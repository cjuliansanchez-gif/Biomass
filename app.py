"""App Streamlit: predicción de biomasa de pasturas a partir de una imagen.

Pipeline (idéntico al notebook de entrenamiento):
imagen -> resize (W x H) -> normalización ImageNet -> DINOv2 congelado
-> [CLS ; promedio de parches] -> modelo sklearn (Ridge) -> 3 componentes
-> GDM = Verde + Trébol ; Total = Verde + Muerto + Trébol
"""
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps
from transformers import AutoModel

MODEL_DIR = Path(__file__).parent / "modelo"
MODEL_FILE = MODEL_DIR / "modelo_final.joblib"
CONFIG_FILE = MODEL_DIR / "config.json"

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

LABELS = {
    "Dry_Total_g": "Biomasa seca total",
    "Dry_Green_g": "Vegetación verde seca",
    "Dry_Dead_g": "Material muerto seco",
    "Dry_Clover_g": "Trébol seco",
    "GDM_g": "Materia verde seca (GDM)",
}

st.set_page_config(page_title="Biomasa de pasturas", page_icon="🌿", layout="wide")


@st.cache_resource(show_spinner="Cargando modelo (la primera vez puede tardar)...")
def load_models():
    """Carga config, regresor entrenado y backbone DINOv2 (una sola vez)."""
    config = json.loads(CONFIG_FILE.read_text())
    regressor = joblib.load(MODEL_FILE)

    local_backbone = MODEL_DIR / "dinov2_base"
    source = str(local_backbone) if local_backbone.exists() else config["backbone"]
    backbone = AutoModel.from_pretrained(source).eval()  # CPU
    return config, regressor, backbone


def preprocess(img: Image.Image, width: int, height: int) -> torch.Tensor:
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = img.resize((width, height), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
    return (x - MEAN) / STD


@torch.no_grad()
def embed(images, backbone, width, height, batch_size=8) -> np.ndarray:
    feats = []
    for i in range(0, len(images), batch_size):
        batch = torch.stack([preprocess(im, width, height) for im in images[i:i + batch_size]])
        out = backbone(pixel_values=batch).last_hidden_state
        feats.append(torch.cat([out[:, 0], out[:, 1:].mean(dim=1)], dim=1).numpy())
    return np.concatenate(feats)


def complete_targets(pred3: np.ndarray) -> pd.DataFrame:
    pred3 = np.clip(pred3, 0, None)  # la biomasa no puede ser negativa
    green, dead, clover = pred3.T
    return pd.DataFrame({
        "Dry_Total_g": green + dead + clover,
        "Dry_Green_g": green,
        "Dry_Dead_g": dead,
        "Dry_Clover_g": clover,
        "GDM_g": green + clover,
    })


# ----------------------------- Interfaz -----------------------------
st.title("🌿 Estimación de biomasa de pasturas")
st.caption("Sube una o varias fotos cenitales (vista desde arriba) de pastura y el modelo "
           "estima la biomasa seca en gramos.")

with st.sidebar:
    st.header("Acerca del modelo")
    st.markdown(
        "- **Extractor:** DINOv2 (congelado)\n"
        "- **Regresor:** Ridge sobre los embeddings\n"
        "- **Entrada:** solo la imagen\n"
        "- **R² ponderado (validación cruzada agrupada por fecha):** ≈ 0.58\n\n"
        "Es un *baseline* entrenado con ~357 imágenes: úsalo como estimación "
        "orientativa, no como medición exacta."
    )

if not (MODEL_FILE.exists() and CONFIG_FILE.exists()):
    st.error("No se encontró `modelo/modelo_final.joblib` o `modelo/config.json`. "
             "Cópialos a la carpeta `modelo/` junto a `app.py`.")
    st.stop()

config, regressor, backbone = load_models()
W, H = config["img_width"], config["img_height"]

files = st.file_uploader("Imágenes (JPG o PNG)", type=["jpg", "jpeg", "png"],
                         accept_multiple_files=True)

if not files:
    st.info("Sube al menos una imagen para empezar.")
    st.stop()

images, names = [], []
for f in files:
    try:
        images.append(Image.open(io.BytesIO(f.getvalue())))
        names.append(f.name)
    except Exception:
        st.warning(f"No se pudo abrir «{f.name}». Se omite.")

if not images:
    st.stop()

# El modelo se entrenó con imágenes 2:1 (2000x1000). Avisamos si difiere mucho.
for im, name in zip(images, names):
    ratio = im.width / im.height
    if not 1.7 <= ratio <= 2.3:
        st.warning(f"«{name}» tiene proporción {ratio:.2f}:1 (el entrenamiento usó ~2:1). "
                   "La imagen se deformará al redimensionarla y la predicción puede ser menos fiable.")

if st.button("Predecir biomasa", type="primary"):
    with st.spinner("Calculando..."):
        X = embed(images, backbone, W, H)
        preds = complete_targets(regressor.predict(X))
    preds.insert(0, "imagen", names)
    st.session_state["preds"] = preds
    st.session_state["images"] = images

if "preds" in st.session_state and len(st.session_state["preds"]) == len(images):
    preds = st.session_state["preds"]

    st.subheader("Resultados")
    for i, (im, row) in enumerate(zip(images, preds.itertuples(index=False))):
        c1, c2 = st.columns([1, 1])
        with c1:
            st.image(im, caption=row.imagen, use_container_width=True)
        with c2:
            st.metric("Biomasa seca total", f"{row.Dry_Total_g:.1f} g")
            comp = pd.DataFrame({
                "Componente": ["Verde", "Muerto", "Trébol"],
                "Gramos": [row.Dry_Green_g, row.Dry_Dead_g, row.Dry_Clover_g],
            }).set_index("Componente")
            st.bar_chart(comp)
            st.caption(f"Materia verde seca (GDM): {row.GDM_g:.1f} g")
        if i < len(images) - 1:
            st.divider()

    table = preds.rename(columns={"imagen": "Imagen", **LABELS}).round(2)
    st.subheader("Tabla completa (g)")
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button("Descargar CSV", table.to_csv(index=False).encode("utf-8"),
                       file_name="predicciones_biomasa.csv", mime="text/csv")
