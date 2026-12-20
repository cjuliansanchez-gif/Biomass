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
BACKBONE_DIR = MODEL_DIR / "dinov2_base"
CONFIG_FILE = MODEL_DIR / "config.json"


LABELS = {
    "Dry_Total_g": "Biomasa seca total",
    "Dry_Green_g": "Vegetación verde seca",
    "Dry_Dead_g": "Material muerto seco",
    "Dry_Clover_g": "Trébol seco",
    "GDM_g": "Materia verde seca (GDM)",
}

st.set_page_config(page_title="Biomasa de pasturas", page_icon="🌿", layout="wide")

from utils.style import load_css
from utils.sidebar import render_sidebar

load_css()
render_sidebar()

st.markdown(
    """
    <div class="uc-hero">
        <div class="uc-kicker">Universidade de Coimbra</div>
        <h1>Sistema para la Predicción del Riesgo de Deserción</h1>
        <p>
            Prototipo académico para apoyar la identificación temprana de estudiantes
            que podrían requerir acompañamiento, construido a partir del dataset de la
            Universidad de Coimbra, Portugal.
        </p>
        <div class="uc-badge-row">
            <span class="uc-badge">Random Forest</span>
            <span class="uc-badge">Análisis académico</span>
            <span class="uc-badge">Predicción individual y masiva</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="page-panel">
        <span class="uc-section-label">Introducción</span>
        <h3>Descubra cómo el sistema apoya la permanencia estudiantil</h3>
        <p>
            Esta herramienta une datos académicos y aprendizaje automático para ofrecer
            una visión clara del riesgo de deserción y facilitar intervenciones tempranas.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="feature-card-grid">
        <div class="feature-card">
            <h3>Dashboard académico</h3>
            <p>Explora métricas del modelo, distribuciones clave del dataset y la información que sustenta el análisis.</p>
        </div>
        <div class="feature-card">
            <h3>Predicción individual</h3>
            <p>Ingresa los datos de un estudiante y recibe una evaluación personalizada del riesgo de abandono.</p>
        </div>
        <div class="feature-card">
            <h3>Predicción masiva</h3>
            <p>Procesa archivos CSV completos para generar estimaciones de riesgo en lotes y apoyar decisiones a escala.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("---")

st.info(
    "Seleccione una opción del menú lateral para explorar el dashboard, crear una predicción individual o procesar un archivo CSV."
)
@st.cache_resource(show_spinner="Cargando modelo...")
def load_models():
    """Carga config, regresor y backbone DINOv2 SOLO desde archivos locales."""
    config = json.loads(CONFIG_FILE.read_text())
    regressor = joblib.load(MODEL_FILE)
    # local_files_only=True: nunca se conecta a Hugging Face
    backbone = AutoModel.from_pretrained(BACKBONE_DIR, local_files_only=True).eval()  # CPU
    return config, regressor, backbone


def preprocess(img: Image.Image, width: int, height: int, mean, std) -> torch.Tensor:
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = img.resize((width, height), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
    return (x - mean) / std


@torch.no_grad()
def embed(images, backbone, width, height, mean, std, batch_size=8) -> np.ndarray:
    feats = []
    for i in range(0, len(images), batch_size):
        batch = torch.stack([preprocess(im, width, height, mean, std) for im in images[i:i + batch_size]])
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
st.title("🌿 Estimación de biomasa de pasturas: ")
st.caption("Competencia Kaggle: CSIRO - Image2Biomass Prediction")
st.caption("Sube una o varias fotos cenitales (vista desde arriba) de pastura y el modelo "
           "estima la biomasa seca en gramos.")

with st.sidebar:
    st.header("Acerca del modelo")
    st.markdown(
        "- **Extractor:** DINOv2 (congelado)\n"
        "- **Regresor:** Ridge sobre los embeddings\n"
        "- **Entrada:** solo la imagen\n"
        "- **R² ponderado (validación cruzada agrupada por fecha):** ≈ 0.58\n\n"
        "Es un *baseline* entrenado con ~357 imágenes: úsarlo como estimación "
        "orientativa, no como medición exacta."
    )

missing = [str(p.relative_to(MODEL_DIR.parent)) for p in (MODEL_FILE, CONFIG_FILE)
           if not p.exists()]
if not (BACKBONE_DIR / "config.json").exists():
    missing.append("modelo/dinov2_base/ (pesos de DINOv2)")
if missing:
    st.error("Faltan archivos del modelo: " + ", ".join(missing) + ". Revisa el README.")
    st.stop()

config, regressor, backbone = load_models()
# Compatible con ambos formatos de config (tile_w/tile_h o img_width/img_height)
W = config.get("tile_w", config.get("img_width"))
H = config.get("tile_h", config.get("img_height"))
if W is None or H is None:
    st.error("El config.json no indica el tamaño de imagen (tile_w/tile_h).")
    st.stop()
MEAN = torch.tensor(config.get("mean", [0.485, 0.456, 0.406])).view(3, 1, 1)
STD = torch.tensor(config.get("std", [0.229, 0.224, 0.225])).view(3, 1, 1)

# Esta app solo implementa: 1 tile, sin recorte, embedding [CLS ; promedio de parches]
if (config.get("grid_x", 1), config.get("grid_y", 1)) != (1, 1) or config.get("crop_pct", 0.0):
    st.error("El modelo se entrenó con mosaico (tiles) o recorte, que esta app no implementa.")
    st.stop()
n_expected = getattr(regressor, "n_features_in_", None)
if n_expected is not None and n_expected != 2 * backbone.config.hidden_size:
    st.error(f"El modelo espera {n_expected} características, pero esta app produce "
             f"{2 * backbone.config.hidden_size} (solo embeddings). Probablemente el modelo "
             "usa también características de color, que no están implementadas.")
    st.stop()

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
        X = embed(images, backbone, W, H, MEAN, STD)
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
