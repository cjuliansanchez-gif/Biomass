# App de estimación de biomasa (Streamlit)

## Estructura
```
biomasa_app/
├── app.py
├── requirements.txt
└── modelo/
    ├── modelo_final.joblib   # sale de la sección 10 del notebook
    └── config.json           # idem
```
Opcional: `modelo/dinov2_base/` (si la guardaste con `model.save_pretrained`).
Si no existe, la app descarga `facebook/dinov2-base` desde Hugging Face la primera vez.

## Ejecutar en local
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Publicar en Streamlit Community Cloud
1. Sube la carpeta a un repositorio de GitHub (incluye `modelo/`).
2. En https://share.streamlit.io crea una app apuntando a `app.py`.
3. Fija en `requirements.txt` la versión de scikit-learn usada en Colab.
