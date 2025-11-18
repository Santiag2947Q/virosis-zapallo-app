# app_virosis.py

from pathlib import Path
import io

import cv2
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ========= CONFIGURACIÓN =========

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
IMG_SIZE = (160, 160)
CLASS_NAMES = ["SANA", "VIROSIS"]   # 0 = SANAS, 1 = VIROSIS


def recortar_hoja(img_bgr: np.ndarray) -> np.ndarray | None:
    """Misma función de recorte que usamos al entrenar (espera BGR)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, mask = cv2.threshold(
        blur, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    if np.mean(mask == 255) > 0.5:
        mask = 255 - mask

    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    ys, xs = np.where(mask == 255)
    if len(ys) == 0:
        return None

    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()

    return img_bgr[y1:y2, x1:x2]


@st.cache_resource
def cargar_modelo():
    model_path = MODELS_DIR / "modelo_virosis.keras"
    if not model_path.exists():
        raise FileNotFoundError(f"No se encontró el modelo en {model_path}")
    model = tf.keras.models.load_model(str(model_path))
    return model


def predecir_desde_pil(img_pil: Image.Image):
    """
    Recibe una imagen PIL (de cámara o upload),
    recorta la hoja, la preprocesa y devuelve (clase, prob, imagen_rgb_recortada).
    """
    model = cargar_modelo()

    img_pil = img_pil.convert("RGB")
    img_np = np.array(img_pil)          # RGB
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    crop = recortar_hoja(img_bgr)
    if crop is None:
        crop = img_bgr

    crop = cv2.resize(crop, IMG_SIZE)
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    x = crop_rgb.astype(np.float32)
    x = preprocess_input(x)
    x = np.expand_dims(x, axis=0)

    prob = float(cargar_modelo().predict(x)[0][0])   # prob de VIROSIS
    idx = 1 if prob >= 0.5 else 0
    etiqueta = CLASS_NAMES[idx]

    return etiqueta, prob, crop_rgb


# ========= INTERFAZ STREAMLIT =========

st.set_page_config(page_title="Detector de Virosis en Hojas", page_icon="🌿")

st.title("🌿 Detector de Virosis en Hojas de Zapallo")
st.write("Tómale una foto a la hoja o sube una imagen, y el modelo te dirá si está **SANA** o tiene **VIROSIS**.")

tab1, tab2 = st.tabs(["📷 Cámara", "📁 Subir imagen"])

imagen_pil = None

with tab1:
    st.subheader("Usar cámara")
    foto = st.camera_input("Toma la foto de la hoja:")
    if foto is not None:
        imagen_pil = Image.open(io.BytesIO(foto.getvalue()))

with tab2:
    st.subheader("Subir archivo")
    archivo = st.file_uploader("Sube una foto de la hoja", type=["jpg", "jpeg", "png"])
    if archivo is not None:
        imagen_pil = Image.open(archivo)

if imagen_pil is not None:
    st.write("Procesando imagen...")
    etiqueta, prob, crop_rgb = predecir_desde_pil(imagen_pil)

    prob_viro = prob
    prob_sana = 1.0 - prob_viro

    if etiqueta == "VIROSIS":
        texto = f"🔴 **VIROSIS** (p = {prob_viro:.2%})"
    else:
        texto = f"🟢 **SANA** (p virosis = {prob_viro:.2%})"

    st.image(crop_rgb, caption=texto, use_column_width=True)

    st.metric("Prob. VIROSIS", f"{prob_viro:.2%}")
    st.metric("Prob. SANA", f"{prob_sana:.2%}")
else:
    st.info("Usa la cámara o sube una foto para analizar la hoja.")
