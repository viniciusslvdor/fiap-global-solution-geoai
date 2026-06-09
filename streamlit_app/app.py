from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageDraw
import tifffile

API_BASE_URL = "http://127.0.0.1:8000/api/v1"
LAND_USE_MODEL_KEY = "land-use-classifier"
SHIP_MODEL_KEY = "ship-detector"
SUPPORTED_TYPES = ["tif", "tiff", "png", "jpg", "jpeg", "bmp", "webp"]

st.set_page_config(page_title="Geospatial ML", layout="wide")
st.title("Geospatial ML Control Panel")
st.caption("POC para classificacao de uso do solo e deteccao de navios integrada por API.")

with st.sidebar:
    st.header("API")
    api_base_url = st.text_input("Base URL", value=API_BASE_URL)
    st.caption("Suba a API FastAPI antes de usar a interface.")


def fetch_json(url: str) -> tuple[bool, object]:
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        return True, response.json()
    except requests.RequestException as exc:
        return False, str(exc)


ok, models_payload = fetch_json(f"{api_base_url}/models")
if not ok:
    st.error(f"Nao foi possivel acessar a API: {models_payload}")
    st.stop()

models_df = pd.DataFrame(models_payload)

def post_file(url: str, uploaded_file) -> tuple[bool, object]:
    files = {
        "file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type or "application/octet-stream")
    }
    try:
        response = requests.post(url, files=files, timeout=120)
        response.raise_for_status()
        return True, response.json()
    except requests.RequestException as exc:
        return False, str(exc)


def file_to_image(uploaded_file) -> Image.Image:
    suffix = Path(uploaded_file.name).suffix.lower()
    payload = uploaded_file.getvalue()

    if suffix in {".tif", ".tiff"}:
        array = np.asarray(tifffile.imread(io.BytesIO(payload)))

        if array.ndim == 2:
            array = np.stack([array, array, array], axis=-1)
        elif array.ndim == 3 and array.shape[0] in (3, 4, 13) and array.shape[-1] not in (3, 4, 13):
            array = np.transpose(array, (1, 2, 0))
        elif array.ndim != 3:
            raise ValueError(f"Formato TIFF nao suportado para preview: {array.shape}")

        channels = array.shape[-1]
        if channels >= 13:
            array = array[..., [3, 2, 1]]
        elif channels == 4:
            array = array[..., :3]
        elif channels == 1:
            array = np.repeat(array, 3, axis=-1)
        elif channels != 3:
            raise ValueError(f"Numero de canais nao suportado para preview: {channels}")

        array = array.astype(np.float32)
        min_val = float(array.min())
        max_val = float(array.max())
        if max_val > min_val:
            array = (array - min_val) / (max_val - min_val) * 255.0
        else:
            array = np.zeros_like(array, dtype=np.float32)

        return Image.fromarray(array.astype(np.uint8), mode="RGB")

    return Image.open(io.BytesIO(payload)).convert("RGB")


def render_detections(uploaded_file, detections: list[dict[str, object]]) -> Image.Image:
    image = file_to_image(uploaded_file)
    draw = ImageDraw.Draw(image)

    for detection in detections:
        x1 = float(detection["x1"])
        y1 = float(detection["y1"])
        x2 = float(detection["x2"])
        y2 = float(detection["y2"])
        confidence = float(detection["confidence"])
        class_name = str(detection.get("class_name", "ship"))

        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text((x1 + 4, max(0, y1 - 14)), f"{class_name} {confidence:.2f}", fill="red")

    return image


tabs = st.tabs(["Uso do solo", "Navios", "Modelos", "Historico"])

with tabs[0]:
    st.subheader("Classificacao de uso do solo")
    preview_width = 560
    uploaded_file = st.file_uploader(
        "Envie uma imagem para classificacao",
        type=SUPPORTED_TYPES,
        accept_multiple_files=False,
        key="land_use_uploader",
    )

    if uploaded_file is not None:
        try:
            land_use_preview = file_to_image(uploaded_file)
            st.image(land_use_preview, caption="Imagem enviada", width=preview_width)
        except Exception as exc:
            st.warning(f"Nao foi possivel gerar preview da imagem: {exc}")
        if st.button("Executar inferencia de uso do solo", type="primary"):
            with st.spinner("Enviando imagem para a API..."):
                ok_pred, payload = post_file(f"{api_base_url}/predict/{LAND_USE_MODEL_KEY}", uploaded_file)
                if not ok_pred:
                    st.error(f"Falha na inferencia: {payload}")
                else:
                    result = payload["result"]
                    st.success("Inferencia concluida.")
                    metric_col1, metric_col2 = st.columns(2)
                    metric_col1.metric("Classe prevista", result["predicted_class"])
                    metric_col2.metric("Confianca", f"{result['confidence'] * 100:.2f}%")

                    probs_df = pd.DataFrame(
                        {
                            "classe": list(result["probabilities"].keys()),
                            "probabilidade": list(result["probabilities"].values()),
                        }
                    ).sort_values("probabilidade", ascending=False)
                    st.bar_chart(probs_df.set_index("classe"))
                    st.dataframe(probs_df, use_container_width=True)

with tabs[1]:
    st.subheader("Deteccao de navios")
    preview_width = 560
    ship_file = st.file_uploader(
        "Envie uma imagem para detectar navios",
        type=SUPPORTED_TYPES,
        accept_multiple_files=False,
        key="ship_uploader",
    )

    if ship_file is not None:
        try:
            ship_preview = file_to_image(ship_file)
            st.image(ship_preview, caption="Imagem enviada", width=preview_width)
        except Exception as exc:
            st.warning(f"Nao foi possivel gerar preview da imagem: {exc}")
        if st.button("Executar deteccao de navios", type="primary"):
            with st.spinner("Enviando imagem para a API..."):
                ok_pred, payload = post_file(f"{api_base_url}/detect/{SHIP_MODEL_KEY}", ship_file)
                if not ok_pred:
                    st.error(f"Falha na deteccao: {payload}")
                else:
                    result = payload["result"]
                    detections = result["detections"]
                    st.success("Deteccao concluida.")

                    metric_col1, metric_col2 = st.columns(2)
                    metric_col1.metric("Navios detectados", result["ship_count"])
                    metric_col2.metric("Alerta", result["alert"])

                    if detections:
                        rendered = render_detections(ship_file, detections)
                        st.image(rendered, caption="Deteccao com bounding boxes", width=preview_width)

                        det_df = pd.DataFrame(detections)
                        st.dataframe(det_df, use_container_width=True)
                    else:
                        st.info("Nenhum navio foi detectado nesta imagem.")

with tabs[2]:
    st.subheader("Modelos registrados")
    st.dataframe(models_df, use_container_width=True)
    st.caption("O registry ja inclui classificacao de uso do solo e deteccao de navios.")

with tabs[3]:
    ok_recent, recent_payload = fetch_json(f"{api_base_url}/predict/recent")
    st.subheader("Inferencias recentes")
    if ok_recent:
        recent_df = pd.DataFrame(recent_payload)
        if recent_df.empty:
            st.info("Nenhuma inferencia registrada ainda.")
        else:
            st.dataframe(recent_df, use_container_width=True)
    else:
        st.warning(f"Nao foi possivel carregar historico: {recent_payload}")
