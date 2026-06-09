from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
import tifffile

from app.core.config import LAND_USE_IMAGE_SIZE, LAND_USE_LABELS, LAND_USE_MODEL_PATH
from app.core.schemas import ClassificationResult

RGB_BAND_INDICES = (3, 2, 1)


class LandUseClassifier:
    def __init__(self, model_path: Path = LAND_USE_MODEL_PATH) -> None:
        self.model_path = model_path
        self.labels = LAND_USE_LABELS
        self.image_size = LAND_USE_IMAGE_SIZE
        self._model: tf.keras.Model | None = None

    @property
    def status(self) -> str:
        return "ready" if self.model_path.exists() else "missing_model"

    def _load_model(self) -> tf.keras.Model:
        if self._model is None:
            if not self.model_path.exists():
                raise FileNotFoundError(f"Modelo nao encontrado em {self.model_path}")
            self._model = tf.keras.models.load_model(self.model_path)
        return self._model

    def _normalize_to_255(self, array: np.ndarray) -> np.ndarray:
        array = array.astype(np.float32)
        min_val = float(np.min(array))
        max_val = float(np.max(array))
        if max_val > min_val:
            array = (array - min_val) / (max_val - min_val) * 255.0
        else:
            array = np.zeros_like(array, dtype=np.float32)
        return array

    def _prepare_tiff_array(self, array: np.ndarray) -> np.ndarray:
        if array.ndim == 2:
            array = np.stack([array, array, array], axis=-1)
        elif array.ndim == 3 and array.shape[0] in (3, 4, 13) and array.shape[-1] not in (3, 4, 13):
            array = np.transpose(array, (1, 2, 0))
        elif array.ndim != 3:
            raise ValueError(f"Formato TIFF nao suportado: {array.shape}")

        channels = array.shape[-1]
        if channels >= 13:
            array = array[..., list(RGB_BAND_INDICES)]
        elif channels == 4:
            array = array[..., :3]
        elif channels == 1:
            array = np.repeat(array, 3, axis=-1)
        elif channels != 3:
            raise ValueError(f"Numero de canais nao suportado: {channels}")

        array = self._normalize_to_255(array)
        return array

    def _load_image_bytes(self, image_bytes: bytes, filename: str) -> np.ndarray:
        suffix = Path(filename).suffix.lower()
        if suffix in {".tif", ".tiff"}:
            with tifffile.TiffFile(io.BytesIO(image_bytes)) as tif:
                array = tif.asarray()
            array = self._prepare_tiff_array(np.asarray(array))
        else:
            with Image.open(io.BytesIO(image_bytes)) as image:
                image = image.convert("RGB")
                array = np.array(image, dtype=np.float32)

        array = tf.image.resize(array, [self.image_size, self.image_size]).numpy().astype(np.float32)
        return np.expand_dims(array, axis=0)

    def predict_bytes(self, image_bytes: bytes, filename: str) -> ClassificationResult:
        model = self._load_model()
        batch = self._load_image_bytes(image_bytes, filename)
        probabilities = model.predict(batch, verbose=0)[0]
        predicted_index = int(np.argmax(probabilities))
        predicted_class = self.labels[predicted_index]
        confidence = float(probabilities[predicted_index])

        return ClassificationResult(
            model_key="land-use-classifier",
            predicted_class=predicted_class,
            confidence=confidence,
            probabilities={label: float(probabilities[idx]) for idx, label in enumerate(self.labels)},
        )
