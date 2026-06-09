from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from ultralytics import YOLO

from app.core.config import SHIP_ALERT_THRESHOLD, SHIP_DETECTOR_MODEL_DIR
from app.core.schemas import DetectionBox, DetectionResult


class ShipDetector:
    def __init__(self, model_dir: Path = SHIP_DETECTOR_MODEL_DIR) -> None:
        self.model_dir = model_dir
        self._model: YOLO | None = None
        self._model_path: Path | None = None

    @property
    def status(self) -> str:
        return "ready" if self._resolve_model_path() is not None else "missing_model"

    def _resolve_model_path(self) -> Path | None:
        if self._model_path is not None and self._model_path.exists():
            return self._model_path

        candidates = sorted(
            self.model_dir.rglob("best.pt") if self.model_dir.exists() else [],
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            self._model_path = candidates[0]
            return self._model_path

        return None

    def _load_model(self) -> YOLO:
        model_path = self._resolve_model_path()
        if model_path is None:
            raise FileNotFoundError(
                f"Modelo de deteccao nao encontrado em {self.model_dir}. "
                "Treine o notebook e salve o best.pt nessa estrutura."
            )

        if self._model is None:
            self._model = YOLO(str(model_path))
        return self._model

    def _load_image_bytes(self, image_bytes: bytes) -> np.ndarray:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image = image.convert("RGB")
            array = np.array(image, dtype=np.uint8)
        return array

    def predict_bytes(self, image_bytes: bytes, filename: str) -> DetectionResult:
        model = self._load_model()
        image = self._load_image_bytes(image_bytes)
        results = model.predict(image, verbose=False)
        first_result = results[0]

        boxes: list[DetectionBox] = []
        class_names = first_result.names
        for box in first_result.boxes:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
            boxes.append(
                DetectionBox(
                    class_id=class_id,
                    class_name=class_names.get(class_id, "ship"),
                    confidence=confidence,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )

        ship_count = len(boxes)
        alert = "alta_concentracao" if ship_count >= SHIP_ALERT_THRESHOLD else "normal"

        return DetectionResult(
            model_key="ship-detector",
            ship_count=ship_count,
            alert=alert,
            detections=boxes,
        )