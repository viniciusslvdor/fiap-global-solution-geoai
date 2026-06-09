from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.core.schemas import ModelInfo
from app.ml.classifiers.land_use import LandUseClassifier
from app.ml.detectors.ship_detector import ShipDetector


@dataclass
class ModelRegistration:
    key: str
    task_type: Literal["classification", "detection"]
    display_name: str
    description: str
    service: object


class ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[str, ModelRegistration] = {}

    def register(self, registration: ModelRegistration) -> None:
        self._models[registration.key] = registration

    def get(self, key: str) -> ModelRegistration:
        if key not in self._models:
            raise KeyError(f"Modelo nao registrado: {key}")
        return self._models[key]

    def list_models(self) -> list[ModelInfo]:
        models: list[ModelInfo] = []
        for registration in self._models.values():
            status = getattr(registration.service, "status", "unknown")
            models.append(
                ModelInfo(
                    key=registration.key,
                    task_type=registration.task_type,
                    display_name=registration.display_name,
                    description=registration.description,
                    status=status,
                )
            )
        return models


registry = ModelRegistry()
registry.register(
    ModelRegistration(
        key="land-use-classifier",
        task_type="classification",
        display_name="Land Use Classifier",
        description="Classificacao de uso do solo com EuroSAT MS.",
        service=LandUseClassifier(),
    )
)
registry.register(
    ModelRegistration(
        key="ship-detector",
        task_type="detection",
        display_name="Ship Detector",
        description="Detector de navios em imagens espaciais com YOLOv8.",
        service=ShipDetector(),
    )
)
