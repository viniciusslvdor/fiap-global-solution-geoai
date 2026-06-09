from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    services: dict[str, str]


class ModelInfo(BaseModel):
    key: str
    task_type: Literal["classification", "detection"]
    display_name: str
    description: str
    status: str


class PredictionRecord(BaseModel):
    id: int | None = None
    timestamp: datetime
    model_key: str
    task_type: str
    image_name: str
    predicted_class: str
    confidence: float
    raw_result: dict[str, Any] = Field(default_factory=dict)


class ClassificationResult(BaseModel):
    model_key: str
    task_type: Literal["classification"] = "classification"
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]


class DetectionBox(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionResult(BaseModel):
    model_key: str
    task_type: Literal["detection"] = "detection"
    ship_count: int
    alert: str
    detections: list[DetectionBox]


class PredictResponse(BaseModel):
    result: ClassificationResult | DetectionResult
    stored: bool


class LandUsePredictResponse(BaseModel):
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
