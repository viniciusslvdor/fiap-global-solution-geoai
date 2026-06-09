from __future__ import annotations

from datetime import datetime

from fastapi import File, HTTPException, UploadFile, status

from app.api.dependencies import model_registry, prediction_repository
from app.core.schemas import ClassificationResult, DetectionResult, PredictResponse, PredictionRecord


async def run_inference(model_key: str, file: UploadFile, expected_task_type: str | None = None) -> PredictResponse:
    try:
        registration = model_registry.get(model_key)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    if expected_task_type is not None and registration.task_type != expected_task_type:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Modelo {model_key} nao e do tipo {expected_task_type}.",
        )

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Arquivo vazio.")

    if not hasattr(registration.service, "predict_bytes"):
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail=f"Modelo {model_key} ainda nao esta disponivel para inferencia.",
        )

    result = registration.service.predict_bytes(payload, file.filename or "upload.bin")
    if isinstance(result, ClassificationResult):
        predicted_class = result.predicted_class
        confidence = result.confidence
    elif isinstance(result, DetectionResult):
        predicted_class = "ship" if result.ship_count > 0 else "no_ship"
        confidence = max((box.confidence for box in result.detections), default=0.0)
    else:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Resultado de inferencia invalido.")

    record = PredictionRecord(
        timestamp=datetime.utcnow(),
        model_key=model_key,
        task_type=registration.task_type,
        image_name=file.filename or "upload.bin",
        predicted_class=predicted_class,
        confidence=confidence,
        raw_result=result.model_dump(),
    )
    prediction_repository.save_prediction(record)

    return PredictResponse(result=result, stored=True)