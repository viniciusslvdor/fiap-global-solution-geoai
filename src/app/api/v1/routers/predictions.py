from fastapi import APIRouter, File, UploadFile

from app.api.v1.services.inference import run_inference
from app.core.schemas import PredictResponse, PredictionRecord

router = APIRouter(prefix="/predict", tags=["predictions"])


@router.post("/{model_key}", response_model=PredictResponse)
async def predict(model_key: str, file: UploadFile = File(...)) -> PredictResponse:
    return await run_inference(model_key, file)


@router.get("/recent", response_model=list[PredictionRecord])
def recent_predictions(limit: int = 20) -> list[PredictionRecord]:
    from app.api.dependencies import prediction_repository

    return prediction_repository.fetch_recent(limit=limit)
