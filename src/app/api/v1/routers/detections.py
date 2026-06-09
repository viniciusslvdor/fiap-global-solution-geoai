from fastapi import APIRouter, File, UploadFile

from app.api.v1.services.inference import run_inference
from app.core.schemas import PredictResponse

router = APIRouter(prefix="/detect", tags=["detections"])


@router.post("/{model_key}", response_model=PredictResponse)
async def detect(model_key: str, file: UploadFile = File(...)) -> PredictResponse:
    return await run_inference(model_key, file, expected_task_type="detection")