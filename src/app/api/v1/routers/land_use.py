from fastapi import APIRouter, File, UploadFile

from app.api.v1.routers.predictions import predict
from app.core.schemas import PredictResponse

router = APIRouter(prefix="/land-use", tags=["land-use"])


@router.post("/predict", response_model=PredictResponse)
async def predict_land_use(file: UploadFile = File(...)) -> PredictResponse:
    return await predict("land-use-classifier", file)
