from fastapi import APIRouter

from app.api.v1.routers.health import router as health_router
from app.api.v1.routers.detections import router as detections_router
from app.api.v1.routers.land_use import router as land_use_router
from app.api.v1.routers.models import router as models_router
from app.api.v1.routers.predictions import router as predictions_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(detections_router)
api_router.include_router(land_use_router)
api_router.include_router(models_router)
api_router.include_router(predictions_router)
