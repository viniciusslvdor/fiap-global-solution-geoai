from fastapi import APIRouter

from app.api.dependencies import model_registry
from app.core.schemas import ModelInfo

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=list[ModelInfo])
def list_models() -> list[ModelInfo]:
    return model_registry.list_models()
