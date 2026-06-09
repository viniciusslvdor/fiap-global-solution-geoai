from app.core.config import DB_PATH
from app.db.sqlite import PredictionRepository
from app.ml.registry import registry

prediction_repository = PredictionRepository(DB_PATH)
model_registry = registry
