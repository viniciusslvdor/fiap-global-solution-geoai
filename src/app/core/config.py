from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
MODELS_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "predictions.db"
LAND_USE_MODEL_PATH = MODELS_DIR / "land_use_eurosat.keras"
SHIP_DETECTOR_MODEL_DIR = MODELS_DIR / "ship_detector"

SHIP_ALERT_THRESHOLD = 15

LAND_USE_LABELS = [
    "water",
    "agriculture",
    "industrial_area",
    "urban_area",
    "forest",
    "pasture",
]

LAND_USE_IMAGE_SIZE = 64
API_TITLE = "Geospatial ML API"
API_VERSION = "1.0.0"
