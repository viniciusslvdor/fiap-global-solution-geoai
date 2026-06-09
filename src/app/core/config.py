from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
MODELS_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "solo_predictions.db"
LAND_USE_MODEL_PATH = MODELS_DIR / "solo_eurosat.keras"
SHIP_DETECTOR_MODEL_DIR = MODELS_DIR / "ship_detector"

SHIP_ALERT_THRESHOLD = 15

LAND_USE_LABELS = [
    "agua",
    "agricultura",
    "area_industrial",
    "area_urbana",
    "floresta",
    "pastagem",
]

LAND_USE_IMAGE_SIZE = 64
API_TITLE = "Geospatial ML API"
API_VERSION = "1.0.0"
