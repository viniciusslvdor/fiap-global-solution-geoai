from fastapi import FastAPI

from app.api.v1.api import api_router
from app.core.config import API_TITLE, API_VERSION

app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description="API para workloads geoespaciais de ML com suporte a multiplos modelos.",
)

app.include_router(api_router, prefix="/api/v1")


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Geospatial ML API online.",
        "docs": "/docs",
        "version": API_VERSION,
    }
