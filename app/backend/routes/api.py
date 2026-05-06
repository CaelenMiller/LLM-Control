from fastapi import APIRouter

from app.backend.model_registry import get_model_registry
from app.backend.sample_data import DASHBOARD_SUMMARY, DATASET_REGISTRY

router = APIRouter()


@router.get("/status")
def get_status():
    return DASHBOARD_SUMMARY


@router.get("/models")
def get_models():
    return {"models": get_model_registry()}


@router.get("/models/{model_id}")
def get_model(model_id: str):
    for model in get_model_registry():
        if model["id"] == model_id:
            return model
    return {"error": f"Unknown model id: {model_id}"}


@router.get("/datasets")
def get_datasets():
    return {"datasets": DATASET_REGISTRY}
