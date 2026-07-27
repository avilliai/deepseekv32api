from fastapi import APIRouter
router = APIRouter()

SUPPORTED_MODELS = ["deepseek/deepseek-v3.2"]
DEFAULT_MODEL = "deepseek/deepseek-v3.2"

@router.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{"id": m, "object": "model", "created": 1700000000, "owned_by": "deepseek"} for m in SUPPORTED_MODELS]
    }