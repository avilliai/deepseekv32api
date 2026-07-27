from fastapi import APIRouter
router = APIRouter()

SUPPORTED_MODELS = ["deepseek/deepseek-v3.2"]
DEFAULT_MODEL = "deepseek/deepseek-v3.2"


def normalize_model(model: object) -> str:
    """Return a model identifier accepted by the upstream service.

    The proxy currently exposes a single model.  Clients often send a
    provider-specific alias (or an empty/null value), so keep the endpoint
    compatible by routing every unsupported value to the configured default
    instead of forwarding it upstream.
    """
    if isinstance(model, str) and model in SUPPORTED_MODELS:
        return model
    return DEFAULT_MODEL


@router.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{"id": m, "object": "model", "created": 1700000000, "owned_by": "deepseek"} for m in SUPPORTED_MODELS]
    }
