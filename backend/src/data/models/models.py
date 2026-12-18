import json
from pathlib import Path
from src.core.types import ModelSpec

MODELS_DIR = Path(__file__).parent

def load_models(directory: Path = MODELS_DIR) -> dict[str, ModelSpec]:
    models: dict[str, ModelSpec] = {}
    for path in sorted(directory.glob("*.json")):
        with path.open(encoding="utf-8-sig") as f:
            rows = json.load(f)
        for row in rows:
            try:
                spec = ModelSpec.from_dict(row)
            except KeyError as missing:
                raise ValueError(
                    f"{path.name}: model '{row.get('id', '?')}' is missing field {missing}"
                ) from None
            if spec.id in models:
                raise ValueError(f"{path.name}: duplicate model id '{spec.id}'")
            models[spec.id] = spec
    return models

MODELS: dict[str, ModelSpec] = load_models()

def get_model(key: str) -> ModelSpec:
    if key in MODELS:
        return MODELS[key]
    for model in MODELS.values():
        if model.name.lower() == key.lower():
            return model
    raise ValueError(f"Unknown model '{key}'. Try list_models() to see the options.")

def list_models(status: str | None = "active", type: str | None = None) -> list[ModelSpec]:
    return [
        m for m in MODELS.values()
        if (status is None or m.status == status) and (type is None or m.type == type)
    ]