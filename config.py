import os
from google import genai
from google.genai import types


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
)


def get_models() -> list[str]:
    configured_models = os.getenv("GEMINI_MODELS")
    if configured_models is None:
        return list(DEFAULT_MODELS)
    models = [model.strip() for model in configured_models.split(",") if model.strip()]
    if not models:
        raise RuntimeError("GEMINI_MODELS must contain at least one model name.")
    return models


def _read_positive_float(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a positive number.") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be a positive number.")
    return value


def get_timeout_seconds() -> float:
    return _read_positive_float("GEMINI_TIMEOUT_SECONDS", 30.0)


def get_cooldown_seconds() -> float:
    return _read_positive_float("MODEL_COOLDOWN_SECONDS", 300.0)


def _read_key_from_dotenv(dotenv_path=".env"):
    if not os.path.exists(dotenv_path):
        return None
    with open(dotenv_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and value:
                return value
    return None


def get_api_key():
    return (
        os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or _read_key_from_dotenv(os.path.join(BASE_DIR, ".env"))
    )


api_key = get_api_key()
client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=30000)) if api_key else None


def get_client():
    if client is None:
        raise RuntimeError(
            "API key not found. Set GEMINI_API_KEY in PowerShell, or create .env with GEMINI_API_KEY=your_key"
        )
    return client
