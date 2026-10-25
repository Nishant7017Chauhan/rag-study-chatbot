import os
from google import genai

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS = [
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
]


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
client = genai.Client(api_key=api_key) if api_key else None


def get_client():
    if client is None:
        raise RuntimeError(
            "API key not found. Set GEMINI_API_KEY in PowerShell, or create .env with GEMINI_API_KEY=your_key"
        )
    return client
