import time

try:
    from ChatBot.config import get_api_key, get_models
except ImportError:
    from config import get_api_key, get_models

from google import genai
from google.genai import types


client = genai.Client(
    api_key=get_api_key(),
    http_options=types.HttpOptions(timeout=20000),
)

for round_no in (1, 2):
    for model_name in get_models():
        started_at = time.perf_counter()
        try:
            client.models.generate_content(model=model_name, contents="Say hi")
            print(
                round_no,
                model_name,
                "OK",
                round(time.perf_counter() - started_at, 2),
                "s",
                flush=True,
            )
        except Exception as exc:
            # Never print exception text: Gemini errors can include request details.
            print(
                round_no,
                model_name,
                "FAIL",
                round(time.perf_counter() - started_at, 2),
                "s",
                type(exc).__name__,
                flush=True,
            )
