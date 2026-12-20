from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient


class FakeGeminiError(Exception):
    def __init__(self, status_code):
        super().__init__(f"Gemini failed with status {status_code}")
        self.status_code = status_code


class FakeModels:
    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append((model, contents, config))
        outcome = self.outcomes[model]
        if isinstance(outcome, list):
            outcome = outcome.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def configure_fake_gemini(monkeypatch, outcomes, models):
    from ChatBot import chatbot

    fake_models = FakeModels(outcomes)
    fake_client = SimpleNamespace(models=fake_models)
    monkeypatch.setattr(chatbot, "get_client", lambda: fake_client)
    monkeypatch.setattr(chatbot, "get_models", lambda: models)
    monkeypatch.setattr(chatbot, "get_timeout_seconds", lambda: 30.0)
    monkeypatch.setattr(chatbot, "get_cooldown_seconds", lambda: 300.0)
    monkeypatch.setattr(chatbot, "_model_cooldowns", {})
    monkeypatch.setattr(chatbot.time, "sleep", lambda _: None)
    return chatbot, fake_models


def test_first_model_fails_then_second_succeeds(monkeypatch):
    chatbot, fake_models = configure_fake_gemini(
        monkeypatch,
        {
            "model-a": FakeGeminiError(400),
            "model-b": SimpleNamespace(text="second answer"),
        },
        ["model-a", "model-b"],
    )

    assert chatbot._ask_model("prompt") == "second answer"
    assert [call[0] for call in fake_models.calls] == ["model-a", "model-b"]


@pytest.mark.parametrize("status_code", [429, 503])
def test_retry_on_retryable_status(monkeypatch, status_code):
    chatbot, fake_models = configure_fake_gemini(
        monkeypatch,
        {
            "model-a": [
                FakeGeminiError(status_code),
                SimpleNamespace(text="retry answer"),
            ],
        },
        ["model-a"],
    )

    assert chatbot._ask_model("prompt") == "retry answer"
    assert [call[0] for call in fake_models.calls] == ["model-a", "model-a"]
    assert fake_models.calls[0][2].http_options.timeout == 30000


@pytest.mark.parametrize(
    "failure",
    [FakeGeminiError(504), TimeoutError("timeout")],
    ids=["504", "timeout"],
)
def test_504_or_timeout_does_not_retry(monkeypatch, failure):
    chatbot, fake_models = configure_fake_gemini(
        monkeypatch,
        {
            "model-a": failure,
            "model-b": SimpleNamespace(text="next model answer"),
        },
        ["model-a", "model-b"],
    )

    assert chatbot._ask_model("prompt") == "next model answer"
    assert [call[0] for call in fake_models.calls] == ["model-a", "model-b"]


def test_cooldown_skips_failed_model(monkeypatch):
    chatbot, fake_models = configure_fake_gemini(
        monkeypatch,
        {
            "model-a": FakeGeminiError(400),
            "model-b": SimpleNamespace(text="answer"),
        },
        ["model-a", "model-b"],
    )

    assert chatbot._ask_model("first") == "answer"
    assert chatbot._ask_model("second") == "answer"
    assert [call[0] for call in fake_models.calls] == [
        "model-a",
        "model-b",
        "model-b",
    ]


def test_all_models_fail_returns_friendly_503(monkeypatch):
    from ChatBot import api, chatbot

    fake_models = FakeModels(
        {
            "model-a": FakeGeminiError(503),
            "model-b": FakeGeminiError(504),
        }
    )
    fake_client = SimpleNamespace(models=fake_models)
    monkeypatch.setattr(chatbot, "get_client", lambda: fake_client)
    monkeypatch.setattr(chatbot, "get_models", lambda: ["model-a", "model-b"])
    monkeypatch.setattr(chatbot, "get_timeout_seconds", lambda: 30.0)
    monkeypatch.setattr(chatbot, "get_cooldown_seconds", lambda: 300.0)
    monkeypatch.setattr(chatbot, "_model_cooldowns", {})
    monkeypatch.setattr(chatbot.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        chatbot,
        "get_rag_context_with_sources",
        lambda *args, **kwargs: ("retrieved context", []),
    )

    with TestClient(api.app) as test_client:
        response = test_client.post("/chat", json={"message": "question"})

    assert response.status_code == 503
    assert response.json()["detail"] == api.FRIENDLY_CHAT_ERROR


def test_unexpected_chat_error_returns_generic_500(monkeypatch):
    from ChatBot import api

    def fail_chat(*args, **kwargs):
        raise RuntimeError("database connection details")

    monkeypatch.setattr(api, "chat_once", fail_chat)

    with TestClient(api.app) as test_client:
        response = test_client.post("/chat", json={"message": "question"})

    assert response.status_code == 500
    assert response.json()["detail"] == api.GENERIC_CHAT_ERROR
