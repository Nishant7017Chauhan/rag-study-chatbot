import logging

from ChatBot import config


def _write_dotenv(path, contents):
    path.write_text(contents, encoding="utf-8")


def test_environment_value_uses_dotenv_when_variable_is_missing(
    tmp_path, monkeypatch
):
    dotenv_path = tmp_path / ".env"
    _write_dotenv(
        dotenv_path,
        "# comment\r\nDATABASE_URL = 'postgresql://dotenv'\r\n",
    )
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(config, "DOTENV_PATH", dotenv_path)

    assert config.get_environment_value("DATABASE_URL") == "postgresql://dotenv"


def test_environment_value_prefers_real_environment_variable(
    tmp_path, monkeypatch
):
    dotenv_path = tmp_path / ".env"
    _write_dotenv(dotenv_path, "DATABASE_URL=postgresql://dotenv\r\n")
    monkeypatch.setenv("DATABASE_URL", "postgresql://environment")
    monkeypatch.setattr(config, "DOTENV_PATH", dotenv_path)

    assert config.get_environment_value("DATABASE_URL") == "postgresql://environment"


def test_environment_value_does_not_log_value(tmp_path, monkeypatch, caplog):
    dotenv_path = tmp_path / ".env"
    secret = "postgresql://dotenv-secret"
    _write_dotenv(dotenv_path, f"DATABASE_URL={secret}\r\n")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(config, "DOTENV_PATH", dotenv_path)

    with caplog.at_level(logging.INFO):
        config.get_environment_value("DATABASE_URL")

    assert secret not in caplog.text
