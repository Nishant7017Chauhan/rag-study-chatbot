import pytest


@pytest.fixture(autouse=True)
def reset_auth_rate_limit_state():
    from ChatBot import auth

    with auth._auth_attempts_lock:
        auth._auth_attempts.clear()
        auth._last_auth_attempt_cleanup = 0.0
    yield
    with auth._auth_attempts_lock:
        auth._auth_attempts.clear()
