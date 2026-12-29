from types import SimpleNamespace

import pytest

from backend.app.security import (
    api_key_matches,
    parse_allowed_origins,
    validate_runtime_settings,
)


def test_cors_origins_are_exact_and_never_use_railway_suffix_matching():
    origins = parse_allowed_origins(
        "https://dashboard.example.com",
        "https://admin.example.com, https://preview.example.com/",
        "production",
    )
    assert origins == {
        "https://dashboard.example.com",
        "https://admin.example.com",
        "https://preview.example.com",
    }
    assert "https://attacker.up.railway.app" not in origins
    assert "*" not in origins


def test_development_adds_only_localhost_origins():
    origins = parse_allowed_origins("http://localhost:5173", "", "development")
    assert "http://localhost:5173" in origins
    assert "http://127.0.0.1:5173" in origins


def test_api_key_comparison_requires_nonempty_values():
    assert api_key_matches("secret-value", "secret-value")
    assert not api_key_matches("wrong-value", "secret-value")
    assert not api_key_matches("", "secret-value")
    assert not api_key_matches("secret-value", "")


def test_production_requires_api_key_and_trusted_frontend_origin():
    base = dict(
        ENVIRONMENT="production",
        API_KEY="a-long-random-secret",
        DEMO_MODE=False,
        FRONTEND_ORIGIN="https://dashboard.example.com",
        MAX_REQUEST_BYTES=1048576,
    )
    validate_runtime_settings(SimpleNamespace(**base))

    for overrides, message in [
        ({"API_KEY": ""}, "RECOVERYTWIN_API_KEY"),
        ({"DEMO_MODE": True}, "DEMO_MODE"),
        ({"FRONTEND_ORIGIN": "http://localhost:5173"}, "FRONTEND_ORIGIN"),
        ({"MAX_REQUEST_BYTES": 0}, "MAX_REQUEST_BYTES"),
    ]:
        config = {**base, **overrides}
        with pytest.raises(RuntimeError, match=message):
            validate_runtime_settings(SimpleNamespace(**config))


def test_nonproduction_does_not_require_deployment_secrets():
    validate_runtime_settings(
        SimpleNamespace(
            ENVIRONMENT="development",
            API_KEY="",
            DEMO_MODE=True,
            FRONTEND_ORIGIN="http://localhost:5173",
            MAX_REQUEST_BYTES=1048576,
        )
    )
