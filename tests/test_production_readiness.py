from types import SimpleNamespace
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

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
        API_KEY="a" * 44,
        DEMO_MODE=False,
        FRONTEND_ORIGIN="https://dashboard.example.com",
        MAX_REQUEST_BYTES=1048576,
    )
    validate_runtime_settings(SimpleNamespace(**base))

    for overrides, message in [
        ({"API_KEY": ""}, "RECOVERYTWIN_API_KEY"),
        ({"DEMO_MODE": True}, "DEMO_MODE"),
        ({"FRONTEND_ORIGIN": "http://localhost:5173"}, "FRONTEND_ORIGIN"),
        ({"FRONTEND_ORIGIN": "https://dashboard.example.com/path"}, "HTTPS origins"),
        ({"CORS_ORIGINS": "https://untrusted.example.com/path"}, "HTTPS origins"),
        ({"API_KEY": "short"}, "at least 32 characters"),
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

def test_data_service_requires_artifacts_unless_demo_mode_is_explicit(tmp_path, monkeypatch):
    from backend.app.config import settings
    from backend.app.services.data_service import DataService

    path_names = [
        "TEST_DATA", "TRAIN_DATA", "PHASE7_REPORT", "PHASE8_REPORT",
        "PHASE3_REPORT", "PHASE5_SUMMARY", "PHASE6_SUMMARY",
        "PHASE7_PREDICTIONS",
    ]
    for name in path_names:
        monkeypatch.setattr(settings, name, tmp_path / name.lower())
    monkeypatch.setattr(settings, "DEMO_MODE", False)

    service = DataService()
    with pytest.raises(RuntimeError, match="Required RecoveryTwin data artifacts are missing"):
        service.load()
    assert not service.is_loaded

    monkeypatch.setattr(settings, "DEMO_MODE", True)
    preview = DataService()
    preview.load()
    assert preview.is_loaded
    assert preview.demo_mode
    overview = preview.get_overview()
    assert overview["data_mode"] == "synthetic_demo"
    assert overview["expected_recovery"] is None
    assert overview["policy_regret"] is None
    assert preview.get_policies() == []
    assert preview.get_model_metrics()["predictive"] == {}


def test_api_key_middleware_and_public_health_routes(monkeypatch):
    from fastapi.testclient import TestClient
    from backend.app.config import settings
    from backend.app.services.data_service import data_service
    from backend.app.main import app

    monkeypatch.setattr(settings, "API_KEY", "phase6-test-secret")
    monkeypatch.setattr(data_service, "load", lambda: setattr(data_service, "_loaded", True))
    monkeypatch.setattr(data_service, "_loaded", False)

    with TestClient(app) as client:
        assert client.get("/api/overview").status_code == 401
        protected = client.get("/api/overview", headers={"X-API-Key": "phase6-test-secret"})
        assert protected.status_code == 200
        assert protected.headers["cache-control"] == "no-store"
        assert protected.headers["x-content-type-options"] == "nosniff"
        assert client.get("/api/health/live").status_code == 200
        assert client.get("/api/health/ready").status_code == 200


def test_api_cors_does_not_trust_arbitrary_railway_subdomains(monkeypatch):
    from fastapi.testclient import TestClient
    from backend.app.config import settings
    from backend.app.services.data_service import data_service
    from backend.app.main import app

    monkeypatch.setattr(settings, "API_KEY", "phase6-test-secret")
    monkeypatch.setattr(data_service, "load", lambda: setattr(data_service, "_loaded", True))
    monkeypatch.setattr(data_service, "_loaded", False)

    with TestClient(app) as client:
        response = client.options(
            "/api/overview",
            headers={
                "Origin": "https://untrusted.up.railway.app",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "x-api-key",
            },
        )
        assert "access-control-allow-origin" not in response.headers


def test_health_routes_are_registered_in_openapi():
    from backend.app.main import app
    paths = set(app.openapi()["paths"])
    assert "/api/health/live" in paths
    assert "/api/health/ready" in paths
