"""Small, dependency-free security helpers for the RecoveryTwin API."""
from __future__ import annotations

import hmac
from urllib.parse import urlsplit


def parse_allowed_origins(frontend_origin: str, extra_origins: str = "", environment: str = "development") -> set[str]:
    """Return exact origins only. No wildcard or suffix-based host matching."""
    origins = {frontend_origin.strip().rstrip("/")} if frontend_origin.strip() else set()
    origins.update(
        item.strip().rstrip("/")
        for item in extra_origins.split(",")
        if item.strip()
    )
    if environment != "production":
        origins.update({"http://localhost:5173", "http://127.0.0.1:5173"})
    return origins


def api_key_matches(provided: str | None, expected: str) -> bool:
    """Constant-time API-key comparison."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def validate_runtime_settings(settings: object) -> None:
    """Fail closed for unsafe production configuration."""
    environment = str(getattr(settings, "ENVIRONMENT", "development")).lower()
    if environment != "production":
        return
    api_key = str(getattr(settings, "API_KEY", ""))
    if len(api_key) < 32:
        raise RuntimeError("RECOVERYTWIN_API_KEY must contain at least 32 characters in production.")
    if getattr(settings, "DEMO_MODE", False):
        raise RuntimeError("DEMO_MODE must be false in production.")
    frontend_origin = str(getattr(settings, "FRONTEND_ORIGIN", "")).rstrip("/")
    if not frontend_origin or frontend_origin in {"http://localhost:5173", "http://127.0.0.1:5173"}:
        raise RuntimeError("Set FRONTEND_ORIGIN to the exact trusted production frontend origin.")
    origins = [frontend_origin] + [
        item.strip().rstrip("/")
        for item in str(getattr(settings, "CORS_ORIGINS", "")).split(",")
        if item.strip()
    ]
    for origin in origins:
        parsed = urlsplit(origin)
        if parsed.scheme != "https" or not parsed.netloc or parsed.path or parsed.query or parsed.fragment:
            raise RuntimeError("Production CORS origins must be exact HTTPS origins without paths.")
    if int(getattr(settings, "MAX_REQUEST_BYTES", 0)) <= 0:
        raise RuntimeError("MAX_REQUEST_BYTES must be a positive integer.")
