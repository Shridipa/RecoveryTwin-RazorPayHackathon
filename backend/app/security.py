"""Small, dependency-free security helpers for the RecoveryTwin API."""
from __future__ import annotations

import hmac
from typing import Iterable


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
    if not getattr(settings, "API_KEY", ""):
        raise RuntimeError("RECOVERYTWIN_API_KEY is required when ENVIRONMENT=production.")
    if getattr(settings, "DEMO_MODE", False):
        raise RuntimeError("DEMO_MODE must be false in production.")
    frontend_origin = str(getattr(settings, "FRONTEND_ORIGIN", "")).rstrip("/")
    if not frontend_origin or frontend_origin in {"http://localhost:5173", "http://127.0.0.1:5173"}:
        raise RuntimeError("Set FRONTEND_ORIGIN to the exact trusted production frontend origin.")
    if int(getattr(settings, "MAX_REQUEST_BYTES", 0)) <= 0:
        raise RuntimeError("MAX_REQUEST_BYTES must be a positive integer.")
