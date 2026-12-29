"""Liveness and readiness health endpoints."""
from datetime import datetime, timezone

from fastapi import APIRouter, Response

from backend.app.services.data_service import data_service

router = APIRouter()


@router.get("/health/live")
async def liveness():
    """Process liveness; does not imply that data are ready."""
    return {
        "status": "alive",
        "service": "RecoveryTwin API",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/health")
@router.get("/health/ready")
async def readiness(response: Response):
    """Readiness check for deployment probes and operators."""
    ready = data_service.is_loaded
    if not ready:
        response.status_code = 503
    return {
        "status": "healthy" if ready else "loading",
        "service": "RecoveryTwin API",
        "version": "1.1.0",
        "ready": ready,
        "models_loaded": ready,
        "data_mode": "demo" if data_service.demo_mode else "dataset" if ready else "unloaded",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
