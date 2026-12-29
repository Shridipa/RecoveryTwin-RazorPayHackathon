"""RecoveryTwin API application with fail-closed production defaults."""
import logging
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import settings
from backend.app.security import api_key_matches, parse_allowed_origins, validate_runtime_settings
from backend.app.services.data_service import data_service
from backend.app.api.routes import health, overview, payments, decisions, analytics, scenarios

logger = logging.getLogger("recoverytwin.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Validate configuration and load the configured dataset at startup."""
    validate_runtime_settings(settings)
    logger.info("Starting RecoveryTwin API (environment=%s)", settings.ENVIRONMENT)
    data_service.load()
    logger.info(
        "RecoveryTwin ready (data_mode=%s, test_rows=%s)",
        "demo" if data_service.demo_mode else "dataset",
        len(data_service.test_data) if data_service.test_data is not None else 0,
    )
    yield
    logger.info("RecoveryTwin API stopped")


app = FastAPI(
    title="RecoveryTwin API",
    description="Synthetic-data payment recovery research and decision-support API.",
    version="1.1.0",
    lifespan=lifespan,
    docs_url=None if settings.ENVIRONMENT == "production" else "/docs",
    redoc_url=None if settings.ENVIRONMENT == "production" else "/redoc",
    openapi_url=None if settings.ENVIRONMENT == "production" else "/openapi.json",
)

allowed_origins = parse_allowed_origins(
    settings.FRONTEND_ORIGIN, settings.CORS_ORIGINS, settings.ENVIRONMENT
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(allowed_origins),
    allow_credentials=False,
    allow_methods=["GET", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
    expose_headers=["X-Request-ID"],
)


@app.middleware("http")
async def security_and_request_middleware(request: Request, call_next):
    """Authenticate data routes, bound request size, and add safe response headers."""
    candidate_request_id = request.headers.get("x-request-id", "")
    request_id = candidate_request_id if re.fullmatch(r"[A-Za-z0-9._-]{1,128}", candidate_request_id) else str(uuid.uuid4())
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > settings.MAX_REQUEST_BYTES:
                response = JSONResponse(
                    status_code=413,
                    content={"detail": "Request body exceeds configured size limit.", "request_id": request_id},
                )
                response.headers["X-Request-ID"] = request_id
                response.headers["X-Content-Type-Options"] = "nosniff"
                response.headers["Cache-Control"] = "no-store"
                return response
        except ValueError:
            response = JSONResponse(status_code=400, content={"detail": "Invalid Content-Length."})
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Cache-Control"] = "no-store"
            return response

    path = request.url.path
    public_health_paths = {"/api/health", "/api/health/live", "/api/health/ready"}
    if request.method != "OPTIONS" and path.startswith("/api/") and path not in public_health_paths and settings.API_KEY:
        supplied = request.headers.get("x-api-key")
        if not api_key_matches(supplied, settings.API_KEY):
            response = JSONResponse(
                status_code=401,
                content={"detail": "A valid X-API-Key header is required.", "request_id": request_id},
                headers={"WWW-Authenticate": "ApiKey"},
            )
            response.headers["X-Request-ID"] = request_id
            response.headers["Cache-Control"] = "no-store"
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Referrer-Policy"] = "no-referrer"
            response.headers["X-Frame-Options"] = "DENY"
            return response

    started = time.monotonic()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    if path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    elapsed_ms = round((time.monotonic() - started) * 1000, 2)
    route = request.scope.get("route")
    route_template = getattr(route, "path", "unmatched")
    logger.info(
        "request_complete request_id=%s method=%s route=%s status=%s duration_ms=%s",
        request_id, request.method, route_template, response.status_code, elapsed_ms,
    )
    return response


app.include_router(health.router, prefix="/api")
app.include_router(overview.router, prefix="/api")
app.include_router(payments.router, prefix="/api")
app.include_router(decisions.router, prefix="/api")
app.include_router(analytics.router, prefix="/api")
app.include_router(scenarios.router, prefix="/api")


@app.get("/")
async def root():
    return {
        "service": "RecoveryTwin API",
        "version": app.version,
        "status": "ready" if data_service.is_loaded else "not_ready",
        "environment": settings.ENVIRONMENT,
        "data_mode": "demo" if data_service.demo_mode else "dataset" if data_service.is_loaded else "unloaded",
    }
