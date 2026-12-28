"""REALVISION FastAPI Application Entrypoint (MediaDNA Intelligence Engine)."""

import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.config import get_settings
from app.database.session import init_db
from app.ml.registry import model_registry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("realvision")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    init_db()
    logger.info("REALVISION database initialized (%s)", settings.environment)
    if settings.inference_preload_on_startup:
        logger.info("Preloading ML models on startup...")
        model_registry.load_ai_gen_model()
        model_registry.load_deepfake_model()
    yield
    logger.info("REALVISION shutting down.")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="REALVISION API",
        description="REALVISION 2.0 — Explainable Multimodal AI for Digital Media Authenticity (MediaDNA Engine) · Developer: Krishna Vamshi (Individual Project)",
        version=settings.app_version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=[settings.workspace_header_name, "X-RealVision-Report-ID", "X-TruePixel-Report-ID"],
    )

    _rl_lock = threading.Lock()
    _rl_general: dict[str, deque[float]] = defaultdict(deque)
    _rl_analysis: dict[str, deque[float]] = defaultdict(deque)

    @app.middleware("http")
    async def rate_limit_and_log_requests(request: Request, call_next):
        start = time.perf_counter()
        path = request.url.path
        if (
            settings.rate_limit_enabled
            and settings.environment != "test"
            and request.method != "OPTIONS"
            and path.startswith("/api/")
        ):
            client_ip = (
                request.headers.get("CF-Connecting-IP")
                or request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
                or (request.client.host if request.client else "unknown")
            )
            now = time.monotonic()
            is_heavy = (
                request.method == "POST"
                and (path.startswith("/api/analysis/") or path.endswith("/reanalyze"))
            )
            bucket_map = _rl_analysis if is_heavy else _rl_general
            limit = settings.analysis_rate_limit_per_minute if is_heavy else settings.rate_limit_per_minute
            with _rl_lock:
                q = bucket_map[client_ip]
                while q and now - q[0] > 60.0:
                    q.popleft()
                if len(q) >= limit:
                    return JSONResponse(
                        status_code=429,
                        content={"detail": "Rate limit exceeded. Please wait a moment and try again."},
                    )
                q.append(now)

        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        # Avoid logging media content or query secrets
        logger.info("%s %s -> %s (%.1fms)", request.method, path, response.status_code, elapsed_ms)
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception):
        logger.exception("Unhandled error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred. Please check server logs."},
        )

    app.include_router(router)

    # Unified production deployment: serve compiled React SPA from STATIC_DIR
    static_dir_env = os.getenv("STATIC_DIR", "")
    static_dir = Path(static_dir_env) if static_dir_env else None
    if static_dir and static_dir.is_dir():
        assets_dir = static_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str):
            # Never hijack API or OpenAPI routes
            if full_path.startswith(("api/", "docs", "redoc", "openapi.json", "health")):
                return JSONResponse(status_code=404, content={"detail": "Not found."})
            candidate = (static_dir / full_path).resolve()
            if full_path and str(candidate).startswith(str(static_dir.resolve())) and candidate.is_file():
                return FileResponse(str(candidate))
            index_file = static_dir / "index.html"
            if index_file.is_file():
                return FileResponse(str(index_file))
            return JSONResponse(status_code=404, content={"detail": "Frontend bundle not found."})

    return app


app = create_app()
