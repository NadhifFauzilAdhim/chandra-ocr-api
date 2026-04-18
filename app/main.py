"""
ChandraOCR API — FastAPI application entry point.

Provides a REST API for extracting text from images
using Chandra OCR 2.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.logging_config import setup_logging
from app.routers import health_router, ocr_router

# ── Setup logging ─────────────────────────────────────────
logger = setup_logging(debug=settings.DEBUG)


# ── Lifespan (startup / shutdown) ─────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager: log on startup and shutdown."""
    logger.info("🚀 %s v%s started", settings.APP_NAME, settings.APP_VERSION)
    logger.info("   OCR Method : %s", settings.OCR_METHOD)
    logger.info("   Debug Mode : %s", settings.DEBUG)
    logger.info("   Max Upload : %d MB", settings.MAX_FILE_SIZE_MB)
    yield
    logger.info("👋 %s stopped", settings.APP_NAME)


# ── Initialize FastAPI ──────────────────────────────────
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=settings.APP_DESCRIPTION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── Middleware ────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register Routers ─────────────────────────────────────
app.include_router(health_router, tags=["Health"])
app.include_router(ocr_router, tags=["OCR"])


# ── Root endpoint ─────────────────────────────────────────
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint — basic API information."""
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/health",
    }
