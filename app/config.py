"""
OCR Server application configuration.
Uses pydantic-settings for environment variable management.
"""

import os
from dataclasses import dataclass, field


@dataclass
class Settings:
    """Main application configuration."""

    # ── Server ──────────────────────────────────────────────
    APP_NAME: str = "ChandraOCR API"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = "REST API for text extraction from images using Chandra OCR 2"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False

    # ── OCR Engine ──────────────────────────────────────────
    OCR_METHOD: str = "hf"  # "hf" (local) or "vllm" (requires Docker)
    MAX_OUTPUT_TOKENS: int = 12384
    INCLUDE_IMAGES: bool = False
    INCLUDE_HEADERS_FOOTERS: bool = False

    # ── Upload ──────────────────────────────────────────────
    ALLOWED_EXTENSIONS: tuple = (".jpg", ".jpeg", ".png")
    MAX_FILE_SIZE_MB: int = 10  # Maximum file size in MB

    @property
    def max_file_size_bytes(self) -> int:
        return self.MAX_FILE_SIZE_MB * 1024 * 1024

    def __post_init__(self):
        """Override from environment variables if present."""
        self.OCR_METHOD = os.getenv("OCR_METHOD", self.OCR_METHOD)
        self.HOST = os.getenv("HOST", self.HOST)
        self.PORT = int(os.getenv("PORT", str(self.PORT)))
        self.DEBUG = os.getenv("DEBUG", "").lower() in ("true", "1", "yes")
        self.MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", str(self.MAX_FILE_SIZE_MB)))
        self.MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", str(self.MAX_OUTPUT_TOKENS)))


settings = Settings()
