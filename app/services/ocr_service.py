"""
Service layer for Chandra OCR.
Handles model initialization and text extraction from images.
"""

import logging
from io import BytesIO

from PIL import Image
from chandra.model import InferenceManager
from chandra.model.schema import BatchInputItem

from app.config import settings

logger = logging.getLogger("chandra_api")


class OCRService:
    """
    Service for running OCR using Chandra OCR 2.

    Manages the lifecycle of InferenceManager and provides
    methods to extract text from raw image bytes.
    """

    def __init__(self):
        self._model: InferenceManager | None = None

    def _get_model(self) -> InferenceManager:
        """
        Lazy-load InferenceManager.
        Model is initialized only when needed for the first time.
        """
        if self._model is None:
            logger.info(
                "Initializing Chandra OCR with method='%s'",
                settings.OCR_METHOD,
            )
            self._model = InferenceManager(method=settings.OCR_METHOD)
            logger.info("Chandra OCR initialized successfully")
        return self._model

    async def extract_text(self, image_bytes: bytes) -> str:
        """
        Extract text from raw image bytes.

        Args:
            image_bytes: Raw bytes of the image file.

        Returns:
            Extracted text in markdown format.

        Raises:
            ValueError: If the image cannot be read or processed.
            RuntimeError: If the OCR process fails.
        """
        # ── 1. Open and convert image ───────────────────────
        try:
            image = Image.open(BytesIO(image_bytes)).convert("RGB")
            logger.debug(
                "Image opened successfully: size=%s, mode=%s",
                image.size,
                image.mode,
            )
        except Exception as exc:
            logger.error("Failed to open image: %s", exc)
            raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

        # ── 2. Prepare batch input ────────────────────────────
        batch = [
            BatchInputItem(
                image=image,
                prompt_type="ocr_layout",
            )
        ]

        # ── 3. Run inference ─────────────────────────────
        try:
            model = self._get_model()
            results = model.generate(
                batch,
                max_output_tokens=settings.MAX_OUTPUT_TOKENS,
                include_images=settings.INCLUDE_IMAGES,
                include_headers_footers=settings.INCLUDE_HEADERS_FOOTERS,
            )
        except Exception as exc:
            logger.error("OCR inference failed: %s", exc)
            raise RuntimeError(f"OCR process failed: {exc}") from exc

        # ── 4. Retrieve result ────────────────────────────────────
        result = results[0]

        if getattr(result, "error", False):
            logger.error("Chandra returned an error in the OCR result")
            raise RuntimeError("Chandra OCR returned an error during the inference process")

        text = result.markdown or ""
        logger.info(
            "OCR complete: %d characters extracted",
            len(text),
        )
        return text


# Singleton instance — used throughout the application
ocr_service = OCRService()
