"""
Service layer for Chandra OCR.
Handles model initialization and text extraction from images.
"""

import logging
import os
from functools import wraps
from io import BytesIO
from pathlib import Path

from PIL import Image
from chandra.model import InferenceManager
from chandra.model.schema import BatchInputItem

from app.config import settings

logger = logging.getLogger("chandra_api")

# ── Directory for disk-offloaded model weights ────────────
OFFLOAD_DIR = Path(os.getenv("OFFLOAD_FOLDER", "./offload"))


def _patch_hf_load_model() -> None:
    """
    Monkey-patch chandra's HF load_model to include offload_folder.

    When the model is too large for available GPU VRAM, HuggingFace's
    device_map="auto" will offload some weights to disk, which requires
    an explicit offload_folder path.

    We must patch BOTH `chandra.model.hf.load_model` AND the re-exported
    reference at `chandra.model.load_model`, since InferenceManager uses
    the latter (imported at module level via `from chandra.model.hf import load_model`).
    """
    try:
        import chandra.model as model_module
        import chandra.model.hf as hf_module
    except ImportError:
        return

    @wraps(hf_module.load_model)
    def _patched_load_model():
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        hf_settings = hf_module.settings

        device_map = "auto"
        if hf_settings.TORCH_DEVICE:
            device_map = {"": hf_settings.TORCH_DEVICE}

        kwargs = {
            "dtype": torch.bfloat16,
            "device_map": device_map,
            "offload_folder": str(OFFLOAD_DIR),
            "offload_state_dict": True,
        }
        if hf_settings.TORCH_ATTN:
            kwargs["attn_implementation"] = hf_settings.TORCH_ATTN

        OFFLOAD_DIR.mkdir(parents=True, exist_ok=True)
        logger.info("Offload folder set to: %s", OFFLOAD_DIR.resolve())

        model = AutoModelForImageTextToText.from_pretrained(
            hf_settings.MODEL_CHECKPOINT, **kwargs
        )
        model = model.eval()
        processor = AutoProcessor.from_pretrained(hf_settings.MODEL_CHECKPOINT)
        processor.tokenizer.padding_side = "left"
        model.processor = processor
        return model

    # Patch both the source module AND the re-exported reference
    hf_module.load_model = _patched_load_model
    model_module.load_model = _patched_load_model
    logger.info("Patched chandra load_model with offload_folder support")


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

            # Patch HF model loading to support disk offloading
            if settings.OCR_METHOD == "hf":
                _patch_hf_load_model()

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
