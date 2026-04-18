"""
Router for OCR endpoint.
"""

import logging
import os
import time

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config import settings
from app.schemas import OCRSuccessResponse, OCRErrorResponse
from app.services import ocr_service

logger = logging.getLogger("chandra_api")

router = APIRouter()


def _validate_file(file: UploadFile) -> None:
    """
    Validate uploaded file:
    - Content-type must be image
    - Extension must be jpg/jpeg/png

    Raises:
        HTTPException 400 if validation fails.
    """
    # Validate content type
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Only image files are allowed.",
        )

    # Validate extension
    if file.filename:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in settings.ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"File extension '{ext}' is not supported. "
                    f"Allowed extensions: {', '.join(settings.ALLOWED_EXTENSIONS)}"
                ),
            )


def _validate_file_size(content: bytes) -> None:
    """
    Validate file size.

    Raises:
        HTTPException 400 if file is too large.
    """
    if len(content) > settings.max_file_size_bytes:
        raise HTTPException(
            status_code=400,
            detail=(
                f"File size ({len(content) / 1024 / 1024:.1f} MB) "
                f"exceeds the maximum limit of {settings.MAX_FILE_SIZE_MB} MB."
            ),
        )


@router.post(
    "/ocr",
    response_model=OCRSuccessResponse,
    responses={
        400: {"model": OCRErrorResponse, "description": "Invalid file"},
        500: {"model": OCRErrorResponse, "description": "Error during OCR process"},
    },
    summary="Extract text from image",
    description="Upload an image file (JPG/PNG/JPEG) and get the extracted text using Chandra OCR 2.",
)
async def perform_ocr(
    file: UploadFile = File(..., description="Image file for OCR (jpg/png/jpeg)"),
):
    """
    Main OCR endpoint.

    Receives an image file via form-data and returns
    the extracted text using Chandra OCR 2.
    """
    logger.info(
        "OCR request received: filename='%s', content_type='%s'",
        file.filename,
        file.content_type,
    )

    # ── 1. Validate file ─────────────────────────────────────
    _validate_file(file)

    # ── 2. Read file content ──────────────────────────────────
    try:
        content = await file.read()
    except Exception as exc:
        logger.error("Failed to read uploaded file: %s", exc)
        raise HTTPException(status_code=400, detail="Failed to read the uploaded file.")

    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    # ── 3. Validate size ───────────────────────────────────
    _validate_file_size(content)

    logger.info("Valid file: size=%.2f KB", len(content) / 1024)

    # ── 4. Process OCR ────────────────────────────────────────
    start_time = time.time()

    try:
        text = await ocr_service.extract_text(content)
    except ValueError as exc:
        # Error from image validation (corrupted file, etc)
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        # Error from OCR process
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        logger.exception("Unexpected error during OCR process")
        raise HTTPException(
            status_code=500,
            detail=f"An unexpected error occurred: {exc}",
        )

    elapsed = time.time() - start_time
    logger.info("OCR completed in %.2f seconds", elapsed)

    return OCRSuccessResponse(success=True, text=text)
