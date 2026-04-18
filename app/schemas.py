"""
Pydantic schemas for API request and response validation.
"""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Response schema for the health check endpoint."""
    status: str = "ok"


class OCRSuccessResponse(BaseModel):
    """Response schema for successful OCR processing."""
    success: bool = True
    text: str


class OCRErrorResponse(BaseModel):
    """Response schema for OCR processing errors."""
    success: bool = False
    error: str
