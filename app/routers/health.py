"""
Router for health check endpoint.
"""

from fastapi import APIRouter

from app.schemas import HealthResponse

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Check if the server is running properly.",
)
async def health_check():
    """Simple health check endpoint."""
    return HealthResponse(status="ok")
