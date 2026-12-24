"""Module 5 Integration package connecting GradeX Backend and grading pipelines to OCR Engine."""

from app.integration.contract import (
    BackendGradingPayload,
    BackendOCRJobResponse,
    BackendOCRRequest,
)

__all__ = [
    "BackendOCRRequest",
    "BackendOCRJobResponse",
    "BackendGradingPayload",
]

