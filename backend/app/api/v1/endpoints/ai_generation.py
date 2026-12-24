"""AI-assisted assignment drafting.

Returns suggested questions for the teacher's editor. Nothing is persisted here;
the teacher reviews/edits the draft and saves it through POST /assignments.
"""

import asyncio
import logging
from pathlib import Path
from typing import Annotated, NoReturn
from uuid import uuid4

from fastapi import APIRouter, Depends, File, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.api.v1.endpoints.auth import AUTH_ERROR_RESPONSES
from app.core.dependencies import api_error, require_teacher
from app.schemas.ai_generation import (
    AssignmentGenerationRequest,
    ExtractedCourseMaterial,
    GeneratedAssignmentDraft,
    QuestionPaperOCRPage,
    QuestionPaperOCRResponse,
    QuestionPaperParseRequest,
)
from app.schemas.ocr import JobStatusResponse, OCRDocumentResult
from app.services.ocr_client import OCRError, OCRServiceClient, OCRServiceUnavailableError, get_ocr_client
from app.schemas.auth import ErrorResponse
from app.services.course_material_service import (
    MAX_FILE_BYTES,
    MaterialExtractionError,
    extract_course_material,
    extract_material_with_ocr,
)
from app.services.ai_generation_service import (
    AIGenerationError,
    AIGenerationService,
    AIRateLimitedError,
    AIServiceUnavailableError,
    AITimeoutError,
    get_ai_generation_service,
)
from app.services.auth_service import CurrentUser

router = APIRouter(prefix="/assignments", tags=["assignments"])


def _handle_ai_error(exc: Exception) -> NoReturn:
    if isinstance(exc, AIServiceUnavailableError):
        raise api_error(
            status.HTTP_503_SERVICE_UNAVAILABLE, "ai_unavailable", "AI generation is currently unavailable."
        ) from None
    if isinstance(exc, AIRateLimitedError):
        raise api_error(
            status.HTTP_429_TOO_MANY_REQUESTS, "ai_rate_limited", "AI generation is busy. Try again in a minute."
        ) from None
    if isinstance(exc, AITimeoutError):
        raise api_error(
            status.HTTP_504_GATEWAY_TIMEOUT, "ai_timeout", "AI generation took too long. Try fewer questions."
        ) from None
    raise api_error(
        status.HTTP_502_BAD_GATEWAY, "ai_generation_failed", "AI generation failed. Try again."
    ) from None


def _normalize_paper_to_pdf(filename: str, data: bytes) -> tuple[bytes, str]:
    """Validate PDF or wrap an uploaded question-paper image into a single-page PDF for OCR."""
    if not data:
        raise api_error(status.HTTP_422_UNPROCESSABLE_CONTENT, "empty_file", "Uploaded file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise api_error(status.HTTP_413_CONTENT_TOO_LARGE, "file_too_large", "File is larger than 25 MB.")
    ext = Path(filename or "paper.pdf").suffix.lower()
    if ext == ".pdf":
        if not data.startswith(b"%PDF-"):
            raise api_error(status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid_pdf", "File does not appear to be a valid PDF.")
        return data, Path(filename or "paper.pdf").name
    if ext in (".png", ".jpg", ".jpeg", ".webp"):
        try:
            import pymupdf

            img_doc = pymupdf.open(stream=data, filetype=ext.lstrip("."))
            pdf_bytes = img_doc.convert_to_pdf()
            img_doc.close()
            if not pdf_bytes.startswith(b"%PDF-"):
                raise ValueError("Invalid PDF conversion")
            stem = Path(filename or "paper").stem or "paper"
            return pdf_bytes, f"{stem}.pdf"
        except Exception as exc:
            logger.warning("Failed to convert question-paper image to PDF: %s", exc)
            raise api_error(
                status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid_image", "Could not read the uploaded image file."
            ) from None
    raise api_error(
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        "unsupported_type",
        "Supported question paper formats are PDF, PNG, JPG, JPEG, and WebP.",
    )


@router.post(
    "/generate-ai",
    response_model=GeneratedAssignmentDraft,
    summary="Draft assignment questions with AI (teachers only; not saved)",
    responses={
        **AUTH_ERROR_RESPONSES,
        403: {"model": ErrorResponse, "description": "Only teachers can generate assignments."},
        429: {"model": ErrorResponse, "description": "AI provider rate limit reached; retry later."},
        502: {"model": ErrorResponse, "description": "AI provider returned an unusable response."},
        503: {"model": ErrorResponse, "description": "AI generation is unavailable or not configured."},
        504: {"model": ErrorResponse, "description": "AI generation timed out."},
    },
)
async def generate_assignment_draft(
    body: AssignmentGenerationRequest,
    _teacher: Annotated[CurrentUser, Depends(require_teacher)],
    service: Annotated[AIGenerationService, Depends(get_ai_generation_service)],
) -> GeneratedAssignmentDraft:
    try:
        return await service.generate(body)
    except (AIServiceUnavailableError, AIRateLimitedError, AITimeoutError, AIGenerationError) as exc:
        _handle_ai_error(exc)


@router.post(
    "/question-paper/ocr",
    response_model=QuestionPaperOCRResponse,
    summary="Run OCR on a teacher-uploaded question paper (PDF or image) for review before question extraction",
    responses={
        **AUTH_ERROR_RESPONSES,
        403: {"model": ErrorResponse, "description": "Only teachers can upload question papers."},
        413: {"model": ErrorResponse, "description": "File larger than 25 MB."},
        415: {"model": ErrorResponse, "description": "Unsupported file type."},
        422: {"model": ErrorResponse, "description": "Unreadable file or no readable text."},
        503: {"model": ErrorResponse, "description": "OCR service unavailable."},
    },
)
async def ocr_question_paper(
    _teacher: Annotated[CurrentUser, Depends(require_teacher)],
    ocr_client: Annotated[OCRServiceClient, Depends(get_ocr_client)],
    file: UploadFile = File(..., description="Question paper PDF or photo (PNG, JPG, WebP)"),
) -> QuestionPaperOCRResponse:
    data = await file.read(MAX_FILE_BYTES + 1)
    filename = file.filename or "question-paper.pdf"
    pdf_bytes, pdf_name = await run_in_threadpool(_normalize_paper_to_pdf, filename, data)
    try:
        job = await ocr_client.submit_pdf(
            file_bytes=pdf_bytes,
            filename=pdf_name,
            submission_id=f"qp-{uuid4().hex[:12]}",
            run_async=False,
        )
        res = await ocr_client.get_job_result(job.job_id)
        for _ in range(45):
            if isinstance(res, OCRDocumentResult):
                break
            if isinstance(res, JobStatusResponse) and res.status in ("failed", "cancelled"):
                raise api_error(status.HTTP_422_UNPROCESSABLE_CONTENT, "ocr_failed", res.error or "OCR failed on question paper.")
            await asyncio.sleep(1.0)
            res = await ocr_client.get_job_result(job.job_id)
    except OCRServiceUnavailableError:
        raise api_error(status.HTTP_503_SERVICE_UNAVAILABLE, "ocr_unavailable", "OCR service is temporarily unavailable.") from None
    except OCRError as exc:
        logger.warning("Question paper OCR failed: %s", exc)
        raise api_error(status.HTTP_502_BAD_GATEWAY, "ocr_error", "OCR service failed to read the question paper.") from None

    if not isinstance(res, OCRDocumentResult):
        raise api_error(status.HTTP_504_GATEWAY_TIMEOUT, "ocr_timeout", "OCR is still processing the question paper; try again.")

    pages = [
        QuestionPaperOCRPage(
            page_number=p.page_number,
            full_text=p.full_text or "",
            warnings=list(p.warnings or []),
            blocks=[
                {
                    "block_id": b.block_id,
                    "type": b.type,
                    "text": b.text,
                    "confidence": b.confidence,
                    "uncertain": bool((b.metadata or {}).get("uncertain")),
                }
                for b in sorted(p.text_blocks, key=lambda blk: blk.sequence)
            ],
        )
        for p in sorted(res.pages, key=lambda pg: pg.page_number)
    ]
    raw_text = "\n\n".join(
        f"[Page {p.page_number}]\n{p.full_text.strip()}" for p in pages if p.full_text.strip()
    )
    if not raw_text.strip():
        raise api_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "no_text",
            "OCR could not read any text from this question paper.",
        )
    return QuestionPaperOCRResponse(
        filename=filename,
        raw_text=raw_text,
        pages=pages,
        warnings=list(res.warnings or []),
    )


@router.post(
    "/question-paper/parse",
    response_model=GeneratedAssignmentDraft,
    summary="Parse teacher-reviewed OCR text of a question paper into structured questions & rubrics",
    responses={
        **AUTH_ERROR_RESPONSES,
        403: {"model": ErrorResponse, "description": "Only teachers can parse question papers."},
        429: {"model": ErrorResponse, "description": "AI provider rate limit reached; retry later."},
        502: {"model": ErrorResponse, "description": "AI provider returned an unusable response."},
        503: {"model": ErrorResponse, "description": "AI generation is unavailable or not configured."},
        504: {"model": ErrorResponse, "description": "AI generation timed out."},
    },
)
async def parse_question_paper(
    body: QuestionPaperParseRequest,
    _teacher: Annotated[CurrentUser, Depends(require_teacher)],
    service: Annotated[AIGenerationService, Depends(get_ai_generation_service)],
) -> GeneratedAssignmentDraft:
    try:
        return await service.parse_question_paper(body)
    except (AIServiceUnavailableError, AIRateLimitedError, AITimeoutError, AIGenerationError) as exc:
        _handle_ai_error(exc)


@router.post(
    "/materials/extract",
    response_model=ExtractedCourseMaterial,
    summary="Extract text from course material attached while creating an assignment (teachers only; not saved)",
    description=(
        "Accepts a PDF, DOCX, PPTX or TXT file and returns its text, which the editor then sends as "
        "`course_material` to POST /assignments/generate-ai. The file and text are not stored."
    ),
    responses={
        **AUTH_ERROR_RESPONSES,
        403: {"model": ErrorResponse, "description": "Only teachers can attach course material."},
        413: {"model": ErrorResponse, "description": "File larger than 25 MB."},
        415: {"model": ErrorResponse, "description": "Unsupported file type."},
        422: {"model": ErrorResponse, "description": "File unreadable, encrypted, or has no text."},
    },
)
async def extract_material(
    _teacher: Annotated[CurrentUser, Depends(require_teacher)],
    ocr_client: Annotated[OCRServiceClient, Depends(get_ocr_client)],
    file: UploadFile = File(..., description="Notes, syllabus, or rulebook: PDF, DOCX, PPTX, TXT, or handwritten PNG/JPG/WebP (max 25 MB)"),
) -> ExtractedCourseMaterial:
    data = await file.read(MAX_FILE_BYTES + 1)  # bounded read: never buffer more than the limit
    try:
        result = await extract_material_with_ocr(file.filename or "material", data, ocr_client=ocr_client)
    except MaterialExtractionError as exc:
        status_code = {
            "file_too_large": status.HTTP_413_CONTENT_TOO_LARGE,
            "unsupported_type": status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            "ocr_unavailable": status.HTTP_503_SERVICE_UNAVAILABLE,
        }.get(exc.code, status.HTTP_422_UNPROCESSABLE_CONTENT)
        raise api_error(status_code, exc.code, exc.message) from None
    except OCRError as exc:
        logger.warning("Material OCR failed: %s", exc)
        raise api_error(status.HTTP_502_BAD_GATEWAY, "ocr_error", "OCR service failed to read the uploaded image.") from None
    return ExtractedCourseMaterial(
        filename=result.filename,
        text=result.text,
        characters=result.characters,
        truncated=result.truncated,
        pages=result.pages,
    )
