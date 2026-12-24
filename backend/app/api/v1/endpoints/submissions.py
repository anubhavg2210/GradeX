"""Submission and OCR Integration Endpoints (Module 5 Backend Integration).

Endpoints:
  - POST /assignments/{assignment_id}/submissions (Students upload assignment PDF)
  - GET /submissions/{submission_id}/status (Authorized status check and OCR polling)
  - GET /submissions/{submission_id}/ocr-result (Authorized structured OCR result retrieval; returns 202 while processing)
  - DELETE /submissions/{submission_id}/ocr-job (Authorized cancellation and cleanup of OCR processing)

Privacy Convention:
  - Unauthorized access attempts to another student's submission or another teacher's
    course assignment return 404, never revealing the existence of the resource.
"""

import asyncio
import logging
from typing import Annotated, Any, NoReturn, Union
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Response, UploadFile, status
from fastapi.responses import JSONResponse

from app.api.v1.endpoints.assignments import get_assignment_service
from app.api.v1.endpoints.auth import AUTH_ERROR_RESPONSES
from app.api.v1.endpoints.notifications import Notifications
from app.core.dependencies import (
    api_error,
    get_bearer_token,
    require_authenticated_user,
    require_student,
    require_teacher,
)
from app.schemas.auth import ErrorResponse
from app.database.grading_repository import GradingRepositoryError
from app.schemas.grading import (
    GradePublishRequest,
    GradingCorrection,
    GradingCorrectionsRequest,
    GradingSuggestionResponse,
    LateDecisionRequest,
    PublishedGradeResponse,
)
from app.schemas.integrity import IntegrityDismissalRecord, IntegrityDismissalRequest, IntegrityReport
from app.schemas.ocr import (
    JobStatusResponse,
    McqSubmissionRequest,
    OCRDocumentResult,
    SubmissionOCRCorrectionsRequest,
    SubmissionOCRStatusResponse,
)
from app.services.assignment_service import (
    AssignmentNotFoundError,
    AssignmentRepositoryError,
    AssignmentService,
)
from app.services.ai_generation_service import (
    AIGenerationError,
    AIRateLimitedError,
    AIServiceUnavailableError,
    AITimeoutError,
)
from app.schemas.user import Role
from app.services.auth_service import CurrentUser
from app.services.grading_service import GradingService
from app.services.ocr_client import (
    OCRInvalidFileError,
    OCRJobCancelledError,
    OCRJobFailedError,
    OCRJobNotFoundError,
    OCRServiceUnavailableError,
    OCRTimeoutError,
    get_ocr_client,
)
from app.services.submission_service import (
    SubmissionIntegrationNotConfiguredError,
    SubmissionNotFoundError,
    SubmissionPermissionError,
    SubmissionRepository,
    SubmissionRepositoryError,
    SubmissionService,
    SubmissionValidationError,
    get_submission_repository,
    late_fields,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["submissions"])

StudentUser = Annotated[CurrentUser, Depends(require_student)]
TeacherUser = Annotated[CurrentUser, Depends(require_teacher)]
AnyUser = Annotated[CurrentUser, Depends(require_authenticated_user)]
AccessToken = Annotated[str, Depends(get_bearer_token)]


def get_grading_status_repository():
    """grading_results reader for the submission list (overridable in tests)."""
    from app.database.grading_repository import SupabaseGradingRepository

    return SupabaseGradingRepository()


def get_submission_service(
    repo: Annotated[SubmissionRepository, Depends(get_submission_repository)],
    assignment_service: Annotated[AssignmentService, Depends(get_assignment_service)],
    ocr_client=Depends(get_ocr_client),
    grading_repo: Annotated[Any, Depends(get_grading_status_repository)] = None,
) -> SubmissionService:
    return SubmissionService(repo, assignment_service, ocr_client, grading_repo=grading_repo)


Service = Annotated[SubmissionService, Depends(get_submission_service)]


def _grading_statuses(user: CurrentUser, records: list, repo: Any, access_token: str) -> dict[UUID, str]:
    """Teacher only: grading_results status per submission, so AI-checked work awaiting approval is
    distinguishable from work not graded yet (the submission row stays e.g. 'ocr_completed' until publish).
    Best-effort: on failure the list is returned without grading statuses."""
    if user.role is not Role.TEACHER or repo is None or not records:
        return {}
    ids = [r.id for r in records]
    try:
        grades = [
            g for start in range(0, len(ids), 100)
            for g in repo.list_by_submission_ids(ids[start : start + 100], access_token=access_token)
        ]
    except Exception as exc:
        logger.warning("Submission list: grading statuses unavailable: %s", type(exc).__name__)
        return {}
    return {g.submission_id: getattr(g.status, "value", g.status) for g in grades}

ERROR_RESPONSES: dict[int | str, dict] = {
    **AUTH_ERROR_RESPONSES,
    400: {"model": ErrorResponse, "description": "Invalid submission PDF or OCR failure."},
    403: {"model": ErrorResponse, "description": "Permission denied for this role."},
    404: {"model": ErrorResponse, "description": "Assignment or submission not found or not accessible."},
    422: {"model": ErrorResponse, "description": "Validation error."},
    503: {"model": ErrorResponse, "description": "Database or OCR service unavailable."},
    504: {"model": ErrorResponse, "description": "OCR service timeout."},
}


def _handle_error(exc: Exception) -> NoReturn:
    if isinstance(exc, (SubmissionNotFoundError, AssignmentNotFoundError, OCRJobNotFoundError)):
        raise api_error(status.HTTP_404_NOT_FOUND, "not_found", "Requested resource was not found.") from None
    if isinstance(exc, AssignmentRepositoryError):
        logger.error("Assignment repository error: %s", type(exc).__name__)
        raise api_error(status.HTTP_503_SERVICE_UNAVAILABLE, "storage_unavailable", "Storage service unavailable.") from None
    if isinstance(exc, SubmissionPermissionError):
        raise api_error(status.HTTP_403_FORBIDDEN, "forbidden", "You do not have permission for this action.") from None
    if isinstance(exc, SubmissionValidationError):
        raise api_error(status.HTTP_422_UNPROCESSABLE_CONTENT, exc.code, exc.message) from None
    if isinstance(exc, OCRInvalidFileError):
        raise api_error(status.HTTP_400_BAD_REQUEST, "invalid_pdf", str(exc)) from None
    if isinstance(exc, OCRJobFailedError):
        raise api_error(status.HTTP_400_BAD_REQUEST, "ocr_job_failed", str(exc)) from None
    if isinstance(exc, OCRJobCancelledError):
        raise api_error(status.HTTP_400_BAD_REQUEST, "ocr_job_cancelled", str(exc)) from None
    if isinstance(exc, OCRTimeoutError):
        raise api_error(status.HTTP_504_GATEWAY_TIMEOUT, "ocr_timeout", "OCR service request timed out.") from None
    if isinstance(exc, (OCRServiceUnavailableError, SubmissionIntegrationNotConfiguredError)):
        logger.error("Service unavailable: %s", type(exc).__name__)
        raise api_error(status.HTTP_503_SERVICE_UNAVAILABLE, "service_unavailable", "Service temporarily unavailable.") from None
    if isinstance(exc, SubmissionRepositoryError):
        logger.error("Submission repository error: %s", type(exc).__name__)
        raise api_error(status.HTTP_503_SERVICE_UNAVAILABLE, "storage_unavailable", "Storage service unavailable.") from None

    logger.exception("Unexpected error in submission endpoint: %s", exc)
    raise api_error(status.HTTP_500_INTERNAL_SERVER_ERROR, "internal_error", "An internal error occurred.") from None


@router.post(
    "/assignments/{assignment_id}/submissions",
    status_code=status.HTTP_201_CREATED,
    response_model=SubmissionOCRStatusResponse,
    summary="Submit assignment PDF (students only)",
    description=(
        "Enrolled students upload a PDF containing handwritten/printed assignment answers. "
        "The submission is validated and queued for OCR processing."
    ),
    responses=ERROR_RESPONSES,
)
async def submit_assignment(
    assignment_id: UUID,
    student: StudentUser,
    token: AccessToken,
    service: Service,
    notifications: Notifications,
    background: BackgroundTasks,
    file: UploadFile = File(..., description="Student scanned answer PDF"),
) -> SubmissionOCRStatusResponse:
    try:
        content = await file.read()
        filename = file.filename or "submission.pdf"
        record = await service.submit_assignment_pdf(
            student=student,
            assignment_id=assignment_id,
            filename=filename,
            file_bytes=content,
            access_token=token,
        )
        result = SubmissionOCRStatusResponse(
            submission_id=record.id,
            assignment_id=record.assignment_id,
            student_id=record.student_id,
            status=record.status,
            ocr_job_id=record.ocr_job_id,
            ocr_stage="queued",
            ocr_progress=0,
            created_at=record.created_at,
            updated_at=record.updated_at,
            **late_fields(record),
        )
    except Exception as exc:
        _handle_error(exc)
    background.add_task(
        notifications.notify_submission_received,
        student,
        assignment_id=assignment_id,
        submission_id=record.id,
        late=bool(getattr(result, "late_status", None) or record.late_status),
        access_token=token,
    )
    return result


@router.post(
    "/assignments/{assignment_id}/submissions/mcq",
    status_code=status.HTTP_201_CREATED,
    response_model=SubmissionOCRStatusResponse,
    summary="Submit online MCQ answers (students only)",
    description=(
        "Enrolled students submit selected options for an MCQ-only assignment without uploading a PDF. "
        "Stored directly in submissions and submission_answers."
    ),
    responses=ERROR_RESPONSES,
)
async def submit_assignment_mcq(
    assignment_id: UUID,
    body: McqSubmissionRequest,
    student: StudentUser,
    token: AccessToken,
    service: Service,
    notifications: Notifications,
    background: BackgroundTasks,
) -> SubmissionOCRStatusResponse:
    try:
        record = await service.submit_assignment_mcq(
            student=student,
            assignment_id=assignment_id,
            answers=[a.model_dump() for a in body.answers],
            access_token=token,
        )
        result = await service.get_submission_status(student, record.id, access_token=token)
    except Exception as exc:
        _handle_error(exc)
    background.add_task(
        notifications.notify_submission_received,
        student,
        assignment_id=assignment_id,
        submission_id=record.id,
        late=bool(getattr(result, "late_status", None) or record.late_status),
        access_token=token,
    )
    return result


@router.get(
    "/submissions",
    response_model=list[SubmissionOCRStatusResponse],
    summary="List accessible submissions",
    description="Students receive their own submissions; teachers receive submissions for assignments they own.",
    responses=ERROR_RESPONSES,
)
def list_submissions(
    user: AnyUser,
    token: AccessToken,
    service: Service,
    grading_repo: Annotated[Any, Depends(get_grading_status_repository)],
) -> list[SubmissionOCRStatusResponse]:
    try:
        records = service.list_submissions(user, access_token=token)
        grading_status = _grading_statuses(user, records, grading_repo, token)
        return [
            SubmissionOCRStatusResponse(
                submission_id=record.id,
                assignment_id=record.assignment_id,
                student_id=record.student_id,
                status=record.status,
                ocr_job_id=record.ocr_job_id,
                created_at=record.created_at,
                updated_at=record.updated_at,
                grading_status=grading_status.get(record.id),
                **late_fields(record),
            )
            for record in records
        ]
    except Exception as exc:
        _handle_error(exc)


@router.post(
    "/submissions/{submission_id}/late-decision",
    response_model=SubmissionOCRStatusResponse,
    summary="Accept, reject or re-open a late submission (owning teacher)",
    description=(
        "For submissions handed in after the due date (`late_status` is set). `accepted` keeps the work "
        "for grading and deducts `penalty_percent` (0-100; 50 = half marks) from the final score when the "
        "grade is published. `rejected` means the work is not accepted and no grade can be published. "
        "`pending` undoes an earlier decision. The decision is locked once a grade is published."
    ),
    responses=ERROR_RESPONSES,
)
async def decide_late_submission(
    submission_id: UUID,
    body: LateDecisionRequest,
    teacher: TeacherUser,
    token: AccessToken,
    service: Service,
    notifications: Notifications,
    background: BackgroundTasks,
) -> SubmissionOCRStatusResponse:
    try:
        record = await service.decide_late_submission(
            teacher,
            submission_id,
            body.decision,
            body.penalty_percent,
            body.note,
            access_token=token,
        )
        background.add_task(
            notifications.notify_late_decision,
            teacher,
            submission_id=record.id,
            assignment_id=record.assignment_id,
            student_id=record.student_id,
            decision=str(getattr(body.decision, "value", body.decision)),
            penalty_percent=body.penalty_percent,
            note=body.note,
            access_token=token,
        )
        return SubmissionOCRStatusResponse(
            submission_id=record.id,
            assignment_id=record.assignment_id,
            student_id=record.student_id,
            status=record.status,
            ocr_job_id=record.ocr_job_id,
            created_at=record.created_at,
            updated_at=record.updated_at,
            **late_fields(record),
        )
    except Exception as exc:
        _handle_error(exc)


@router.get(
    "/submissions/{submission_id}/pdf",
    summary="Signed URL for a submission's uploaded PDF",
    description=(
        "Owning student or owning teacher. Returns a short-lived signed URL for the original PDF "
        "stored in Supabase Storage (`student-submissions`)."
    ),
    responses=ERROR_RESPONSES,
)
async def get_submission_pdf(
    submission_id: UUID,
    user: AnyUser,
    token: AccessToken,
    service: Service,
) -> dict:
    try:
        return await service.get_submission_pdf_url(user, submission_id, access_token=token)
    except Exception as exc:
        _handle_error(exc)


@router.get(
    "/submissions/{submission_id}/status",
    response_model=SubmissionOCRStatusResponse,
    summary="Get submission status and OCR progress",
    description="Check submission lifecycle and live OCR stage progress. Enforces strict student/teacher authorization.",
    responses=ERROR_RESPONSES,
)
async def get_submission_status(
    submission_id: UUID,
    user: AnyUser,
    token: AccessToken,
    service: Service,
) -> SubmissionOCRStatusResponse:
    try:
        return await service.get_submission_status(user, submission_id, access_token=token)
    except Exception as exc:
        _handle_error(exc)


@router.get(
    "/submissions/{submission_id}/ocr-result",
    response_model=OCRDocumentResult,
    summary="Get structured OCR document result",
    description="Retrieve completed OCR results (pages, text blocks, math formulas, quality scores). Returns 202 while processing.",
    responses={
        **ERROR_RESPONSES,
        202: {"description": "OCR processing still underway."},
    },
)
async def get_submission_ocr_result(
    submission_id: UUID,
    user: AnyUser,
    token: AccessToken,
    service: Service,
) -> Any:
    try:
        res = await service.get_submission_ocr_result(user, submission_id, access_token=token)
        if isinstance(res, JobStatusResponse):
            # Processing still underway: return 202 Accepted without parsing as completed result
            return JSONResponse(
                status_code=status.HTTP_202_ACCEPTED,
                content={
                    "job_id": res.job_id,
                    "status": res.status,
                    "stage": res.stage,
                    "progress": res.progress,
                    "message": f"OCR processing is currently in stage '{res.stage}' ({res.progress}%). Retry shortly.",
                },
            )
        return res
    except Exception as exc:
        _handle_error(exc)


@router.put(
    "/submissions/{submission_id}/ocr-corrections",
    response_model=OCRDocumentResult,
    summary="Save teacher OCR text corrections for a student submission",
    description="Teacher-only. Stores corrected block texts or page texts and applies them immediately to OCR & AI grading.",
    responses=ERROR_RESPONSES,
)
async def save_submission_ocr_corrections(
    submission_id: UUID,
    body: SubmissionOCRCorrectionsRequest,
    teacher: TeacherUser,
    token: AccessToken,
    service: Service,
) -> OCRDocumentResult:
    try:
        return await service.save_ocr_corrections(
            teacher,
            submission_id,
            body.block_corrections,
            body.page_texts,
            access_token=token,
        )
    except Exception as exc:
        _handle_error(exc)


@router.get(
    "/submissions/{submission_id}/integrity",
    response_model=IntegrityReport,
    summary="Compare submission text with same-assignment submissions",
    description=(
        "Teacher-only, request-time comparison of OCR passages from submissions for the same assignment. "
        "Similarity is review evidence, not a misconduct finding. No external web search is performed."
    ),
    responses=ERROR_RESPONSES,
)
async def get_submission_integrity(
    submission_id: UUID,
    teacher: TeacherUser,
    token: AccessToken,
    service: Service,
) -> IntegrityReport:
    try:
        return await service.analyze_submission_integrity(teacher, submission_id, access_token=token)
    except Exception as exc:
        _handle_error(exc)


@router.put(
    "/submissions/{submission_id}/integrity/dismiss",
    response_model=dict[str, IntegrityDismissalRecord],
    summary="Dismiss or restore an integrity signal on a submission (teacher only)",
    description=(
        "Owning teacher only. Records whether an automated integrity signal (similarity, handwriting, "
        "ai_writing, ai_origin) has been reviewed and dismissed, with an optional teacher note."
    ),
    responses=ERROR_RESPONSES,
)
async def dismiss_submission_integrity_signal(
    submission_id: UUID,
    body: IntegrityDismissalRequest,
    teacher: TeacherUser,
    token: AccessToken,
    service: Service,
) -> dict[str, IntegrityDismissalRecord]:
    try:
        return await service.dismiss_integrity_signal(
            teacher,
            submission_id,
            body.signal_key,
            body.dismissed,
            body.note,
            access_token=token,
        )
    except Exception as exc:
        _handle_error(exc)


def get_grading_service(
    repo: Annotated[SubmissionRepository, Depends(get_submission_repository)],
    assignment_service: Annotated[AssignmentService, Depends(get_assignment_service)],
    ocr_client=Depends(get_ocr_client),
) -> GradingService:
    from app.database.attachment_repository import SupabaseAttachmentRepository
    from app.database.grading_repository import SupabaseGradingRepository
    from app.services.attachment_service import AttachmentService

    attachments = AttachmentService(SupabaseAttachmentRepository(), assignment_service, ocr_client)
    return GradingService(
        repo, assignment_service, ocr_client, SupabaseGradingRepository(),
        question_material=attachments.question_material,
        question_images=attachments.question_images,
    )


Grading = Annotated[GradingService, Depends(get_grading_service)]


def _handle_grading_error(exc: Exception) -> NoReturn:
    if isinstance(exc, AIRateLimitedError):
        raise api_error(
            status.HTTP_429_TOO_MANY_REQUESTS, "ai_rate_limited", "AI providers are rate limited. Try again shortly."
        ) from None
    if isinstance(exc, AITimeoutError):
        raise api_error(status.HTTP_504_GATEWAY_TIMEOUT, "ai_timeout", "AI answer check took too long. Try again.") from None
    if isinstance(exc, AIServiceUnavailableError):
        raise api_error(
            status.HTTP_503_SERVICE_UNAVAILABLE, "ai_unavailable", "The AI Engine is unavailable or not configured."
        ) from None
    if isinstance(exc, AIGenerationError):
        logger.error("AI grading failed: %s", exc)
        raise api_error(status.HTTP_502_BAD_GATEWAY, "ai_failed", "The AI Engine could not check the answers.") from None
    if isinstance(exc, GradingRepositoryError):
        logger.error("Grading storage error: %s", exc)
        raise api_error(
            status.HTTP_503_SERVICE_UNAVAILABLE, "storage_unavailable", "Grade storage is unavailable."
        ) from None
    _handle_error(exc)


@router.post(
    "/submissions/{submission_id}/grade",
    response_model=GradingSuggestionResponse,
    summary="AI answer check against the teacher's answer keys",
    description=(
        "Teacher-only. Compares the submission's OCR text with each question's answer key via the AI Engine "
        "and returns suggested marks and feedback per question. Stored as a pending-review suggestion; "
        "never published to the student by this call."
    ),
    responses={
        **ERROR_RESPONSES,
        429: {"model": ErrorResponse, "description": "AI providers rate limited."},
        502: {"model": ErrorResponse, "description": "AI Engine failed."},
    },
)
async def grade_submission(
    submission_id: UUID,
    teacher: TeacherUser,
    token: AccessToken,
    grading: Grading,
) -> GradingSuggestionResponse:
    try:
        return await grading.grade_submission(teacher, submission_id, access_token=token)
    except Exception as exc:
        _handle_grading_error(exc)


@router.get(
    "/submissions/{submission_id}/grading",
    response_model=GradingSuggestionResponse,
    summary="Last stored AI answer check",
    description="Teacher-only. Returns the last stored answer-check suggestion, or 404 if none exists yet.",
    responses=ERROR_RESPONSES,
)
async def get_submission_grading(
    submission_id: UUID,
    teacher: TeacherUser,
    token: AccessToken,
    grading: Grading,
) -> GradingSuggestionResponse:
    try:
        saved = await grading.get_saved_suggestion(teacher, submission_id, access_token=token)
    except Exception as exc:
        _handle_grading_error(exc)
    if saved is None:
        raise api_error(status.HTTP_404_NOT_FOUND, "not_found", "No answer check has been run for this submission yet.")
    return saved


@router.put(
    "/submissions/{submission_id}/grading/corrections",
    response_model=list[GradingCorrection],
    summary="Tell the AI where its grading was wrong (teacher only)",
    description=(
        "Owning teacher only. Replaces this submission's corrections: per question, the right mark and why the "
        "AI was wrong. Future AI answer checks of the same question in this assignment are given these "
        "corrections and told to follow them. No model is retrained; send an empty list to remove them."
    ),
    responses=ERROR_RESPONSES,
)
async def save_grading_corrections(
    submission_id: UUID,
    body: GradingCorrectionsRequest,
    teacher: TeacherUser,
    token: AccessToken,
    grading: Grading,
) -> list[GradingCorrection]:
    try:
        return await grading.save_corrections(
            teacher,
            submission_id,
            body.corrections,
            access_token=token,
            recheck_unapproved=body.recheck_unapproved,
        )
    except Exception as exc:
        _handle_grading_error(exc)


@router.post(
    "/submissions/{submission_id}/grading/publish",
    response_model=PublishedGradeResponse,
    summary="Approve and publish the final grade (teacher only)",
    description=(
        "Owning teacher only. Stores the teacher's final score and feedback as approved and publishes it, "
        "making it visible to the student. A per-question breakdown (mark, AI explanation, strengths, areas to "
        "improve, or the teacher's correction note) is frozen for the student at this point; answer-key details "
        "(matched/missing concepts, course evidence) are never published. Calling again replaces the published "
        "grade and refreshes the breakdown."
    ),
    responses=ERROR_RESPONSES,
)
async def publish_submission_grade(
    submission_id: UUID,
    body: GradePublishRequest,
    teacher: TeacherUser,
    token: AccessToken,
    grading: Grading,
    notifications: Notifications,
    background: BackgroundTasks,
) -> PublishedGradeResponse:
    # Read before publishing: an already-published grade being replaced is an "updated result".
    previous_status = await asyncio.to_thread(notifications.submission_status, submission_id, access_token=token)
    try:
        published = await grading.publish_grade(
            teacher, submission_id, body.final_score, body.final_feedback, access_token=token,
            show_solutions=body.show_solutions, bonuses=body.bonuses,
        )
    except Exception as exc:
        _handle_grading_error(exc)
    background.add_task(
        notifications.notify_result_published,
        teacher,
        submission_id,
        updated=previous_status == "published",
        final_score=published.final_score,
        max_score=published.max_score,
        access_token=token,
    )
    return published


@router.get(
    "/results",
    response_model=list[PublishedGradeResponse],
    summary="All published grades visible to the caller",
    description=(
        "Students: published grades of their own submissions. Teachers: published grades on their own "
        "assignments. One request instead of one per submission."
    ),
    responses=ERROR_RESPONSES,
)
async def list_results(user: AnyUser, token: AccessToken, grading: Grading) -> list[PublishedGradeResponse]:
    try:
        return await grading.list_published_grades(user, access_token=token)
    except Exception as exc:
        _handle_grading_error(exc)


@router.get(
    "/submissions/{submission_id}/result",
    response_model=PublishedGradeResponse,
    summary="Published grade for a submission",
    description=(
        "The submitting student or the owning teacher. Returns only a published grade (final score and "
        "teacher feedback); 404 if the grade has not been published."
    ),
    responses=ERROR_RESPONSES,
)
async def get_submission_result(
    submission_id: UUID,
    user: AnyUser,
    token: AccessToken,
    grading: Grading,
) -> PublishedGradeResponse:
    try:
        result = await grading.get_published_grade(user, submission_id, access_token=token)
    except Exception as exc:
        _handle_grading_error(exc)
    if result is None:
        raise api_error(status.HTTP_404_NOT_FOUND, "not_found", "No published grade for this submission.")
    return result


@router.delete(
    "/submissions/{submission_id}/ocr-job",
    summary="Cancel OCR processing job",
    description="Cancel active or queued OCR processing job for this submission.",
    responses=ERROR_RESPONSES,
)
async def cancel_submission_ocr_job(
    submission_id: UUID,
    user: AnyUser,
    token: AccessToken,
    service: Service,
) -> dict:
    try:
        return await service.cancel_submission_ocr_job(user, submission_id, access_token=token)
    except Exception as exc:
        _handle_error(exc)
