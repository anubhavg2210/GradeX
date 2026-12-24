"""Submission management and OCR integration business logic (Module 5 Backend Integration).

Enforces:
  - Role-based submission creation (Students only).
  - Published assignment access validation.
  - Asynchronous OCR job dispatch.
  - Strict student-to-student data isolation (students can never access another student's submission).
  - Teacher course-level ownership validation (teachers can only access submissions for assignments they own).
  - Repository abstraction pattern with UnconfiguredSubmissionRepository pending database owner schema confirmation.
  - Explicit 202 processing handling vs 200 completion without text fabrication.
"""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Protocol, Union
from uuid import UUID, uuid4
from pydantic import BaseModel, ConfigDict

from app.schemas.integrity import (
    AIWritingAnalysis,
    HandwritingAnalysisStatus,
    IntegrityDismissalRecord,
    IntegrityReport,
    OCRQualitySummary,
    PDFOriginAnalysis,
    SimilarSubmission,
)
from app.services.pdf_forensics import analyze_ai_writing, analyze_pdf_forensics
from app.schemas.ocr import (
    JobStatusResponse,
    OCRDocumentResult,
    SubmissionOCRStatusResponse,
)
from app.schemas.user import Role
from app.services.assignment_service import (
    AssignmentNotFoundError,
    AssignmentPermissionError,
    AssignmentService,
    get_assignment_repository,
)
from app.services.auth_service import CurrentUser
from app.services.ocr_client import (
    OCRError,
    OCRInvalidFileError,
    OCRJobCancelledError,
    OCRJobFailedError,
    OCRJobNotFoundError,
    OCRServiceClient,
    OCRServiceUnavailableError,
    OCRTimeoutError,
    get_ocr_client,
)
from app.services.plagiarism import compare_ocr_documents, summarize_ocr
from app.services.copy_detection import COPY_FLAG_OVERLAP, similarity_to_others

logger = logging.getLogger(__name__)

# Whole-sheet overlaps below this are not worth showing a teacher.
_SIMILARITY_REPORT_MIN = 0.3


def _ocr_text(document: OCRDocumentResult) -> str:
    pages = sorted(document.pages, key=lambda page: page.page_number)
    return "\n".join(page.full_text for page in pages if page.full_text)


# Security & size limits
MAX_PDF_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB limit
MIN_PDF_SIZE_BYTES = 10  # Minimum valid header bytes


def _is_replaceable(api_status: str) -> bool:
    """A student may replace their submission until grading starts (OCR stages included)."""
    return api_status in ("submitted", "late_pending") or api_status.startswith("ocr_")


def apply_ocr_corrections(
    ocr: OCRDocumentResult, raw_corrections: Optional[Dict[str, Any]]
) -> OCRDocumentResult:
    """Overlay teacher-corrected text blocks or per-page full text onto an OCRDocumentResult."""
    if not isinstance(raw_corrections, dict) or not raw_corrections:
        return ocr
    block_corr = raw_corrections.get("block_corrections")
    page_corr = raw_corrections.get("page_texts")
    block_map: Dict[str, str] = (
        {str(k): str(v) for k, v in block_corr.items()} if isinstance(block_corr, dict) else {}
    )
    page_map: Dict[str, str] = (
        {str(k): str(v) for k, v in page_corr.items()} if isinstance(page_corr, dict) else {}
    )
    if not block_map and not page_map:
        return ocr

    updated_pages = []
    for page in ocr.pages:
        page_changed = False
        updated_blocks = []
        for blk in page.text_blocks:
            if blk.block_id in block_map:
                page_changed = True
                meta = {**blk.metadata, "teacher_corrected": True}
                updated_blocks.append(blk.model_copy(update={"text": block_map[blk.block_id], "metadata": meta}))
            else:
                updated_blocks.append(blk)
        page_key = str(page.page_number)
        if page_key in page_map:
            new_full_text = page_map[page_key]
            page_changed = True
        elif page_changed:
            new_full_text = "\n".join(b.text for b in updated_blocks if b.text)
        else:
            new_full_text = page.full_text
        if page_changed:
            updated_pages.append(
                page.model_copy(
                    update={
                        "text_blocks": updated_blocks,
                        "full_text": new_full_text,
                        "metadata": {**page.metadata, "teacher_corrected": True},
                    }
                )
            )
        else:
            updated_pages.append(page)
    return ocr.model_copy(update={"pages": updated_pages})


class SubmissionRecord(BaseModel):
    """Internal submission record as stored in the repository."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    assignment_id: UUID
    student_id: UUID
    filename: str
    ocr_job_id: Optional[str] = None
    status: str = "submitted"  # 'submitted', 'ocr_queued', 'ocr_processing', 'ocr_completed', 'ocr_completed_with_warnings', 'ocr_degraded', 'ocr_failed', 'ocr_cancelled'
    created_at: str
    updated_at: str
    # Belated submissions (set by the database when handed in after the due date).
    submitted_at: Optional[str] = None
    late_status: Optional[str] = None  # None (on time) | 'pending' | 'accepted' | 'rejected'
    late_penalty_percent: Optional[float] = None
    late_decision_note: Optional[str] = None
    late_decided_at: Optional[str] = None
    pdf_path: Optional[str] = None


LATE_DECIDED_STATUSES = ("accepted", "rejected")


def late_fields(record: SubmissionRecord) -> Dict[str, Any]:
    """Belated-submission fields shared by every submission status response."""
    return {
        "submitted_at": record.submitted_at,
        "late_status": record.late_status,
        "late_penalty_percent": record.late_penalty_percent,
        "late_decision_note": record.late_decision_note,
        "late_decided_at": record.late_decided_at,
    }


class SubmissionRepositoryError(Exception):
    """Base exception for submission repository failures."""


class SubmissionIntegrationNotConfiguredError(SubmissionRepositoryError):
    """No confirmed submission repository is available yet."""


class SubmissionNotFoundError(Exception):
    """Submission does not exist or caller is unauthorized to view it."""


class SubmissionPermissionError(Exception):
    """User lacks required permissions for this submission."""


class SubmissionValidationError(Exception):
    """Submission rejected due to business validation failure."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class SubmissionRepository(Protocol):
    """Protocol for submission persistence. access_token is the caller's verified Supabase token."""

    def create(
        self,
        submission_id: UUID,
        assignment_id: UUID,
        student_id: UUID,
        filename: str,
        ocr_job_id: Optional[str],
        status: str,
        *,
        access_token: str,
    ) -> SubmissionRecord: ...

    def get(self, submission_id: UUID, *, access_token: str) -> Optional[SubmissionRecord]: ...

    def list_by_assignment(
        self, assignment_id: UUID, *, access_token: str
    ) -> List[SubmissionRecord]: ...

    def list_by_student(
        self, student_id: UUID, *, access_token: str
    ) -> List[SubmissionRecord]: ...

    def update_status(
        self,
        submission_id: UUID,
        status: str,
        ocr_job_id: Optional[str] = None,
        *,
        access_token: str,
    ) -> Optional[SubmissionRecord]: ...

    def set_late_decision(
        self,
        submission_id: UUID,
        late_status: str,
        penalty_percent: Optional[float],
        note: Optional[str],
        *,
        access_token: str,
    ) -> Optional[SubmissionRecord]:
        """Record the owning teacher's ruling on a late submission."""
        ...


class UnconfiguredSubmissionRepository:
    """Placeholder repository until Person 4 / Database Owner confirms the submissions table contract."""

    def _fail(self, *args: Any, **kwargs: Any) -> Any:
        raise SubmissionIntegrationNotConfiguredError("submission repository is not configured")

    create = get = list_by_assignment = list_by_student = update_status = set_late_decision = _fail


def get_submission_repository() -> SubmissionRepository:
    """Dependency provider returning the submission repository implementation."""
    from app.database.submission_repository import SupabaseSubmissionRepository

    return SupabaseSubmissionRepository()


class SubmissionService:
    """Coordinates student assignment submissions, OCR processing, and status tracking."""

    def __init__(
        self,
        repository: SubmissionRepository,
        assignment_service: AssignmentService,
        ocr_client: OCRServiceClient,
        grading_repo: Optional[Any] = None,
    ) -> None:
        self.repo = repository
        self.assignment_service = assignment_service
        self.ocr_client = ocr_client
        self.grading_repo = grading_repo

    def list_submissions(self, user: CurrentUser, *, access_token: str) -> list[SubmissionRecord]:
        """List only the caller's submissions or submissions for their own assignments."""
        if user.role is Role.STUDENT:
            records = self.repo.list_by_student(user.id, access_token=access_token)
            return sorted(
                (record for record in records if record.student_id == user.id),
                key=lambda record: record.created_at,
                reverse=True,
            )
        if user.role is Role.TEACHER:
            # Only the ids are needed (not questions/answer keys), and one batched submissions query
            # replaces one query per assignment.
            assignment_ids = sorted(set(self.assignment_service.owned_ids(user, access_token=access_token)))
            owned = set(assignment_ids)
            list_many = getattr(self.repo, "list_by_assignments", None)
            if list_many is not None:
                fetched = list_many(assignment_ids, access_token=access_token) if assignment_ids else []
            else:
                fetched = [
                    s for aid in assignment_ids for s in self.repo.list_by_assignment(aid, access_token=access_token)
                ]
            records = [submission for submission in fetched if submission.assignment_id in owned]
            return sorted(records, key=lambda record: record.created_at, reverse=True)
        raise SubmissionPermissionError("Invalid role")

    async def submit_assignment_pdf(
        self,
        student: CurrentUser,
        assignment_id: UUID,
        filename: str,
        file_bytes: bytes,
        *,
        access_token: str,
    ) -> SubmissionRecord:
        """Submit a PDF assignment for OCR processing."""
        if student.role is not Role.STUDENT:
            raise SubmissionPermissionError("Only students can submit assignments")

        # Validation: File size
        if len(file_bytes) > MAX_PDF_SIZE_BYTES:
            raise SubmissionValidationError(
                "file_too_large",
                f"File size exceeds maximum allowed limit of {MAX_PDF_SIZE_BYTES // (1024 * 1024)} MB.",
            )
        if len(file_bytes) < MIN_PDF_SIZE_BYTES:
            raise SubmissionValidationError("file_too_small", "File is empty or truncated.")

        # Validation: Extension and magic bytes
        if not filename.lower().endswith(".pdf"):
            raise SubmissionValidationError("invalid_file_type", "Submission must be a PDF document (.pdf).")

        if not file_bytes.startswith(b"%PDF-"):
            raise SubmissionValidationError("invalid_pdf_header", "File content does not start with valid PDF magic bytes.")

        # 1. Verify student access + check any existing submission concurrently
        assignment, student_subs = await asyncio.gather(
            asyncio.to_thread(self.assignment_service.get_for, student, assignment_id, access_token=access_token),
            asyncio.to_thread(self.repo.list_by_student, student.id, access_token=access_token),
        )
        if not assignment:
            raise SubmissionNotFoundError("Assignment not found or inaccessible")

        # 1b. Resubmission: one submission per student per assignment. Refuse before any OCR
        #     work if grading has started; otherwise remember the old OCR job to cancel later.
        previous = next((s for s in student_subs if s.assignment_id == assignment_id), None)
        if previous is not None and not _is_replaceable(previous.status):
            raise SubmissionValidationError(
                "already_submitted",
                "You have already submitted this assignment and it is being reviewed, so it can no longer be replaced.",
            )
        if previous is not None and previous.late_status in LATE_DECIDED_STATUSES:
            raise SubmissionValidationError(
                "late_decision_locked",
                "Your teacher has already decided on this late submission, so it can no longer be replaced.",
            )
        if previous is not None and self.grading_repo is not None:
            list_grades = getattr(self.grading_repo, "list_by_submission_ids", None)
            if list_grades is not None:
                grades = await asyncio.to_thread(list_grades, [previous.id], access_token=access_token)
                if any(getattr(getattr(g, "status", None), "value", getattr(g, "status", None)) in ("approved", "published", "rejected") for g in grades):
                    raise SubmissionValidationError(
                        "already_submitted",
                        "Your submission has already been reviewed and can no longer be replaced.",
                    )

        submission_id = previous.id if previous is not None else uuid4()

        upload_pdf = getattr(self.repo, "upload_pdf", None)
        set_pdf_path = getattr(self.repo, "set_pdf_path", None)
        save_forensics = getattr(self.repo, "save_pdf_forensics", None)
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name).strip("._") or "submission.pdf"
        storage_path = f"{student.id}/{submission_id}/{uuid4().hex[:8]}/{safe_name}"

        async def _submit_ocr():
            try:
                return await self.ocr_client.submit_pdf(
                    file_bytes=file_bytes,
                    filename=filename,
                    submission_id=str(submission_id),
                    run_async=True,
                )
            except OCRInvalidFileError as e:
                raise SubmissionValidationError("ocr_file_rejected", str(e)) from e
            except OCRError as e:
                logger.error("OCR service failed to accept submission: %s", type(e).__name__)
                raise

        async def _upload_storage() -> bool:
            if upload_pdf is None or set_pdf_path is None:
                return False
            try:
                await asyncio.to_thread(upload_pdf, storage_path, file_bytes, access_token=access_token)
                return True
            except SubmissionIntegrationNotConfiguredError:
                return False
            except Exception as e:
                logger.warning("Failed to upload submission PDF to Supabase Storage: %s", e)
                return False

        async def _compute_forensics() -> Optional[dict]:
            if save_forensics is None:
                return None
            try:
                return await asyncio.to_thread(analyze_pdf_forensics, file_bytes)
            except Exception as e:
                logger.debug("Skipping pdf_forensics analysis: %s", e)
                return None

        # 2. Submit to OCR, upload original PDF to Supabase Storage, and compute forensics in parallel
        job_resp, storage_uploaded, forensics = await asyncio.gather(
            _submit_ocr(),
            _upload_storage(),
            _compute_forensics(),
        )
        ocr_job_id = job_resp.job_id
        initial_status = "ocr_queued"

        # 3. Store submission record in repository
        record = await asyncio.to_thread(
            self.repo.create,
            submission_id=submission_id,
            assignment_id=assignment_id,
            student_id=student.id,
            filename=filename,
            ocr_job_id=ocr_job_id,
            status=initial_status,
            access_token=access_token,
        )

        # 3b. Persist pdf_path + pdf_forensics metadata concurrently
        post_tasks = []
        if storage_uploaded and set_pdf_path is not None:
            post_tasks.append(asyncio.to_thread(set_pdf_path, record.id, storage_path, access_token=access_token))
        if forensics is not None and save_forensics is not None:
            post_tasks.append(asyncio.to_thread(save_forensics, record.id, forensics, access_token=access_token))
        if post_tasks:
            results = await asyncio.gather(*post_tasks, return_exceptions=True)
            for res in results:
                if isinstance(res, Exception):
                    logger.warning("Post-create submission metadata task failed: %s", res)
            if storage_uploaded:
                record = record.model_copy(update={"pdf_path": storage_path, "filename": safe_name})

        # 4. The replaced upload's OCR job is no longer needed; stop it so it does not keep
        #    using CPU. Best-effort: the new submission is already saved either way.
        if previous is not None and previous.ocr_job_id and previous.ocr_job_id != ocr_job_id:
            try:
                await self.ocr_client.cancel_job(previous.ocr_job_id)
            except Exception as e:  # noqa: BLE001 - cleanup must never fail the upload
                logger.warning("Could not cancel replaced OCR job: %s", type(e).__name__)
        return record

    async def get_submission_status(
        self,
        user: CurrentUser,
        submission_id: UUID,
        *,
        access_token: str,
    ) -> SubmissionOCRStatusResponse:
        """Query submission status, enforcing student isolation and teacher course-level access."""
        submission = await asyncio.to_thread(self.repo.get, submission_id, access_token=access_token)
        if not submission:
            raise SubmissionNotFoundError("Submission not found")

        await asyncio.to_thread(self._check_access, user, submission, access_token=access_token)

        # Check latest OCR status if job is queued or processing
        ocr_stage = None
        ocr_progress = 0
        error_msg = None
        warnings: List[str] = []

        if submission.ocr_job_id:
            try:
                ocr_status = await self.ocr_client.get_job_status(submission.ocr_job_id)
                ocr_stage = ocr_status.stage
                ocr_progress = ocr_status.progress
                warnings = ocr_status.warnings
                error_msg = ocr_status.error

                # Map OCR status to submission status only while still in the OCR stage;
                # never revert review/grading/published/late statuses back to ocr_*.
                can_advance_ocr = submission.status == "submitted" or submission.status.startswith("ocr_")
                mapped_status = f"ocr_{ocr_status.status}"
                if can_advance_ocr and mapped_status != submission.status:
                    await asyncio.to_thread(
                        self.repo.update_status,
                        submission_id=submission.id,
                        status=mapped_status,
                        ocr_job_id=submission.ocr_job_id,
                        access_token=access_token,
                    )
                    submission = submission.model_copy(update={"status": mapped_status})
            except OCRError as e:
                logger.warning("Could not refresh live OCR status for job %s: %s", submission.ocr_job_id, e)

        return SubmissionOCRStatusResponse(
            submission_id=submission.id,
            assignment_id=submission.assignment_id,
            student_id=submission.student_id,
            status=submission.status,
            ocr_job_id=submission.ocr_job_id,
            ocr_stage=ocr_stage,
            ocr_progress=ocr_progress,
            warnings=warnings,
            error_message=error_msg,
            created_at=submission.created_at,
            updated_at=submission.updated_at,
            **late_fields(submission),
        )

    async def get_submission_ocr_result(
        self,
        user: CurrentUser,
        submission_id: UUID,
        *,
        access_token: str,
    ) -> Union[OCRDocumentResult, JobStatusResponse]:
        """Retrieve completed OCR result, or 202 processing status, enforcing strict authorization."""
        submission = await asyncio.to_thread(self.repo.get, submission_id, access_token=access_token)
        if not submission:
            raise SubmissionNotFoundError("Submission not found")

        await asyncio.to_thread(self._check_access, user, submission, access_token=access_token)

        if not submission.ocr_job_id:
            raise SubmissionValidationError("no_ocr_job", "No OCR processing job associated with this submission.")

        # Returns either OCRDocumentResult (200) or JobStatusResponse (202 processing)
        res = await self.ocr_client.get_job_result(submission.ocr_job_id)
        if isinstance(res, OCRDocumentResult):
            get_corr = getattr(self.repo, "get_ocr_corrections", None)
            if get_corr is not None:
                corr = await asyncio.to_thread(get_corr, submission.id, access_token=access_token)
                res = apply_ocr_corrections(res, corr)
        return res

    async def save_ocr_corrections(
        self,
        teacher: CurrentUser,
        submission_id: UUID,
        block_corrections: Dict[str, str],
        page_texts: Dict[str, str],
        *,
        access_token: str,
    ) -> OCRDocumentResult:
        """Teacher-only: persist corrected OCR block/page text and return updated OCRDocumentResult."""
        if teacher.role is not Role.TEACHER:
            raise SubmissionPermissionError("Only teachers can save OCR corrections")
        submission = await asyncio.to_thread(self.repo.get, submission_id, access_token=access_token)
        if not submission:
            raise SubmissionNotFoundError("Submission not found")
        await asyncio.to_thread(self._check_access, teacher, submission, access_token=access_token)
        if not submission.ocr_job_id:
            raise SubmissionValidationError("no_ocr_job", "No OCR processing job is associated with this submission.")
        raw = await self.ocr_client.get_job_result(submission.ocr_job_id)
        if not isinstance(raw, OCRDocumentResult):
            raise SubmissionValidationError("ocr_not_ready", "OCR is still processing this submission.")
        payload = {
            "block_corrections": {str(k): str(v) for k, v in block_corrections.items()},
            "page_texts": {str(k): str(v) for k, v in page_texts.items()},
            "updated_at": datetime.now(UTC).isoformat(),
            "updated_by": str(teacher.id),
        }
        save_fn = getattr(self.repo, "save_ocr_corrections", None)
        if save_fn is None:
            raise SubmissionIntegrationNotConfiguredError("OCR correction storage is not configured")
        await asyncio.to_thread(save_fn, submission.id, payload, access_token=access_token)
        return apply_ocr_corrections(raw, payload)

    async def analyze_submission_integrity(
        self,
        user: CurrentUser,
        submission_id: UUID,
        *,
        access_token: str,
    ) -> IntegrityReport:
        """Compare a teacher-owned submission with completed OCR from its assignment only."""
        submission = await asyncio.to_thread(self.repo.get, submission_id, access_token=access_token)
        if not submission:
            raise SubmissionNotFoundError("Submission not found")
        await asyncio.to_thread(self._check_access, user, submission, access_token=access_token)

        if not submission.ocr_job_id:
            raise SubmissionValidationError("no_ocr_job", "No OCR processing job is associated with this submission.")

        current_result = await self.ocr_client.get_job_result(submission.ocr_job_id)
        if isinstance(current_result, JobStatusResponse):
            return IntegrityReport(
                submission_id=submission.id,
                review_status="processing",
                comparisons_completed=0,
                comparisons_skipped=0,
                comparison_complete=False,
                ocr_quality=OCRQualitySummary(),
                notes=["Integrity analysis will be available when OCR processing is complete."],
            )

        other_submissions = [
            record
            for record in await asyncio.to_thread(
                self.repo.list_by_assignment, submission.assignment_id, access_token=access_token
            )
            if record.id != submission.id and record.assignment_id == submission.assignment_id
        ]
        skipped = 0
        sources: list[SubmissionRecord] = []
        for record in other_submissions:
            if record.ocr_job_id:
                sources.append(record)
            else:
                skipped += 1

        semaphore = asyncio.Semaphore(5)

        async def load_source(
            record: SubmissionRecord,
        ) -> tuple[SubmissionRecord, OCRDocumentResult | None]:
            async with semaphore:
                try:
                    result = await self.ocr_client.get_job_result(record.ocr_job_id or "")
                except (OCRJobCancelledError, OCRJobFailedError, OCRJobNotFoundError):
                    return record, None
                return record, result if isinstance(result, OCRDocumentResult) else None

        loaded_sources = await asyncio.gather(*(load_source(record) for record in sources))
        evidence = []
        comparisons_completed = 0
        for source_record, source_result in loaded_sources:
            if source_result is None:
                skipped += 1
                continue
            comparisons_completed += 1
            matches, _ = compare_ocr_documents(
                submission.id,
                current_result,
                source_record.id,
                source_result,
            )
            evidence.extend(matches)

        evidence.sort(key=lambda item: (-item.exact_match_score, item.source_submission_id.hex))

        # Whole-sheet comparison: is this (nearly) the same answer sheet as another student's?
        question_texts = await asyncio.to_thread(
            self._question_texts, user, submission.assignment_id, access_token
        )
        texts = {submission.id: _ocr_text(current_result)}
        compared: dict[UUID, SubmissionRecord] = {}
        for source_record, source_result in loaded_sources:
            if source_result is not None:
                texts[source_record.id] = _ocr_text(source_result)
                compared[source_record.id] = source_record
        # Exact same uploaded file (SHA-256), even when OCR could read no text from it.
        get_hash = getattr(self.ocr_client, "get_file_hash", None)
        identical: set[UUID] = set()
        if get_hash is not None:
            my_hash = await get_hash(submission.ocr_job_id)
            if my_hash:
                other_hashes = await asyncio.gather(*(get_hash(record.ocr_job_id or "") for record in sources))
                identical = {
                    record.id
                    for record, value in zip(sources, other_hashes)
                    if value == my_hash and record.student_id != submission.student_id
                }
        by_record = {record.id: record for record in sources}
        overlaps = {
            other_id: value
            for other_id, value in similarity_to_others(submission.id, texts, question_texts).items()
            if compared[other_id].student_id != submission.student_id
        }
        for other_id in identical:
            overlaps[other_id] = 1.0
        similar = sorted(
            (
                SimilarSubmission(
                    submission_id=other_id,
                    student_id=by_record[other_id].student_id,
                    overlap=value,
                    likely_copy=other_id in identical or value >= COPY_FLAG_OVERLAP,
                    identical_file=other_id in identical,
                    submitted_at=by_record[other_id].submitted_at or by_record[other_id].created_at,
                )
                for other_id, value in overlaps.items()
                if other_id in identical or value >= _SIMILARITY_REPORT_MIN
            ),
            key=lambda item: (item.identical_file, item.overlap),
            reverse=True,
        )[:5]
        copy_flag = any(item.likely_copy for item in similar)

        handwriting = await self._handwriting_analysis(submission.ocr_job_id)
        quality = summarize_ocr(current_result)
        full_ocr_text = "\n\n".join(
            p.full_text for p in sorted(current_result.pages, key=lambda pg: pg.page_number) if p.full_text
        )
        ai_writing = AIWritingAnalysis.model_validate(analyze_ai_writing(full_ocr_text))
        get_forensics = getattr(self.repo, "get_pdf_forensics", None)
        raw_forensics = (
            await asyncio.to_thread(get_forensics, submission.id, access_token=access_token)
            if get_forensics is not None
            else None
        )
        pdf_origin = (
            PDFOriginAnalysis.model_validate(raw_forensics)
            if isinstance(raw_forensics, dict)
            else PDFOriginAnalysis()
        )
        get_dismissals = getattr(self.repo, "get_integrity_dismissals", None)
        raw_dismissals = (
            await asyncio.to_thread(get_dismissals, submission.id, access_token=access_token)
            if get_dismissals is not None
            else {}
        )
        dismissals = {
            k: IntegrityDismissalRecord.model_validate(v)
            for k, v in (raw_dismissals or {}).items()
            if isinstance(v, dict) and v.get("dismissed")
        }
        notes = [
            "This compares OCR text only with submissions for the same assignment; it does not search the internet.",
            "Text similarity is a review signal, not a finding of misconduct. Semantic embeddings are not configured.",
            "Printed OCR regions are excluded to reduce repeated question-prompt matches; question-level answer alignment is unavailable.",
        ]
        if skipped:
            notes.append(f"{skipped} same-assignment submission(s) could not be compared because OCR was unavailable or incomplete.")
        if quality.low_confidence_regions or quality.unreadable_pages or quality.missing_pages:
            notes.append("OCR uncertainty or page gaps may affect these comparisons; verify the original scan.")
        if copy_flag:
            notes.insert(
                0,
                (
                    "Possible copying: another student uploaded byte-for-byte the same PDF file for this assignment."
                    if similar[0].identical_file
                    else f"Possible copying: {round(similar[0].overlap * 100)}% of the answers match another "
                    "student's submission (question text excluded)."
                )
                + " Both students are flagged; the system cannot tell who copied from whom. "
                "Compare the two scans before deciding anything.",
            )
        if handwriting.status == "possible_different_handwriting":
            notes.append(
                "Possible different handwriting within this submission (unvalidated heuristic; teacher-only). "
                "Compare the line samples yourself before drawing any conclusion."
            )
        if ai_writing.status == "possible_ai_assisted":
            notes.append(f"AI-copied writing signal (heuristic): {ai_writing.summary}")
        if pdf_origin.status == "possible_ai_generated":
            notes.append(f"PDF/image origin metadata signal: {pdf_origin.summary}")

        has_active_signal = (
            (bool(evidence) or copy_flag) and "similarity" not in dismissals
        ) or (
            handwriting.status == "possible_different_handwriting" and "handwriting" not in dismissals
        ) or (
            ai_writing.status == "possible_ai_assisted" and "ai_writing" not in dismissals
        ) or (
            pdf_origin.status == "possible_ai_generated" and "ai_origin" not in dismissals
        )

        return IntegrityReport(
            submission_id=submission.id,
            review_status="needs_teacher_review" if has_active_signal else "no_matches",
            copy_flag=copy_flag,
            similar_submissions=similar,
            comparisons_completed=comparisons_completed,
            comparisons_skipped=skipped,
            comparison_complete=skipped == 0,
            handwriting_analysis=handwriting,
            ai_writing_analysis=ai_writing,
            pdf_origin_analysis=pdf_origin,
            dismissals=dismissals,
            ocr_quality=quality,
            evidence=evidence,
            notes=notes,
        )

    async def dismiss_integrity_signal(
        self,
        teacher: CurrentUser,
        submission_id: UUID,
        signal_key: str,
        dismissed: bool,
        note: Optional[str],
        *,
        access_token: str,
    ) -> dict[str, IntegrityDismissalRecord]:
        if teacher.role is not Role.TEACHER:
            raise SubmissionPermissionError("Only teachers can update integrity dismissals")
        submission = await asyncio.to_thread(self.repo.get, submission_id, access_token=access_token)
        if not submission:
            raise SubmissionNotFoundError("Submission not found")
        await asyncio.to_thread(self._check_access, teacher, submission, access_token=access_token)
        save_fn = getattr(self.repo, "save_integrity_dismissal", None)
        if save_fn is None:
            raise SubmissionIntegrationNotConfiguredError("Integrity dismissal storage is not configured")
        raw = await asyncio.to_thread(
            save_fn,
            submission_id,
            signal_key,
            dismissed,
            note,
            teacher_id=teacher.id,
            access_token=access_token,
        )
        return {
            k: IntegrityDismissalRecord.model_validate(v)
            for k, v in (raw or {}).items()
            if isinstance(v, dict) and v.get("dismissed")
        }

    async def submit_assignment_mcq(
        self,
        student: CurrentUser,
        assignment_id: UUID,
        answers: list[dict[str, Any]],
        *,
        access_token: str,
    ) -> SubmissionRecord:
        """Persist an online MCQ quiz submission directly into submissions + submission_answers."""
        if student.role is not Role.STUDENT:
            raise SubmissionPermissionError("Only students can submit assignments")
        assignment = await asyncio.to_thread(
            self.assignment_service.get_for, student, assignment_id, access_token=access_token
        )
        questions = list(assignment.content.questions)
        if not questions:
            raise SubmissionValidationError("no_questions", "This assignment has no questions.")
        if not all(getattr(q, "type", None) == "mcq" for q in questions):
            raise SubmissionValidationError(
                "not_mcq_only", "Online MCQ submission is only for MCQ assignments; upload a PDF instead."
            )

        previous = next(
            (
                s
                for s in await asyncio.to_thread(self.repo.list_by_student, student.id, access_token=access_token)
                if s.assignment_id == assignment_id
            ),
            None,
        )
        if previous is not None:
            if not _is_replaceable(previous.status) or previous.late_status in LATE_DECIDED_STATUSES:
                raise SubmissionValidationError(
                    "already_submitted",
                    "You have already submitted this assignment and it is being reviewed, so it can no longer be replaced.",
                )
        submission_id = previous.id if previous is not None else uuid4()

        # Fetch real question UUIDs when repository exposes them; fall back to deterministic UUID5 otherwise.
        from uuid import NAMESPACE_URL, uuid5

        get_q_fn = getattr(self.assignment_service._repository, "get_questions", None)
        q_records = (
            await asyncio.to_thread(get_q_fn, assignment_id, access_token=access_token)
            if get_q_fn is not None
            else []
        )
        q_id_by_pos = {qr.position: qr.id for qr in q_records}

        by_pos = {int(a["question_position"]): str(a["selected_option_id"]) for a in answers}
        answer_rows: list[dict[str, Any]] = []
        for pos, q in enumerate(questions, start=1):
            selected = by_pos.get(pos)
            if not selected:
                raise SubmissionValidationError("missing_answer", f"Select an answer for question {pos}.")
            valid_ids = {opt.id for opt in getattr(q, "options", [])}
            if selected not in valid_ids:
                raise SubmissionValidationError("invalid_option", f"Invalid option '{selected}' for question {pos}.")
            qid = q_id_by_pos.get(pos) or uuid5(NAMESPACE_URL, f"{assignment_id}:{pos}")
            opt_text = next((opt.text for opt in q.options if opt.id == selected), "")
            answer_rows.append(
                {
                    "question_id": str(qid),
                    "selected_option_id": selected,
                    "answer_text": f"Q{pos}. Selected {selected}) {opt_text}".strip(),
                }
            )

        record = await asyncio.to_thread(
            self.repo.create,
            submission_id=submission_id,
            assignment_id=assignment_id,
            student_id=student.id,
            filename="mcq-submission.json",
            ocr_job_id=None,
            status="submitted",
            access_token=access_token,
        )
        save_answers = getattr(self.repo, "save_student_answers", None)
        if save_answers is not None:
            await asyncio.to_thread(save_answers, record.id, answer_rows, access_token=access_token)
        return record

    def _question_texts(self, user: CurrentUser, assignment_id: UUID, access_token: str) -> list[str]:
        """The assignment's question texts, so answers that copy the question aren't counted as copying.
        Best-effort: without them the comparison still runs (slightly more prone to over-matching)."""
        try:
            assignment = self.assignment_service.get_for(user, assignment_id, access_token=access_token)
            return [q.text for q in assignment.content.questions]
        except Exception as exc:
            logger.warning("Copy check: question texts unavailable: %s", type(exc).__name__)
            return []

    async def _handwriting_analysis(self, ocr_job_id: str) -> HandwritingAnalysisStatus:
        """Within-submission handwriting consistency from the OCR service. Never fails the report."""
        try:
            raw = await self.ocr_client.get_handwriting_analysis(ocr_job_id)
        except Exception as exc:  # noqa: BLE001 - an optional signal must not break integrity review
            logger.warning("Handwriting analysis unavailable: %s", type(exc).__name__)
            return HandwritingAnalysisStatus(reason="The OCR service could not run handwriting analysis.")
        try:
            return HandwritingAnalysisStatus(
                status=raw.get("status", "unavailable"),
                method=raw.get("method"),
                model_version=raw.get("version"),
                reason=raw.get("reason"),
                threshold=raw.get("threshold"),
                lines_analyzed=raw.get("lines_analyzed"),
                flagged=raw.get("flagged") or [],
                segments=raw.get("segments") or [],
                limitations=raw.get("limitations"),
            )
        except ValueError as exc:  # pydantic ValidationError: unexpected payload
            logger.warning("Unexpected handwriting analysis payload: %s", exc)
            return HandwritingAnalysisStatus(reason="Handwriting analysis returned an unexpected result.")

    async def decide_late_submission(
        self,
        teacher: CurrentUser,
        submission_id: UUID,
        decision: str,
        penalty_percent: float,
        note: str,
        *,
        access_token: str,
    ) -> SubmissionRecord:
        """Owning teacher accepts (optionally with a mark deduction), rejects, or re-opens a late submission.

        The decision is locked once a grade is published, so a published score always matches the
        decision it was calculated from.
        """
        if teacher.role is not Role.TEACHER:
            raise SubmissionPermissionError("Only teachers can decide on late submissions")
        submission = await asyncio.to_thread(self.repo.get, submission_id, access_token=access_token)
        if not submission:
            raise SubmissionNotFoundError("Submission not found")
        await asyncio.to_thread(
            self._check_teacher_assignment_ownership, teacher, submission.assignment_id, access_token=access_token
        )
        if submission.late_status is None:
            raise SubmissionValidationError("not_late", "This submission was handed in on time.")
        if submission.status == "published":
            raise SubmissionValidationError(
                "grade_already_published",
                "A grade has already been published for this submission, so the late decision can no longer change.",
            )
        record = await asyncio.to_thread(
            self.repo.set_late_decision,
            submission_id,
            decision,
            round(penalty_percent, 2) if decision == "accepted" else None,
            (note.strip() or None) if decision != "pending" else None,
            access_token=access_token,
        )
        if record is None:
            raise SubmissionRepositoryError("Late decision could not be saved (check submissions RLS)")
        return record

    async def get_submission_pdf_url(
        self,
        user: CurrentUser,
        submission_id: UUID,
        *,
        access_token: str,
    ) -> Dict[str, Any]:
        """Return a short-lived signed URL for the student's uploaded PDF in Supabase Storage."""
        submission = await asyncio.to_thread(self.repo.get, submission_id, access_token=access_token)
        if not submission:
            raise SubmissionNotFoundError("Submission not found")
        await asyncio.to_thread(self._check_access, user, submission, access_token=access_token)
        if not submission.pdf_path:
            raise SubmissionNotFoundError("No PDF file is stored in cloud storage for this submission.")
        get_signed_url = getattr(self.repo, "get_pdf_signed_url", None)
        if get_signed_url is None:
            raise SubmissionIntegrationNotConfiguredError("Submission PDF storage is not configured")
        url = await asyncio.to_thread(get_signed_url, submission.pdf_path, access_token=access_token)
        if not url:
            raise SubmissionNotFoundError("Submission PDF file could not be located in cloud storage.")
        return {
            "submission_id": str(submission.id),
            "filename": submission.filename,
            "url": url,
            "expires_in": 15 * 60,
        }

    async def cancel_submission_ocr_job(
        self,
        user: CurrentUser,
        submission_id: UUID,
        *,
        access_token: str,
    ) -> Dict[str, str]:
        """Cancel an active OCR processing job (student who submitted or teacher owning assignment)."""
        submission = await asyncio.to_thread(self.repo.get, submission_id, access_token=access_token)
        if not submission:
            raise SubmissionNotFoundError("Submission not found")

        await asyncio.to_thread(self._check_access, user, submission, access_token=access_token)

        if not submission.ocr_job_id:
            raise SubmissionValidationError("no_ocr_job", "No OCR processing job associated with this submission.")

        resp = await self.ocr_client.cancel_job(submission.ocr_job_id)

        # Update repository status
        await asyncio.to_thread(
            self.repo.update_status,
            submission_id=submission.id,
            status="ocr_cancelled",
            ocr_job_id=submission.ocr_job_id,
            access_token=access_token,
        )
        return resp

    def _check_access(self, user: CurrentUser, submission: SubmissionRecord, *, access_token: str) -> None:
        """Enforce access control rules:

        - Students can only see their own submissions.
        - Teachers can only see submissions for assignments they own.
        - Unauthorized requests return 404 (SubmissionNotFoundError) per privacy convention.
        """
        if user.role is Role.STUDENT:
            if submission.student_id != user.id:
                raise SubmissionNotFoundError("Submission not found")
        elif user.role is Role.TEACHER:
            self._check_teacher_assignment_ownership(user, submission.assignment_id, access_token=access_token)
        else:
            raise SubmissionPermissionError("Invalid role")

    def _check_teacher_assignment_ownership(
        self, teacher: CurrentUser, assignment_id: UUID, *, access_token: str
    ) -> None:
        """Verify that teacher owns the assignment; raise 404 if not found or not owned."""
        try:
            # One small ownership query instead of loading the full assignment (questions + keys).
            self.assignment_service.require_owned(teacher, assignment_id, access_token=access_token)
        except AssignmentNotFoundError:
            raise SubmissionNotFoundError("Assignment not found")
