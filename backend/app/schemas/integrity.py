"""Response schemas for teacher-facing submission integrity analysis."""

from datetime import datetime
from typing import Any, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field

from app.schemas.ocr import BoundingBox


class OCRRegionReference(BaseModel):
    page_number: int = Field(ge=1)
    region_id: str | None = None
    bounding_box: BoundingBox | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    original_text: str = ""


class OCRQualitySummary(BaseModel):
    mean_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    low_confidence_regions: list[OCRRegionReference] = Field(default_factory=list)
    unreadable_pages: list[int] = Field(default_factory=list)
    missing_pages: list[int] = Field(default_factory=list)


class HandwritingSample(BaseModel):
    page_number: int
    bounding_box: BoundingBox | None = None
    text: str = ""
    image: str = Field(default="", description="PNG data URL of the handwritten line")


class HandwritingFlag(BaseModel):
    label: str = Field(description="Answer/page that looks written by a different hand")
    page_numbers: list[int] = Field(default_factory=list)
    compared_with: str = ""
    difference_score: float
    p_value: float | None = None
    samples: list[HandwritingSample] = Field(default_factory=list)
    reference_samples: list[HandwritingSample] = Field(default_factory=list)


class HandwritingSegmentSummary(BaseModel):
    label: str
    kind: str = ""
    page_numbers: list[int] = Field(default_factory=list)
    line_count: int = 0
    difference_score: float | None = None
    p_value: float | None = None
    flagged: bool = False


class HandwritingAnalysisStatus(BaseModel):
    """Within-submission handwriting consistency. TEACHER-ONLY review signal, never shown to students.

    An unvalidated heuristic (no trained writer-verification model): it flags parts of one submission whose
    handwriting style differs from the rest. It is not evidence of misconduct.
    """

    status: Literal[
        "unavailable", "processing", "insufficient_handwriting", "consistent", "possible_different_handwriting"
    ] = "unavailable"
    method: str | None = None
    validated: Literal[False] = False
    calibrated_score: None = None
    model_name: None = None
    model_version: str | None = None
    reason: str | None = "Handwriting analysis has not run for this submission."
    threshold: float | None = None
    lines_analyzed: int | None = None
    flagged: list[HandwritingFlag] = Field(default_factory=list)
    segments: list[HandwritingSegmentSummary] = Field(default_factory=list)
    limitations: str | None = None


class IntegrityEvidence(BaseModel):
    submission_id: UUID
    answer_id: str = Field(description="OCR page/region locator; not a persisted answer row.")
    source_submission_id: UUID
    source_answer_id: str = Field(description="OCR page/region locator in the authorized source.")
    source_type: Literal["same_assignment_submission"] = "same_assignment_submission"
    source_reference: str
    current_passage: str
    source_passage: str
    exact_match_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Normalized token-sequence similarity for this passage, not a probability or misconduct score.",
    )
    semantic_similarity_score: float | None = None
    current_regions: list[OCRRegionReference] = Field(default_factory=list)
    source_regions: list[OCRRegionReference] = Field(default_factory=list)
    method: Literal["normalized_token_sequence"] = "normalized_token_sequence"
    ocr_uncertain: bool
    context_note: str | None = None
    detected_at: datetime


class SimilarSubmission(BaseModel):
    """Whole-sheet comparison with one other submission to the same assignment (see copy_detection)."""

    submission_id: UUID
    student_id: UUID
    overlap: float = Field(
        ge=0.0, le=1.0,
        description="Share of the shorter answer sheet's text (question text excluded) that also appears in the other.",
    )
    likely_copy: bool = Field(description="Overlap reached the copy-flag threshold; needs teacher review.")
    identical_file: bool = Field(
        default=False, description="Both students uploaded byte-for-byte the same PDF file (SHA-256 match)."
    )
    submitted_at: datetime | None = None


class AIWritingAnalysis(BaseModel):
    """Teacher-only basic LLM-copy / writing style heuristic (only when >= 60 words)."""

    status: Literal["unavailable", "too_short", "no_strong_signals", "possible_ai_assisted"] = "unavailable"
    word_count: int = 0
    signals: list[str] = Field(default_factory=list)
    summary: str = "AI-writing heuristic has not run."
    limitations: str = "Writing style signals are unvalidated heuristics, not proof of AI use or misconduct."


class PDFOriginAnalysis(BaseModel):
    """Teacher-only PDF & embedded image origin / AI metadata forensics."""

    status: Literal["unavailable", "no_ai_markers", "digital_text_pdf", "possible_ai_generated"] = "unavailable"
    summary: str = "PDF origin inspection was not recorded for this submission."
    signals: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    limitations: str = "Metadata inspection is an unvalidated signal and can be stripped or triggered by benign tools."


class IntegrityDismissalRequest(BaseModel):
    signal_key: Literal["similarity", "handwriting", "ai_writing", "ai_origin"]
    dismissed: bool = True
    note: Optional[str] = Field(default=None, max_length=1000)


class IntegrityDismissalRecord(BaseModel):
    signal_key: str
    dismissed: bool = True
    note: Optional[str] = None
    teacher_id: Optional[str] = None
    updated_at: Optional[str] = None


class IntegrityReport(BaseModel):
    submission_id: UUID
    review_status: Literal["processing", "needs_teacher_review", "no_matches"]
    copy_flag: bool = Field(
        default=False,
        description="This answer sheet is (nearly) the same as another student's. Evidence for review, not a finding.",
    )
    similar_submissions: list[SimilarSubmission] = Field(
        default_factory=list, description="Most similar other submissions first (only meaningful overlaps)."
    )
    comparison_scope: Literal["same_assignment"] = "same_assignment"
    comparisons_completed: int = Field(ge=0)
    comparisons_skipped: int = Field(ge=0)
    comparison_complete: bool
    exact_matching: Literal["normalized_token_sequence"] = "normalized_token_sequence"
    semantic_similarity: Literal["unavailable"] = "unavailable"
    handwriting_analysis: HandwritingAnalysisStatus = Field(default_factory=HandwritingAnalysisStatus)
    ai_writing_analysis: AIWritingAnalysis = Field(default_factory=AIWritingAnalysis)
    pdf_origin_analysis: PDFOriginAnalysis = Field(default_factory=PDFOriginAnalysis)
    dismissals: dict[str, IntegrityDismissalRecord] = Field(default_factory=dict)
    ocr_quality: OCRQualitySummary
    evidence: list[IntegrityEvidence] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
