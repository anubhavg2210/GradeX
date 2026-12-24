"""Phase 2 tests: Question-paper OCR -> parse, student OCR corrections, and grading-correction sibling recheck."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
import json
from uuid import uuid4

import httpx
import pymupdf
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.endpoints import ai_generation, assignments, submissions
from app.core.dependencies import get_profile_repository, get_token_verifier
from app.database.grading_repository import GradingResultRecord, GradingStatus
from app.schemas.assignment import (
    AssignmentContent,
    AssignmentStatus,
    SubjectiveQuestion,
)
from app.schemas.grading import GradingCorrectionIn
from app.schemas.user import Role
from app.services.ai_generation_service import AIGenerationService
from app.services.assignment_service import AssignmentRecord, AssignmentService, get_assignment_repository
from app.services.auth_service import CurrentUser
from app.services.grading_service import GradingService
from app.services.ocr_client import OCRServiceClient
from app.services.submission_service import SubmissionRecord, get_submission_repository


def _png_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=100)
    page.insert_text((20, 50), "Question 1 [5 marks]")
    pix = page.get_pixmap()
    png = pix.tobytes("png")
    doc.close()
    return png


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_question_paper_ocr_supports_image_and_parse(verifier, profiles, make_token):
    teacher_id = uuid4()
    student_id = uuid4()
    profiles.add(teacher_id, "teacher")
    profiles.add(student_id, "student")
    t_headers = _bearer(make_token(teacher_id))
    s_headers = _bearer(make_token(student_id))

    ocr_requests: list[bytes] = []

    def ocr_handler(request: httpx.Request) -> httpx.Response:
        now = datetime.now(UTC).isoformat()
        if request.url.path.endswith("/process"):
            ocr_requests.append(request.content)
            return httpx.Response(
                202,
                json={"job_id": "job-qp-1", "submission_id": "qp-1", "status": "completed", "created_at": now},
            )
        return httpx.Response(
            200,
            json={
                "job_id": "job-qp-1",
                "submission_id": "qp-1",
                "status": "completed",
                "pages": [
                    {
                        "page_id": "page-1",
                        "page_number": 1,
                        "status": "completed",
                        "width": 200,
                        "height": 100,
                        "text_blocks": [
                            {
                                "block_id": "b1",
                                "sequence": 1,
                                "type": "printed",
                                "text": "1. Define photosynthesis [5 marks]",
                                "confidence": 0.91,
                                "bounding_box": {"x1": 0, "y1": 0, "x2": 100, "y2": 50},
                            }
                        ],
                        "math_blocks": [],
                        "full_text": "1. Define photosynthesis [5 marks]",
                        "warnings": [],
                        "metadata": {},
                    }
                ],
                "warnings": [],
                "errors": [],
            },
        )

    def ai_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["paper_text"] == "1. Define photosynthesis cleanly [5 marks]"
        return httpx.Response(
            200,
            json={
                "title": "Biology Midterm",
                "instructions": "Answer concisely.",
                "total_marks": 5,
                "questions": [
                    {
                        "question_id": "q_1",
                        "question_type": "SUBJECTIVE",
                        "question_text": "Define photosynthesis cleanly.",
                        "marks": 5,
                        "model_answer": {"text": "Conversion of light energy to chemical energy."},
                    }
                ],
            },
        )

    app = FastAPI()
    app.include_router(ai_generation.router, prefix="/api/v1")
    app.dependency_overrides[get_token_verifier] = lambda: verifier
    app.dependency_overrides[get_profile_repository] = lambda: profiles
    app.dependency_overrides[ai_generation.get_ocr_client] = lambda: OCRServiceClient(
        client=httpx.AsyncClient(base_url="http://127.0.0.1:8001", transport=httpx.MockTransport(ocr_handler))
    )
    app.dependency_overrides[ai_generation.get_ai_generation_service] = lambda: AIGenerationService(
        base_url="http://127.0.0.1:8002", transport=httpx.MockTransport(ai_handler)
    )
    client = TestClient(app)

    # Students cannot use teacher question paper endpoints
    assert (
        client.post(
            "/api/v1/assignments/question-paper/ocr",
            headers=s_headers,
            files={"file": ("paper.png", _png_bytes(), "image/png")},
        ).status_code
        == 403
    )

    # Upload PNG question paper -> wrapped into PDF for OCR
    ocr_resp = client.post(
        "/api/v1/assignments/question-paper/ocr",
        headers=t_headers,
        files={"file": ("paper.png", _png_bytes(), "image/png")},
    )
    assert ocr_resp.status_code == 200, ocr_resp.text
    assert b"%PDF-" in ocr_requests[0]
    assert "Define photosynthesis" in ocr_resp.json()["raw_text"]

    # Parse edited OCR text into structured draft questions
    parse_resp = client.post(
        "/api/v1/assignments/question-paper/parse",
        headers=t_headers,
        json={"paper_text": "1. Define photosynthesis cleanly [5 marks]"},
    )
    assert parse_resp.status_code == 200, parse_resp.text
    draft = parse_resp.json()
    assert draft["title"] == "Biology Midterm"
    assert draft["questions"][0]["text"] == "Define photosynthesis cleanly."
    assert draft["questions"][0]["marks"] == 5


@pytest.mark.anyio
async def test_ocr_corrections_persist_and_feed_grading_and_recheck_siblings():
    teacher = CurrentUser(id=uuid4(), email=None, role=Role.TEACHER)
    aid = uuid4()
    sid1 = uuid4()
    sid2 = uuid4()
    sid3 = uuid4()
    now = datetime.now(UTC)

    assignment = AssignmentRecord(
        id=aid,
        teacher_id=teacher.id,
        status=AssignmentStatus.PUBLISHED,
        content=AssignmentContent(
            title="Quiz",
            due_at=now + timedelta(days=7),
            total_marks=5,
            questions=[SubjectiveQuestion(type="subjective", text="Define osmosis.", marks=5, expected_answer="Water movement.")],
        ),
    )

    class AssignRepo:
        def is_owned_by(self, a_id, t_id, *, access_token):
            return a_id == aid and t_id == teacher.id

        def get(self, a_id, *, access_token):
            return assignment if a_id == aid else None

    class SubRepo:
        def __init__(self):
            self.subs = {
                sid1: SubmissionRecord(id=sid1, assignment_id=aid, student_id=uuid4(), filename="a.pdf", ocr_job_id="j1", status="ocr_completed", created_at=now.isoformat(), updated_at=now.isoformat()),
                sid2: SubmissionRecord(id=sid2, assignment_id=aid, student_id=uuid4(), filename="b.pdf", ocr_job_id="j2", status="ocr_completed", created_at=now.isoformat(), updated_at=now.isoformat()),
                sid3: SubmissionRecord(id=sid3, assignment_id=aid, student_id=uuid4(), filename="c.pdf", ocr_job_id="j3", status="published", created_at=now.isoformat(), updated_at=now.isoformat()),
            }
            self.ocr_corr = {}

        def get(self, sid, *, access_token):
            return self.subs.get(sid)

        def save_ocr_corrections(self, sid, payload, *, access_token):
            self.ocr_corr[sid] = payload
            return payload

        def get_ocr_corrections(self, sid, *, access_token):
            return self.ocr_corr.get(sid)

    class GradeRepo:
        def __init__(self):
            self.rows = {
                sid1: GradingResultRecord(
                    submission_id=sid1, ai_score=Decimal("3"), final_score=Decimal("3"),
                    ai_feedback="ok", final_feedback="ok",
                    evidence={"kind": "ai_answer_check", "suggestion": {"questions": [{"number": 1, "awarded_marks": 3, "explanation": "Partial"}]}},
                    flags={}, confidence=Decimal("0.9"), status=GradingStatus.PENDING_REVIEW,
                ),
                sid2: GradingResultRecord(
                    submission_id=sid2, ai_score=Decimal("3"), final_score=Decimal("3"),
                    ai_feedback="ok", final_feedback="ok",
                    evidence={"kind": "ai_answer_check", "suggestion": {"questions": [{"number": 1, "awarded_marks": 3, "explanation": "Partial"}]}},
                    flags={}, confidence=Decimal("0.9"), status=GradingStatus.PENDING_REVIEW,
                ),
                sid3: GradingResultRecord(
                    submission_id=sid3, ai_score=Decimal("5"), final_score=Decimal("5"),
                    ai_feedback="ok", final_feedback="ok",
                    evidence={}, flags={}, confidence=Decimal("1.0"), status=GradingStatus.PUBLISHED,
                ),
            }

        def get_by_submission_id(self, sid, *, access_token):
            return self.rows.get(sid)

        def list_by_assignment(self, a_id, *, access_token):
            return list(self.rows.values())

        def update_flags(self, sid, flags, *, access_token):
            r = self.rows[sid]
            self.rows[sid] = r.model_copy(update={"flags": flags})
            return self.rows[sid]

        def upsert_suggestion(self, data, *, access_token):
            r = GradingResultRecord(
                submission_id=data.submission_id,
                ai_score=data.ai_score,
                final_score=data.final_score,
                ai_feedback=data.ai_feedback,
                final_feedback=data.final_feedback,
                evidence=data.evidence,
                flags=self.rows.get(data.submission_id).flags if data.submission_id in self.rows else {},
                confidence=data.confidence,
                status=GradingStatus.PENDING_REVIEW,
            )
            self.rows[data.submission_id] = r
            return r

    graded_payloads: list[dict] = []

    def ocr_handler(request: httpx.Request) -> httpx.Response:
        jid = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(
            200,
            json={
                "job_id": jid,
                "submission_id": "sub",
                "status": "completed",
                "pages": [
                    {
                        "page_id": "p1",
                        "page_number": 1,
                        "status": "completed",
                        "width": 500,
                        "height": 500,
                        "text_blocks": [{"block_id": "b1", "sequence": 1, "type": "handwritten", "text": "typo osmosis", "bounding_box": {"x1": 0, "y1": 0, "x2": 100, "y2": 50}}],
                        "math_blocks": [],
                        "full_text": "typo osmosis",
                        "warnings": [],
                        "metadata": {},
                    }
                ],
                "warnings": [],
                "errors": [],
            },
        )

    def ai_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        graded_payloads.append(payload)
        return httpx.Response(
            200,
            json={
                "submission_id": payload["submission_id"],
                "assignment_id": str(aid),
                "total_awarded_marks": 5.0,
                "total_max_marks": 5.0,
                "percentage": 100.0,
                "overall_feedback": "Good",
                "review_required": False,
                "review_reasons": [],
                "questions": [
                    {
                        "number": 1,
                        "question_text": "Define osmosis.",
                        "question_type": "subjective",
                        "max_marks": 5.0,
                        "awarded_marks": 5.0,
                        "explanation": "Accurate",
                        "strengths": [],
                        "areas_for_improvement": [],
                        "matched_concepts": [],
                        "missing_concepts": [],
                        "review_required": False,
                        "review_reasons": [],
                        "evidence": [],
                    }
                ],
            },
        )

    sub_repo = SubRepo()
    grade_repo = GradeRepo()
    ocr_client = OCRServiceClient(client=httpx.AsyncClient(base_url="http://127.0.0.1:8001", transport=httpx.MockTransport(ocr_handler)))
    assign_svc = AssignmentService(AssignRepo())

    from app.services.submission_service import SubmissionService

    sub_svc = SubmissionService(sub_repo, assign_svc, ocr_client)
    corrected_doc = await sub_svc.save_ocr_corrections(
        teacher, sid1, {"b1": "Corrected: diffusion of water"}, {}, access_token="t"
    )
    assert corrected_doc.pages[0].full_text == "Corrected: diffusion of water"
    assert corrected_doc.pages[0].text_blocks[0].text == "Corrected: diffusion of water"

    grading_svc = GradingService(
        sub_repo, assign_svc, ocr_client, grade_repo,
        ai_base_url="http://127.0.0.1:8002", transport=httpx.MockTransport(ai_handler),
    )

    # 1) Grading sid1 sees the corrected OCR transcript
    await grading_svc.grade_submission(teacher, sid1, access_token="t")
    assert "Corrected: diffusion of water" in graded_payloads[0]["student_text"]

    # 2) Saving grading correction on sid1 with recheck_unapproved=True re-checks pending sid2 ONLY (never published sid3)
    graded_payloads.clear()
    await grading_svc.save_corrections(
        teacher,
        sid1,
        [GradingCorrectionIn(question_number=1, teacher_marks=5.0, note="Equilibrium note accepted.")],
        access_token="t",
        recheck_unapproved=True,
    )
    assert [p["submission_id"] for p in graded_payloads] == [str(sid2)]
