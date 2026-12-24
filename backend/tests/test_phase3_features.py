"""Phase 3 tests: handwritten materials OCR, teacher-only rulebook & syllabus privacy + grading enforcement."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
import json
from uuid import uuid4

import httpx
import pymupdf
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.endpoints import ai_generation, assignments
from app.core.dependencies import get_profile_repository, get_token_verifier
from app.schemas.assignment import AssignmentCreate, AssignmentStatus
from app.services.assignment_service import AssignmentService, get_assignment_repository
from app.services.course_material_index_service import CourseMaterialIndexService
from app.services.ocr_client import OCRServiceClient
from app.services.user_service import Role
from conftest import bearer


def _img_bytes(label: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=240, height=120)
    page.insert_text((20, 60), label)
    pix = page.get_pixmap()
    data = pix.tobytes("png")
    doc.close()
    return data


def test_teacher_only_rulebook_and_syllabus_hidden_from_students(verifier, profiles, make_token):
    teacher_id = uuid4()
    student_id = uuid4()
    profiles.add(teacher_id, "teacher")
    profiles.add(student_id, "student")
    t_headers = bearer(make_token(teacher_id))
    s_headers = bearer(make_token(student_id))

    records = {}

    class MemAssignRepo:
        def owns_course(self, course_id, t_id, *, access_token):
            return True

        def create(self, t_id, content, *, access_token):
            from app.services.assignment_service import AssignmentRecord
            aid = uuid4()
            rec = AssignmentRecord(id=aid, teacher_id=t_id, status=AssignmentStatus.DRAFT, content=content)
            records[aid] = rec
            return rec

        def get(self, aid, *, access_token):
            return records.get(aid)

        def set_status(self, aid, st, *, access_token):
            rec = records[aid].model_copy(update={"status": st})
            records[aid] = rec
            return rec

        def get_published_for_student(self, aid, sid, *, access_token):
            rec = records.get(aid)
            if rec and rec.status == AssignmentStatus.PUBLISHED:
                return rec
            return None

        def list_published_for_student(self, sid, *, access_token):
            return [r for r in records.values() if r.status == AssignmentStatus.PUBLISHED]

    app = FastAPI()
    app.include_router(assignments.router, prefix="/api/v1")
    app.dependency_overrides[get_token_verifier] = lambda: verifier
    app.dependency_overrides[get_profile_repository] = lambda: profiles
    app.dependency_overrides[get_assignment_repository] = lambda: MemAssignRepo()
    client = TestClient(app)

    create_resp = client.post(
        "/api/v1/assignments",
        headers=t_headers,
        json={
            "title": "Algorithms Exam",
            "due_at": (datetime.now(UTC) + timedelta(days=7)).isoformat(),
            "total_marks": 10,
            "syllabus_text": "Only BFS and DFS covered.",
            "rulebook_text": "Award 0 marks if recursion depth is ignored.",
            "question_mode": "programming",
            "programming_language": "Python",
            "allow_out_of_notes": True,
            "questions": [
                {
                    "type": "subjective",
                    "text": "Implement BFS",
                    "marks": 10,
                    "expected_answer": "Queue-based traversal",
                    "extra_marks_policy": "bonus",
                    "extra_marks_cap": 2,
                }
            ],
        },
    )
    assert create_resp.status_code == 201, create_resp.text
    aid = create_resp.json()["id"]
    assert create_resp.json()["syllabus_text"] == "Only BFS and DFS covered."
    assert create_resp.json()["rulebook_text"] == "Award 0 marks if recursion depth is ignored."

    assert client.post(f"/api/v1/assignments/{aid}/publish", headers=t_headers).status_code == 200

    # Student view must NEVER receive teacher-only rulebook, syllabus, answer keys, or bonus caps
    student_resp = client.get(f"/api/v1/assignments/{aid}", headers=s_headers)
    assert student_resp.status_code == 200
    body = student_resp.json()
    assert "syllabus_text" not in body
    assert "rulebook_text" not in body
    assert "allow_out_of_notes" not in body
    assert "expected_answer" not in body["questions"][0]
    assert "extra_marks_policy" not in body["questions"][0]
    assert body["question_mode"] == "programming"
    assert body["programming_language"] == "Python"


@pytest.mark.anyio
async def test_handwritten_image_supported_for_extract_and_course_rag(verifier, profiles, make_token):
    teacher_id = uuid4()
    profiles.add(teacher_id, "teacher")
    t_headers = bearer(make_token(teacher_id))

    seen_pdfs: list[bytes] = []

    def ocr_handler(request: httpx.Request) -> httpx.Response:
        now = datetime.now(UTC).isoformat()
        if request.url.path.endswith("/process"):
            seen_pdfs.append(request.content)
            return httpx.Response(202, json={"job_id": "job-hw-1", "submission_id": "hw", "status": "completed", "created_at": now})
        if "/status/" in request.url.path:
            return httpx.Response(200, json={"job_id": "job-hw-1", "status": "completed", "stage": "done", "progress": 100, "created_at": now, "updated_at": now, "warnings": []})
        return httpx.Response(
            200,
            json={
                "job_id": "job-hw-1",
                "submission_id": "hw",
                "status": "completed",
                "pages": [
                    {
                        "page_id": "p1",
                        "page_number": 1,
                        "status": "completed",
                        "width": 240,
                        "height": 120,
                        "text_blocks": [],
                        "math_blocks": [],
                        "full_text": "Rule 1: Always check edge cases on arrays and trees.",
                        "warnings": [],
                        "metadata": {},
                    }
                ],
                "warnings": [],
                "errors": [],
            },
        )

    ocr_client = OCRServiceClient(client=httpx.AsyncClient(base_url="http://127.0.0.1:8001", transport=httpx.MockTransport(ocr_handler)))

    # 1. /assignments/materials/extract accepts PNG image for syllabus/rulebook/notes
    app = FastAPI()
    app.include_router(ai_generation.router, prefix="/api/v1")
    app.dependency_overrides[get_token_verifier] = lambda: verifier
    app.dependency_overrides[get_profile_repository] = lambda: profiles
    app.dependency_overrides[ai_generation.get_ocr_client] = lambda: ocr_client
    client = TestClient(app)

    ext_resp = client.post(
        "/api/v1/assignments/materials/extract",
        headers=t_headers,
        files={"file": ("handwritten_rulebook.png", _img_bytes("Rule 1"), "image/png")},
    )
    assert ext_resp.status_code == 200, ext_resp.text
    assert "Always check edge cases" in ext_resp.json()["text"]
    assert any(b"%PDF-" in raw for raw in seen_pdfs)

    # 2. CourseMaterialIndexService.upload accepts handwritten image -> OCR -> /v1/materials/index
    indexed_payloads: list[dict] = []

    def ai_handler(request: httpx.Request) -> httpx.Response:
        indexed_payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"course_id": "c1", "material_id": "m1", "filename": "notes.png", "chunks_indexed": 1})

    svc = CourseMaterialIndexService(ocr_client=ocr_client, ai_base_url="http://127.0.0.1:8002", transport=httpx.MockTransport(ai_handler))
    res = await svc.upload("c1", "handwritten_notes.jpg", _img_bytes("Notes"))
    assert res["extraction"] == "ocr"
    assert indexed_payloads[0]["pages"][0]["text"] == "Rule 1: Always check edge cases on arrays and trees."
