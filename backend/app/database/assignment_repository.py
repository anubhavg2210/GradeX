"""Supabase implementation of AssignmentRepository and related models.

Maps to existing Supabase tables:
- assignments (id, teacher_id, course_id, title, description, due_at, total_marks, status, version, timestamps)
  (`description` stores the API's `instructions` field)
- assignment_questions (id [UUID], assignment_id, position, question_type, question_text, marks, instructions, options, created_at)
- question_answer_keys (question_id [PK], correct_option_id, expected_answer, teacher_notes)

Enforces:
- Real question UUIDs (never generates IDs from question positions).
- Nullable course_id (never substitutes teacher_id for course_id).
- Separation of answer keys (students never retrieve answer keys).
- Questions ordered by position asc.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal
import logging
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from app.database.supabase import get_user_supabase
from app.schemas.assignment import (
    AssignmentCreate,
    AssignmentContent,
    AssignmentStatus,
    Marks,
    McqOption,
    McqQuestion,
    SubjectiveQuestion,
)
from app.services.assignment_service import (
    AssignmentInUseError,
    AssignmentIntegrationNotConfiguredError,
    AssignmentRecord,
    AssignmentRepository,
    AssignmentRepositoryError,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Database Record Models
# --------------------------------------------------------------------------


class AssignmentQuestionRecord(BaseModel):
    """Database representation of a question in assignment_questions."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    assignment_id: UUID
    position: int
    question_type: str  # 'mcq' or 'subjective'
    question_text: str
    marks: Decimal
    instructions: Optional[str] = None
    options: Optional[List[Dict[str, Any]]] = None


def _assignment_content_from_row(
    row: dict[str, Any], questions: list[Any], *, include_teacher_policies: bool
) -> AssignmentContent:
    return AssignmentContent(
        title=row["title"],
        instructions=row.get("description"),
        due_at=datetime.fromisoformat(row["due_at"]),
        total_marks=Decimal(str(row["total_marks"])),
        questions=questions,
        syllabus_text=row.get("syllabus_text") if include_teacher_policies else None,
        rulebook_text=row.get("rulebook_text") if include_teacher_policies else None,
        question_mode=row.get("question_mode") or "standard",
        programming_language=row.get("programming_language"),
        allow_out_of_notes=bool(row.get("allow_out_of_notes")) if include_teacher_policies else False,
    )


def _db_marks(value: Decimal) -> int | float:
    """`total_marks`/`marks` are integer columns; send whole numbers as ints so Postgres accepts them.

    Fractional marks are passed through unchanged and will be rejected by the database.
    """
    return int(value) if value == value.to_integral_value() else float(value)


class QuestionAnswerKeyRecord(BaseModel):
    """Database representation of an answer key in question_answer_keys."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    question_id: UUID
    correct_option_id: Optional[str] = None
    expected_answer: Optional[str] = None
    teacher_notes: Optional[str] = None


# --------------------------------------------------------------------------
# Supabase Repository Implementation
# --------------------------------------------------------------------------


class SupabaseAssignmentRepository:
    """Supabase-backed assignment repository operating under the caller's JWT/RLS context."""

    @staticmethod
    def _client(access_token: str):
        try:
            return get_user_supabase(access_token)
        except Exception as exc:
            raise AssignmentIntegrationNotConfiguredError(str(exc)) from exc

    def create(
        self, teacher_id: UUID, content: AssignmentCreate, *, access_token: str
    ) -> AssignmentRecord:
        """Store a new assignment as a draft owned by teacher_id."""
        client = self._client(access_token)
        assignment_id = uuid4()
        now_str = datetime.now(UTC).isoformat()

        try:
            # 1. Insert into assignments table (nullable course_id preserved)
            assignment_payload = {
                "id": str(assignment_id),
                "teacher_id": str(teacher_id),
                "course_id": str(content.course_id) if getattr(content, "course_id", None) else None,
                "title": content.title,
                "description": content.instructions,
                "due_at": content.due_at.isoformat(),
                "total_marks": _db_marks(content.total_marks),
                "status": AssignmentStatus.DRAFT.value,
                "syllabus_text": content.syllabus_text,
                "rulebook_text": content.rulebook_text,
                "question_mode": content.question_mode,
                "programming_language": content.programming_language,
                "allow_out_of_notes": content.allow_out_of_notes,
                "created_at": now_str,
                "updated_at": now_str,
            }
            client.table("assignments").insert(assignment_payload).execute()

            # 2. Insert questions with real UUIDs and position ordering
            for position, question in enumerate(content.questions, start=1):
                question_id = uuid4()
                q_payload: Dict[str, Any] = {
                    "id": str(question_id),
                    "assignment_id": str(assignment_id),
                    "position": position,
                    "question_type": question.type,
                    "question_text": question.text,
                    "marks": _db_marks(question.marks),
                    "instructions": getattr(question, "instructions", None),
                    "options": [opt.model_dump() for opt in question.options]
                    if isinstance(question, McqQuestion)
                    else None,
                    "extra_marks_policy": getattr(question, "extra_marks_policy", "none"),
                    "extra_marks_cap": float(getattr(question, "extra_marks_cap", 0) or 0),
                    "created_at": now_str,
                }
                client.table("assignment_questions").insert(q_payload).execute()

                # 3. Store answer key separately in question_answer_keys
                correct_opt = getattr(question, "correct_option_id", None)
                expected_ans = getattr(question, "expected_answer", None)
                if correct_opt is not None or expected_ans is not None:
                    ak_payload = {
                        "question_id": str(question_id),
                        "correct_option_id": correct_opt,
                        "expected_answer": expected_ans,
                        "teacher_notes": None,
                    }
                    client.table("question_answer_keys").insert(ak_payload).execute()

            return AssignmentRecord(
                id=assignment_id,
                teacher_id=teacher_id,
                status=AssignmentStatus.DRAFT,
                content=AssignmentContent.model_validate(content.model_dump(exclude={"course_id"})),
                course_id=content.course_id,
            )
        except AssignmentRepositoryError:
            raise
        except Exception as exc:
            logger.exception("Failed to create assignment in Supabase: %s", exc)
            raise AssignmentRepositoryError("Failed to create assignment") from exc

    def get(self, assignment_id: UUID, *, access_token: str) -> AssignmentRecord | None:
        """Fetch assignment by ID with full questions and teacher answer keys."""
        client = self._client(access_token)
        try:
            resp = (
                client.table("assignments")
                .select(
                    "id, teacher_id, course_id, title, description, due_at, total_marks, status, "
                    "syllabus_text, rulebook_text, question_mode, programming_language, allow_out_of_notes"
                )
                .eq("id", str(assignment_id))
                .execute()
            )
            data = resp.data
            if not data:
                return None
            row = data[0] if isinstance(data, list) else data

            # Fetch questions in position order
            questions = self._fetch_questions_with_keys(client, assignment_id)

            content = _assignment_content_from_row(row, questions, include_teacher_policies=True)

            return AssignmentRecord(
                id=UUID(str(row["id"])),
                teacher_id=UUID(str(row["teacher_id"])),
                status=AssignmentStatus(row["status"]),
                content=content,
                course_id=UUID(str(row["course_id"])) if row.get("course_id") else None,
            )
        except AssignmentRepositoryError:
            raise
        except Exception as exc:
            logger.exception("Failed to fetch assignment from Supabase: %s", exc)
            raise AssignmentRepositoryError("Failed to fetch assignment") from exc

    def is_owned_by(self, assignment_id: UUID, teacher_id: UUID, *, access_token: str) -> bool:
        """Single-row ownership check used by submission access control (one round trip)."""
        client = self._client(access_token)
        try:
            response = (
                client.table("assignments")
                .select("id")
                .eq("id", str(assignment_id))
                .eq("teacher_id", str(teacher_id))
                .limit(1)
                .execute()
            )
            return bool(response.data)
        except Exception as exc:
            logger.exception("Failed to verify assignment ownership: %s", exc)
            raise AssignmentRepositoryError("Failed to verify assignment ownership") from exc

    def owns_course(self, course_id: UUID, teacher_id: UUID, *, access_token: str) -> bool:
        """Verify that an optional assignment course belongs to its creating teacher."""
        client = self._client(access_token)
        try:
            response = (
                client.table("courses")
                .select("id")
                .eq("id", str(course_id))
                .eq("teacher_id", str(teacher_id))
                .execute()
            )
            return bool(response.data)
        except Exception as exc:
            logger.exception("Failed to verify course ownership for assignment: %s", exc)
            raise AssignmentRepositoryError("Failed to verify assignment course ownership") from exc

    def list_by_teacher(self, teacher_id: UUID, *, access_token: str) -> list[AssignmentRecord]:
        """List all assignments belonging to a teacher."""
        client = self._client(access_token)
        try:
            resp = (
                client.table("assignments")
                .select(
                    "id, teacher_id, course_id, title, description, due_at, total_marks, status, "
                    "syllabus_text, rulebook_text, question_mode, programming_language, allow_out_of_notes"
                )
                .eq("teacher_id", str(teacher_id))
                .execute()
            )
            rows = resp.data or []
            records: list[AssignmentRecord] = []
            questions_by_id = self._questions_by_assignment(
                client, [UUID(str(row["id"])) for row in rows], with_keys=True
            )

            for row in rows:
                assignment_id = UUID(str(row["id"]))
                questions = questions_by_id.get(assignment_id, [])
                content = _assignment_content_from_row(row, questions, include_teacher_policies=True)
                records.append(
                    AssignmentRecord(
                        id=assignment_id,
                        teacher_id=UUID(str(row["teacher_id"])),
                        status=AssignmentStatus(row["status"]),
                        content=content,
                        course_id=UUID(str(row["course_id"])) if row.get("course_id") else None,
                    )
                )

            return records
        except AssignmentRepositoryError:
            raise
        except Exception as exc:
            logger.exception("Failed to list assignments by teacher: %s", exc)
            raise AssignmentRepositoryError("Failed to list assignments") from exc

    def list_ids_by_teacher(self, teacher_id: UUID, *, access_token: str) -> list[UUID]:
        """Ids of the teacher's assignments: one small query, no questions or answer keys."""
        client = self._client(access_token)
        try:
            resp = client.table("assignments").select("id").eq("teacher_id", str(teacher_id)).execute()
            return [UUID(str(row["id"])) for row in (resp.data or [])]
        except Exception as exc:
            logger.exception("Failed to list assignment ids by teacher: %s", exc)
            raise AssignmentRepositoryError("Failed to list assignments") from exc

    def get_published_for_student(
        self, assignment_id: UUID, student_id: UUID, *, access_token: str
    ) -> AssignmentRecord | None:
        """Fetch published assignment for a student. Answer keys are strictly omitted."""
        client = self._client(access_token)
        try:
            resp = (
                client.table("assignments")
                .select("id, teacher_id, course_id, title, description, due_at, total_marks, status, question_mode, programming_language")
                .eq("id", str(assignment_id))
                .eq("status", AssignmentStatus.PUBLISHED.value)
                .execute()
            )
            data = resp.data
            if not data:
                return None
            row = data[0] if isinstance(data, list) else data

            # Check course enrollment if course_id is set
            course_id = row.get("course_id")
            if course_id:
                enroll_resp = (
                    client.table("course_enrollments")
                    .select("id")
                    .eq("course_id", str(course_id))
                    .eq("student_id", str(student_id))
                    .eq("status", "active")
                    .execute()
                )
                if not enroll_resp.data:
                    return None

            # Fetch questions WITHOUT answer keys
            questions = self._fetch_questions_student_safe(client, assignment_id)

            content = _assignment_content_from_row(row, questions, include_teacher_policies=False)

            return AssignmentRecord(
                id=UUID(str(row["id"])),
                teacher_id=UUID(str(row["teacher_id"])),
                status=AssignmentStatus.PUBLISHED,
                content=content,
                course_id=UUID(str(row["course_id"])) if row.get("course_id") else None,
            )
        except AssignmentRepositoryError:
            raise
        except Exception as exc:
            logger.exception("Failed to fetch published assignment for student: %s", exc)
            raise AssignmentRepositoryError("Failed to fetch published assignment") from exc

    def list_published_for_student(
        self, student_id: UUID, *, access_token: str
    ) -> list[AssignmentRecord]:
        """List published assignments accessible to this student without answer keys."""
        client = self._client(access_token)
        try:
            resp = (
                client.table("assignments")
                .select("id, teacher_id, course_id, title, description, due_at, total_marks, status, question_mode, programming_language")
                .eq("status", AssignmentStatus.PUBLISHED.value)
                .execute()
            )
            rows = resp.data or []
            records: list[AssignmentRecord] = []

            # One query for all of the student's enrollments instead of one per assignment.
            if any(row.get("course_id") for row in rows):
                enroll_resp = (
                    client.table("course_enrollments")
                    .select("course_id")
                    .eq("student_id", str(student_id))
                    .eq("status", "active")
                    .execute()
                )
                enrolled = {str(r["course_id"]) for r in (enroll_resp.data or [])}
                rows = [row for row in rows if not row.get("course_id") or str(row["course_id"]) in enrolled]
            questions_by_id = self._questions_by_assignment(
                client, [UUID(str(row["id"])) for row in rows], with_keys=False
            )

            for row in rows:
                assignment_id = UUID(str(row["id"]))
                course_id = row.get("course_id")
                questions = questions_by_id.get(assignment_id, [])
                content = _assignment_content_from_row(row, questions, include_teacher_policies=False)
                records.append(
                    AssignmentRecord(
                        id=assignment_id,
                        teacher_id=UUID(str(row["teacher_id"])),
                        status=AssignmentStatus.PUBLISHED,
                        content=content,
                        course_id=UUID(str(course_id)) if course_id else None,
                    )
                )

            return records
        except AssignmentRepositoryError:
            raise
        except Exception as exc:
            logger.exception("Failed to list published assignments for student: %s", exc)
            raise AssignmentRepositoryError("Failed to list published assignments") from exc

    def replace_content(
        self, assignment_id: UUID, content: AssignmentContent, *, access_token: str
    ) -> AssignmentRecord | None:
        """Replace assignment content, questions, and answer keys.

        Questions are updated in place by position so their UUIDs survive the edit:
        ``submission_answers.question_id`` points at them, and a published assignment may
        already have student answers. Only questions removed from the end are deleted, and
        that is refused if any student has answered one of them.
        """
        client = self._client(access_token)
        now_str = datetime.now(UTC).isoformat()

        try:
            existing_resp = (
                client.table("assignment_questions")
                .select("id, position")
                .eq("assignment_id", str(assignment_id))
                .order("position")
                .execute()
            )
            existing_ids = [str(r["id"]) for r in (existing_resp.data or [])]
            kept_ids = existing_ids[: len(content.questions)]
            removed_ids = existing_ids[len(content.questions) :]

            # Check before writing anything, so a refused edit leaves the assignment untouched.
            if removed_ids:
                answered = (
                    client.table("submission_answers")
                    .select("id")
                    .in_("question_id", removed_ids)
                    .limit(1)
                    .execute()
                )
                if answered.data:
                    raise AssignmentInUseError(
                        "Students have already answered a question you removed, so it cannot be deleted. "
                        "Edit the question instead of removing it."
                    )

            # 1. Update assignment record
            update_payload = {
                "title": content.title,
                "description": content.instructions,
                "due_at": content.due_at.isoformat(),
                "total_marks": _db_marks(content.total_marks),
                "syllabus_text": content.syllabus_text,
                "rulebook_text": content.rulebook_text,
                "question_mode": content.question_mode,
                "programming_language": content.programming_language,
                "allow_out_of_notes": content.allow_out_of_notes,
                "updated_at": now_str,
            }
            update_resp = (
                client.table("assignments")
                .update(update_payload)
                .eq("id", str(assignment_id))
                .execute()
            )
            if not update_resp.data:
                return None
            row = update_resp.data[0] if isinstance(update_resp.data, list) else update_resp.data

            # 2. Delete questions removed from the end (their answer keys cascade)
            if removed_ids:
                client.table("assignment_questions").delete().in_("id", removed_ids).execute()

            # 3. Update kept questions in place, insert new ones, and rewrite answer keys
            for position, question in enumerate(content.questions, start=1):
                q_payload: Dict[str, Any] = {
                    "position": position,
                    "question_type": question.type,
                    "question_text": question.text,
                    "marks": _db_marks(question.marks),
                    "instructions": getattr(question, "instructions", None),
                    "options": [opt.model_dump() for opt in question.options]
                    if isinstance(question, McqQuestion)
                    else None,
                    "extra_marks_policy": getattr(question, "extra_marks_policy", "none"),
                    "extra_marks_cap": float(getattr(question, "extra_marks_cap", 0) or 0),
                }
                if position <= len(kept_ids):
                    question_id = kept_ids[position - 1]
                    client.table("assignment_questions").update(q_payload).eq("id", question_id).execute()
                    client.table("question_answer_keys").delete().eq("question_id", question_id).execute()
                else:
                    question_id = str(uuid4())
                    q_payload.update(
                        {"id": question_id, "assignment_id": str(assignment_id), "created_at": now_str}
                    )
                    client.table("assignment_questions").insert(q_payload).execute()

                correct_opt = getattr(question, "correct_option_id", None)
                expected_ans = getattr(question, "expected_answer", None)
                if correct_opt is not None or expected_ans is not None:
                    ak_payload = {
                        "question_id": question_id,
                        "correct_option_id": correct_opt,
                        "expected_answer": expected_ans,
                        "teacher_notes": None,
                    }
                    client.table("question_answer_keys").insert(ak_payload).execute()

            return AssignmentRecord(
                id=assignment_id,
                teacher_id=UUID(str(row["teacher_id"])),
                status=AssignmentStatus(row["status"]),
                content=content,
                course_id=UUID(str(row["course_id"])) if row.get("course_id") else None,
            )
        except (AssignmentRepositoryError, AssignmentInUseError):
            raise
        except Exception as exc:
            logger.exception("Failed to replace assignment content: %s", exc)
            raise AssignmentRepositoryError("Failed to replace assignment content") from exc

    def set_status(
        self, assignment_id: UUID, status: AssignmentStatus, *, access_token: str
    ) -> AssignmentRecord | None:
        """Update assignment status (draft/published)."""
        client = self._client(access_token)
        now_str = datetime.now(UTC).isoformat()
        try:
            resp = (
                client.table("assignments")
                .update({"status": status.value, "updated_at": now_str})
                .eq("id", str(assignment_id))
                .execute()
            )
            if not resp.data:
                return None
            return self.get(assignment_id, access_token=access_token)
        except AssignmentRepositoryError:
            raise
        except Exception as exc:
            logger.exception("Failed to update assignment status: %s", exc)
            raise AssignmentRepositoryError("Failed to update assignment status") from exc

    def delete(self, assignment_id: UUID, *, access_token: str) -> bool:
        """Delete assignment. Refuses with AssignmentInUseError if submissions exist."""
        client = self._client(access_token)
        try:
            # Check for existing submissions
            sub_resp = (
                client.table("submissions")
                .select("id")
                .eq("assignment_id", str(assignment_id))
                .execute()
            )
            if sub_resp.data:
                raise AssignmentInUseError("This assignment cannot be deleted because submissions depend on it.")

            del_resp = client.table("assignments").delete().eq("id", str(assignment_id)).execute()
            return bool(del_resp.data)
        except AssignmentInUseError:
            raise
        except Exception as exc:
            logger.exception("Failed to delete assignment: %s", exc)
            raise AssignmentRepositoryError("Failed to delete assignment") from exc

    def get_questions(
        self, assignment_id: UUID, *, access_token: str
    ) -> list[AssignmentQuestionRecord]:
        """Retrieve assignment questions ordered strictly by position asc."""
        client = self._client(access_token)
        try:
            q_resp = (
                client.table("assignment_questions")
                .select("id, assignment_id, position, question_type, question_text, marks, instructions, options")
                .eq("assignment_id", str(assignment_id))
                .order("position")
                .execute()
            )
            rows = q_resp.data or []
            return [
                AssignmentQuestionRecord(
                    id=UUID(str(r["id"])),
                    assignment_id=UUID(str(r["assignment_id"])),
                    position=int(r["position"]),
                    question_type=str(r["question_type"]),
                    question_text=str(r["question_text"]),
                    marks=Decimal(str(r["marks"])),
                    instructions=r.get("instructions"),
                    options=r.get("options"),
                )
                for r in rows
            ]
        except Exception as exc:
            logger.exception("Failed to get questions for assignment: %s", exc)
            raise AssignmentRepositoryError("Failed to get assignment questions") from exc

    def get_answer_keys(
        self, assignment_id: UUID, *, access_token: str
    ) -> dict[UUID, QuestionAnswerKeyRecord]:
        """Retrieve answer keys for assignment questions (authorized teacher logic only)."""
        client = self._client(access_token)
        try:
            questions = self.get_questions(assignment_id, access_token=access_token)
            if not questions:
                return {}

            q_ids = [str(q.id) for q in questions]
            ak_resp = (
                client.table("question_answer_keys")
                .select("question_id, correct_option_id, expected_answer, teacher_notes")
                .in_("question_id", q_ids)
                .execute()
            )
            rows = ak_resp.data or []
            return {
                UUID(str(r["question_id"])): QuestionAnswerKeyRecord(
                    id=UUID(str(r["question_id"])),  # question_id is the table's primary key
                    question_id=UUID(str(r["question_id"])),
                    correct_option_id=r.get("correct_option_id"),
                    expected_answer=r.get("expected_answer"),
                    teacher_notes=r.get("teacher_notes"),
                )
                for r in rows
            }
        except Exception as exc:
            logger.exception("Failed to get answer keys for assignment: %s", exc)
            raise AssignmentRepositoryError("Failed to get answer keys") from exc

    def verify_ownership(
        self, assignment_id: UUID, teacher_id: UUID, *, access_token: str
    ) -> bool:
        """Verify that an assignment is owned by the specified teacher."""
        client = self._client(access_token)
        try:
            resp = (
                client.table("assignments")
                .select("id")
                .eq("id", str(assignment_id))
                .eq("teacher_id", str(teacher_id))
                .execute()
            )
            return bool(resp.data)
        except Exception as exc:
            logger.exception("Failed to verify assignment ownership: %s", exc)
            return False

    # ---- Internal Helpers -------------------------------------------------

    # Max ids per PostgREST ``in.(...)`` filter, keeping request URLs well under proxy limits.
    _IN_CHUNK = 100

    def _fetch_questions_with_keys(self, client: Any, assignment_id: UUID) -> list[Any]:
        """Fetch questions in position order with teacher-only answer keys attached."""
        return self._questions_by_assignment(client, [assignment_id], with_keys=True)[assignment_id]

    def _fetch_questions_student_safe(self, client: Any, assignment_id: UUID) -> list[Any]:
        """Fetch questions in position order. Answer keys are strictly omitted from DB queries."""
        return self._questions_by_assignment(client, [assignment_id], with_keys=False)[assignment_id]

    def _questions_by_assignment(
        self, client: Any, assignment_ids: list[UUID], *, with_keys: bool
    ) -> dict[UUID, list[Any]]:
        """Questions for many assignments at once, in position order, keyed by assignment id.

        One query for all questions (plus one for answer keys when ``with_keys``) instead of one or two
        per assignment, which made listing N assignments cost 2N sequential round trips to Supabase.
        Without ``with_keys`` the answer-key table is never queried (student-safe).
        """
        grouped: dict[UUID, list[Any]] = {aid: [] for aid in assignment_ids}
        if not assignment_ids:
            return grouped
        q_rows: list[dict[str, Any]] = []
        q_cols = (
            "id, assignment_id, position, question_type, question_text, marks, instructions, options, extra_marks_policy, extra_marks_cap"
            if with_keys
            else "id, assignment_id, position, question_type, question_text, marks, instructions, options"
        )
        for chunk in _chunks([str(a) for a in assignment_ids], self._IN_CHUNK):
            q_resp = (
                client.table("assignment_questions")
                .select(q_cols)
                .in_("assignment_id", chunk)
                .order("position")
                .execute()
            )
            q_rows.extend(q_resp.data or [])

        ak_map: dict[str, dict[str, Any]] = {}
        if with_keys and q_rows:
            for chunk in _chunks([str(r["id"]) for r in q_rows], self._IN_CHUNK):
                ak_resp = (
                    client.table("question_answer_keys")
                    .select("question_id, correct_option_id, expected_answer")
                    .in_("question_id", chunk)
                    .execute()
                )
                ak_map.update({str(r["question_id"]): r for r in (ak_resp.data or [])})

        for r in sorted(q_rows, key=lambda row: row.get("position") or 0):
            question = _question_from_row(r, ak_map.get(str(r["id"]), {}), with_keys=with_keys)
            grouped.setdefault(UUID(str(r["assignment_id"])), []).append(question)
        return grouped


def _chunks(items: list[str], size: int) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _question_from_row(r: dict[str, Any], ak: dict[str, Any], *, with_keys: bool) -> Any:
    if r["question_type"] == "mcq":
        options = [McqOption(id=opt["id"], text=opt["text"]) for opt in (r.get("options") or [])]
        if with_keys:
            correct = ak.get("correct_option_id") or (options[0].id if options else "A")
        else:
            # Placeholder so McqQuestion passes validation; the student serializer strips it.
            correct = options[0].id if options else "PROTECTED"
        return McqQuestion(
            type="mcq",
            text=r["question_text"],
            marks=Decimal(str(r["marks"])),
            options=options,
            correct_option_id=correct,
        )
    return SubjectiveQuestion(
        type="subjective",
        text=r["question_text"],
        marks=Decimal(str(r["marks"])),
        instructions=r.get("instructions"),
        expected_answer=ak.get("expected_answer") if with_keys else None,  # never populated for students
        extra_marks_policy=(r.get("extra_marks_policy") or "none") if with_keys else "none",
        extra_marks_cap=Decimal(str(r.get("extra_marks_cap") or 0)) if with_keys else Decimal(0),
    )
