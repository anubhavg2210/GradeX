"""Marking rubric generator for subjective questions.

Produces criteria with explicit point allocations, expected concepts,
and acceptable alternative formulations grounded in course materials.
"""

from __future__ import annotations

import logging
from typing import List, Optional
from pydantic import BaseModel, Field

from app.llm.gemini_client import GeminiClient
from app.llm.fallback_client import get_llm_client
from app.llm import prompts
from app.schemas.assignment import Rubric, RubricCriterion

logger = logging.getLogger(__name__)


class _RawRubricCriterion(BaseModel):
    """LLM-facing criterion schema.

    Mirrors RubricCriterion but without `gt=0` on max_marks: the google-genai SDK cannot
    express `exclusiveMinimum` in a response schema and rejects the request outright.
    Positivity is enforced afterwards when building real RubricCriterion objects.
    """
    criterion_id: str
    description: str
    max_marks: float
    expected_concepts: List[str] = Field(default_factory=list)
    acceptable_alternatives: List[str] = Field(default_factory=list)


class _RawRubricResponse(BaseModel):
    """Intermediate schema for LLM rubric generation."""
    instructions: Optional[str] = None
    criteria: List[_RawRubricCriterion] = Field(min_length=1)


class RubricGenerator:
    """Service to create rubrics for subjective questions."""

    def __init__(self, gemini_client: Optional[GeminiClient] = None):
        self.gemini_client = gemini_client or get_llm_client()

    def generate_rubric(
        self,
        question_text: str,
        max_marks: float,
        course_context: str,
        model_answer: Optional[str] = None,
        grounded: bool = True,
        rulebook: Optional[str] = None,
        syllabus: Optional[str] = None,
    ) -> Rubric:
        """Generate a structured marking rubric for a subjective question.

        Args:
            question_text: The subjective question prompt.
            max_marks: Total marks available for the question.
            course_context: Course excerpts grounding the rubric.
            model_answer: Optional reference model answer.
            grounded: False when no course material exists; the rubric then uses standard topic knowledge.

        Returns:
            Rubric with criteria strictly summing to max_marks.
        """
        if max_marks <= 0:
            raise ValueError(f"max_marks must be greater than 0, got {max_marks}")
        if not question_text or not question_text.strip():
            raise ValueError("question_text cannot be empty.")

        model_answer_section = f"\n### MODEL ANSWER REFERENCE:\n{model_answer}" if model_answer else ""
        if grounded:
            material_section = f"### RELEVANT COURSE MATERIAL:\n{course_context}"
            alternatives_source = "supported by the course material"
            system_instruction = prompts.SYSTEM_ASSIGNMENT_GENERATOR
        else:
            material_section = "### RELEVANT COURSE MATERIAL:\nNone available. Base the rubric on standard knowledge of the subject."
            alternatives_source = "accepted in standard references"
            system_instruction = prompts.SYSTEM_ASSIGNMENT_GENERATOR_TOPIC_ONLY

        prompt = f"""### QUESTION (Max Marks: {max_marks}):
{question_text}
{model_answer_section}
{material_section}"""
        if rulebook and rulebook.strip():
            prompt += f"\n\n### TEACHER GRADING RULEBOOK (MANDATORY):\n{rulebook.strip()}"
        if syllabus and syllabus.strip():
            prompt += f"\n\n### COURSE SYLLABUS SCOPE:\n{syllabus.strip()}"
        prompt += f"""

Generate a clear, objective marking rubric for grading this subjective question.
Requirements:
1. Divide the evaluation into logical criteria (e.g. concept definitions, analysis, examples).
2. The sum of all criteria marks MUST EXACTLY equal {max_marks}.
3. Specify expected concepts for full marks on each criterion.
4. Specify acceptable alternative formulations and equivalent terminology {alternatives_source}.
5. Support partial credit within each criterion.
"""

        raw = self.gemini_client.generate_structured(
            prompt=prompt,
            response_schema=_RawRubricResponse,
            system_instruction=system_instruction,
        )

        # Non-positive marks from the LLM become a small placeholder; reconciliation below rescales
        # every criterion so the total matches max_marks exactly.
        criteria = [
            RubricCriterion(**{**c.model_dump(), "max_marks": c.max_marks if c.max_marks > 0 else 0.5})
            for c in raw.criteria
        ]

        # Normalize and reconcile criteria marks to guarantee exact equality with max_marks
        reconciled_criteria = self._reconcile_marks(criteria, max_marks)

        return Rubric(
            criteria=reconciled_criteria,
            total_marks=max_marks,
            instructions=raw.instructions or "Evaluate against criteria and allow partial credit for valid reasoning.",
        )

    @staticmethod
    def basic_rubric(max_marks: float, key_points: Optional[List[str]] = None) -> Rubric:
        """Deterministic rubric used when no LLM provider could generate one.

        One criterion per key point (up to 4), marks split evenly; or a single holistic
        criterion if there are no key points. Teachers are expected to refine it.
        """
        points = [p for p in (key_points or []) if p and p.strip()][:4]
        if not points:
            criteria = [
                RubricCriterion(
                    criterion_id="crit_1",
                    description="Accurate, complete and well-reasoned answer to the question.",
                    max_marks=max_marks,
                )
            ]
        else:
            share = round(max_marks / len(points), 2)
            criteria = [
                RubricCriterion(
                    criterion_id=f"crit_{i + 1}",
                    description=f"Correctly explains: {p}",
                    max_marks=share,
                    expected_concepts=[p],
                )
                for i, p in enumerate(points)
            ]
            criteria = RubricGenerator._reconcile_marks(criteria, max_marks)
        return Rubric(
            criteria=criteria,
            total_marks=max_marks,
            instructions="Auto-generated basic rubric (AI rubric unavailable). Please review before publishing.",
        )

    @staticmethod
    def _reconcile_marks(
        criteria: List[RubricCriterion],
        target_total: float,
    ) -> List[RubricCriterion]:
        """Adjust criteria marks if needed so they sum exactly to target_total."""
        if not criteria:
            return criteria

        current_sum = sum(c.max_marks for c in criteria)
        diff = round(target_total - current_sum, 2)

        if abs(diff) > 0.001:
            # Scale proportionally or adjust the final criterion
            if current_sum > 0:
                scale = target_total / current_sum
                adjusted: List[RubricCriterion] = []
                running_sum = 0.0
                # Minimum per-criterion mark; shrinks for low-mark questions so the floor
                # itself can't push the total above target_total.
                floor = min(0.5, round(target_total / (2 * len(criteria)), 2)) or 0.01

                for i, c in enumerate(criteria):
                    if i == len(criteria) - 1:
                        # Final item takes the exact remainder without overshooting target_total
                        final_marks = max(0.0, round(target_total - running_sum, 2))
                        adjusted.append(c.model_copy(update={"max_marks": final_marks}))
                    else:
                        remaining_items = len(criteria) - 1 - i
                        max_allowed = max(0.0, round(target_total - running_sum - 0.01 * remaining_items, 2))
                        scaled_mark = max(floor, round(c.max_marks * scale, 2))
                        scaled_mark = min(scaled_mark, max_allowed)
                        running_sum += scaled_mark
                        adjusted.append(c.model_copy(update={"max_marks": scaled_mark}))
                return adjusted
            else:
                # Distribute evenly if all were 0
                even_mark = round(target_total / len(criteria), 2)
                return [c.model_copy(update={"max_marks": even_mark}) for c in criteria]

        return criteria

