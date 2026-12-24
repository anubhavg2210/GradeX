import { useState, type Dispatch, type SetStateAction } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { ArrowLeft, CheckCircle2, ChevronLeft, ChevronRight } from "lucide-react";
import { useAppState } from "../../App";
import { QuestionFileGallery, useAssignmentFiles } from "../../components/assignments/QuestionFiles";
import { Button, Panel, useToast } from "../../components/ui";
import { extractErrorMessage, submissionService } from "../../services/api";
import type { Submission } from "../../types/models";

export function AssessmentPage({
  submissions: studentRows,
  setSubmissions,
}: {
  submissions: Submission[];
  setSubmissions: Dispatch<SetStateAction<Submission[]>>;
}) {
  const { user, assignments: assignmentList } = useAppState();
  const navigate = useNavigate();
  const toast = useToast();
  const { assignmentId } = useParams();
  const assignment = assignmentList.find((item) => item.id === assignmentId);
  const filesByQuestion = useAssignmentFiles(assignmentId);
  const existing = studentRows.find((item) => item.studentId === user?.id && item.assignmentId === assignmentId);
  const [index, setIndex] = useState(0);
  const [answers, setAnswers] = useState<Record<string, number>>({});
  const [submitting, setSubmitting] = useState(false);
  const [submitted, setSubmitted] = useState(false);

  if (!assignment) {
    return (
      <div style={{ padding: "4rem", textAlign: "center" }}>
        <h2>Assessment not found</h2>
        <Button variant="secondary" onClick={() => navigate("/app/student/assignments")}>
          Back to Assignments
        </Button>
      </div>
    );
  }

  const questions = assignment.questions;
  const current = questions[index];
  const answeredCount = questions.filter((q) => answers[q.id] !== undefined).length;
  const locked = submitted || Boolean(existing && existing.state === "Published");

  const submitAssessment = async () => {
    if (!user || submitting || locked) return;
    const firstMissing = questions.findIndex((q) => answers[q.id] === undefined);
    if (firstMissing >= 0) {
      setIndex(firstMissing);
      toast(`Please select an option for Question ${firstMissing + 1} before submitting.`, "info");
      return;
    }
    setSubmitting(true);
    try {
      const payload = questions.map((q, qIdx) => {
        const optIdx = answers[q.id];
        return {
          question_position: qIdx + 1,
          selected_option_id: q.optionIds?.[optIdx] ?? String.fromCharCode(65 + optIdx),
        };
      });
      const created = await submissionService.submitMcq(assignment.id, payload);
      setSubmissions((curr) => [...curr.filter((item) => item.id !== created.id), created]);
      setSubmitted(true);
      toast("MCQ answers submitted for review.", "success");
    } catch (error) {
      toast(extractErrorMessage(error, "Could not submit your MCQ answers."), "info");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">ONLINE ASSESSMENT</div>
          <h1>{assignment.title}</h1>
          <p className="page-subtitle">
            Question {index + 1} of {questions.length} · {assignment.totalMarks} marks total
          </p>
        </div>
        <div className="heading-actions">
          <Button variant="secondary" onClick={() => navigate("/app/student/assignments")}>
            <ArrowLeft size={14} />
            Exit assessment
          </Button>
        </div>
      </div>

      <div className="assessment-layout">
        <Panel className="assessment-card">
          {(submitted || existing) && (
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: "8px",
                padding: "10px 14px",
                borderRadius: "10px",
                background: "#EEF7EE",
                color: "#173D2B",
                marginBottom: "1rem",
                fontSize: "13px",
                fontWeight: 500,
              }}
            >
              <CheckCircle2 size={16} />
              <span>
                {existing?.state === "Published"
                  ? "This assessment has already been graded and published."
                  : "Your answers have been submitted. Resubmitting before review updates your responses."}
              </span>
            </div>
          )}
          {current ? (
            <div>
              <div className="question-prompt" style={{ marginBottom: "1.5rem" }}>
                <span className="eyebrow" style={{ color: "#173D2B" }}>
                  QUESTION {index + 1} · {current.marks} MARKS
                </span>
                <h2 style={{ fontSize: "16px", marginTop: "6px" }}>{current.prompt}</h2>
                <QuestionFileGallery files={filesByQuestion[index + 1] ?? []} />
              </div>
              <div className="mcq-options" style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
                {(current.options ?? ["Option A", "Option B", "Option C", "Option D"]).map((opt, optIdx) => (
                  <label
                    key={optIdx}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: "0.75rem",
                      cursor: "pointer",
                      padding: "0.75rem 1rem",
                      borderRadius: "10px",
                      border: answers[current.id] === optIdx ? "1.5px solid #173D2B" : "1px solid #E7EBE3",
                      background: answers[current.id] === optIdx ? "rgba(200, 241, 105, 0.15)" : "#FFFFFF",
                      transition: "border-color .18s, background .18s",
                    }}
                  >
                    <input
                      type="radio"
                      name={`question-${current.id}`}
                      checked={answers[current.id] === optIdx}
                      onChange={() => setAnswers((curr) => ({ ...curr, [current.id]: optIdx }))}
                    />
                    <span style={{ fontSize: "11px", fontWeight: answers[current.id] === optIdx ? 650 : 400 }}>
                      {opt}
                    </span>
                  </label>
                ))}
              </div>
              <div
                className="assessment-nav"
                style={{ display: "flex", justifyContent: "space-between", marginTop: "2rem" }}
              >
                <Button
                  variant="secondary"
                  disabled={index === 0}
                  onClick={() => setIndex((i) => i - 1)}
                >
                  <ChevronLeft size={14} />
                  Previous
                </Button>
                {index < questions.length - 1 ? (
                  <Button onClick={() => setIndex((i) => i + 1)}>
                    Next
                    <ChevronRight size={14} />
                  </Button>
                ) : (
                  <Button
                    disabled={submitting || locked || answeredCount < questions.length}
                    onClick={() => void submitAssessment()}
                  >
                    {submitting
                      ? "Submitting…"
                      : submitted
                      ? "Submitted"
                      : existing
                      ? "Resubmit answers"
                      : "Submit answers"}
                  </Button>
                )}
              </div>
            </div>
          ) : (
            <p className="table-empty" style={{ padding: "2rem", textAlign: "center" }}>
              No questions configured for this assessment.
            </p>
          )}
        </Panel>
      </div>
    </>
  );
}
