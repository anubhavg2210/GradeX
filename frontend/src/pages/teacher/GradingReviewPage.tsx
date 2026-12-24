import { useEffect, useState, type Dispatch, type SetStateAction } from "react";
import { claimAutoCheck } from "../../lib/autoAnswerCheck";
import { useNavigate, useParams } from "react-router-dom";
import { ArrowLeft, Check, ExternalLink, ShieldCheck } from "lucide-react";
import { useAppState } from "../../App";
import { Badge, Button, Panel, StatusBadge, useToast } from "../../components/ui";
import { IntegrationNotice } from "../../components/common/IntegrationNotice";
import { FormattedText, cleanAiFeedback } from "../../components/common/FormattedText";
import { AlternativeMethodCard, type BonusDraft } from "../../components/grading/AlternativeMethodCard";
import { formatMarks } from "../../lib/grades";
import { formatDate } from "../../lib/utils";
import { useStudentNames } from "../../lib/useStudentNames";
import {
  extractErrorMessage,
  lateAdjustedScore,
  submissionService,
  withPublishedGrade,
  type BackendGradingCorrection,
  type BackendGradingSuggestion,
  type BackendHandwritingSample,
  type BackendIntegrityReport,
} from "../../services/api";
import type { Submission } from "../../types/models";

function baseScoreFromSubmission(sub: Submission | undefined): number {
  return Math.round(((sub?.grading?.scoreBeforeLatePenalty ?? sub?.grading?.suggestedScore ?? 0) - (sub?.grading?.bonusMarks ?? 0)) * 100) / 100;
}

function bonusesFromQuestions(
  questions: Array<{ number: number; bonusMarks?: number | null; bonusReason?: string | null; bonus_marks?: number | null; bonus_reason?: string | null }> | undefined
): Record<number, BonusDraft> {
  return Object.fromEntries(
    (questions ?? [])
      .filter((q) => (q.bonusMarks ?? q.bonus_marks ?? 0) > 0)
      .map((q) => [
        q.number,
        { marks: (q.bonusMarks ?? q.bonus_marks) as number, reason: q.bonusReason ?? q.bonus_reason ?? "" },
      ])
  );
}

function HandwritingSamples({ title, samples }: { title: string; samples: BackendHandwritingSample[] }) {
  return (
    <div className="handwriting-samples">
      <strong>{title}</strong>
      {samples.map((sample, index) => (
        <figure key={`${sample.page_number}-${index}`}>
          {sample.image && <img src={sample.image} alt={`Handwritten line on page ${sample.page_number}`} />}
          <figcaption>
            Page {sample.page_number}: “{sample.text}”
          </figcaption>
        </figure>
      ))}
    </div>
  );
}

/** Teacher-only, unvalidated within-submission handwriting consistency check. */
function HandwritingCheck({ analysis }: { analysis: BackendIntegrityReport["handwriting_analysis"] }) {
  if (analysis.status === "possible_different_handwriting") {
    return (
      <div className="handwriting-check handwriting-check-flagged">
        <h4>Possible different handwriting — needs teacher review</h4>
        {analysis.flagged.map((flag, index) => (
          <div key={`${flag.label}-${index}`} className="handwriting-flag">
            <p>
              <strong>{flag.label}</strong>
              {!flag.label.includes("different hands") && <> looks different from {flag.compared_with}</>} · difference{" "}
              {flag.difference_score.toFixed(2)} (flag threshold {analysis.threshold?.toFixed(2) ?? "—"})
            </p>
            <div className="handwriting-compare">
              <HandwritingSamples title={flag.label.split(" and ")[0]} samples={flag.samples} />
              <HandwritingSamples title={flag.compared_with} samples={flag.reference_samples} />
            </div>
          </div>
        ))}
        {analysis.limitations && <p className="handwriting-note">{analysis.limitations}</p>}
      </div>
    );
  }
  const message =
    analysis.status === "consistent"
      ? `Handwriting looks consistent across this submission (${analysis.lines_analyzed ?? 0} lines compared; unvalidated check).`
      : analysis.status === "insufficient_handwriting"
      ? `Handwriting check: ${analysis.reason ?? "not enough handwriting to compare."}`
      : analysis.status === "processing"
      ? "Handwriting check will run once OCR has finished."
      : `Handwriting check unavailable${analysis.reason ? `: ${analysis.reason}` : "."}`;
  return <p className="handwriting-check">{message}</p>;
}

const NO_OCR_TEXT_NOTICE = "OCR finished but found no readable text in this submission.";

/** AI total with the teacher's corrected marks substituted for the questions they corrected. */
function totalWithCorrections(check: BackendGradingSuggestion, corrections: BackendGradingCorrection[]): number {
  const delta = corrections.reduce((sum, c) => {
    const q = check.questions.find((item) => item.number === c.question_number);
    return q ? sum + (c.teacher_marks - q.awarded_marks) : sum;
  }, 0);
  return Math.round((check.total_awarded_marks + delta) * 100) / 100;
}

export function GradingReviewPage({
  submissions: rows,
  setSubmissions,
}: {
  submissions: Submission[];
  setSubmissions: Dispatch<SetStateAction<Submission[]>>;
}) {
  const { submissionId } = useParams();
  const navigate = useNavigate();
  const toast = useToast();
  const { assignments: assignmentList, courses } = useAppState();
  const names = useStudentNames(courses);

  const submission = rows.find((item) => item.id === submissionId);
  const assignment = submission ? assignmentList.find((a) => a.id === submission.assignmentId) : undefined;
  const student = submission ? names[submission.studentId] : undefined;

  // A published total may include bonus marks; the score box holds the mark out of the maximum.
  const [score, setScore] = useState<number>(() => baseScoreFromSubmission(submission));
  // Bonus marks per question number (e.g. for a correct method the course did not teach). Pre-filled from
  // an already-published grade so re-publishing keeps them unless the teacher removes them.
  const [bonuses, setBonuses] = useState<Record<number, BonusDraft>>(() =>
    bonusesFromQuestions(submission?.grading?.questionResults)
  );
  const setBonus = (questionNumber: number, bonus: BonusDraft | null) =>
    setBonuses((current) => {
      const next = { ...current };
      if (bonus) next[questionNumber] = bonus;
      else delete next[questionNumber];
      return next;
    });
  const [feedback, setFeedback] = useState<string>(
    submission?.grading?.feedback?.comment ?? ""
  );
  const [approving, setApproving] = useState(false);
  const [publishError, setPublishError] = useState("");
  const [showSolutions, setShowSolutions] = useState(true);
  const [integrityReport, setIntegrityReport] = useState<Awaited<ReturnType<typeof submissionService.getIntegrity>> | null>(null);
  const [integrityError, setIntegrityError] = useState("");
  const [integrityLoading, setIntegrityLoading] = useState(false);
  const [pdfLoading, setPdfLoading] = useState(false);
  const [dismissingSignal, setDismissingSignal] = useState<string | null>(null);
  const [ocrText, setOcrText] = useState("");
  const [ocrConfidence, setOcrConfidence] = useState<number | null>(null);
  const [ocrNotice, setOcrNotice] = useState("");
  const [answerCheck, setAnswerCheck] = useState<BackendGradingSuggestion | null>(null);
  const [answerCheckError, setAnswerCheckError] = useState("");
  const [checkingAnswers, setCheckingAnswers] = useState(false);
  // Teacher corrections of the AI check: stored per submission and given to future AI checks.
  const [corrections, setCorrections] = useState<BackendGradingCorrection[]>([]);
  const [editingQuestion, setEditingQuestion] = useState<number | null>(null);
  const [draftMarks, setDraftMarks] = useState(0);
  const [draftNote, setDraftNote] = useState("");
  const [savingCorrections, setSavingCorrections] = useState(false);
  const [recheckClassmates, setRecheckClassmates] = useState(true);
  const [correctionError, setCorrectionError] = useState("");

  // Show the last stored AI answer check; if none exists yet, run one automatically (once per
  // submission per visit) so the teacher sees correctness without hunting for the button.
  useEffect(() => {
    setAnswerCheck(null);
    setAnswerCheckError("");
    setCorrections([]);
    setEditingQuestion(null);
    setScore(baseScoreFromSubmission(submission));
    setBonuses(bonusesFromQuestions(submission?.grading?.questionResults));
    setFeedback(submission?.grading?.feedback?.comment ?? "");
    setShowSolutions(true);
    setPublishError("");
    if (!submission) return;
    let active = true;
    const id = submission.id;
    submissionService
      .getAnswerCheck(id)
      .then((saved) => {
        if (!active) return;
        if (saved) {
          setAnswerCheck(saved);
          const savedCorrections = saved.teacher_corrections ?? [];
          setCorrections(savedCorrections);
          if (submission.state !== "Published") {
            setScore(totalWithCorrections(saved, savedCorrections));
            setFeedback((current) => current || cleanAiFeedback(saved.overall_feedback));
          }
        } else if (claimAutoCheck(id)) {
          void runAnswerCheck();
        } else {
          // A background check of this submission is running (or ran): show its result when it is saved.
          let attempts = 0;
          const poll = () => {
            if (!active || attempts++ >= 12) return;
            submissionService
              .getAnswerCheck(id)
              .then((result) => {
                if (!active) return;
                if (result) {
                  setAnswerCheck(result);
                  setCorrections(result.teacher_corrections ?? []);
                  if (submission.state !== "Published") setScore(totalWithCorrections(result, result.teacher_corrections ?? []));
                  setFeedback((current) => current || cleanAiFeedback(result.overall_feedback));
                } else {
                  window.setTimeout(poll, 5_000);
                }
              })
              .catch(() => undefined);
          };
          window.setTimeout(poll, 3_000);
        }
      })
      .catch(() => {
        /* Storage unavailable: the teacher can still run a check with the button. */
      });
    if (submission.state === "Published") {
      submissionService
        .getPublishedResult(id)
        .then((grade) => {
          if (!active || !grade) return;
          const bonusSum = grade.bonus_marks ?? 0;
          const base = Math.round(((grade.score_before_late_penalty ?? grade.final_score) - bonusSum) * 100) / 100;
          setScore(base);
          setBonuses(bonusesFromQuestions(grade.questions));
          setFeedback(grade.final_feedback);
        })
        .catch(() => {
          /* Fall back to the AI suggestion values. */
        });
    }
    return () => {
      active = false;
    };
  }, [submission?.id]);

  const runAnswerCheck = async () => {
    if (!submission) return;
    setCheckingAnswers(true);
    setAnswerCheckError("");
    try {
      const result = await submissionService.checkAnswers(submission.id);
      setAnswerCheck(result);
      setSubmissions((current) =>
        current.map((item) =>
          item.id === submission.id && item.state !== "Published" ? { ...item, state: "Graded" } : item
        )
      );
      if (submission.state !== "Published") setScore(totalWithCorrections(result, corrections));
      if (!feedback.trim()) setFeedback(cleanAiFeedback(result.overall_feedback));
    } catch (error) {
      setAnswerCheckError(extractErrorMessage(error, "Could not check the answers."));
    } finally {
      setCheckingAnswers(false);
    }
  };

  const openUploadedPdf = async () => {
    if (!submission || pdfLoading) return;
    setPdfLoading(true);
    try {
      const res = await submissionService.getPdfUrl(submission.id);
      window.open(res.url, "_blank", "noopener,noreferrer");
    } catch (error) {
      toast(extractErrorMessage(error, "Original PDF is not available in storage."), "info");
    } finally {
      setPdfLoading(false);
    }
  };

  const toggleSignalDismissal = async (
    signalKey: "similarity" | "handwriting" | "ai_writing" | "ai_origin",
    currentlyDismissed: boolean
  ) => {
    if (!submission || !integrityReport || dismissingSignal) return;
    setDismissingSignal(signalKey);
    try {
      const updated = await submissionService.dismissIntegritySignal(submission.id, {
        signal_key: signalKey,
        dismissed: !currentlyDismissed,
      });
      setIntegrityReport((prev) => (prev ? { ...prev, dismissals: updated } : prev));
      toast(!currentlyDismissed ? "Signal marked dismissed for this submission." : "Signal restored.", "success");
    } catch (error) {
      toast(extractErrorMessage(error, "Could not update signal dismissal."), "info");
    } finally {
      setDismissingSignal(null);
    }
  };

  const startCorrection = (number: number, aiMarks: number) => {
    const existing = corrections.find((c) => c.question_number === number);
    setEditingQuestion(number);
    setDraftMarks(existing?.teacher_marks ?? aiMarks);
    setDraftNote(existing?.note ?? "");
    setCorrectionError("");
  };

  const persistCorrections = async (
    next: { question_number: number; teacher_marks: number; note: string }[],
    recheckUnapproved = false
  ) => {
    if (!submission) return;
    setSavingCorrections(true);
    setCorrectionError("");
    try {
      const saved = await submissionService.saveCorrections(submission.id, next, recheckUnapproved);
      setCorrections(saved);
      setEditingQuestion(null);
      if (answerCheck && submission.state !== "Published") setScore(totalWithCorrections(answerCheck, saved));
      toast(
        next.length
          ? recheckUnapproved
            ? "Correction saved and applied to pending classmates' submissions."
            : "Correction saved. The AI will follow it when grading this question for other students."
          : "Corrections removed."
      );
    } catch (error) {
      setCorrectionError(extractErrorMessage(error, "Could not save the correction."));
    } finally {
      setSavingCorrections(false);
    }
  };

  const otherCorrections = (number: number) =>
    corrections
      .filter((c) => c.question_number !== number)
      .map(({ question_number, teacher_marks, note }) => ({ question_number, teacher_marks, note }));

  const saveCorrection = (number: number) =>
    void persistCorrections(
      [
        ...otherCorrections(number),
        { question_number: number, teacher_marks: draftMarks, note: draftNote.trim() },
      ],
      recheckClassmates
    );

  const removeCorrection = (number: number) => void persistCorrections(otherCorrections(number));

  // The submissions list carries no OCR text, so fetch the OCR service result for this submission.
  useEffect(() => {
    setOcrText("");
    setOcrConfidence(null);
    setOcrNotice("");
    if (!submission || submission.ocr.extractedText) return;

    let active = true;
    setOcrNotice("Loading OCR text...");
    submissionService
      .getOcrResult(submission.id)
      .then((result) => {
        if (!active) return;
        if (!("pages" in result)) {
          setOcrNotice(`OCR is still running (${result.stage}, ${result.progress}%). Reopen this page shortly.`);
          return;
        }
        const pages = [...result.pages].sort((a, b) => a.page_number - b.page_number);
        const text = pages
          .filter((page) => page.full_text.trim())
          .map((page) => (pages.length > 1 ? `— Page ${page.page_number} —\n${page.full_text}` : page.full_text))
          .join("\n\n");
        const confidences = pages.flatMap((page) =>
          page.text_blocks.map((block) => block.confidence).filter((c): c is number => c !== null)
        );
        setOcrText(text);
        setOcrConfidence(confidences.length ? confidences.reduce((sum, c) => sum + c, 0) / confidences.length : null);
        setOcrNotice(text ? "" : NO_OCR_TEXT_NOTICE);
      })
      .catch((error: unknown) => {
        if (active) setOcrNotice(extractErrorMessage(error, "Could not load OCR text."));
      });

    return () => {
      active = false;
    };
  }, [submission?.id]);

  useEffect(() => {
    if (!submission) {
      setIntegrityReport(null);
      setIntegrityError("");
      return;
    }

    let active = true;
    setIntegrityLoading(true);
    setIntegrityError("");
    submissionService
      .getIntegrity(submission.id)
      .then((report) => {
        if (active) setIntegrityReport(report);
      })
      .catch((error: unknown) => {
        if (active) {
          setIntegrityError(extractErrorMessage(error, "Could not load integrity evidence."));
        }
      })
      .finally(() => {
        if (active) setIntegrityLoading(false);
      });

    return () => {
      active = false;
    };
  }, [submission?.id]);

  if (!submission) {
    return (
      <div style={{ padding: "4rem", textAlign: "center" }}>
        <h2>Submission not found</h2>
        <p style={{ margin: "1rem 0", color: "#5C6E61" }}>
          Submission record {submissionId} was not found in the current workspace queue.
        </p>
        <Button variant="secondary" onClick={() => navigate("/app/submissions")}>
          <ArrowLeft size={14} />
          Back to Submissions
        </Button>
      </div>
    );
  }

  const maxMarks = assignment?.totalMarks ?? answerCheck?.total_max_marks ?? 0;
  const scoreInvalid = !Number.isFinite(score) || score < 0 || (maxMarks > 0 && score > maxMarks);
  const alreadyPublished = submission.state === "Published";
  // Late work needs the teacher's decision before a grade can be published (enforced by the API too).
  const late = submission.late;
  const lateBlocksPublish = late?.status === "pending" || late?.status === "rejected";
  const latePenalty = late?.status === "accepted" ? late.penaltyPercent ?? 0 : 0;
  const bonusList = Object.entries(bonuses)
    .map(([number, bonus]) => ({ question_number: Number(number), marks: bonus.marks, reason: bonus.reason.trim() }))
    .sort((a, b) => a.question_number - b.question_number);
  const bonusTotal = bonusList.reduce((sum, b) => sum + (Number.isFinite(b.marks) ? b.marks : 0), 0);
  const bonusCap = (questionNumber: number) => {
    const q = answerCheck?.questions.find((item) => item.number === questionNumber);
    return q?.alternative_method?.max_bonus ?? (q ? q.max_marks / 2 : Infinity);
  };
  const bonusInvalid = bonusList.some((b) => !(b.marks > 0) || b.marks > bonusCap(b.question_number) + 1e-9);
  const publishedScorePreview = lateAdjustedScore((Number.isFinite(score) ? score : 0) + bonusTotal, latePenalty);

  const approveGrade = async () => {
    if (scoreInvalid || bonusInvalid) return;
    setApproving(true);
    setPublishError("");
    try {
      const grade = await submissionService.publishGrade(submission.id, score, feedback, showSolutions, bonusList);
      setSubmissions((current) =>
        current.map((item) => (item.id === submission.id ? withPublishedGrade(item, grade) : item))
      );
      const bonusNote = grade.bonus_marks ? `, including +${formatMarks(grade.bonus_marks)} bonus` : "";
      toast(`Grade (${grade.final_score}/${grade.max_score ?? maxMarks}${bonusNote}) published to ${student?.name ?? "the student"}.`);
      navigate("/app/submissions");
    } catch (error) {
      setPublishError(extractErrorMessage(error, "Could not publish the grade."));
    } finally {
      setApproving(false);
    }
  };

  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">EVALUATION CONSOLE</div>
          <h1>Grading & Assessment Review</h1>
          <p className="page-subtitle">
            {assignment?.title ?? "Assignment"} · Student: {student?.name ?? "Student"}
          </p>
        </div>
        <div className="heading-actions">
          <Button variant="secondary" onClick={() => navigate("/app/submissions")}>
            <ArrowLeft size={14} />
            Back to queue
          </Button>
        </div>
      </div>

      <div className="grading-review-split">
        {/* LEFT COLUMN: OCR & SUBMISSION EXTRACT */}
        <Panel className="ocr-pane-content">
          <div className="section-heading">
            <div>
              <h2>Extracted Student Work</h2>
              <p>Submitted {formatDate(submission.submittedAt)} · OCR processed text</p>
            </div>
            <StatusBadge status={submission.ocr.state} />
          </div>

          <div style={{ display: "flex", gap: "10px", margin: "10px 0" }}>
            {(submission.ocr.confidence ?? ocrConfidence) !== null && (
              <Badge tone="sage">
                OCR Confidence: {Math.round((submission.ocr.confidence ?? ocrConfidence ?? 0) * 100)}%
              </Badge>
            )}
            {submission.fileName && <Badge tone="ink">{submission.fileName}</Badge>}
          </div>

          <div
            className="ocr-box"
            style={
              assignment?.questionMode === "programming"
                ? { fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace", whiteSpace: "pre-wrap", fontSize: "12px" }
                : undefined
            }
          >
            {submission.ocr.extractedText ||
              ocrText ||
              submission.answer ||
              ocrNotice ||
              "OCR text is not available yet. Open OCR review to inspect the service result."}
          </div>
          <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", marginTop: "10px" }}>
            <Button
              variant="secondary"
              size="sm"
              onClick={() => navigate(`/app/ocr/${submission.id}`)}
            >
              Review OCR regions
            </Button>
            {submission.fileName && !submission.fileName.endsWith(".json") && (
              <Button
                variant="secondary"
                size="sm"
                disabled={pdfLoading}
                onClick={() => void openUploadedPdf()}
              >
                <ExternalLink size={13} />
                {pdfLoading ? "Opening PDF…" : "View Uploaded PDF"}
              </Button>
            )}
          </div>

          {submission.ocr.expressions && submission.ocr.expressions.length > 0 && (
            <div style={{ marginTop: "14px" }}>
              <strong style={{ fontSize: "11px", color: "#173D2B" }}>Detected Mathematical Expressions:</strong>
              <div style={{ display: "flex", flexWrap: "wrap", gap: "6px", marginTop: "6px" }}>
                {submission.ocr.expressions.map((exp, i) => (
                  <code
                    key={i}
                    style={{
                      padding: "3px 7px",
                      background: "rgba(200, 241, 105, 0.2)",
                      borderRadius: "6px",
                      fontSize: "11px",
                    }}
                  >
                    {exp}
                  </code>
                ))}
              </div>
            </div>
          )}

          {/* Integrity evidence */}
            <div style={{ marginTop: "18px" }}>
              <h3 style={{ fontSize: "13px" }}>Integrity review</h3>
              {integrityLoading && <p role="status">Loading authorized comparison evidence…</p>}
              {integrityError && <p role="alert">{integrityError}</p>}
              {integrityReport && (
                <>
                  <p>
                    Status: {integrityReport.review_status.replaceAll("_", " ")} · compared{" "}
                    {integrityReport.comparisons_completed} of{" "}
                    {integrityReport.comparisons_completed + integrityReport.comparisons_skipped} submissions
                  </p>
                  {integrityReport.copy_flag && (
                    <div className="copy-flag" role="alert">
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px" }}>
                        <strong>
                          Possible copying
                          {integrityReport.dismissals?.similarity?.dismissed ? " (Dismissed by teacher)" : ""}
                        </strong>
                        <Button
                          variant="secondary"
                          size="sm"
                          disabled={dismissingSignal === "similarity"}
                          onClick={() =>
                            void toggleSignalDismissal(
                              "similarity",
                              Boolean(integrityReport.dismissals?.similarity?.dismissed)
                            )
                          }
                        >
                          {integrityReport.dismissals?.similarity?.dismissed ? "Restore" : "Dismiss"}
                        </Button>
                      </div>
                      {(integrityReport.similar_submissions ?? [])
                        .filter((match) => match.likely_copy)
                        .map((match) => (
                          <p key={match.submission_id}>
                            {match.identical_file ? "Exactly the same PDF file as " : `${Math.round(match.overlap * 100)}% of the answers match `}
                            <b>{names[match.student_id]?.name ?? "another student"}</b>'s submission
                            {match.submitted_at ? ` (handed in ${formatDate(match.submitted_at)})` : ""}.{" "}
                            <button className="text-button" onClick={() => navigate(`/app/grading/${match.submission_id}`)}>
                              Compare
                            </button>
                          </p>
                        ))}
                      <small>
                        Question text is excluded. Both students are flagged because the system cannot tell who copied
                        from whom; compare the two scans before deciding anything.
                      </small>
                    </div>
                  )}
                  <p>
                    Exact matching compares OCR text within this assignment. Semantic similarity is unavailable;
                    matches are review signals, not findings of misconduct.
                  </p>
                  {integrityReport.notes.map((note, index) => <p key={`note-${index}`}>{note}</p>)}
                  <HandwritingCheck analysis={integrityReport.handwriting_analysis} />
                  {integrityReport.handwriting_analysis.status === "possible_different_handwriting" && (
                    <div style={{ marginTop: "6px" }}>
                      <Button
                        variant="secondary"
                        size="sm"
                        disabled={dismissingSignal === "handwriting"}
                        onClick={() =>
                          void toggleSignalDismissal(
                            "handwriting",
                            Boolean(integrityReport.dismissals?.handwriting?.dismissed)
                          )
                        }
                      >
                        {integrityReport.dismissals?.handwriting?.dismissed
                          ? "Restore handwriting notice"
                          : "Dismiss handwriting notice"}
                      </Button>
                    </div>
                  )}
                  {integrityReport.ai_writing_analysis && (
                    <div className="integration-notice-card" style={{ marginTop: "10px" }}>
                      <div className="integration-notice-content">
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px" }}>
                          <h4>
                            AI writing style cue (teacher-only · {integrityReport.ai_writing_analysis.word_count} words)
                            {integrityReport.dismissals?.ai_writing?.dismissed ? " · Dismissed" : ""}
                          </h4>
                          {integrityReport.ai_writing_analysis.status === "possible_ai_assisted" && (
                            <Button
                              variant="secondary"
                              size="sm"
                              disabled={dismissingSignal === "ai_writing"}
                              onClick={() =>
                                void toggleSignalDismissal(
                                  "ai_writing",
                                  Boolean(integrityReport.dismissals?.ai_writing?.dismissed)
                                )
                              }
                            >
                              {integrityReport.dismissals?.ai_writing?.dismissed ? "Restore" : "Dismiss"}
                            </Button>
                          )}
                        </div>
                        <p>{integrityReport.ai_writing_analysis.summary}</p>
                        {integrityReport.ai_writing_analysis.signals.length > 0 && (
                          <ul style={{ margin: "4px 0 6px 16px", fontSize: "12px" }}>
                            {integrityReport.ai_writing_analysis.signals.map((sig, i) => (
                              <li key={i}>{sig}</li>
                            ))}
                          </ul>
                        )}
                        <small style={{ color: "#5C6E61" }}>{integrityReport.ai_writing_analysis.limitations}</small>
                      </div>
                    </div>
                  )}
                  {integrityReport.pdf_origin_analysis && (
                    <div className="integration-notice-card" style={{ marginTop: "10px" }}>
                      <div className="integration-notice-content">
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px" }}>
                          <h4>
                            PDF &amp; image origin check (teacher-only)
                            {integrityReport.dismissals?.ai_origin?.dismissed ? " · Dismissed" : ""}
                          </h4>
                          {(integrityReport.pdf_origin_analysis.status === "possible_ai_generated" ||
                            integrityReport.pdf_origin_analysis.status === "digital_text_pdf") && (
                            <Button
                              variant="secondary"
                              size="sm"
                              disabled={dismissingSignal === "ai_origin"}
                              onClick={() =>
                                void toggleSignalDismissal(
                                  "ai_origin",
                                  Boolean(integrityReport.dismissals?.ai_origin?.dismissed)
                                )
                              }
                            >
                              {integrityReport.dismissals?.ai_origin?.dismissed ? "Restore" : "Dismiss"}
                            </Button>
                          )}
                        </div>
                        <p>{integrityReport.pdf_origin_analysis.summary}</p>
                        {integrityReport.pdf_origin_analysis.signals.length > 0 && (
                          <ul style={{ margin: "4px 0 6px 16px", fontSize: "12px" }}>
                            {integrityReport.pdf_origin_analysis.signals.map((sig, i) => (
                              <li key={i}>{sig}</li>
                            ))}
                          </ul>
                        )}
                        <small style={{ color: "#5C6E61" }}>{integrityReport.pdf_origin_analysis.limitations}</small>
                      </div>
                    </div>
                  )}
                  {integrityReport.evidence.map((evidence, index) => (
                    <div className="integration-notice-card" key={`${evidence.source_submission_id}-${index}`}>
                      <div className="integration-notice-content">
                        <h4>Potential text overlap · {Math.round(evidence.exact_match_score * 100)}% token match</h4>
                        <p>Source reference: {evidence.source_reference}</p>
                        <div style={{ display: "grid", gap: "8px", marginTop: "8px" }}>
                          <div><strong>Current passage</strong><p>{evidence.current_passage}</p></div>
                          <div><strong>Comparison passage</strong><p>{evidence.source_passage}</p></div>
                        </div>
                        {evidence.ocr_uncertain && <p>OCR uncertainty applies to this evidence.</p>}
                        {evidence.context_note && <p>{evidence.context_note}</p>}
                      </div>
                    </div>
                  ))}
                  {!integrityReport.evidence.length && integrityReport.comparison_complete && (
                    <p>No matching passage was found in the authorized same-assignment comparison set.</p>
                  )}
                  {!integrityReport.comparison_complete && (
                    <p>Comparison is incomplete; skipped submissions prevent a conclusive no-match result.</p>
                  )}
                  {integrityReport.ocr_quality.low_confidence_regions.length > 0 && (
                    <p>{integrityReport.ocr_quality.low_confidence_regions.length} OCR region(s) require review.</p>
                  )}
                </>
              )}
            </div>
        </Panel>

        {/* RIGHT COLUMN: TEACHER GRADING & RUBRIC SCORING */}
        <Panel className="ocr-pane-content">
          <div className="section-heading">
            <div>
              <h2>Teacher Assessment</h2>
              <p>Verify scoring criteria and qualitative feedback</p>
            </div>
          </div>

          <div className="answer-check">
            <div className="answer-check-head">
              <div>
                <strong>AI answer check</strong>
                <p>Compares the OCR text with each question's answer key. Suggestions only; you decide the grade.</p>
              </div>
              <Button size="sm" disabled={checkingAnswers} onClick={() => void runAnswerCheck()}>
                {checkingAnswers ? "Checking… (up to a minute)" : answerCheck ? "Re-check answers" : "Check answers"}
              </Button>
            </div>

            {answerCheckError && <p className="answer-check-error">{answerCheckError}</p>}

            {answerCheck && (
              <>
                <div className="answer-check-total">
                  <span>
                    Suggested score: <strong>{answerCheck.total_awarded_marks}</strong> / {answerCheck.total_max_marks} (
                    {Math.round(answerCheck.percentage)}%)
                  </span>
                  {answerCheck.review_required && <Badge tone="gold">Needs teacher review</Badge>}
                </div>
                {ocrNotice === NO_OCR_TEXT_NOTICE && (
                  <p className="answer-check-error">
                    OCR could not read any text from this submission, so this AI check is unreliable (it may say no
                    answer was given). Grade it from the PDF instead.
                  </p>
                )}
                {cleanAiFeedback(answerCheck.overall_feedback) && (
                  <FormattedText className="answer-check-feedback" text={cleanAiFeedback(answerCheck.overall_feedback)} />
                )}

                {answerCheck.questions.map((q) => {
                  const correction = corrections.find((c) => c.question_number === q.number);
                  const verdict =
                    q.awarded_marks >= q.max_marks ? "correct" : q.awarded_marks > 0 ? "partial" : "incorrect";
                  return (
                    <div key={q.number} className={`answer-check-question answer-check-${verdict}`}>
                      <div className="answer-check-question-top">
                        <strong>
                          Q{q.number} · {verdict === "correct" ? "Correct" : verdict === "partial" ? "Partly correct" : "Incorrect / not found"}
                        </strong>
                        <span>
                          {q.awarded_marks} / {q.max_marks}
                        </span>
                      </div>
                      <p className="answer-check-question-text">{q.question_text}</p>
                      <p>{q.explanation}</p>
                      {q.matched_concepts.length > 0 && <p>✓ {q.matched_concepts.join(" · ")}</p>}
                      {q.missing_concepts.length > 0 && <p>✗ Missing: {q.missing_concepts.join(" · ")}</p>}
                      {q.review_reasons.length > 0 && <p className="answer-check-review">⚑ {q.review_reasons.join(" ")}</p>}
                      {(q.teacher_corrections_used ?? 0) > 0 && (
                        <p className="answer-check-meta">
                          Graded using {q.teacher_corrections_used} earlier teacher correction
                          {q.teacher_corrections_used === 1 ? "" : "s"} of this question
                        </p>
                      )}
                      {q.alternative_method && (
                        <AlternativeMethodCard
                          method={q.alternative_method}
                          bonus={bonuses[q.number] ?? null}
                          onBonusChange={(bonus) => setBonus(q.number, bonus)}
                          disabled={approving}
                        />
                      )}

                      {editingQuestion === q.number ? (
                        <div className="answer-check-correction">
                          <label>
                            Correct mark{" "}
                            <input
                              type="number"
                              min={0}
                              max={q.max_marks}
                              step={0.5}
                              value={draftMarks}
                              onChange={(e) => setDraftMarks(Number(e.target.value))}
                            />{" "}
                            / {q.max_marks}
                          </label>
                          <textarea
                            className="feedback-textarea"
                            value={draftNote}
                            onChange={(e) => setDraftNote(e.target.value)}
                            maxLength={2000}
                            placeholder="Where was the AI wrong? e.g. Lowercase 'nand' is the NAND gate, accept it. The AI will apply this when grading this question for other students."
                          />
                          <label className="publish-solutions-toggle" style={{ marginTop: "6px", display: "flex", gap: "8px", alignItems: "center" }}>
                            <input
                              type="checkbox"
                              checked={recheckClassmates}
                              onChange={(e) => setRecheckClassmates(e.target.checked)}
                            />
                            Apply this correction &amp; re-check other unapproved submissions for this assignment
                          </label>
                          <div className="answer-check-correction-actions">
                            <Button
                              size="sm"
                              disabled={
                                savingCorrections ||
                                !draftNote.trim() ||
                                !Number.isFinite(draftMarks) ||
                                draftMarks < 0 ||
                                draftMarks > q.max_marks
                              }
                              onClick={() => saveCorrection(q.number)}
                            >
                              {savingCorrections ? "Saving…" : "Save correction"}
                            </Button>
                            <Button size="sm" variant="secondary" onClick={() => setEditingQuestion(null)}>
                              Cancel
                            </Button>
                          </div>
                          {correctionError && <p className="answer-check-error">{correctionError}</p>}
                        </div>
                      ) : correction ? (
                        <div className="answer-check-correction">
                          <p>
                            <strong>
                              Your correction: {correction.teacher_marks} / {correction.max_marks}
                            </strong>{" "}
                            — {correction.note}
                          </p>
                          <div className="answer-check-correction-actions">
                            <Button size="sm" variant="secondary" onClick={() => startCorrection(q.number, q.awarded_marks)}>
                              Edit
                            </Button>
                            <Button
                              size="sm"
                              variant="secondary"
                              disabled={savingCorrections}
                              onClick={() => removeCorrection(q.number)}
                            >
                              Remove
                            </Button>
                          </div>
                          {correctionError && <p className="answer-check-error">{correctionError}</p>}
                        </div>
                      ) : (
                        <Button
                          size="sm"
                          variant="secondary"
                          disabled={!answerCheck.saved}
                          title={answerCheck.saved ? undefined : "This check was not saved, so it cannot be corrected."}
                          onClick={() => startCorrection(q.number, q.awarded_marks)}
                        >
                          AI got this wrong
                        </Button>
                      )}
                    </div>
                  );
                })}
                <p className="answer-check-meta">
                  Checked {formatDate(answerCheck.graded_at)}
                  {answerCheck.saved ? " · saved for review" : " · not saved"}
                </p>
              </>
            )}
          </div>

          <div className="grade-publish">
            {integrityReport?.handwriting_analysis.status === "possible_different_handwriting" && (
              <IntegrationNotice
                tone="warning"
                title="Possible different handwriting in this submission"
                description={`${integrityReport.handwriting_analysis.flagged
                  .map((flag) => flag.label)
                  .join("; ")}. Compare the handwriting samples under Integrity review before publishing. This is an unvalidated check, visible only to teachers; it is never shown to the student.`}
              />
            )}
            {late && (
              <div className="late-banner">
                <IntegrationNotice
                  tone={lateBlocksPublish ? "warning" : "info"}
                  title={
                    late.status === "pending"
                      ? "Late submission: decision needed"
                      : late.status === "rejected"
                      ? "Late submission rejected"
                      : latePenalty
                      ? `Late submission accepted with a ${latePenalty}% deduction`
                      : "Late submission accepted for full marks"
                  }
                  description={
                    late.status === "pending"
                      ? "This work was handed in after the due date. Accept or reject it on the Late submissions page before publishing a grade."
                      : late.status === "rejected"
                      ? "You rejected this late submission, so no grade can be published. Change the decision on the Late submissions page to grade it."
                      : latePenalty
                      ? "Enter the score the work deserves; the deduction is applied when you publish, and the student sees both."
                      : "Grade it like an on-time submission."
                  }
                />
                <Button variant="secondary" size="sm" onClick={() => navigate("/app/late-submissions")}>
                  Open Late submissions
                </Button>
              </div>
            )}
            {alreadyPublished && (
              <IntegrationNotice
                title="Grade published"
                description="The student can see this grade. Publishing again replaces the score and feedback they see."
                tone="info"
              />
            )}
          <div className="rubric-criteria-list">
            <div className="rubric-item-card">
              <div className="rubric-item-top">
                <div>
                  <strong>Total Score Awarded</strong>
                  <p style={{ margin: "2px 0 0", fontSize: "9px", color: "#5C6E61" }}>
                    Maximum marks: {maxMarks || "—"}
                    {answerCheck && ` · AI suggested ${answerCheck.total_awarded_marks}`}
                  </p>
                  {bonusTotal > 0 && !scoreInvalid && !bonusInvalid && (
                    <p style={{ margin: "2px 0 0", fontSize: "9px", color: "#2E7D4F" }}>
                      Bonus +{formatMarks(bonusTotal)} on{" "}
                      {bonusList.map((b) => `Q${b.question_number}`).join(", ")}: the student will receive{" "}
                      {formatMarks(publishedScorePreview)} / {maxMarks || "—"}
                    </p>
                  )}
                  {latePenalty > 0 && !scoreInvalid && (
                    <p style={{ margin: "2px 0 0", fontSize: "9px", color: "#b5524b" }}>
                      Late deduction −{latePenalty}%{bonusTotal > 0 ? " (applied to the total with bonus)" : ""}: the
                      student will receive {formatMarks(publishedScorePreview)} / {maxMarks || "—"}
                    </p>
                  )}
                </div>
                <div className="rubric-score-input">
                  <input
                    type="number"
                    min={0}
                    max={maxMarks || undefined}
                    step={0.5}
                    value={score}
                    onChange={(e) => setScore(Number(e.target.value))}
                  />
                  <span>/ {maxMarks || "—"}</span>
                </div>
              </div>
            </div>
          </div>

          <div style={{ marginTop: "16px" }}>
            <label style={{ display: "block", marginBottom: "6px", fontWeight: 700, fontSize: "11px" }}>
              Formative Feedback for Student
            </label>
            <textarea
              className="feedback-textarea"
              value={feedback}
              onChange={(e) => setFeedback(e.target.value)}
              placeholder="Highlight strengths, address misconceptions, and recommend specific syllabus topics for review..."
            />
          </div>

          <div style={{ marginTop: "20px", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontSize: "10px", color: "#5C6E61", display: "inline-flex", alignItems: "center", gap: "4px" }}>
              <ShieldCheck size={14} style={{ color: "#173D2B" }} />
              The student will see each question's mark with the AI's explanation (or your correction note)
            </span>
            <label className="publish-solutions-toggle">
              <input type="checkbox" checked={showSolutions} onChange={(e) => setShowSolutions(e.target.checked)} />
              Show expected solutions (after the due date)
            </label>
            <Button
              disabled={approving || scoreInvalid || bonusInvalid || lateBlocksPublish}
              title={lateBlocksPublish ? "Decide on this late submission first." : undefined}
              onClick={() => void approveGrade()}
            >
              <Check size={14} />
              {approving ? "Publishing…" : alreadyPublished ? "Update Published Grade" : "Approve & Publish Grade"}
            </Button>
          </div>
          {scoreInvalid && <p className="answer-check-error">Score must be between 0 and {maxMarks}.</p>}
          {bonusInvalid && <p className="answer-check-error">Fix the bonus marks on the highlighted question before publishing.</p>}
          {publishError && <p className="answer-check-error">{publishError}</p>}
          </div>
        </Panel>
      </div>
    </>
  );
}
