import { useEffect, useRef, useState, type Dispatch, type DragEvent, type ReactNode, type SetStateAction } from "react";
import { useNavigate, useParams, useSearchParams } from "react-router-dom";
import { Camera, ChevronLeft, FileText, Paperclip, Plus, Save, Sparkles, Upload, X } from "lucide-react";
import { useAppState } from "../../App";
import { CameraCaptureDialog } from "../../components/common/CameraCaptureDialog";
import { IntegrationNotice } from "../../components/common/IntegrationNotice";
import { QuestionFilesField, useQuestionFiles } from "../../components/assignments/QuestionFiles";
import {
  MAX_COURSE_MATERIAL_CHARS,
  MAX_SYLLABUS_CHARS,
  aiAssignmentService,
  assignmentService,
  extractErrorMessage,
  type ExtractedCourseMaterial,
} from "../../services/api";
import { Badge, Button, Panel, StatusBadge, useToast } from "../../components/ui";
import type { Assignment, Course, Question } from "../../types/models";

function QuestionEditor({
  question,
  index,
  onChange,
  onDelete,
  onMove,
  files,
  allowOutOfNotes,
}: {
  question: Question;
  index: number;
  onChange: (patch: Partial<Question>) => void;
  onDelete: () => void;
  onMove: () => void;
  /** "Attach picture or PDF" field for this question. */
  files?: ReactNode;
  allowOutOfNotes?: boolean;
}) {
  return (
    <article className="question-card">
      <div className="question-head">
        <div className="question-label">
          <span className="question-number">{index + 1}</span>
          Question {index + 1}
          <Badge tone="sage">{question.type}</Badge>
        </div>
        <div className="question-tools">
          <button className="icon-button" aria-label="Move question up" onClick={onMove}>
            <ChevronLeft size={14} />
          </button>
          <button className="icon-button" aria-label="Delete question" onClick={onDelete}>
            <X size={14} />
          </button>
        </div>
      </div>
      <div className="question-two-col">
        <div className="field-block">
          <label>Question prompt</label>
          <textarea
            className="field-textarea"
            value={question.prompt}
            onChange={(event) => onChange({ prompt: event.target.value })}
            placeholder="Write your question..."
          />
        </div>
        <div className="field-block">
          <label>Type · marks</label>
          <select
            className="field-select"
            value={question.type}
            onChange={(event) => onChange({ type: event.target.value as Question["type"] })}
          >
            <option value="Subjective">Subjective</option>
            <option value="MCQ">MCQ</option>
          </select>
          <input
            className="field-input question-mark-input"
            type="number"
            min={1}
            value={question.marks}
            onChange={(event) => onChange({ marks: Number(event.target.value) })}
            aria-label={`Marks for question ${index + 1}`}
          />
        </div>
      </div>
      <div className="field-block expected-answer">
        <label>
          {question.type === "MCQ" ? "Correct answer" : "Expected answer / marking guidance"}
        </label>
        <textarea
          className="field-textarea"
          value={question.expectedAnswer}
          onChange={(event) => onChange({ expectedAnswer: event.target.value })}
          placeholder="Provide expected reasoning, rubrics guidelines, and key concepts."
        />
      </div>
      {question.type === "Subjective" && allowOutOfNotes && (
        <div
          className="field-row"
          style={{
            marginTop: "8px",
            padding: "8px 10px",
            background: "#F7F9F5",
            borderRadius: "8px",
            border: "1px solid #E2E8DC",
            alignItems: "center",
          }}
        >
          <div className="field-block" style={{ margin: 0, flex: 1 }}>
            <label htmlFor={`extra-policy-${question.id}`} style={{ fontSize: "12px" }}>
              Out-of-notes web-verified answer policy
            </label>
            <select
              id={`extra-policy-${question.id}`}
              className="field-select"
              value={question.extraMarksPolicy ?? "none"}
              onChange={(event) => {
                const policy = event.target.value as "none" | "bonus";
                onChange({
                  extraMarksPolicy: policy,
                  extraMarksCap: policy === "bonus" ? (question.extraMarksCap && question.extraMarksCap > 0 ? question.extraMarksCap : 1) : 0,
                });
              }}
            >
              <option value="none">No extra marks (0 bonus)</option>
              <option value="bonus">Give extra marks (teacher-set cap)</option>
            </select>
          </div>
          {(question.extraMarksPolicy ?? "none") === "bonus" && (
            <div className="field-block" style={{ margin: 0, width: "130px" }}>
              <label htmlFor={`extra-cap-${question.id}`} style={{ fontSize: "12px" }}>Extra marks cap</label>
              <input
                id={`extra-cap-${question.id}`}
                className="field-input"
                type="number"
                min={0.5}
                max={50}
                step={0.5}
                value={question.extraMarksCap ?? 1}
                onChange={(event) => onChange({ extraMarksCap: Math.max(0, Number(event.target.value) || 0) })}
              />
            </div>
          )}
        </div>
      )}
      {question.type === "MCQ" && (
        <div className="mcq-options">
          {(question.options ?? ["Option A", "Option B", "Option C", "Option D"]).map((option, optionIndex) => (
            <label key={optionIndex}>
              <input
                type="radio"
                name={`correct-${question.id}`}
                checked={(question.correctOption ?? 0) === optionIndex}
                onChange={() => onChange({ correctOption: optionIndex })}
              />
              <input
                value={option}
                onChange={(event) =>
                  onChange({
                    options: (question.options ?? ["Option A", "Option B", "Option C", "Option D"]).map(
                      (item, current) => (current === optionIndex ? event.target.value : item)
                    ),
                  })
                }
                aria-label={`Option ${optionIndex + 1}`}
              />
            </label>
          ))}
        </div>
      )}
      {files}
    </article>
  );
}

const MATERIAL_EXTENSIONS = ["pdf", "docx", "pptx", "txt", "md", "png", "jpg", "jpeg", "webp"];

function defaultOneWeekDueAt(): string {
  const target = new Date(Date.now() + 7 * 86_400_000);
  const y = target.getFullYear();
  const m = String(target.getMonth() + 1).padStart(2, "0");
  const d = String(target.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}T23:59`;
}
const MAX_MATERIAL_FILE_BYTES = 25 * 1024 * 1024;

type AttachedMaterial = ExtractedCourseMaterial & { id: string };

/** Combine attached files and pasted notes into the single text block sent to the AI. */
function combineAttachments(materials: AttachedMaterial[], pastedNotes: string, notesHeading: string): string {
  const parts = materials.map((m) => `### Source: ${m.filename}\n${m.text}`);
  if (pastedNotes.trim()) parts.push(`### ${notesHeading}\n${pastedNotes.trim()}`);
  return parts.join("\n\n");
}

async function extractDroppedMaterialFiles(
  files: FileList | File[] | null,
  maxChars: number,
  toast: ReturnType<typeof useToast>,
  onExtracted: (extracted: ExtractedCourseMaterial) => void,
  onPendingDelta: (delta: number) => void
) {
  if (!files?.length) return;
  for (const file of Array.from(files)) {
    const extension = file.name.split(".").pop()?.toLowerCase() ?? "";
    if (!MATERIAL_EXTENSIONS.includes(extension)) {
      toast(`${file.name}: attach a PDF, DOCX, PPTX, TXT or image (PNG/JPG/WebP) file.`, "info");
      continue;
    }
    if (file.size > MAX_MATERIAL_FILE_BYTES) {
      toast(`${file.name}: file exceeds the 25 MB limit.`, "info");
      continue;
    }
    onPendingDelta(1);
    try {
      const extracted = await aiAssignmentService.extractCourseMaterial(file);
      onExtracted(extracted);
      if (extracted.truncated || extracted.characters > maxChars) {
        toast(`${file.name} is very long; keep the total under ${maxChars.toLocaleString()} characters.`, "info");
      }
    } catch (err) {
      toast(`${file.name}: ${extractErrorMessage(err, "could not read this file.")}`, "info");
    } finally {
      onPendingDelta(-1);
    }
  }
}

/** Files + pasted text for AI drafting (course material). Nothing is stored until assignment save. */
function useAttachments(maxChars: number, notesHeading: string) {
  const toast = useToast();
  const [materials, setMaterials] = useState<AttachedMaterial[]>([]);
  const [notes, setNotes] = useState("");
  const [extracting, setExtracting] = useState(0);
  const text = combineAttachments(materials, notes, notesHeading);

  const attach = (files: FileList | File[] | null) =>
    extractDroppedMaterialFiles(
      files,
      maxChars,
      toast,
      (extracted) => setMaterials((current) => [...current, { ...extracted, id: crypto.randomUUID() }]),
      (delta) => setExtracting((n) => n + delta)
    );

  return {
    materials,
    remove: (id: string) => setMaterials((current) => current.filter((m) => m.id !== id)),
    notes,
    setNotes,
    extracting,
    attach,
    text,
    maxChars,
    tooLong: text.length > maxChars,
  };
}

type Attachments = ReturnType<typeof useAttachments>;

/** Shared drag-and-drop / file picker box for PDF, DOCX, PPTX, TXT or image files. */
function FileDropZone({
  buttonLabel,
  disabled,
  onFiles,
}: {
  buttonLabel: string;
  disabled: boolean;
  onFiles: (files: FileList | File[] | null) => void;
}) {
  const [dragging, setDragging] = useState(false);
  const [cameraOpen, setCameraOpen] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  return (
    <>
      <div
        className={`material-drop ${dragging ? "drag-active" : ""}`}
        onDragOver={(event: DragEvent<HTMLDivElement>) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event: DragEvent<HTMLDivElement>) => {
          event.preventDefault();
          setDragging(false);
          onFiles(event.dataTransfer.files);
        }}
      >
        <input
          ref={inputRef}
          className="visually-hidden"
          type="file"
          multiple
          accept=".pdf,.docx,.pptx,.txt,.md,.png,.jpg,.jpeg,.webp"
          onChange={(event) => {
            onFiles(event.target.files);
            event.target.value = "";
          }}
        />
        <div style={{ display: "flex", gap: "6px", flexWrap: "wrap", justifyContent: "center" }}>
          <Button variant="secondary" size="sm" disabled={disabled} onClick={() => inputRef.current?.click()}>
            <Paperclip size={13} />
            {buttonLabel}
          </Button>
          <Button variant="secondary" size="sm" disabled={disabled} onClick={() => setCameraOpen(true)}>
            <Camera size={13} />
            Camera
          </Button>
        </div>
        <small>PDF, DOCX, PPTX, TXT or handwritten photo (PNG/JPG/WebP) · up to 25 MB each</small>
      </div>
      <CameraCaptureDialog
        open={cameraOpen}
        onOpenChange={setCameraOpen}
        title={buttonLabel}
        filenamePrefix="document-scan"
        onCapture={(file) => onFiles([file])}
      />
    </>
  );
}

/** Persisted Syllabus / Rulebook field combining drag-and-drop file extraction + editable text. */
function PolicyAttachmentField({
  id,
  label,
  hint,
  buttonLabel,
  placeholder,
  value,
  onChange,
  disabled,
}: {
  id: string;
  label: string;
  hint?: string;
  buttonLabel: string;
  placeholder: string;
  value: string;
  onChange: Dispatch<SetStateAction<string>>;
  disabled: boolean;
}) {
  const toast = useToast();
  const [extracting, setExtracting] = useState(0);
  const [filenames, setFilenames] = useState<string[]>([]);
  const tooLong = value.length > MAX_SYLLABUS_CHARS;

  const attach = (files: FileList | File[] | null) =>
    void extractDroppedMaterialFiles(
      files,
      MAX_SYLLABUS_CHARS,
      toast,
      (res) => {
        onChange((curr) => (curr.trim() ? `${curr.trim()}\n\n${res.text}` : res.text));
        setFilenames((curr) => (curr.includes(res.filename) ? curr : [...curr, res.filename]));
        toast(`Extracted ${label.toLowerCase()} from ${res.filename}.`);
      },
      (delta) => setExtracting((n) => n + delta)
    );

  return (
    <div className="field-block">
      <label htmlFor={id}>{label}</label>
      {hint && <small className="attachment-hint">{hint}</small>}
      <FileDropZone buttonLabel={buttonLabel} disabled={disabled || extracting > 0} onFiles={attach} />
      {(filenames.length > 0 || extracting > 0) && (
        <ul className="material-list">
          {filenames.map((name) => (
            <li className="material-item" key={name}>
              <span className="file-icon">
                <FileText size={14} />
              </span>
              <span className="material-meta">
                <strong title={name}>{name}</strong>
                <small>Added to text below</small>
              </span>
            </li>
          ))}
          {extracting > 0 && (
            <li className="material-item material-loading">
              <span className="button-spinner" />
              Reading {extracting} file{extracting === 1 ? "" : "s"}…
            </li>
          )}
        </ul>
      )}
      <textarea
        id={id}
        className="field-textarea material-notes"
        rows={3}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        placeholder={placeholder}
      />
      {value.length > 0 && (
        <small className={`material-count ${tooLong ? "over-limit" : ""}`}>
          {value.length.toLocaleString()} / {MAX_SYLLABUS_CHARS.toLocaleString()} characters
          {tooLong ? " — too long, shorten the text" : ""}
        </small>
      )}
    </div>
  );
}

/** Drop zone + attached file list + paste box for one AI input. */
function AttachmentField({
  id,
  label,
  hint,
  buttonLabel,
  notesPlaceholder,
  attachments,
  disabled,
}: {
  id: string;
  label: string;
  hint?: string;
  buttonLabel: string;
  notesPlaceholder: string;
  attachments: Attachments;
  disabled: boolean;
}) {
  const { materials, extracting, text, maxChars, tooLong } = attachments;

  return (
    <div className="field-block">
      <label htmlFor={`${id}-notes`}>{label}</label>
      {hint && <small className="attachment-hint">{hint}</small>}
      <FileDropZone
        buttonLabel={buttonLabel}
        disabled={disabled}
        onFiles={(files) => void attachments.attach(files)}
      />

      {(materials.length > 0 || extracting > 0) && (
        <ul className="material-list">
          {materials.map((material) => (
            <li className="material-item" key={material.id}>
              <span className="file-icon">
                <FileText size={14} />
              </span>
              <span className="material-meta">
                <strong title={material.filename}>{material.filename}</strong>
                <small>
                  {material.characters.toLocaleString()} characters
                  {material.pages ? ` · ${material.pages} page${material.pages === 1 ? "" : "s"}` : ""}
                  {material.truncated ? " · truncated" : ""}
                </small>
              </span>
              <button
                className="icon-button"
                aria-label={`Remove ${material.filename}`}
                disabled={disabled}
                onClick={() => attachments.remove(material.id)}
              >
                <X size={13} />
              </button>
            </li>
          ))}
          {extracting > 0 && (
            <li className="material-item material-loading">
              <span className="button-spinner" />
              Reading {extracting} file{extracting === 1 ? "" : "s"}…
            </li>
          )}
        </ul>
      )}

      <textarea
        id={`${id}-notes`}
        className="field-textarea material-notes"
        value={attachments.notes}
        onChange={(event) => attachments.setNotes(event.target.value)}
        placeholder={notesPlaceholder}
      />
      {text.length > 0 && (
        <small className={`material-count ${tooLong ? "over-limit" : ""}`}>
          {text.length.toLocaleString()} / {maxChars.toLocaleString()} characters
          {tooLong ? " — too long, remove a file or shorten the text" : ""}
        </small>
      )}
    </div>
  );
}

/** ISO timestamp -> value for an <input type="datetime-local"> in the browser's timezone. */
function toLocalInputValue(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.valueOf())) return "";
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

export function AssignmentEditor({
  courses: courseList,
  assignments: existingAssignments,
  setAssignments,
}: {
  courses: Course[];
  assignments: Assignment[];
  setAssignments: Dispatch<SetStateAction<Assignment[]>>;
}) {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const { assignmentId } = useParams();
  const { submissions } = useAppState();
  const toast = useToast();
  // Edit mode: the assignment being edited (draft or published), once loaded.
  const [editing, setEditing] = useState<Assignment | null>(null);
  const [loadingExisting, setLoadingExisting] = useState(Boolean(assignmentId));
  const [originalDueAt, setOriginalDueAt] = useState("");
  const [questions, setQuestions] = useState<Question[]>([
    { id: crypto.randomUUID(), prompt: "", type: "Subjective", marks: 5, expectedAnswer: "" },
  ]);
  const [title, setTitle] = useState("");
  const [description, setDescription] = useState("");
  const [dueAt, setDueAt] = useState(() => defaultOneWeekDueAt());
  const [questionMode, setQuestionMode] = useState<"standard" | "programming">("standard");
  const [programmingLanguage, setProgrammingLanguage] = useState("");
  const [allowOutOfNotes, setAllowOutOfNotes] = useState(false);
  const [defaultExtraPolicy, setDefaultExtraPolicy] = useState<"none" | "bonus">("none");
  const [defaultExtraCap, setDefaultExtraCap] = useState(1);
  const [savedSyllabusText, setSavedSyllabusText] = useState("");
  const [savedRulebookText, setSavedRulebookText] = useState("");
  const [difficulty, setDifficulty] = useState("Mixed");
  const [count, setCount] = useState("3");
  const [type, setType] = useState<"Subjective" | "MCQ" | "Mixed">("Mixed");
  const [topic, setTopic] = useState("");
  const [aiTotalMarks, setAiTotalMarks] = useState("20");
  const [generating, setGenerating] = useState(false);
  const [paperFilename, setPaperFilename] = useState("");
  const [paperOcrText, setPaperOcrText] = useState("");
  const [paperOcrWarnings, setPaperOcrWarnings] = useState<string[]>([]);
  const [paperLoadingOcr, setPaperLoadingOcr] = useState(false);
  const [paperCameraOpen, setPaperCameraOpen] = useState(false);
  const [paperParsing, setPaperParsing] = useState(false);
  const paperInputRef = useRef<HTMLInputElement>(null);
  const [saving, setSaving] = useState(false);
  const [courseId, setCourseId] = useState(searchParams.get("courseId") ?? courseList[0]?.id ?? "");
  // Attached while creating the assignment and only used for AI drafting; not stored.
  const courseMaterial = useAttachments(MAX_COURSE_MATERIAL_CHARS, "Teacher notes");
  const extractingCount = courseMaterial.extracting;
  const total = questions.reduce((sum, item) => sum + item.marks, 0);
  // Pictures/PDFs per question: picked here, uploaded/moved/removed when the assignment is saved.
  const questionFiles = useQuestionFiles(assignmentId, questions.map((q) => q.id), !loadingExisting);
  const submissionCount = editing ? submissions.filter((s) => s.assignmentId === editing.id).length : 0;

  useEffect(() => {
    if (!assignmentId) return;
    let cancelled = false;
    setLoadingExisting(true);
    assignmentService
      .getAssignment(assignmentId)
      .then((existing) => {
        if (cancelled) return;
        const localDue = toLocalInputValue(existing.dueAt);
        setEditing(existing);
        setTitle(existing.title);
        setDescription(existing.description);
        setDueAt(localDue);
        setOriginalDueAt(localDue);
        setCourseId(existing.courseId);
        setQuestions(existing.questions.map((q) => ({ ...q, id: crypto.randomUUID() })));
        setQuestionMode(existing.questionMode ?? "standard");
        setProgrammingLanguage(existing.programmingLanguage ?? "");
        setAllowOutOfNotes(Boolean(existing.allowOutOfNotes));
        const bonusQ = existing.questions.find((q) => q.type === "Subjective" && q.extraMarksPolicy === "bonus");
        setDefaultExtraPolicy(bonusQ ? "bonus" : "none");
        setDefaultExtraCap(bonusQ?.extraMarksCap && bonusQ.extraMarksCap > 0 ? bonusQ.extraMarksCap : 1);
        setSavedSyllabusText(existing.syllabusText ?? "");
        setSavedRulebookText(existing.rulebookText ?? "");
      })
      .catch((err) => {
        if (cancelled) return;
        toast(extractErrorMessage(err, "Could not load this assignment."), "info");
        navigate("/app/assignments");
      })
      .finally(() => {
        if (!cancelled) setLoadingExisting(false);
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [assignmentId]);

  const updateQuestion = (id: string, patch: Partial<Question>) =>
    setQuestions((current) => current.map((item) => (item.id === id ? { ...item, ...patch } : item)));

  const applyOutOfNotesPolicyToQuestions = (policy: "none" | "bonus", cap: number) =>
    setQuestions((current) =>
      current.map((item) =>
        item.type === "Subjective"
          ? { ...item, extraMarksPolicy: policy, extraMarksCap: policy === "bonus" ? cap : 0 }
          : item
      )
    );

  const combinedPolicyText = [savedSyllabusText.trim(), savedRulebookText.trim()].filter(Boolean).join("\n\n");

  const handleAiGenerateClick = async () => {
    // With material attached, fall back to the first file's name so a topic isn't mandatory.
    const materialTopic = courseMaterial.materials[0]?.filename.replace(/\.[^.]+$/, "") ?? "";
    const aiTopic = (topic.trim() || title.trim() || materialTopic).slice(0, 300);
    const questionCount = Number(count);
    const targetMarks = Math.floor(Number(aiTotalMarks));
    if (aiTopic.length < 3) {
      toast("Enter a topic (or an assignment title) for the AI to write questions about.", "info");
      return;
    }
    if (!Number.isFinite(targetMarks) || targetMarks < questionCount) {
      toast(`Total marks must be a whole number of at least ${questionCount} (one per question).`, "info");
      return;
    }
    if (extractingCount > 0) {
      toast("Wait for the attached files to finish reading.", "info");
      return;
    }
    if (courseMaterial.tooLong) {
      toast(
        `Course material is too long (${courseMaterial.text.length.toLocaleString()} / ${courseMaterial.maxChars.toLocaleString()} characters). Remove a file or shorten the pasted text.`,
        "info"
      );
      return;
    }

    setGenerating(true);
    try {
      const draft = await aiAssignmentService.generateDraft({
        topic: aiTopic,
        instructions: description.trim() || undefined,
        questionCount,
        questionFormat: type.toLowerCase() as "mixed" | "subjective" | "mcq",
        difficulty: difficulty.toLowerCase() as "easy" | "medium" | "hard" | "mixed",
        totalMarks: targetMarks,
        courseMaterial: courseMaterial.text || undefined,
        syllabus: combinedPolicyText || undefined,
      });
      // Replace the editor's blank starter question(s); otherwise append to the teacher's work.
      const editorIsBlank = questions.every((q) => !q.prompt.trim() && !q.expectedAnswer.trim());
      setQuestions((current) => (editorIsBlank ? draft.questions : [...current, ...draft.questions]));
      if (!title.trim()) setTitle(draft.title);
      if (!description.trim() && draft.instructions) setDescription(draft.instructions);
      toast(
        `Added ${draft.questions.length} AI-drafted question${draft.questions.length === 1 ? "" : "s"}. ` +
          (draft.groundedInCourseMaterials
            ? "They are based on your attached course material"
            : "They are based on the topic only (no course material attached)") +
          (combinedPolicyText ? " and follow your syllabus / rulebook." : ".") +
          " Review them before saving."
      );
    } catch (err) {
      toast(extractErrorMessage(err, "AI generation failed. Try again."), "info");
    } finally {
      setGenerating(false);
    }
  };

  const applyDraftQuestions = (draft: Awaited<ReturnType<typeof aiAssignmentService.generateDraft>>, label: string) => {
    const editorIsBlank = questions.every((q) => !q.prompt.trim() && !q.expectedAnswer.trim());
    setQuestions((current) => (editorIsBlank ? draft.questions : [...current, ...draft.questions]));
    if (!title.trim()) setTitle(draft.title);
    if (!description.trim() && draft.instructions) setDescription(draft.instructions);
    toast(
      `Added ${draft.questions.length} ${label} question${draft.questions.length === 1 ? "" : "s"}. Review marks and answer keys before saving.`
    );
  };

  const handleQuestionPaperUpload = async (files: FileList | File[] | null) => {
    const file = files?.[0];
    if (!file) return;
    setPaperLoadingOcr(true);
    setPaperOcrWarnings([]);
    try {
      const res = await aiAssignmentService.ocrQuestionPaper(file);
      setPaperFilename(res.filename);
      setPaperOcrText(res.raw_text);
      const pageWarnings = res.pages.flatMap((p) => p.warnings.map((w) => `Page ${p.page_number}: ${w}`));
      setPaperOcrWarnings([...(res.warnings ?? []), ...pageWarnings]);
      toast("Question paper OCR complete. Review or edit any misread text before extracting questions.");
    } catch (err) {
      toast(extractErrorMessage(err, "Could not run OCR on the uploaded question paper."), "info");
    } finally {
      setPaperLoadingOcr(false);
      if (paperInputRef.current) paperInputRef.current.value = "";
    }
  };

  const handleParseQuestionPaper = async () => {
    if (paperOcrText.trim().length < 10) {
      toast("Upload a question paper or enter its OCR text first.", "info");
      return;
    }
    if (extractingCount > 0) {
      toast("Wait for attached notes/syllabus files to finish reading.", "info");
      return;
    }
    const targetMarks = Math.floor(Number(aiTotalMarks));
    setPaperParsing(true);
    try {
      const draft = await aiAssignmentService.parseQuestionPaper({
        paperText: paperOcrText,
        totalMarks: Number.isFinite(targetMarks) && targetMarks > 0 ? targetMarks : undefined,
        title: title.trim() || paperFilename.replace(/\.[^.]+$/, "") || undefined,
        courseMaterial: courseMaterial.text || undefined,
        syllabus: combinedPolicyText || undefined,
        teacherInstructions: description.trim() || undefined,
      });
      applyDraftQuestions(draft, "parsed");
    } catch (err) {
      toast(extractErrorMessage(err, "Could not extract questions from OCR text."), "info");
    } finally {
      setPaperParsing(false);
    }
  };

  const saveAssignment = async (state: Assignment["state"]) => {
    const cleanTitle = title.trim();
    if (!cleanTitle) {
      toast("Add an assignment title before saving.", "info");
      return;
    }
    // Students only see published assignments from courses they're enrolled in, so an
    // assignment without a course would be invisible to every student.
    const selectedCourseId = courseId || courseList[0]?.id;
    if (!editing && !selectedCourseId) {
      toast("Create a course first (Courses page) and enroll your students; assignments must belong to a course.", "info");
      return;
    }
    if (!questions.length || questions.some((q) => !q.prompt.trim()) || total <= 0) {
      toast("Add question prompts and valid marks before saving.", "info");
      return;
    }
    const deadline = new Date(dueAt);
    if (Number.isNaN(deadline.valueOf())) {
      toast("Choose a valid due date before saving.", "info");
      return;
    }

    setSaving(true);
    if (editing) {
      try {
        let saved = await assignmentService.updateAssignment(editing.id, {
          title: cleanTitle,
          description: description.trim(),
          // Only send the deadline if it changed, so overdue assignments stay editable.
          dueAt: dueAt !== originalDueAt ? deadline.toISOString() : undefined,
          totalMarks: total,
          questions: questions.map((q) => ({ ...q, prompt: q.prompt.trim() })),
          syllabusText: savedSyllabusText.trim() || null,
          rulebookText: savedRulebookText.trim() || null,
          questionMode,
          programmingLanguage: questionMode === "programming" ? programmingLanguage.trim() || null : null,
          allowOutOfNotes,
        });
        if (state === "Published" && saved.state !== "Published") {
          saved = await assignmentService.publishAssignment(saved.id);
        }
        const fileFailures = await questionFiles.sync(saved.id, questions.map((q) => q.id));
        if (fileFailures) toast(`${fileFailures} attached file(s) could not be saved. Open the assignment to retry.`, "info");
        setAssignments((current) => current.map((item) => (item.id === saved.id ? saved : item)));
        toast(
          editing.state === "Published"
            ? "Changes saved. Students now see the updated assignment."
            : state === "Published"
            ? "Assignment updated and published to students."
            : "Draft updated."
        );
        navigate("/app/assignments");
      } catch (err) {
        toast(extractErrorMessage(err, "Could not save changes. Check all fields and try again."), "info");
      } finally {
        setSaving(false);
      }
      return;
    }
    try {
      let created = await assignmentService.createAssignment({
        courseId: selectedCourseId,
        title: cleanTitle,
        description: description.trim(),
        dueAt: deadline.toISOString(),
        totalMarks: total,
        questions: questions.map((q) => ({ ...q, prompt: q.prompt.trim() })),
        syllabusText: savedSyllabusText.trim() || null,
        rulebookText: savedRulebookText.trim() || null,
        questionMode,
        programmingLanguage: questionMode === "programming" ? programmingLanguage.trim() || null : null,
        allowOutOfNotes,
      });

      if (state === "Published") {
        created = await assignmentService.publishAssignment(created.id);
      }
      const fileFailures = await questionFiles.sync(created.id, questions.map((q) => q.id));
      if (fileFailures) toast(`${fileFailures} attached file(s) could not be saved. Open the assignment to retry.`, "info");
      setAssignments((current) => [created, ...current]);
      toast(
        state === "Published"
          ? "Assignment created and published to students successfully!"
          : "Assignment draft saved successfully."
      );
      navigate("/app/assignments");
    } catch (err) {
      toast(extractErrorMessage(err, "Could not save assignment. Check all fields and try again."), "info");
    } finally {
      setSaving(false);
    }
  };

  if (loadingExisting) {
    return (
      <Panel className="empty-state" style={{ padding: "3rem 1.5rem", textAlign: "center", color: "#5C6E61" }}>
        <span className="button-spinner" /> Loading assignment…
      </Panel>
    );
  }

  const editingPublished = editing?.state === "Published";

  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">{editing ? "ASSIGNMENT EDITOR" : "ASSIGNMENT CREATION CONSOLE"}</div>
          <h1>
            {editing ? "Edit assignment" : "Create assignment"}{" "}
            {editing && <StatusBadge status={editing.state} />}
          </h1>
          <p className="page-subtitle">
            {editingPublished
              ? "This assignment is live. Changes to details, due date and questions apply to students as soon as you save."
              : editing
              ? "Update this draft, then save it or publish it to students."
              : "Give your class a clear, thoughtful next step with structured questions and rubrics."}
          </p>
        </div>
        <div className="heading-actions">
          {editing && (
            <Button variant="secondary" disabled={saving} onClick={() => navigate("/app/assignments")}>
              Cancel
            </Button>
          )}
          {editingPublished ? (
            <Button disabled={saving} onClick={() => saveAssignment("Published")}>
              <Save size={15} />
              Save changes
            </Button>
          ) : (
            <>
              <Button variant="secondary" disabled={saving} onClick={() => saveAssignment("Draft")}>
                <FileText size={15} />
                Save draft
              </Button>
              <Button disabled={saving} onClick={() => saveAssignment("Published")}>
                <Upload size={15} />
                {editing ? "Save & publish" : "Publish assignment"}
              </Button>
            </>
          )}
        </div>
      </div>

      {submissionCount > 0 && (
        <IntegrationNotice
          tone="warning"
          title={`${submissionCount} submission${submissionCount === 1 ? " has" : "s have"} already been made`}
          description={
            "Edits apply to everyone, including students who already submitted. Their existing answers are kept, " +
            "so prefer editing a question over removing it — removing a question students have answered is refused."
          }
        />
      )}

      <div className="editor-layout">
        <div className="editor-main">
          <Panel className="editor-card">
            <div className="section-heading">
              <div>
                <h2>Assignment details</h2>
                <p>Basic information displayed to students</p>
              </div>
            </div>
            <div className="field-block">
              <label htmlFor="assignment-title">Assignment title</label>
              <input
                id="assignment-title"
                className="field-input"
                value={title}
                onChange={(event) => setTitle(event.target.value)}
                placeholder="e.g. Algorithms & Complexity — Problem Set 03"
              />
            </div>
            <div className="field-block">
              <label htmlFor="assignment-description">Description & instructions for students</label>
              <textarea
                id="assignment-description"
                className="field-textarea"
                value={description}
                onChange={(event) => setDescription(event.target.value)}
                placeholder="Set the context and let students know the topics covered, permitted resources, and expectations..."
              />
            </div>
          </Panel>

          <Panel className="editor-card">
            <div className="section-heading">
              <div>
                <h2>Questions</h2>
                <p>{`${questions.length} questions · ${total} marks total`}</p>
              </div>
            </div>
            <div className="question-list">
              {questions.map((question, index) => (
                <QuestionEditor
                  key={question.id}
                  question={question}
                  index={index}
                  onChange={(patch) => updateQuestion(question.id, patch)}
                  onDelete={() => setQuestions((current) => current.filter((item) => item.id !== question.id))}
                  files={<QuestionFilesField questionKey={question.id} files={questionFiles} />}
                  allowOutOfNotes={allowOutOfNotes}
                  onMove={() =>
                    setQuestions((current) => {
                      if (!index) return current;
                      const next = [...current];
                      [next[index - 1], next[index]] = [next[index], next[index - 1]];
                      return next;
                    })
                  }
                />
              ))}
            </div>
            <Button
              className="add-question-button"
              variant="secondary"
              onClick={() =>
                setQuestions((current) => [
                  ...current,
                  {
                    id: crypto.randomUUID(),
                    prompt: "",
                    type: "Subjective",
                    marks: 5,
                    expectedAnswer: "",
                    extraMarksPolicy: allowOutOfNotes ? defaultExtraPolicy : "none",
                    extraMarksCap: allowOutOfNotes && defaultExtraPolicy === "bonus" ? defaultExtraCap : 0,
                  },
                ])
              }
            >
              <Plus size={14} />
              Add a question
            </Button>
          </Panel>
        </div>

        <aside className="editor-side">
          <Panel className="ai-panel">
            <div className="ai-title">
              <span className="feature-symbol">
                <Sparkles size={15} />
              </span>
              <div>
                <strong>Generate with AI</strong>
                <small>Assisted drafting engine</small>
              </div>
            </div>

            <p className="modal-description">
              Drafts questions, model answers and rubrics with AI. Attach the course material for this
              assignment so questions are based on it; without it, questions come from the topic alone. Add a
              syllabus or rulebook to keep questions in scope and following your rules. Files are only read for
              drafting; nothing is saved until you save the assignment.
            </p>

            <AttachmentField
              id="ai-material"
              label="Course material"
              buttonLabel="Attach notes, slides or readings"
              notesPlaceholder="…or paste course notes / key points here (optional)"
              attachments={courseMaterial}
              disabled={generating}
            />

            <div className="field-block">
              <label htmlFor="ai-topic">Topic</label>
              <input
                id="ai-topic"
                className="field-input"
                value={topic}
                onChange={(event) => setTopic(event.target.value)}
                placeholder={title.trim() || "e.g. Newton's laws of motion"}
                maxLength={300}
              />
            </div>

            <div className="field-block">
              <label>Target difficulty</label>
              <div className="difficulty-options">
                {["Easy", "Medium", "Hard", "Mixed"].map((item) => (
                  <button
                    key={item}
                    type="button"
                    className={difficulty === item ? "active" : ""}
                    onClick={() => setDifficulty(item)}
                  >
                    {item}
                  </button>
                ))}
              </div>
            </div>
            <div className="field-block">
              <label htmlFor="question-count">Question count</label>
              <select
                id="question-count"
                className="field-select"
                value={count}
                onChange={(event) => setCount(event.target.value)}
              >
                {["3", "5", "8"].map((item) => (
                  <option key={item} value={item}>
                    {item} questions
                  </option>
                ))}
              </select>
            </div>
            <div className="field-block">
              <label htmlFor="question-type">Question format</label>
              <select
                id="question-type"
                className="field-select"
                value={type}
                onChange={(event) => setType(event.target.value as typeof type)}
              >
                <option value="Mixed">Mix of subjective & MCQ</option>
                <option value="Subjective">Subjective only</option>
                <option value="MCQ">MCQ only</option>
              </select>
            </div>
            <div className="field-block">
              <label htmlFor="ai-total-marks">Total marks to distribute</label>
              <input
                id="ai-total-marks"
                className="field-input"
                type="number"
                min={1}
                step={1}
                value={aiTotalMarks}
                onChange={(event) => setAiTotalMarks(event.target.value)}
              />
            </div>
            <Button
              className="full-button"
              variant="secondary"
              disabled={generating || saving || extractingCount > 0}
              onClick={() => void handleAiGenerateClick()}
            >
              {generating ? (
                <>
                  <span className="button-spinner" />
                  Generating… (up to a minute)
                </>
              ) : (
                "Generate question prompts"
              )}
            </Button>

            <hr style={{ border: "none", borderTop: "1px solid #E7EBE3", margin: "18px 0" }} />

            <div className="section-heading" style={{ marginBottom: "8px" }}>
              <div>
                <h2 style={{ fontSize: "15px" }}>Upload Question Paper (PDF / Photo)</h2>
                <p>Run OCR on an existing paper or photo, fix any OCR typos, then extract questions &amp; answer keys.</p>
              </div>
              <Badge tone="sage">OCR</Badge>
            </div>
            <input
              ref={paperInputRef}
              type="file"
              accept=".pdf,.png,.jpg,.jpeg,.webp"
              style={{ display: "none" }}
              onChange={(e) => void handleQuestionPaperUpload(e.target.files)}
            />
            <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", marginBottom: "10px" }}>
              <Button
                variant="secondary"
                disabled={paperLoadingOcr || paperParsing || saving}
                onClick={() => paperInputRef.current?.click()}
              >
                <Upload size={14} />
                {paperLoadingOcr ? "Running OCR…" : paperFilename ? `Re-upload (${paperFilename})` : "Upload question paper"}
              </Button>
              <Button
                variant="secondary"
                disabled={paperLoadingOcr || paperParsing || saving}
                onClick={() => setPaperCameraOpen(true)}
              >
                <Camera size={14} />
                Take photo
              </Button>
              {paperOcrText && (
                <Button
                  disabled={paperParsing || paperLoadingOcr || saving}
                  onClick={() => void handleParseQuestionPaper()}
                >
                  <Sparkles size={14} />
                  {paperParsing ? "Extracting questions…" : "Extract questions into editor"}
                </Button>
              )}
            </div>
            {paperOcrWarnings.length > 0 && (
              <div style={{ fontSize: "11px", color: "#8B5E1A", marginBottom: "8px" }}>
                {paperOcrWarnings.map((w, i) => (
                  <p key={i} style={{ margin: "2px 0" }}>• {w}</p>
                ))}
              </div>
            )}
            {paperOcrText && (
              <div className="field-block" style={{ marginTop: "6px" }}>
                <label htmlFor="paper-ocr-review">Detected question paper text (editable)</label>
                <textarea
                  id="paper-ocr-review"
                  rows={8}
                  value={paperOcrText}
                  onChange={(e) => setPaperOcrText(e.target.value)}
                  style={{ width: "100%", fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace", fontSize: "12px" }}
                />
              </div>
            )}
            <CameraCaptureDialog
              open={paperCameraOpen}
              onOpenChange={setPaperCameraOpen}
              title="Capture question paper"
              description="Take a clear photo of the printed or handwritten question paper to run OCR."
              filenamePrefix="question-paper"
              onCapture={(file) => void handleQuestionPaperUpload([file])}
            />
          </Panel>

          <Panel className="editor-card">
            <div className="section-heading">
              <div>
                <h2>Assignment settings</h2>
              </div>
            </div>
            <div className="field-block">
              <label htmlFor="course-select">Course</label>
              <select
                id="course-select"
                className="field-select"
                value={courseId || courseList[0]?.id || ""}
                onChange={(event) => setCourseId(event.target.value)}
                disabled={Boolean(editing)}
                title={editing ? "An assignment's course can't be changed after it is created." : undefined}
              >
                {courseList.map((course) => (
                  <option value={course.id} key={course.id}>
                    {course.name} · {course.code}
                  </option>
                ))}
                {!courseList.length && <option value="">No courses created yet</option>}
              </select>
            </div>
            <div className="field-block">
              <label htmlFor="due-date">Due date</label>
              <input
                id="due-date"
                className="field-input"
                type="datetime-local"
                value={dueAt}
                onChange={(event) => setDueAt(event.target.value)}
              />
            </div>
            <div className="field-block">
              <label htmlFor="total-marks">Total marks</label>
              <input
                id="total-marks"
                className="field-input"
                type="number"
                value={total}
                readOnly
              />
            </div>

            <div className="field-block">
              <label htmlFor="question-mode">Assignment mode</label>
              <select
                id="question-mode"
                className="field-select"
                value={questionMode}
                onChange={(event) => setQuestionMode(event.target.value as "standard" | "programming")}
              >
                <option value="standard">Standard (theory / short / MCQ)</option>
                <option value="programming">Programming (handwritten on-paper code)</option>
              </select>
              {questionMode === "programming" && (
                <div style={{ marginTop: "8px" }}>
                  <input
                    className="field-input"
                    value={programmingLanguage}
                    onChange={(event) => setProgrammingLanguage(event.target.value)}
                    placeholder="Language hint (e.g. Python, C++, Java — optional)"
                    maxLength={60}
                  />
                  <small style={{ color: "#5C6E61", display: "block", marginTop: "4px" }}>
                    AI grading checks logic &amp; flow while ignoring handwritten indentation and capitalization differences.
                  </small>
                </div>
              )}
            </div>

            <div className="field-block">
              <label style={{ display: "flex", alignItems: "center", gap: "8px", cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={allowOutOfNotes}
                  onChange={(event) => {
                    const enabled = event.target.checked;
                    setAllowOutOfNotes(enabled);
                    if (!enabled) applyOutOfNotesPolicyToQuestions("none", 0);
                  }}
                />
                <span>Check answers out of notes on web</span>
              </label>
              <small style={{ color: "#5C6E61", display: "block", marginTop: "4px" }}>
                When students answer using valid concepts beyond class notes, verify on web and award up to your chosen extra marks cap (or 0).
              </small>
              {allowOutOfNotes && (
                <div
                  style={{
                    marginTop: "10px",
                    padding: "10px 12px",
                    borderRadius: "10px",
                    background: "#F5F7F2",
                    border: "1px solid #E3E8DC",
                    display: "grid",
                    gap: "8px",
                  }}
                >
                  <div className="field-block" style={{ margin: 0 }}>
                    <label htmlFor="default-extra-policy" style={{ fontSize: "12px" }}>
                      Extra marks for valid out-of-notes answers
                    </label>
                    <select
                      id="default-extra-policy"
                      className="field-select"
                      value={defaultExtraPolicy}
                      onChange={(event) => {
                        const policy = event.target.value as "none" | "bonus";
                        const nextCap = policy === "bonus" ? (defaultExtraCap > 0 ? defaultExtraCap : 1) : 0;
                        setDefaultExtraPolicy(policy);
                        if (policy === "bonus" && defaultExtraCap <= 0) setDefaultExtraCap(1);
                        applyOutOfNotesPolicyToQuestions(policy, nextCap);
                      }}
                    >
                      <option value="none">No extra marks (0 bonus)</option>
                      <option value="bonus">Allow bonus up to extra marks cap</option>
                    </select>
                  </div>
                  {defaultExtraPolicy === "bonus" && (
                    <div className="field-block" style={{ margin: 0 }}>
                      <label htmlFor="default-extra-cap" style={{ fontSize: "12px" }}>
                        Extra marks cap (per subjective question)
                      </label>
                      <input
                        id="default-extra-cap"
                        className="field-input"
                        type="number"
                        min={0}
                        max={50}
                        step={0.5}
                        value={defaultExtraCap}
                        onChange={(event) => {
                          const cap = Math.max(0, Number(event.target.value) || 0);
                          setDefaultExtraCap(cap);
                          applyOutOfNotesPolicyToQuestions("bonus", cap);
                        }}
                      />
                    </div>
                  )}
                  <small style={{ color: "#5C6E61", fontSize: "11px" }}>
                    Applies to all subjective questions (you can also override each question individually on the left).
                  </small>
                </div>
              )}
            </div>

            <hr style={{ border: "none", borderTop: "1px solid #E7EBE3", margin: "14px 0" }} />

            <div className="section-heading" style={{ marginBottom: "8px" }}>
              <div>
                <h2 style={{ fontSize: "14px" }}>Teacher-only Syllabus &amp; Rulebook</h2>
                <p style={{ fontSize: "12px" }}>
                  Used for AI drafting, rubric generation &amp; grading, and stored with the assignment. Never shown to students.
                </p>
              </div>
              <Badge tone="gold">Teacher only</Badge>
            </div>

            {existingAssignments.some((a) => a.id !== editing?.id && (a.syllabusText || a.rulebookText)) && (
              <div className="field-block">
                <label htmlFor="copy-policy-select">Copy from previous assignment</label>
                <select
                  id="copy-policy-select"
                  className="field-select"
                  defaultValue=""
                  onChange={(event) => {
                    const source = existingAssignments.find((a) => a.id === event.target.value);
                    if (!source) return;
                    if (source.syllabusText) setSavedSyllabusText(source.syllabusText);
                    if (source.rulebookText) setSavedRulebookText(source.rulebookText);
                    toast(`Copied syllabus/rulebook from "${source.title}".`);
                    event.target.value = "";
                  }}
                >
                  <option value="">Select a previous assignment…</option>
                  {existingAssignments
                    .filter((a) => a.id !== editing?.id && (a.syllabusText || a.rulebookText))
                    .map((a) => (
                      <option key={a.id} value={a.id}>
                        {a.title} ({a.syllabusText ? "Syllabus" : ""}{a.syllabusText && a.rulebookText ? " + " : ""}{a.rulebookText ? "Rulebook" : ""})
                      </option>
                    ))}
                </select>
              </div>
            )}

            <PolicyAttachmentField
              id="teacher-syllabus-text"
              label="Syllabus scope"
              hint="Topics & curriculum boundaries; questions and grading stay within this scope."
              buttonLabel="Attach syllabus file"
              placeholder="…or paste syllabus topics here (typed, PDF, or handwritten photo)."
              value={savedSyllabusText}
              onChange={setSavedSyllabusText}
              disabled={saving || generating}
            />

            <PolicyAttachmentField
              id="teacher-rulebook-text"
              label="Grading rulebook"
              hint="Mandatory marking rules, allowed methods, partial-credit constraints, required steps, or deductions."
              buttonLabel="Attach rulebook file"
              placeholder="…or paste marking rules here (typed, PDF, or handwritten photo)."
              value={savedRulebookText}
              onChange={setSavedRulebookText}
              disabled={saving || generating}
            />
          </Panel>
        </aside>
      </div>
    </>
  );
}
