import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { ArrowLeft, BookOpen, MessageCircle, Pencil, Plus, Trash2, TrendingUp, Upload, UserPlus, X } from "lucide-react";
import { useAppState } from "../../App";
import { Button, Panel, StatusBadge, useToast } from "../../components/ui";
import { formatDate } from "../../lib/utils";
import { courseService, extractErrorMessage, type EnrolledStudentResponse } from "../../services/api";
import type { Course } from "../../types/models";
import { StudentPerformanceDialog } from "./StudentPerformance";
import { clearStudentNameCache } from "../../lib/useStudentNames";

function StudentsPanel({ courseId, onCountChange }: { courseId: string; onCountChange: (count: number) => void }) {
  const toast = useToast();
  const [students, setStudents] = useState<EnrolledStudentResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [email, setEmail] = useState("");
  const [busy, setBusy] = useState(false);
  // Student whose assignment-by-assignment performance chart is open.
  const [performanceFor, setPerformanceFor] = useState<{ id: string; name: string } | null>(null);

  const load = useCallback(async () => {
    try {
      const roster = await courseService.getStudents(courseId);
      setStudents(roster);
      onCountChange(roster.length);
    } catch (err) {
      toast(extractErrorMessage(err, "Could not load the student roster."), "info");
    } finally {
      setLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [courseId]);

  useEffect(() => {
    void load();
  }, [load]);

  const enroll = async (event: FormEvent) => {
    event.preventDefault();
    if (!email.trim()) return;
    setBusy(true);
    try {
      await courseService.enrollStudentByEmail(courseId, email);
      clearStudentNameCache();
      toast(`Enrolled ${email.trim()}. They can now see this course's published assignments.`);
      setEmail("");
      await load();
    } catch (err) {
      toast(extractErrorMessage(err, "Could not enroll that student."), "info");
    } finally {
      setBusy(false);
    }
  };

  const remove = async (student: EnrolledStudentResponse) => {
    const label = student.email || student.name || "this student";
    if (!window.confirm(`Remove ${label} from this course? They will stop seeing its assignments.`)) return;
    try {
      await courseService.removeStudent(courseId, student.student_id);
      clearStudentNameCache();
      toast(`Removed ${label}.`, "info");
      await load();
    } catch (err) {
      toast(extractErrorMessage(err, "Could not remove that student."), "info");
    }
  };

  return (
    <Panel className="recent-card">
      <div className="section-heading">
        <div>
          <h2>Students</h2>
          <p>Enrolled students see this course's published assignments</p>
        </div>
      </div>
      <form className="field-block" onSubmit={enroll}>
        <label htmlFor="enroll-email">Enroll by email</label>
        <input
          id="enroll-email"
          className="field-input"
          type="email"
          placeholder="student@school.edu"
          value={email}
          onChange={(event) => setEmail(event.target.value)}
          required
        />
        <Button className="full-button" disabled={busy || !email.trim()} style={{ marginTop: 8 }}>
          <UserPlus size={14} />
          {busy ? "Enrolling…" : "Enroll student"}
        </Button>
      </form>
      {loading ? (
        <p style={{ color: "#5C6E61" }}>Loading roster…</p>
      ) : students.length ? (
        <ul style={{ listStyle: "none", padding: 0, margin: 0 }}>
          {students.map((student) => (
            <li
              key={student.student_id}
              style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, padding: "8px 0", borderTop: "1px solid rgba(0,0,0,.06)" }}
            >
              <span style={{ minWidth: 0 }}>
                <strong style={{ display: "block" }}>{student.name || student.email || "Student"}</strong>
                <small style={{ color: "#5C6E61", overflowWrap: "anywhere" }}>
                  {student.email || `ID ${student.student_id.slice(0, 8)}…`}
                </small>
              </span>
              <span style={{ display: "flex", flex: "0 0 auto" }}>
                <button
                  type="button"
                  className="icon-button"
                  aria-label={`Performance of ${student.name || student.email || "student"}`}
                  title="Performance"
                  onClick={() =>
                    setPerformanceFor({ id: student.student_id, name: student.name || student.email || "Student" })
                  }
                >
                  <TrendingUp size={14} />
                </button>
                <Link
                  className="icon-button"
                  to={`/app/messages?course=${courseId}&student=${student.student_id}`}
                  aria-label={`Message ${student.name || student.email || "student"}`}
                  title="Message"
                >
                  <MessageCircle size={14} />
                </Link>
                <button
                  type="button"
                  className="icon-button"
                  aria-label={`Remove ${student.email || student.name || "student"}`}
                  onClick={() => void remove(student)}
                >
                  <X size={14} />
                </button>
              </span>
            </li>
          ))}
        </ul>
      ) : (
        <p style={{ color: "#5C6E61" }}>No students enrolled yet.</p>
      )}
      <StudentPerformanceDialog courseId={courseId} student={performanceFor} onClose={() => setPerformanceFor(null)} />
    </Panel>
  );
}

function MaterialsPanel({ courseId }: { courseId: string }) {
  const toast = useToast();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [materials, setMaterials] = useState<
    Array<{ material_id: string; filename: string; pages?: number; chunks?: number; indexed_at?: string }>
  >([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await courseService.listMaterials(courseId);
      setMaterials(res.materials ?? []);
    } catch (err) {
      setError(extractErrorMessage(err, "Could not load indexed course materials."));
    } finally {
      setLoading(false);
    }
  }, [courseId]);

  useEffect(() => {
    void load();
  }, [load]);

  const handleUpload = async (file: File | undefined) => {
    if (!file) return;
    setUploading(true);
    setError("");
    try {
      const res = await courseService.uploadMaterial(courseId, file);
      toast(
        res.duplicate
          ? `${file.name} is already indexed for this course.`
          : `Indexed ${file.name} (${res.chunks_indexed ?? 0} passages) for AI drafting & grading.`
      );
      await load();
    } catch (err) {
      const msg = extractErrorMessage(err, "Could not index this material.");
      setError(msg);
      toast(msg, "info");
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleDelete = async (materialId: string, filename: string) => {
    setDeletingId(materialId);
    try {
      await courseService.deleteMaterial(courseId, materialId);
      setMaterials((curr) => curr.filter((m) => m.material_id !== materialId));
      toast(`Removed ${filename} from course RAG index.`);
    } catch (err) {
      toast(extractErrorMessage(err, "Could not remove material."), "info");
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <Panel style={{ padding: "20px", marginTop: "20px" }}>
      <div className="section-heading">
        <div>
          <h2>Course Notes &amp; Reference Materials (RAG)</h2>
          <p>Upload typed PDF/DOCX/PPTX/TXT or handwritten notes (scanned PDF, PNG, JPG, WebP) so AI drafting &amp; grading cite this course&apos;s notes.</p>
        </div>
        <div>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,.pptx,.txt,.md,.png,.jpg,.jpeg,.webp"
            style={{ display: "none" }}
            onChange={(e) => void handleUpload(e.target.files?.[0])}
          />
          <Button variant="secondary" disabled={uploading} onClick={() => fileInputRef.current?.click()}>
            <Upload size={14} />
            {uploading ? "Indexing (OCR / embeddings)…" : "Upload course notes"}
          </Button>
        </div>
      </div>

      {error && <p role="alert" className="answer-check-error">{error}</p>}

      {loading ? (
        <p style={{ color: "#5C6E61", fontSize: "13px" }}>Loading course materials…</p>
      ) : materials.length === 0 ? (
        <div style={{ padding: "18px 0", color: "#5C6E61", fontSize: "13px", display: "flex", alignItems: "center", gap: "8px" }}>
          <BookOpen size={16} />
          No course notes indexed yet. Upload lecture notes or handwritten sheets above.
        </div>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Filename</th>
                <th>Pages</th>
                <th>Indexed chunks</th>
                <th>Indexed at</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {materials.map((m) => (
                <tr key={m.material_id}>
                  <td><strong>{m.filename}</strong></td>
                  <td>{m.pages ?? "—"}</td>
                  <td>{m.chunks ?? 0}</td>
                  <td>{m.indexed_at ? formatDate(m.indexed_at) : "—"}</td>
                  <td>
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={deletingId === m.material_id}
                      onClick={() => void handleDelete(m.material_id, m.filename)}
                    >
                      <Trash2 size={13} />
                      {deletingId === m.material_id ? "Removing…" : "Remove"}
                    </Button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}

export function CourseDetailPage({ courses: courseList }: { courses: Course[] }) {
  const { assignments: assignmentList, submissions, setCourses } = useAppState();
  const { courseId } = useParams();
  const navigate = useNavigate();
  const toast = useToast();
  const course = courseList.find((item) => item.id === courseId);
  const [editingCourse, setEditingCourse] = useState(false);
  const [courseName, setCourseName] = useState("");
  const [courseDescription, setCourseDescription] = useState("");
  const [savingCourse, setSavingCourse] = useState(false);

  if (!course) {
    return (
      <div style={{ padding: "4rem", textAlign: "center" }}>
        <h2>Course not found</h2>
        <p style={{ margin: "1rem 0", color: "#5C6E61" }}>
          The requested course could not be located in this workspace.
        </p>
        <Button variant="secondary" onClick={() => navigate("/app/courses")}>
          <ArrowLeft size={14} />
          Back to Courses
        </Button>
      </div>
    );
  }

  const courseAssignments = assignmentList.filter((item) => item.courseId === course.id);
  const assignmentById = new Map(courseAssignments.map((a) => [a.id, a]));
  const publishedCourseSubs = submissions.filter(
    (s) => s.state === "Published" && assignmentById.has(s.assignmentId) && s.grading
  );
  const averagePercent =
    publishedCourseSubs.length > 0
      ? Math.round(
          publishedCourseSubs.reduce((sum, s) => {
            const max = assignmentById.get(s.assignmentId)?.totalMarks || 100;
            const score = s.grading?.suggestedScore ?? 0;
            return sum + (max > 0 ? (score / max) * 100 : 0);
          }, 0) / publishedCourseSubs.length
        )
      : null;

  const updateStudentCount = (count: number) =>
    setCourses((current) =>
      current.map((item) => (item.id === course.id && item.students !== count ? { ...item, students: count } : item))
    );

  const startEditCourse = () => {
    setCourseName(course.name);
    setCourseDescription("");
    setEditingCourse(true);
  };

  const saveCourseEdit = async (event: FormEvent) => {
    event.preventDefault();
    const trimmed = courseName.trim();
    if (!trimmed) {
      toast("Course name cannot be empty.", "info");
      return;
    }
    setSavingCourse(true);
    try {
      const updated = await courseService.updateCourse(course.id, {
        name: trimmed,
        ...(courseDescription.trim() ? { description: courseDescription.trim() } : {}),
      });
      setCourses((current) =>
        current.map((item) => (item.id === course.id ? { ...item, name: updated.name } : item))
      );
      setEditingCourse(false);
      toast("Course details updated.", "success");
    } catch (error) {
      toast(extractErrorMessage(error, "Could not update course details."), "info");
    } finally {
      setSavingCourse(false);
    }
  };

  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">COURSE DETAILS</div>
          <h1>{course.name}</h1>
          <p className="page-subtitle">
            {course.code} · {course.instructor}
          </p>
        </div>
        <div className="heading-actions">
          <Button variant="secondary" onClick={startEditCourse}>
            <Pencil size={14} />
            Edit course
          </Button>
          <Button onClick={() => navigate(`/app/assignment/new?courseId=${encodeURIComponent(course.id)}`)}>
            <Plus size={15} />
            Create assignment
          </Button>
        </div>
      </div>

      {editingCourse && (
        <Panel className="editor-card" style={{ marginBottom: "1rem" }}>
          <form onSubmit={saveCourseEdit}>
            <div className="section-heading">
              <div>
                <h2>Edit course details</h2>
                <p>Update the course title or description shown to students.</p>
              </div>
            </div>
            <div style={{ display: "grid", gap: "12px", maxWidth: "560px" }}>
              <div className="field-block">
                <label htmlFor="edit-course-name">Course name</label>
                <input
                  id="edit-course-name"
                  className="field-input"
                  value={courseName}
                  onChange={(e) => setCourseName(e.target.value)}
                  required
                />
              </div>
              <div className="field-block">
                <label htmlFor="edit-course-desc">Description (optional)</label>
                <input
                  id="edit-course-desc"
                  className="field-input"
                  value={courseDescription}
                  onChange={(e) => setCourseDescription(e.target.value)}
                  placeholder="Optional course description"
                />
              </div>
              <div style={{ display: "flex", gap: "8px" }}>
                <Button type="submit" size="sm" disabled={savingCourse}>
                  {savingCourse ? "Saving…" : "Save changes"}
                </Button>
                <Button type="button" variant="secondary" size="sm" onClick={() => setEditingCourse(false)}>
                  Cancel
                </Button>
              </div>
            </div>
          </form>
        </Panel>
      )}

      <div className="metric-strip">
        {[
          ["Course enrollments", course.students, "Current roster"],
          ["Course assignments", courseAssignments.length, "Assigned to this class"],
          [
            "Published average",
            averagePercent !== null ? `${averagePercent}%` : "—",
            publishedCourseSubs.length
              ? `Across ${publishedCourseSubs.length} published grade${publishedCourseSubs.length === 1 ? "" : "s"}`
              : "No published grades yet",
          ],
        ].map(([label, value, note]) => (
          <Panel className="metric-card" key={label.toString()}>
            <span>{label}</span>
            <strong>{value}</strong>
            <small>{note}</small>
          </Panel>
        ))}
      </div>

      <div className="course-detail-grid">
        <Panel className="recent-card">
          <div className="section-heading">
            <div>
              <h2>Course assignments</h2>
              <p>Work assigned to enrolled students</p>
            </div>
          </div>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Assignment</th>
                  <th>Format</th>
                  <th>Marks</th>
                  <th>Due Date</th>
                  <th>Status</th>
                  <th aria-label="Actions" />
                </tr>
              </thead>
              <tbody>
                {courseAssignments.length ? (
                  courseAssignments.map((item) => (
                    <tr key={item.id}>
                      <td>
                        <strong>{item.title}</strong>
                      </td>
                      <td>{item.submissionType}</td>
                      <td>{item.totalMarks} marks</td>
                      <td>{formatDate(item.dueAt)}</td>
                      <td>
                        <StatusBadge status={item.state} />
                      </td>
                      <td>
                        <Button
                          variant="secondary"
                          size="sm"
                          onClick={() => navigate(`/app/assignment/${item.id}/edit`)}
                        >
                          <Pencil size={13} />
                          Edit
                        </Button>
                      </td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={6} style={{ textAlign: "center", padding: "2rem", color: "#5C6E61" }}>
                      No assignments created yet for this course. Click "Create assignment" above to add one.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </Panel>
        <StudentsPanel courseId={course.id} onCountChange={updateStudentCount} />
      </div>
      <MaterialsPanel courseId={course.id} />
    </>
  );
}
