import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  Activity, ArrowRight, BookOpen, CheckCircle2, ChevronRight, Copy, FileText,
  MessageSquareWarning, Plus, ScanText, ShieldAlert, ShieldCheck, Sparkles, Users,
} from "lucide-react";
import { useAppState } from "../../App";
import { Avatar, Badge, Button, Panel, StatusBadge } from "../../components/ui";
import { ClassAnalytics } from "./ClassAnalytics";
import { ClassLearningGaps } from "../../components/gaps/LearningGaps";
import { useStudentNames } from "../../lib/useStudentNames";
import { formatDate } from "../../lib/utils";
import { reviewService, type ReviewQueue } from "../../services/api";
import type { Submission } from "../../types/models";

/** Dashboard summary of the Review queue: one card per manual-review section. */
function ReviewSummary() {
  const navigate = useNavigate();
  // Show the last known counts at once; refresh them in the background.
  const [queue, setQueue] = useState<ReviewQueue | null>(() => reviewService.peekQueue());
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let active = true;
    reviewService
      .getQueue()
      .then((result) => active && setQueue(result))
      .catch(() => active && !reviewService.peekQueue() && setFailed(true));
    return () => {
      active = false;
    };
  }, []);

  const sections = [
    { tab: "ocr", label: "OCR review", hint: "OCR failed or low OCR confidence", icon: ScanText, count: queue?.ocr.length },
    { tab: "trust", label: "Low trust score", hint: "AI grades that need a check", icon: ShieldAlert, count: queue?.low_trust.length },
    { tab: "requests", label: "Student requests", hint: "Students asking for a re-check", icon: MessageSquareWarning, count: queue?.student_requests.length },
    { tab: "copying", label: "Possible copying", hint: "Similar student submissions", icon: Copy, count: queue?.copying?.length },
  ];

  return (
    <Panel className="review-panel dashboard-review">
      <div className="section-heading">
        <div>
          <h2>Needs your review</h2>
          <p>{failed ? "The review queue could not be loaded." : "Submissions waiting for a manual decision"}</p>
        </div>
        <button className="text-button" onClick={() => navigate("/app/reviews")}>
          Open queue
          <ArrowRight size={13} />
        </button>
      </div>
      <div className="review-summary" style={{ marginBottom: 0 }}>
        {sections.map(({ tab, label, hint, icon: Icon, count }) => (
          <button
            key={tab}
            type="button"
            className={`review-summary-card${count ? " has-items" : ""}`}
            onClick={() => navigate(`/app/reviews?tab=${tab}`)}
          >
            <span className="review-summary-icon"><Icon size={16} /></span>
            <span className="review-summary-copy">
              <small>{label}</small>
              <strong>{count ?? (failed ? "—" : "…")}</strong>
              <small style={{ fontWeight: 400 }}>{hint}</small>
            </span>
          </button>
        ))}
      </div>
    </Panel>
  );
}

function StatCard({
  title,
  value,
  note,
  change,
  icon: Icon,
  featured = false,
  alert = false,
}: {
  title: string;
  value: string;
  note: string;
  change: string;
  icon: typeof Users;
  featured?: boolean;
  alert?: boolean;
}) {
  return (
    <Panel className={`stat-card ${featured ? "stat-feature" : ""} ${alert ? "stat-alert" : ""}`}>
      <div className="stat-top">
        <span>{title}</span>
        <span className="stat-icon">
          <Icon size={16} />
        </span>
      </div>
      <div className="stat-value-row">
        <strong>{value}</strong>
        <span className="stat-change">{change}</span>
      </div>
      <div className="stat-foot">{note}</div>
      <svg className="stat-spark" viewBox="0 0 84 30" aria-hidden="true">
        <polyline
          points="0,23 12,19 24,20 36,12 48,15 60,7 72,10 84,3"
          fill="none"
          stroke="#173D2B"
          strokeWidth="1.8"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    </Panel>
  );
}

function RecentSubmissions({ rows }: { rows: Submission[] }) {
  const { user, assignments: assignmentList, courses } = useAppState();
  const navigate = useNavigate();
  const names = useStudentNames(courses, user?.role === "teacher");

  if (!rows.length) {
    return (
      <div className="table-empty" style={{ padding: "1.75rem", textAlign: "center", color: "#5C6E61" }}>
        No student submissions received in this queue yet. Submissions uploaded by students will appear here.
      </div>
    );
  }

  const submissionDetails = rows.map((submission) => ({
    submission,
    student: names[submission.studentId],
    assignment: assignmentList.find((item) => item.id === submission.assignmentId),
  }));

  return (
    <div className="table-scroll">
      <table className="data-table">
        <thead>
          <tr>
            <th>Student</th>
            <th>Assignment</th>
            <th>Submitted</th>
            <th>OCR Status</th>
            <th>Score</th>
            <th>Status</th>
            <th>Action</th>
          </tr>
        </thead>
        <tbody>
          {submissionDetails.map(({ submission, student, assignment }) => (
            <tr key={submission.id}>
              <td>
                <span className="student-name">
                  {student && (
                    <Avatar
                      name={student.name}
                      initials={student.name.split(/\s+/).map((part) => part[0]).join("").slice(0, 2).toUpperCase()}
                    />
                  )}
                  {student?.name ?? "Student"}
                </span>
              </td>
              <td>{assignment?.title ?? "Assignment"}</td>
              <td>{formatDate(submission.submittedAt)}</td>
              <td>
                <StatusBadge status={submission.ocr.state} />
              </td>
              <td className="score-cell">
                {submission.grading
                  ? `${submission.grading.suggestedScore} / ${assignment?.totalMarks ?? "—"}`
                  : "—"}
              </td>
              <td>
                <StatusBadge status={submission.state} />
              </td>
              <td>
                <button
                  className="text-button"
                  onClick={() =>
                    navigate(
                      user?.role === "teacher"
                        ? `/app/grading/${submission.id}`
                        : `/app/student/submit/${submission.assignmentId}`
                    )
                  }
                >
                  {user?.role === "teacher" ? "Review" : "Open"}
                  <ChevronRight size={13} />
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function TeacherOverview() {
  const navigate = useNavigate();
  const { user, courses: courseList, assignments: assignmentList, submissions } = useAppState();
  const studentNames = useStudentNames(courseList, user?.role === "teacher");
  const recentSubmissions = [...submissions]
    .sort((a, b) => Date.parse(b.submittedAt) - Date.parse(a.submittedAt))
    .slice(0, 5);
  const activeAssignment = assignmentList.find((item) => item.state === "Published") ?? assignmentList[0];
  const upcomingDeadlines = assignmentList
    .filter((item) => Date.parse(item.dueAt) >= Date.now())
    .sort((a, b) => Date.parse(a.dueAt) - Date.parse(b.dueAt))
    .slice(0, 3);
  const totalStudents = courseList.reduce((acc, c) => acc + (c.students || 0), 0);
  const activeAssignmentSubmissions = activeAssignment
    ? submissions.filter((submission) => submission.assignmentId === activeAssignment.id).length
    : 0;
  const activeCourseStudentCount = courseList.find((course) => course.id === activeAssignment?.courseId)?.students ?? 0;
  const turnoutPercent = activeCourseStudentCount > 0
    ? Math.min(100, (activeAssignmentSubmissions / activeCourseStudentCount) * 100)
    : null;

  return (
    <>
      <div className="welcome-row">
        <div>
          <div className="eyebrow">FACULTY WORKSPACE</div>
          <h1>Good morning, {user?.name.split(" ")[0] ?? "Professor"}.</h1>
          <p className="page-subtitle">Your classroom, intelligently organized and grounded in academic authority.</p>
          <div className="welcome-context">
            <span>{courseList.length} course{courseList.length === 1 ? "" : "s"}</span>
            <i />
            <span>{assignmentList.length} assignment{assignmentList.length === 1 ? "" : "s"}</span>
            <i />
            <span>{submissions.length} submission{submissions.length === 1 ? "" : "s"}</span>
          </div>
        </div>
        <Button onClick={() => navigate("/app/assignment/new")}>
          <Plus size={16} />
          Create assignment
        </Button>
      </div>

      <div className="stat-grid dashboard-stats">
        {[
          {
            title: "Active courses",
            value: String(courseList.length),
            note: "Loaded from backend",
            change: `${courseList.length} registered`,
            icon: BookOpen,
            featured: true,
          },
          {
            title: "Assignments",
            value: String(assignmentList.length),
            note: "Created across courses",
            change: `${assignmentList.filter((a) => a.state === "Published").length} published`,
            icon: FileText,
            alert: assignmentList.length === 0,
          },
          {
            title: "Course enrollments",
            value: String(totalStudents),
            note: "Across course rosters",
            change: "Live roster",
            icon: Users,
          },
          {
            title: "Submissions",
            value: String(submissions.length),
            note: "In submission queue",
            change: "Loaded submission count",
            icon: Activity,
          },
        ].map((item) => (
          <StatCard key={item.title} {...item} />
        ))}
      </div>

      <ReviewSummary />

      <div className="dashboard-grid">
        <Panel className="grading-feature">
          <div className="feature-top">
            <div className="feature-title">
              <span className="feature-symbol">
                <Sparkles size={16} />
              </span>
              <span>
                <strong>Assignment Velocity</strong>
                <small>Review progress and submission turnout.</small>
              </span>
            </div>
            {activeAssignment && (
              <Badge tone="sage">
                <i className="live-dot" />
                {activeAssignment.state}
              </Badge>
            )}
          </div>
          {activeAssignment ? (
            <>
              <h2 className="feature-assignment">{activeAssignment.title}</h2>
              <p className="feature-course">Due {formatDate(activeAssignment.dueAt)}</p>
              <div className="progress-row">
                <span>
                  <strong>{activeAssignmentSubmissions}</strong> submissions received
                </span>
                <span>{activeAssignment.totalMarks} marks</span>
              </div>
              {turnoutPercent !== null ? (
                <div className="progress-track" aria-label={`${Math.round(turnoutPercent)}% submission turnout`}>
                  <span style={{ width: `${turnoutPercent}%` }} />
                </div>
              ) : (
                <small>Submission turnout is unavailable without an enrolled-student roster.</small>
              )}
              <div className="feature-bottom">
                <div className="feature-meta">
                  <span>
                    <CheckCircle2 size={13} />
                    {activeAssignment.submissionType} format
                  </span>
                </div>
                <Button variant="secondary" size="sm" onClick={() => navigate("/app/submissions")}>
                  View queue
                  <ArrowRight size={14} />
                </Button>
              </div>
            </>
          ) : (
            <div style={{ padding: "2rem 0", color: "#5C6E61" }}>
              <p>No assignments created yet. Set up an assignment to begin receiving student submissions.</p>
              <Button size="sm" onClick={() => navigate("/app/assignment/new")} style={{ marginTop: "1rem" }}>
                <Plus size={14} />
                Create first assignment
              </Button>
            </div>
          )}
          <span className="feature-watermark">
            <ShieldCheck size={138} strokeWidth={0.55} />
          </span>
        </Panel>

        <Panel className="deadline-card dashboard-deadlines">
          <div className="section-heading">
            <div>
              <h2>Upcoming deadlines</h2>
              <p>Assignments scheduled for your classes</p>
            </div>
            <button className="text-button" onClick={() => navigate("/app/assignments")}>
              View all
              <ArrowRight size={13} />
            </button>
          </div>
          <div className="timeline">
            {upcomingDeadlines.length > 0 ? (
              upcomingDeadlines.map((item) => (
                <div className="timeline-item" key={item.id}>
                  <strong>{item.title}</strong>
                  <div>
                    <span>{item.totalMarks} marks · {item.submissionType}</span>
                    <b>Due {formatDate(item.dueAt)}</b>
                  </div>
                </div>
              ))
            ) : (
              <p className="table-empty" style={{ padding: "1rem 0", color: "#5C6E61" }}>
                No deadlines scheduled yet.
              </p>
            )}
          </div>
        </Panel>
      </div>

      <ClassAnalytics submissions={submissions} assignments={assignmentList} />
      <ClassLearningGaps submissions={submissions} assignments={assignmentList} courses={courseList} names={studentNames} />

      <Panel className="recent-card dashboard-recent">
        <div className="section-heading">
          <div>
            <h2>Recent submissions</h2>
            <p>Latest student work handed in for assessment</p>
          </div>
          <button className="text-button" onClick={() => navigate("/app/submissions")}>
            View all
            <ArrowRight size={13} />
          </button>
        </div>
        <RecentSubmissions rows={recentSubmissions} />
      </Panel>
    </>
  );
}
