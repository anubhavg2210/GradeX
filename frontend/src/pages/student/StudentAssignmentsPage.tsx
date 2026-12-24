import { type Dispatch, type SetStateAction } from "react";
import { useNavigate } from "react-router-dom";
import { CalendarDays, ChevronRight, FileText } from "lucide-react";
import { useAppState } from "../../App";
import { Button, Panel, StatusBadge } from "../../components/ui";
import { IntegrationNotice } from "../../components/common/IntegrationNotice";
import { formatDate } from "../../lib/utils";
import type { Course, Submission } from "../../types/models";

export function StudentAssignmentsPage({
  courses: _courseList,
}: {
  courses: Course[];
  joinedCourseIds: string[];
  setJoinedCourseIds: Dispatch<SetStateAction<string[]>>;
  submissions: Submission[];
}) {
  const { assignments: assignmentList } = useAppState();
  const navigate = useNavigate();
  const visibleAssignments = assignmentList.filter((item) => item.state === "Published");

  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">STUDENT COURSEWORK</div>
          <h1>My assignments</h1>
          <p className="page-subtitle">A calm, clear view of what’s due, what format to prepare, and what you’ve handed in.</p>
        </div>
      </div>

      {
        <IntegrationNotice
          title="Course self-enrollment is unavailable"
          description="There is no student invite-code endpoint. Ask your instructor to add you; only backend-confirmed enrollments appear here."
          endpoint="Enrollment management is teacher-operated"
          tone="info"
        />
      }

      <div className="student-assignment-list">
        {visibleAssignments.length > 0 ? (
          visibleAssignments.map((item) => {
            const course = _courseList.find((c) => c.id === item.courseId);
            const actionLabel = item.submissionType === "MCQ" ? "Start assessment" : "Submit PDF";
            return (
              <Panel className="student-assignment-row" key={item.id}>
                <span className="student-assignment-icon">
                  <FileText size={17} />
                </span>
                <span className="assignment-row-copy">
                  <strong>{item.title}</strong>
                  <small>
                    {course?.code ? `${course.code} · ` : ""}
                    {item.totalMarks} marks · {item.submissionType} format
                  </small>
                </span>
                <span className="assignment-row-due">
                  <CalendarDays size={13} />
                  Due {formatDate(item.dueAt)}
                </span>
                <StatusBadge status="Published" />
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() =>
                    navigate(
                      item.submissionType === "MCQ"
                        ? `/app/student/assessment/${item.id}`
                        : `/app/student/submit/${item.id}`
                    )
                  }
                >
                  {actionLabel}
                  <ChevronRight size={13} />
                </Button>
              </Panel>
            );
          })
        ) : (
          <Panel className="empty-state" style={{ padding: "3rem", textAlign: "center", color: "#5C6E61" }}>
            No published assignments available for your enrolled courses right now. Check back as term gets underway.
          </Panel>
        )}
      </div>
    </>
  );
}
