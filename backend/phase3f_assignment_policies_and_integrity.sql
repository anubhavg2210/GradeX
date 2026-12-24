-- Phase 3f: Assignment policies (teacher-only syllabus & rulebook, programming mode, out-of-notes bonus cap),
-- persisted integrity dismissals, and Storage RLS fixes for teacher-materials & student-submissions.

BEGIN;

-- 1. Teacher-only assignment policies & question mode on public.assignments
ALTER TABLE public.assignments
    ADD COLUMN IF NOT EXISTS syllabus_text TEXT,
    ADD COLUMN IF NOT EXISTS rulebook_text TEXT,
    ADD COLUMN IF NOT EXISTS question_mode TEXT NOT NULL DEFAULT 'standard',
    ADD COLUMN IF NOT EXISTS programming_language TEXT,
    ADD COLUMN IF NOT EXISTS allow_out_of_notes BOOLEAN NOT NULL DEFAULT false;

ALTER TABLE public.assignments
    DROP CONSTRAINT IF EXISTS assignments_question_mode_check;
ALTER TABLE public.assignments
    ADD CONSTRAINT assignments_question_mode_check
    CHECK (question_mode IN ('standard', 'programming'));

-- 2. Teacher-configured out-of-notes bonus marks policy & exact cap per question
ALTER TABLE public.assignment_questions
    ADD COLUMN IF NOT EXISTS extra_marks_policy TEXT NOT NULL DEFAULT 'none',
    ADD COLUMN IF NOT EXISTS extra_marks_cap NUMERIC(6,2) NOT NULL DEFAULT 0;

ALTER TABLE public.assignment_questions
    DROP CONSTRAINT IF EXISTS assignment_questions_extra_marks_policy_check;
ALTER TABLE public.assignment_questions
    ADD CONSTRAINT assignment_questions_extra_marks_policy_check
    CHECK (extra_marks_policy IN ('none', 'bonus'));

ALTER TABLE public.assignment_questions
    DROP CONSTRAINT IF EXISTS assignment_questions_extra_marks_cap_check;
ALTER TABLE public.assignment_questions
    ADD CONSTRAINT assignment_questions_extra_marks_cap_check
    CHECK (extra_marks_cap >= 0);

-- 3. Teacher-only persisted integrity signal dismissals (similarity, AI-copy, AI-origin PDF)
ALTER TABLE public.submissions
    ADD COLUMN IF NOT EXISTS integrity_dismissals JSONB NOT NULL DEFAULT '{}'::jsonb;

-- 4. Fix typo in teacher-materials Storage RLS policies:
--    `storage.foldername(c.name)` referenced courses.name instead of storage.objects.name.
DROP POLICY IF EXISTS "Teachers upload own course materials" ON storage.objects;
CREATE POLICY "Teachers upload own course materials"
    ON storage.objects FOR INSERT
    WITH CHECK (
        bucket_id = 'teacher-materials'
        AND (storage.foldername(name))[1] = (SELECT auth.uid()::text)
        AND EXISTS (
            SELECT 1
            FROM public.courses c
            JOIN public.profiles p ON p.id = c.teacher_id
            WHERE c.id::text = (storage.foldername(objects.name))[2]
              AND c.teacher_id = (SELECT auth.uid())
              AND p.role = 'teacher'
              AND p.is_disabled = false
        )
    );

DROP POLICY IF EXISTS "Teachers read own course materials" ON storage.objects;
CREATE POLICY "Teachers read own course materials"
    ON storage.objects FOR SELECT
    USING (
        bucket_id = 'teacher-materials'
        AND (storage.foldername(name))[1] = auth.uid()::text
        AND EXISTS (
            SELECT 1
            FROM public.courses c
            JOIN public.profiles p ON p.id = c.teacher_id
            WHERE c.id::text = (storage.foldername(objects.name))[2]
              AND c.teacher_id = auth.uid()
              AND p.role = 'teacher'
              AND p.is_disabled = false
        )
    );

DROP POLICY IF EXISTS "Teachers update own course materials" ON storage.objects;
CREATE POLICY "Teachers update own course materials"
    ON storage.objects FOR UPDATE
    USING (
        bucket_id = 'teacher-materials'
        AND (storage.foldername(name))[1] = auth.uid()::text
        AND EXISTS (
            SELECT 1
            FROM public.courses c
            JOIN public.profiles p ON p.id = c.teacher_id
            WHERE c.id::text = (storage.foldername(objects.name))[2]
              AND c.teacher_id = auth.uid()
              AND p.role = 'teacher'
              AND p.is_disabled = false
        )
    )
    WITH CHECK (
        bucket_id = 'teacher-materials'
        AND (storage.foldername(name))[1] = auth.uid()::text
        AND EXISTS (
            SELECT 1
            FROM public.courses c
            JOIN public.profiles p ON p.id = c.teacher_id
            WHERE c.id::text = (storage.foldername(objects.name))[2]
              AND c.teacher_id = auth.uid()
              AND p.role = 'teacher'
              AND p.is_disabled = false
        )
    );

DROP POLICY IF EXISTS "Teachers delete own course materials" ON storage.objects;
CREATE POLICY "Teachers delete own course materials"
    ON storage.objects FOR DELETE
    USING (
        bucket_id = 'teacher-materials'
        AND (storage.foldername(name))[1] = auth.uid()::text
        AND EXISTS (
            SELECT 1
            FROM public.courses c
            JOIN public.profiles p ON p.id = c.teacher_id
            WHERE c.id::text = (storage.foldername(objects.name))[2]
              AND c.teacher_id = auth.uid()
              AND p.role = 'teacher'
              AND p.is_disabled = false
        )
    );

-- 5. Allow students to replace/delete their own pending PDFs in student-submissions before grading
DROP POLICY IF EXISTS "Students delete own editable submission PDFs" ON storage.objects;
CREATE POLICY "Students delete own editable submission PDFs"
    ON storage.objects FOR DELETE
    USING (
        bucket_id = 'student-submissions'
        AND (storage.foldername(name))[1] = auth.uid()::text
        AND EXISTS (
            SELECT 1
            FROM public.submissions s
            WHERE s.id::text = (storage.foldername(objects.name))[2]
              AND s.student_id = auth.uid()
              AND s.status IN ('submitted', 'late_pending')
        )
    );

DROP POLICY IF EXISTS "Students update own editable submission PDFs" ON storage.objects;
CREATE POLICY "Students update own editable submission PDFs"
    ON storage.objects FOR UPDATE
    USING (
        bucket_id = 'student-submissions'
        AND (storage.foldername(name))[1] = auth.uid()::text
        AND EXISTS (
            SELECT 1
            FROM public.submissions s
            WHERE s.id::text = (storage.foldername(objects.name))[2]
              AND s.student_id = auth.uid()
              AND s.status IN ('submitted', 'late_pending')
        )
    );

COMMIT;
