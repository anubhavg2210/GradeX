import puppeteer from "puppeteer";
import fs from "fs";
import path from "path";

const SCREENSHOT_DIR = process.env.GRADEX_TEST_SCREENSHOT_DIR || path.resolve("./screenshots");
const BASE_URL = (process.env.GRADEX_FRONTEND_URL || "http://localhost:5173").replace(/\/$/, "");
const CHROME_PATH = process.env.CHROME_EXECUTABLE_PATH || undefined;

const TEACHER_EMAIL = process.env.GRADEX_TEACHER_EMAIL;
const TEACHER_PASSWORD = process.env.GRADEX_TEACHER_PASSWORD;
const STUDENT_EMAIL = process.env.GRADEX_STUDENT_EMAIL;
const STUDENT_PASSWORD = process.env.GRADEX_STUDENT_PASSWORD;

if (!TEACHER_EMAIL || !TEACHER_PASSWORD || !STUDENT_EMAIL || !STUDENT_PASSWORD) {
  console.error(
    "Missing required environment variables: GRADEX_TEACHER_EMAIL, GRADEX_TEACHER_PASSWORD, " +
      "GRADEX_STUDENT_EMAIL, GRADEX_STUDENT_PASSWORD."
  );
  process.exit(1);
}

async function run() {
  fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
  console.log("Launching headless Chrome...");
  const browser = await puppeteer.launch({
    ...(CHROME_PATH ? { executablePath: CHROME_PATH } : {}),
    headless: "new",
    args: ["--no-sandbox", "--disable-setuid-sandbox", "--disable-gpu", "--window-size=1280,850"],
    defaultViewport: { width: 1280, height: 850 },
  });

  const page = await browser.newPage();

  page.on("console", (msg) => {
    if (msg.type() === "error" || msg.type() === "warn") {
      console.log(`[Browser Console ${msg.type()}]: ${msg.text()}`);
    }
  });

  try {
    // STEP 1: Landing Page & Login
    console.log("1. Navigating to Login Page...");
    await page.goto(`${BASE_URL}/login`, { waitUntil: "networkidle0" });
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "01_login_page.png") });

    // STEP 2: Teacher Login
    console.log("2. Signing in as teacher...");
    await page.type("#email", TEACHER_EMAIL);
    await page.type("#password", TEACHER_PASSWORD);
    await page.click("button.full-button");

    await page.waitForFunction(() => window.location.pathname.startsWith("/app"), { timeout: 15000 });
    await new Promise((resolve) => setTimeout(resolve, 2000));
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "03_teacher_dashboard.png") });

    // STEP 3: Teacher Courses Screen
    await page.goto(`${BASE_URL}/app/courses`, { waitUntil: "networkidle0" });
    await new Promise((resolve) => setTimeout(resolve, 1500));
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "04_teacher_courses.png") });

    // STEP 4: Teacher Assignment Editor
    await page.goto(`${BASE_URL}/app/assignment/new`, { waitUntil: "networkidle0" });
    await new Promise((resolve) => setTimeout(resolve, 1500));
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "05_teacher_assignment_creator.png") });

    // STEP 5: Teacher Logout
    await page.click(".profile-logout");
    await page.waitForFunction(() => window.location.pathname === "/" || window.location.pathname === "/login", { timeout: 10000 });
    await new Promise((resolve) => setTimeout(resolve, 1000));

    // STEP 6: Student Login
    console.log("6. Signing in as student...");
    await page.goto(`${BASE_URL}/login`, { waitUntil: "networkidle0" });
    await page.type("#email", STUDENT_EMAIL);
    await page.type("#password", STUDENT_PASSWORD);
    await page.click("button.full-button");

    await page.waitForFunction(() => window.location.pathname.startsWith("/app"), { timeout: 15000 });
    await new Promise((resolve) => setTimeout(resolve, 2000));
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "07_student_dashboard.png") });

    // STEP 7: Student Assignments Screen
    await page.goto(`${BASE_URL}/app/student/assignments`, { waitUntil: "networkidle0" });
    await new Promise((resolve) => setTimeout(resolve, 1500));
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "08_student_assignments.png") });

    // STEP 8: Student Submissions Screen
    await page.goto(`${BASE_URL}/app/submissions`, { waitUntil: "networkidle0" });
    await new Promise((resolve) => setTimeout(resolve, 1500));
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "09_student_submissions.png") });

    console.log("ALL BROWSER WORKFLOW TESTS COMPLETED SUCCESSFULLY!");
  } catch (err) {
    console.error("Browser workflow test error:", err);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "error_state.png") }).catch(() => {});
    process.exitCode = 1;
  } finally {
    await browser.close();
  }
}

run();
