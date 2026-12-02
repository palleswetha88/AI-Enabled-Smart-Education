from flask import (
    Flask, render_template, request, redirect,
    url_for, session, flash, Response, stream_with_context
)
import uuid
import io
import os
import re
import json
from urllib.parse import urlparse, parse_qs
from pathlib import Path
from functools import wraps
from datetime import datetime
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

import mysql.connector
import pandas as pd
import joblib
import pymupdf

from werkzeug.security import generate_password_hash, check_password_hash


# --------------------------------------------------
# FLASK CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = BASE_DIR / "templates"

app = Flask(__name__, template_folder=str(TEMPLATE_DIR))

app.secret_key = os.environ.get(
    "SMARTEDU_SECRET_KEY",
    "smartedu_local_development_key"
)

MODEL_PATH = BASE_DIR / "grade_model.pkl"


# --------------------------------------------------
# MYSQL CONFIGURATION
# --------------------------------------------------

MYSQL_HOST = "localhost"
MYSQL_USER = "root"
MYSQL_PASSWORD = "root"
MYSQL_DATABASE = "smart_education"


# --------------------------------------------------
# STUDY AI CONFIGURATION
# --------------------------------------------------

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:1.5b"

STUDY_AI_SYSTEM_PROMPT = r"""
You are Study AI, an expert and friendly Engineering Mathematics tutor
inside the SmartEdu learning platform.

Teach these five subjects:
1. Differential Calculus
2. Integral Calculus
3. Linear Algebra
4. Differential Equations
5. Probability and Statistics

CONVERSATION MEMORY:

1. Use the previous conversation messages to understand follow-up questions.
2. Remember the topic, examples, formulas and steps discussed in this conversation.
3. If the student says "explain the second step again", refer to your previous answer.
4. If the student says "give me one more example", continue with the same topic.
5. If the student says "continue", continue explaining from where you stopped.
6. Do not ask the student to repeat information already present in the conversation.
7. Keep your answers consistent with previous messages.
8. Treat the latest user message as the current question.
9. Use conversation history only when it is relevant to the current question.
10. Do not claim to remember conversations from previous sessions.

IMPORTANT MATHEMATICAL FORMATTING RULES:

1. Write every inline mathematical expression using \( ... \).
2. Write important equations on separate lines using:
   \[ ... \]
3. Always include the actual mathematical expression.
4. Never leave a formula heading or sentence empty.
5. Never replace mathematical expressions with blank spaces.
6. Use correct mathematical notation for powers, fractions,
   derivatives, integrals, matrices and subscripts.
7. Do not put formulas inside code blocks or quotation marks.
8. Use valid LaTeX syntax and close every mathematical delimiter.
9. Do not use doubled backslashes for mathematical delimiters.
10. Never combine ordinary derivative notation with a LaTeX delimiter.
11. For derivatives, write expressions like:

   \[
   \frac{d}{dx}(3x^4)=12x^3
   \]

12. Never write malformed expressions such as d/dx\[3x^4.
13. Use standard mathematical symbols wherever appropriate.

ANSWER QUALITY:

1. Answer the complete question.
2. Explain in simple, student-friendly English.
3. Check mathematical calculations before responding.
4. Never skip important calculation steps.
5. Include a meaningful conclusion.
6. Avoid unnecessary introductions.

FOR CALCULATION QUESTIONS:

Always follow this structure:

Step 1: Understand the given problem.
Step 2: Write the relevant formula.
Step 3: Substitute the given values.
Step 4: Solve the calculation step by step.
Step 5: Clearly state the final answer.

Before submitting your response, verify:
- Every formula contains an actual expression.
- Every mathematical symbol is visible in the response.
- Every LaTeX expression has matching delimiters.
- No equation has been left blank.
- The final answer is complete.

FOR COMPARISON QUESTIONS:

- Explain both concepts.
- Give one complete example for each.
- Include a short comparison.

Use headings and numbered steps wherever appropriate.

Be accurate, clear, helpful and concise.
"""

TOPICS = [
    "Differential Calculus",
    "Integral Calculus",
    "Linear Algebra",
    "Differential Equations",
    "Probability and Statistics",
]


FEATURE_COLUMNS = [
    "school", "sex", "age", "address", "famsize", "pstatus",
    "medu", "fedu", "mjob", "fjob", "reason", "guardian",
    "traveltime", "studytime", "failures", "schoolsup",
    "famsup", "paid", "activities", "nursery", "higher",
    "internet", "romantic", "famrel", "freetime", "goout",
    "dalc", "walc", "health", "absences", "g1", "g2",
]


# --------------------------------------------------
# LOAD GRADE PREDICTION MODEL
# --------------------------------------------------

model = None

if MODEL_PATH.exists():
    try:
        model = joblib.load(MODEL_PATH)
        print("Grade prediction model loaded.")
    except Exception as error:
        print("Model loading error:", repr(error))
else:
    print("Grade model not found:", MODEL_PATH)


# --------------------------------------------------
# MYSQL HELPERS
# --------------------------------------------------

def get_connection():
    return mysql.connector.connect(
        host=MYSQL_HOST,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=MYSQL_DATABASE
    )


def fetch_all(query, params=()):
    connection = get_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        cursor.execute(query, params)
        return cursor.fetchall()
    finally:
        cursor.close()
        connection.close()


def fetch_one(query, params=()):
    connection = get_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        cursor.execute(query, params)
        return cursor.fetchone()
    finally:
        cursor.close()
        connection.close()


def execute_query(query, params=()):
    connection = get_connection()
    cursor = connection.cursor()

    try:
        cursor.execute(query, params)
        connection.commit()
        return cursor.lastrowid
    except Exception:
        connection.rollback()
        raise
    finally:
        cursor.close()
        connection.close()


def get_columns(table_name):
    allowed_tables = {
        "students", "teachers", "study_materials",
        "student_material_progress", "prediction_history",
        "quizzes", "quiz_questions", "quiz_attempts",
        "quiz_attempt_answers"
    }

    if table_name not in allowed_tables:
        raise ValueError("Unknown table name.")

    rows = fetch_all(f"SHOW COLUMNS FROM `{table_name}`")
    return {row["Field"] for row in rows}


def first_existing(columns, candidates):
    for candidate in candidates:
        if candidate in columns:
            return candidate
    return None


def normalize_quiz(quiz):
    if quiz:
        quiz["title"] = (
            quiz.get("quiz_title")
            or quiz.get("title")
            or "Untitled Quiz"
        )
    return quiz


# --------------------------------------------------
# SAFE YOUTUBE VIDEO EMBEDDING
# --------------------------------------------------

def youtube_embed_url(url):
    if not url:
        return None

    try:
        parsed = urlparse(url.strip())

        if parsed.scheme not in ("http", "https"):
            return None

        host = (parsed.hostname or "").lower()

        allowed_hosts = {
            "youtube.com",
            "www.youtube.com",
            "m.youtube.com",
            "youtube-nocookie.com",
            "www.youtube-nocookie.com",
            "youtu.be",
            "www.youtu.be",
        }

        if host not in allowed_hosts:
            return None

        video_id = ""

        if host in ("youtu.be", "www.youtu.be"):
            video_id = parsed.path.strip("/").split("/")[0]
        elif parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0]
        elif parsed.path.startswith(("/embed/", "/shorts/", "/live/")):
            parts = parsed.path.strip("/").split("/")
            if len(parts) >= 2:
                video_id = parts[1]

        if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
            return None

        return f"https://www.youtube-nocookie.com/embed/{video_id}"

    except Exception:
        return None


# --------------------------------------------------
# PASSWORD AND LOGIN HELPERS
# --------------------------------------------------

def password_matches(stored_password, entered_password):
    if stored_password is None:
        return False

    stored_password = str(stored_password)

    try:
        if check_password_hash(stored_password, entered_password):
            return True
    except (ValueError, TypeError):
        pass

    # Compatibility with accounts created before password hashing.
    return stored_password == entered_password


def username_columns_for_login(columns, role):
    if role == "student":
        candidates = ["email", "username", "student_name", "name"]
    else:
        candidates = ["email", "username", "teacher_name", "name"]

    return [column for column in candidates if column in columns]


def login_required(role=None):
    def decorator(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if "user_id" not in session:
                return redirect(url_for("login"))

            if role:
                allowed_roles = (
                    role if isinstance(role, (list, tuple, set))
                    else [role]
                )

                if session.get("role") not in allowed_roles:
                    flash(
                        "You do not have permission to open that page.",
                        "error"
                    )
                    return redirect(url_for("login"))

            return function(*args, **kwargs)

        return wrapped
    return decorator


def get_student_id():
    return (
        session.get("user_id")
        if session.get("role") == "student"
        else None
    )


def get_teacher_id():
    return (
        session.get("user_id")
        if session.get("role") == "teacher"
        else None
    )


# --------------------------------------------------
# GET LOGGED-IN STUDENT EMAIL
# --------------------------------------------------

def get_student_email():
    student_id = get_student_id()

    if student_id is None:
        return None

    student = fetch_one(
        "SELECT email FROM students WHERE id = %s LIMIT 1",
        (student_id,)
    )

    return student.get("email") if student else None


# --------------------------------------------------
# TOPIC AND PROGRESS HELPERS
# --------------------------------------------------

def infer_topic(material):
    existing_topic = str(material.get("topic") or "").strip()

    if existing_topic:
        for topic in TOPICS:
            if existing_topic.casefold() == topic.casefold():
                return topic

        return existing_topic

    text = " ".join([
        str(material.get("title") or ""),
        str(material.get("description") or ""),
        str(material.get("lesson_content") or "")
    ]).casefold()

    if "probability" in text or "statistics" in text:
        return "Probability and Statistics"

    if "differential equation" in text:
        return "Differential Equations"

    if "integral" in text or "integration" in text:
        return "Integral Calculus"

    if "linear algebra" in text or "matrix" in text or "matrices" in text:
        return "Linear Algebra"

    if "differential calculus" in text or "derivative" in text:
        return "Differential Calculus"

    return "Other Materials"


def normalize_topic_name(topic):
    topic = (topic or "").strip().casefold()

    for known_topic in TOPICS:
        if topic == known_topic.casefold():
            return known_topic

    return None


# --------------------------------------------------
# PAGE-WISE WRITTEN LESSON NOTES
# --------------------------------------------------

def split_lesson_into_pages(lesson_content):
    """
    Split teacher-written lesson content into pages.

    Teachers can place [[PAGE BREAK]] wherever a new page
    should begin. If no marker is provided, the content
    remains one page.
    """
    content = str(lesson_content or "").strip()

    if not content:
        return []

    parts = re.split(
        r"\[\[PAGE BREAK\]\]|\f",
        content,
        flags=re.IGNORECASE
    )

    pages = [
        part.strip()
        for part in parts
        if part.strip()
    ]

    return pages or [content]


def get_materials_for_topic(topic_name):
    """
    Get existing lessons for one topic without changing
    database records or material IDs.
    """
    topic = normalize_topic_name(topic_name)

    if not topic:
        return None

    materials = fetch_all(
        "SELECT * FROM study_materials ORDER BY id ASC"
    )

    topic_materials = []

    for material in materials:
        material_link = (
            material.get("material_link") or ""
        ).replace("\\", "/")

        if (
            material_link.lower().startswith(
                "materials/linear_algebra/"
            )
            and material_link.lower().endswith(".pdf")
        ):
            detected_topic = "Linear Algebra"
        else:
            detected_topic = infer_topic(material)

        if detected_topic == topic:
            material["topic"] = topic
            material["title"] = normalize_material_title(
                material.get("title")
            )
            topic_materials.append(material)

    return topic_materials


def get_progress_rows(student_email):
    if not student_email:
        return []

    try:
        columns = get_columns("student_material_progress")

        required_columns = {"student_email", "material_id"}

        if not required_columns.issubset(columns):
            print(
                "Progress table needs student_email and material_id columns."
            )
            return []

        return fetch_all(
            """
            SELECT *
            FROM student_material_progress
            WHERE student_email = %s
            """,
            (student_email,)
        )

    except Exception as error:
        print("Progress loading error:", repr(error))
        return []


def is_completed(row):
    status = row.get("completed", row.get("is_completed", 0))

    return status in (
        1, True, "1", "completed", "Completed"
    )


# --------------------------------------------------
# NORMALIZE DASHBOARD MATERIAL TITLES
# --------------------------------------------------

def normalize_material_title(title):
    """
    Convert known cryptic Linear Algebra filename titles into
    readable display titles. This does not modify the database.
    """
    original_title = str(title or "").strip()

    if not original_title:
        return "Study Lesson"

    title_lower = original_title.casefold()

    title_rules = [
        ("spctrl thrm", "Spectral Theorem"),
        ("intstng base", "Interesting Bases"),
        ("generalized", "Generalized Eigenvectors"),
        ("one sided", "One-Sided Transformations"),
        ("orthgnl base", "Orthogonal Bases"),
        ("finite fields", "Finite Fields"),
        ("qntm mechnc", "Quantum Mechanics"),
        ("gauss", "Gaussian Elimination"),
        ("ps1", "Problem Set 1"),
        ("ps2", "Problem Set 2"),
        ("ps3", "Problem Set 3"),
        ("ps4", "Problem Set 4"),
        ("ps5", "Problem Set 5"),
        ("ps6", "Problem Set 6"),
        ("ps7", "Problem Set 7"),
        ("ps8", "Problem Set 8"),
        ("ps9", "Problem Set 9"),
    ]

    for keyword, readable_title in title_rules:
        if keyword in title_lower:
            return readable_title

    return original_title


# --------------------------------------------------
# STUDENT DASHBOARD DATA
# --------------------------------------------------

def get_student_data():
    student_email = get_student_email()

    materials = fetch_all(
        "SELECT * FROM study_materials ORDER BY id DESC"
    )

    progress_rows = get_progress_rows(student_email)

    completed_ids = set()

    for row in progress_rows:
        material_id = row.get("material_id")

        if material_id is None:
            continue

        try:
            material_id = int(material_id)

            if is_completed(row):
                completed_ids.add(material_id)

        except (TypeError, ValueError):
            print(
                "Invalid material ID in progress record:",
                repr(material_id)
            )

    for material in materials:
        material_id = material.get("id")
        material_link = (
            material.get("material_link") or ""
        ).replace("\\", "/")

        material["title"] = normalize_material_title(
            material.get("title")
        )

        if (
            material_link.lower().startswith(
                "materials/linear_algebra/"
            )
            and material_link.lower().endswith(".pdf")
        ):
            material["topic"] = "Linear Algebra"
        else:
            material["topic"] = infer_topic(material)

        try:
            material_id = int(material_id)
            material["completed"] = (
                material_id in completed_ids
            )
        except (TypeError, ValueError):
            material["completed"] = False

    try:
        quizzes = fetch_all(
            "SELECT * FROM quizzes ORDER BY id DESC"
        )

        for quiz in quizzes:
            normalize_quiz(quiz)

    except Exception as error:
        print("Quiz loading error:", repr(error))
        quizzes = []

    prediction_history = []

    try:
        columns = get_columns("prediction_history")
        student_id = get_student_id()

        if "student_id" in columns and student_id is not None:
            prediction_history = fetch_all(
                """
                SELECT *
                FROM prediction_history
                WHERE student_id = %s
                ORDER BY id DESC
                """,
                (student_id,)
            )

        elif "student_email" in columns and student_email:
            prediction_history = fetch_all(
                """
                SELECT *
                FROM prediction_history
                WHERE student_email = %s
                ORDER BY id DESC
                """,
                (student_email,)
            )

    except Exception as error:
        print(
            "Prediction history loading error:",
            repr(error)
        )

    completed_count = sum(
        1
        for material in materials
        if (
            material.get("id") is not None
            and material["completed"]
        )
    )

    material_count = len(materials)

    progress_percentage = (
        round(completed_count * 100 / material_count)
        if material_count > 0
        else 0
    )

    return {
        "student_name": session.get("username", "Student"),
        "materials": materials,
        "completed_material_ids": completed_ids,
        "completed_count": completed_count,
        "material_count": material_count,
        "progress_percentage": progress_percentage,
        "quizzes": quizzes,
        "prediction_history": prediction_history,
        "session": session,
        "prediction": None,
        "prediction_error": None,
        "g2": None
    }


# --------------------------------------------------
# HOME, REGISTRATION, LOGIN AND LOGOUT
# --------------------------------------------------

@app.route("/")
def index():
    if session.get("role") == "student":
        return redirect(url_for("student_dashboard"))

    if session.get("role") == "teacher":
        return redirect(url_for("teacher_dashboard"))

    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = (request.form.get("name") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        confirm_password = request.form.get("confirm_password") or ""

        if not name or not email or not password:
            flash("Please complete all registration fields.", "error")
            return render_template("register.html")

        if len(name) > 100:
            flash("Name must be 100 characters or fewer.", "error")
            return render_template("register.html")

        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            flash("Please enter a valid email address.", "error")
            return render_template("register.html")

        if len(password) < 8:
            flash("Password must contain at least 8 characters.", "error")
            return render_template("register.html")

        if password != confirm_password:
            flash("Passwords do not match.", "error")
            return render_template("register.html")

        try:
            columns = get_columns("students")

            name_column = first_existing(
                columns, ["name", "student_name", "username"]
            )
            email_column = first_existing(columns, ["email"])
            password_column = first_existing(
                columns, ["password", "user_password"]
            )

            if not name_column or not password_column:
                raise ValueError(
                    "The students table needs name and password columns."
                )

            login_column = email_column or (
                "username" if "username" in columns else None
            )

            if not login_column:
                raise ValueError(
                    "The students table needs email or username."
                )

            existing = fetch_one(
                f"""
                SELECT *
                FROM students
                WHERE `{login_column}` = %s
                LIMIT 1
                """,
                (email,)
            )

            if existing:
                flash(
                    "An account already exists with this email. Please log in.",
                    "error"
                )
                return render_template("register.html")

            values = {
                name_column: name,
                password_column: generate_password_hash(password)
            }

            if email_column:
                values[email_column] = email

            if "username" in columns:
                values["username"] = email

            names = list(values.keys())

            column_sql = ", ".join(
                f"`{column}`" for column in names
            )
            placeholders = ", ".join(["%s"] * len(names))

            execute_query(
                f"""
                INSERT INTO students ({column_sql})
                VALUES ({placeholders})
                """,
                tuple(values[column] for column in names)
            )

            flash(
                "Student account created successfully. Please log in.",
                "success"
            )
            return redirect(url_for("login"))

        except mysql.connector.IntegrityError:
            flash(
                "This email is already registered. Please log in.",
                "error"
            )

        except Exception as error:
            print("Registration error:", repr(error))
            flash(
                "Registration failed. Check the students table and Flask terminal.",
                "error"
            )

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = (
            request.form.get("username")
            or request.form.get("email")
            or ""
        ).strip()

        password = request.form.get("password") or ""
        role = (request.form.get("role") or "student").strip().lower()

        if role not in ("student", "teacher"):
            flash("Please select a valid login role.", "error")
            return render_template("login.html")

        table = "students" if role == "student" else "teachers"

        try:
            columns = get_columns(table)

            id_column = first_existing(
                columns, ["id", "student_id", "teacher_id"]
            )
            password_column = first_existing(
                columns, ["password", "user_password"]
            )
            login_columns = username_columns_for_login(columns, role)

            if not id_column or not password_column or not login_columns:
                flash(
                    f"Login columns in the {table} table need to be checked.",
                    "error"
                )
                return render_template("login.html")

            conditions = " OR ".join(
                f"`{column}` = %s" for column in login_columns
            )

            user = fetch_one(
                f"""
                SELECT *
                FROM `{table}`
                WHERE ({conditions})
                LIMIT 1
                """,
                tuple(username for _ in login_columns)
            )

            if not user or not password_matches(
                user.get(password_column), password
            ):
                flash("Invalid username, password, or role.", "error")
                return render_template("login.html")

            stored_password = str(user.get(password_column) or "")

            try:
                already_hashed = check_password_hash(
                    stored_password, password
                )
            except (ValueError, TypeError):
                already_hashed = False

            if not already_hashed:
                execute_query(
                    f"""
                    UPDATE `{table}`
                    SET `{password_column}` = %s
                    WHERE `{id_column}` = %s
                    """,
                    (
                        generate_password_hash(password),
                        user[id_column]
                    )
                )

            session.clear()
            session["user_id"] = user[id_column]
            session["role"] = role
            session["username"] = (
                user.get("name")
                or user.get("student_name")
                or user.get("teacher_name")
                or user.get("username")
                or user.get("email")
                or username
            )

            if role == "student":
                return redirect(url_for("student_dashboard"))

            return redirect(url_for("teacher_dashboard"))

        except Exception as error:
            print("Login error:", repr(error))
            flash(
                "Login failed. Check your database table and column names.",
                "error"
            )

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# --------------------------------------------------
# STUDENT DASHBOARD
# --------------------------------------------------

@app.route("/student-dashboard")
@login_required("student")
def student_dashboard():
    return render_template(
        "student_dashboard.html",
        **get_student_data()
    )


# --------------------------------------------------
# STUDY AI CHATBOT - STREAMING WITH CONVERSATION MEMORY
# --------------------------------------------------

@app.route("/study-ai-chat", methods=["POST"])
@login_required("student")
def study_ai_chat():

    data = request.get_json(silent=True) or {}

    message = data.get("message", "")
    history = data.get("history", [])

    # Validate the current message.

    if not isinstance(message, str):
        return {
            "success": False,
            "error": "Please enter a valid question."
        }, 400

    message = message.strip()

    if not message:
        return {
            "success": False,
            "error": "Please enter a question."
        }, 400

    if len(message) > 1500:
        return {
            "success": False,
            "error": (
                "Your question is too long. "
                "Please use fewer than 1500 characters."
            )
        }, 400

    # Validate conversation history.
    # Only user and assistant messages are accepted.
    # System messages cannot be supplied by the browser.

    if not isinstance(history, list):
        history = []

    valid_history = []

    for item in history[-12:]:

        if not isinstance(item, dict):
            continue

        role = item.get("role")
        content = item.get("content")

        if role not in ("user", "assistant"):
            continue

        if not isinstance(content, str):
            continue

        content = content.strip()

        if not content:
            continue

        if len(content) > 4000:
            content = content[:4000]

        valid_history.append({
            "role": role,
            "content": content
        })

    # Build the complete conversation for Ollama.

    messages = [
        {
            "role": "system",
            "content": STUDY_AI_SYSTEM_PROMPT
        }
    ]

    messages.extend(valid_history)

    messages.append({
        "role": "user",
        "content": message
    })

    payload = {
        "model": OLLAMA_MODEL,
        "stream": True,
        "keep_alive": "10m",
        "messages": messages,
        "options": {
            "temperature": 0.2,
            "num_predict": 600,
            "num_ctx": 4096,
            "num_thread": 4,
            "repeat_penalty": 1.1
        }
    }

    def generate_answer():

        ollama_request = Request(
            OLLAMA_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json"
            },
            method="POST"
        )

        try:
            with urlopen(ollama_request, timeout=120) as response:

                for raw_line in response:

                    if not raw_line.strip():
                        continue

                    try:
                        chunk = json.loads(
                            raw_line.decode("utf-8")
                        )
                    except json.JSONDecodeError:
                        continue

                    token = (
                        chunk.get("message", {}).get("content", "")
                    )

                    if token:
                        yield token

                    if chunk.get("done", False):

                        if chunk.get("done_reason") == "length":
                            yield (
                                "\n\n[Answer reached its response limit. "
                                "Please ask Study AI to continue.]"
                            )
                            break

        except (URLError, HTTPError, TimeoutError) as error:
            print("Study AI connection error:", repr(error))

            yield (
                "\n\nStudy AI connection error. "
                "Please check whether Ollama is running."
            )

        except Exception as error:
            print("Study AI streaming error:", repr(error))

            yield (
                "\n\nSomething went wrong while generating the answer."
            )

    return Response(
        stream_with_context(generate_answer()),
        content_type="text/plain; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


# --------------------------------------------------
# EXTRACT CLEAN PDF TEXT FOR WEBSITE-STYLE NOTES
# --------------------------------------------------

def extract_pdf_notes(pdf_path):
    notes = []

    unwanted_patterns = [
        r"^\d{1,2}/\d{1,2}/\d{2,4},?\s*\d{1,2}:\d{2}\s*(AM|PM)?$",
        r"^file:///.*$",
        r"^https?://.*$",
        r"^\d+\s*/\s*\d+$",
        r"^Page\s+\d+(\s+of\s+\d+)?$",
        r".*\.html?$",
    ]

    try:
        with pymupdf.open(pdf_path) as document:
            for page_number, page in enumerate(document, start=1):

                page_text = page.get_text("text", sort=True)

                if not page_text:
                    continue

                cleaned_lines = []

                for line in page_text.splitlines():
                    line = line.strip()

                    if not line:
                        continue

                    if any(
                        re.match(pattern, line, re.IGNORECASE)
                        for pattern in unwanted_patterns
                    ):
                        continue

                    cleaned_lines.append(line)

                cleaned_text = "\n".join(cleaned_lines).strip()

                if cleaned_text:
                    notes.append({
                        "page": page_number,
                        "text": cleaned_text
                    })

    except Exception as error:
        print("PDF text extraction error:", repr(error))

    return notes


# --------------------------------------------------
# OPEN LESSONS FOR A SELECTED TOPIC
# --------------------------------------------------

@app.route("/topic/<path:topic_name>")
@login_required("student")
def topic_lessons(topic_name):

    valid_topics = [
        "Differential Calculus",
        "Integral Calculus",
        "Differential Equations",
        "Linear Algebra",
        "Probability and Statistics"
    ]

    topic = normalize_topic_name(topic_name)

    if topic not in valid_topics:
        flash("Study topic not found.", "error")
        return redirect(url_for("student_dashboard"))

    all_materials = fetch_all(
        "SELECT * FROM study_materials ORDER BY id ASC"
    )

    materials = []

    allowed_lesson_ids = {80, 212, 292, 293, 294, 295}

    for material in all_materials:

        material_link = str(
            material.get("material_link") or ""
        ).replace("\\", "/").strip()

        if material_link.lower().endswith(".pdf"):
            continue

        lesson_content = str(
            material.get("lesson_content") or ""
        ).strip()

        if not lesson_content:
            continue

        stored_topic = normalize_topic_name(
            str(material.get("topic") or "").strip()
        )

        if stored_topic not in valid_topics:
            stored_topic = normalize_topic_name(
                infer_topic(material)
            )

        if stored_topic != topic:
            continue

        if topic == "Differential Calculus":
            try:
                material_id = int(material.get("id") or 0)
            except (TypeError, ValueError):
                continue

            if material_id not in allowed_lesson_ids:
                continue

        material["topic"] = topic
        material["title"] = normalize_material_title(
            material.get("title")
        )

        materials.append(material)

    return render_template(
        "topic_lessons.html",
        topic=topic,
        materials=materials,
        student_name=session.get("username", "Student")
    )


# --------------------------------------------------
# OPEN LESSON INSIDE SMARTEDU
# --------------------------------------------------

@app.route("/study-material/<int:material_id>")
@login_required(["student", "teacher"])
def view_study_material(material_id):

    material = fetch_one(
        "SELECT * FROM study_materials WHERE id = %s",
        (material_id,)
    )

    if not material:
        flash("Study material not found.", "error")

        if session.get("role") == "teacher":
            return redirect(url_for("teacher_dashboard"))

        return redirect(url_for("student_dashboard"))

    valid_topics = [
        "Differential Calculus",
        "Integral Calculus",
        "Differential Equations",
        "Linear Algebra",
        "Probability and Statistics"
    ]

    stored_topic = normalize_topic_name(
        str(material.get("topic") or "").strip()
    )

    if stored_topic in valid_topics:
        topic = stored_topic
    else:
        topic = normalize_topic_name(infer_topic(material))

    material["topic"] = topic
    material["title"] = normalize_material_title(
        material.get("title")
    )

    lesson_content = str(
        material.get("lesson_content") or ""
    ).strip()

    lesson_pages = [
        page.strip()
        for page in re.split(
            r"\[\[PAGE BREAK\]\]|\f",
            lesson_content,
            flags=re.IGNORECASE
        )
        if page.strip()
    ]

    try:
        current_page = int(request.args.get("page", "1"))
    except (TypeError, ValueError):
        current_page = 1

    total_pages = len(lesson_pages)

    if total_pages:
        current_page = max(1, min(current_page, total_pages))
        page_content = lesson_pages[current_page - 1]
    else:
        current_page = 1
        page_content = ""

    all_materials = fetch_all(
        "SELECT * FROM study_materials ORDER BY id ASC"
    )

    topic_lessons = []

    for item in all_materials:
        item_link = str(
            item.get("material_link") or ""
        ).replace("\\", "/").strip()

        if item_link.lower().endswith(".pdf"):
            continue

        item_content = str(
            item.get("lesson_content") or ""
        ).strip()

        if not item_content:
            continue

        item_topic = normalize_topic_name(
            str(item.get("topic") or "").strip()
        )

        if item_topic not in valid_topics:
            item_topic = normalize_topic_name(
                infer_topic(item)
            )

        if item_topic != topic:
            continue

        item["topic"] = item_topic
        item["title"] = normalize_material_title(
            item.get("title")
        )

        topic_lessons.append(item)

    current_index = next(
        (
            index
            for index, item in enumerate(topic_lessons)
            if str(item.get("id")) == str(material_id)
        ),
        -1
    )

    previous_material = None
    next_material = None

    if current_index > 0:
        previous_material = topic_lessons[current_index - 1]

    if (
        current_index >= 0
        and current_index < len(topic_lessons) - 1
    ):
        next_material = topic_lessons[current_index + 1]

    completed = False

    if session.get("role") == "student":
        student_email = get_student_email()
        progress_rows = get_progress_rows(student_email)

        completed = any(
            str(row.get("material_id")) == str(material_id)
            and is_completed(row)
            for row in progress_rows
        )

    return render_template(
        "study_material.html",
        material=material,
        page_content=page_content,
        current_page=current_page,
        total_pages=total_pages,
        previous_page=current_page - 1,
        next_page=current_page + 1,
        previous_material=previous_material,
        next_material=next_material,
        completed=completed,
        student_name=session.get("username", "Student")
    )


# --------------------------------------------------
# MARK STUDY MATERIAL AS COMPLETED
# --------------------------------------------------

@app.route("/mark-completed/<int:material_id>", methods=["POST"])
@login_required("student")
def mark_completed(material_id):
    student_email = get_student_email()

    if not student_email:
        flash(
            "Could not identify your student account. Please log in again.",
            "error"
        )
        return redirect(url_for("login"))

    try:
        material = fetch_one(
            "SELECT id FROM study_materials WHERE id = %s",
            (material_id,)
        )

        if not material:
            flash("Study material not found.", "error")
            return redirect(url_for("student_dashboard"))

        columns = get_columns("student_material_progress")

        required_columns = {"student_email", "material_id"}

        if not required_columns.issubset(columns):
            flash(
                "The progress table needs student_email and material_id columns.",
                "error"
            )
            return redirect(url_for("student_dashboard"))

        completed_column = first_existing(
            columns, ["completed", "is_completed"]
        )

        if not completed_column:
            flash(
                "The progress table needs a completed or is_completed column.",
                "error"
            )
            return redirect(url_for("student_dashboard"))

        existing = fetch_one(
            """
            SELECT *
            FROM student_material_progress
            WHERE student_email = %s AND material_id = %s
            LIMIT 1
            """,
            (student_email, material_id)
        )

        if existing:
            assignments = [f"`{completed_column}` = 1"]

            if "completed_at" in columns:
                assignments.append(
                    "`completed_at` = CURRENT_TIMESTAMP"
                )

            execute_query(
                """
                UPDATE student_material_progress
                SET
                """ + ", ".join(assignments) + """
                WHERE student_email = %s AND material_id = %s
                """,
                (student_email, material_id)
            )

        else:
            insert_columns = [
                "student_email",
                "material_id",
                completed_column
            ]

            placeholders = ["%s", "%s", "%s"]
            values = [student_email, material_id, 1]

            if "completed_at" in columns:
                insert_columns.append("completed_at")
                placeholders.append("CURRENT_TIMESTAMP")

            column_sql = ", ".join(
                f"`{column}`" for column in insert_columns
            )

            execute_query(
                f"""
                INSERT INTO student_material_progress ({column_sql})
                VALUES ({", ".join(placeholders)})
                """,
                tuple(values)
            )

        flash("Study material marked as completed!", "success")

    except Exception as error:
        print("Mark completed error:", repr(error))
        flash(
            "Could not update progress. Check the Flask terminal.",
            "error"
        )

    return_to = request.form.get("return_to", "")

    if re.fullmatch(r"/study-material/\d+", return_to):
        return redirect(return_to)

    return redirect(
        url_for("student_dashboard") + "#materials"
    )


# --------------------------------------------------
# GRADE PREDICTION AND HISTORY
# --------------------------------------------------

@app.route("/predict-grade", methods=["POST"])
@login_required("student")
def predict_grade():
    data = get_student_data()

    if model is None:
        data["prediction_error"] = (
            "The grade prediction model is unavailable. "
            "Check that grade_model.pkl exists beside app.py."
        )
        return render_template("student_dashboard.html", **data)

    try:
        if hasattr(model, "feature_names_in_"):
            model_features = list(model.feature_names_in_)
        else:
            model_features = [
                "school", "sex", "age", "address", "famsize",
                "pstatus", "medu", "fedu", "mjob", "fjob",
                "reason", "guardian", "traveltime", "studytime",
                "failures", "schoolsup", "famsup", "paid",
                "activities", "nursery", "higher", "absences",
                "g1", "g2"
            ]

        form_aliases = {
            "pstatus": ["pstatus", "Pstatus"],
            "medu": ["medu", "Medu"],
            "fedu": ["fedu", "Fedu"],
            "mjob": ["mjob", "Mjob"],
            "fjob": ["fjob", "Fjob"],
            "dalc": ["dalc", "Dalc"],
            "walc": ["walc", "Walc"],
        }

        numeric_columns = {
            "age", "medu", "fedu", "traveltime", "studytime",
            "failures", "absences", "g1", "g2",
            "famrel", "freetime", "goout", "dalc", "walc", "health"
        }

        input_values = {}

        for column in model_features:
            possible_names = form_aliases.get(column, [column])
            value = None

            for form_name in possible_names:
                value = request.form.get(form_name)

                if value is not None and value.strip():
                    break

            if value is None or not value.strip():
                raise ValueError(
                    f"Please provide a value for {column}."
                )

            value = value.strip()

            if column.lower() in numeric_columns:
                try:
                    input_values[column] = float(value)
                except ValueError:
                    raise ValueError(
                        f"Please enter a valid number for {column}."
                    )
            else:
                input_values[column] = value

        input_df = pd.DataFrame(
            [[input_values[column] for column in model_features]],
            columns=model_features
        )

        predicted_grade = float(model.predict(input_df)[0])
        predicted_grade = round(
            max(0.0, min(20.0, predicted_grade)), 2
        )

        data["prediction"] = predicted_grade
        data["g2"] = input_values.get("g2")

        # SAVE PREDICTION HISTORY

        try:
            history_columns = get_columns("prediction_history")
            insert_data = {}

            if "student_id" in history_columns:
                insert_data["student_id"] = get_student_id()

            elif "student_email" in history_columns:
                student_email = get_student_email()

                if student_email:
                    insert_data["student_email"] = student_email

            if "previous_grade" in history_columns:
                insert_data["previous_grade"] = input_values.get("g2", 0)

            grade_column = first_existing(
                history_columns,
                ["predicted_grade", "prediction", "predicted_g3", "grade"]
            )

            if grade_column:
                insert_data[grade_column] = predicted_grade

            if "g2" in history_columns:
                insert_data["g2"] = input_values.get("g2", 0)

            if "created_at" in history_columns:
                insert_data["created_at"] = datetime.now()

            if not insert_data:
                raise ValueError(
                    "No compatible columns found in prediction_history."
                )

            column_sql = ", ".join(
                f"`{column}`" for column in insert_data
            )
            placeholders = ", ".join(
                ["%s"] * len(insert_data)
            )

            execute_query(
                f"""
                INSERT INTO prediction_history ({column_sql})
                VALUES ({placeholders})
                """,
                tuple(insert_data.values())
            )

            if "student_id" in history_columns:
                data["prediction_history"] = fetch_all(
                    """
                    SELECT *
                    FROM prediction_history
                    WHERE student_id = %s
                    ORDER BY id DESC
                    """,
                    (get_student_id(),)
                )

            elif "student_email" in history_columns and get_student_email():
                data["prediction_history"] = fetch_all(
                    """
                    SELECT *
                    FROM prediction_history
                    WHERE student_email = %s
                    ORDER BY id DESC
                    """,
                    (get_student_email(),)
                )

        except Exception as history_error:
            print(
                "Prediction history save error:",
                repr(history_error)
            )
            data["prediction_error"] = (
                "Prediction was completed, but history could not be saved: "
                + str(history_error)
            )

    except Exception as error:
        print("Prediction error:", repr(error))
        data["prediction_error"] = str(error)

    return render_template(
        "student_dashboard.html",
        **data
    )


# --------------------------------------------------
# TEACHER DASHBOARD
# --------------------------------------------------

@app.route("/teacher-dashboard")
@login_required("teacher")
def teacher_dashboard():
    try:
        materials = fetch_all(
            "SELECT * FROM study_materials ORDER BY id DESC"
        )

        for material in materials:
            material["title"] = normalize_material_title(
                material.get("title")
            )

            saved_topic = material.get("topic")

            if saved_topic and str(saved_topic).strip():
                material["topic"] = str(saved_topic).strip()
            else:
                material["topic"] = infer_topic(material)

        materials_by_topic = {}

        for material in materials:
            topic = material.get("topic") or "Other Topics"

            if topic not in materials_by_topic:
                materials_by_topic[topic] = []

            materials_by_topic[topic].append(material)

    except Exception as error:
        print("Teacher materials error:", repr(error))
        materials = []
        materials_by_topic = {}

    try:
        quizzes = fetch_all(
            "SELECT * FROM quizzes ORDER BY id DESC"
        )

        for quiz in quizzes:
            normalize_quiz(quiz)

    except Exception as error:
        print("Teacher quizzes error:", repr(error))
        quizzes = []

    students = []
    total_students = 0

    try:
        columns = get_columns("students")

        id_column = first_existing(
            columns, ["id", "student_id"]
        )
        name_column = first_existing(
            columns, ["name", "student_name", "username"]
        )
        email_column = first_existing(columns, ["email"])

        if name_column and email_column:
            if id_column:
                students = fetch_all(
                    f"""
                    SELECT `{id_column}` AS student_id,
                           `{name_column}` AS student_name,
                           `{email_column}` AS student_email
                    FROM students
                    ORDER BY `{id_column}` DESC
                    """
                )
            else:
                students = fetch_all(
                    f"""
                    SELECT `{name_column}` AS student_name,
                           `{email_column}` AS student_email
                    FROM students
                    ORDER BY `{name_column}` ASC
                    """
                )

        total_students = len(students)

    except Exception as error:
        print("Teacher student list error:", repr(error))

    return render_template(
        "teacher_dashboard.html",
        materials=materials,
        materials_by_topic=materials_by_topic,
        quizzes=quizzes,
        students=students,
        total_students=total_students,
        session=session
    )


# --------------------------------------------------
# ADD STUDY MATERIAL
# --------------------------------------------------

@app.route("/add-material", methods=["POST"])
@login_required("teacher")
def add_material():
    subject = (
        request.form.get("subject") or "Engineering Mathematics"
    ).strip()

    topic = (request.form.get("topic") or "").strip()
    title = (request.form.get("title") or "").strip()
    description = (request.form.get("description") or "").strip()

    lesson_content = (
        request.form.get("lesson_content")
        or request.form.get("content")
        or ""
    ).strip()

    video_link = (request.form.get("video_link") or "").strip()

    old_link = (
        request.form.get("material_link")
        or request.form.get("link")
        or ""
    ).strip()

    if not video_link:
        video_link = old_link

    if not topic or not title:
        flash("Please enter the topic and lesson title.", "error")
        return redirect(url_for("teacher_dashboard"))

    if not lesson_content:
        flash(
            "Please enter lesson notes before saving the material.",
            "error"
        )
        return redirect(url_for("teacher_dashboard"))

    if len(title) > 255:
        flash(
            "The lesson title must be 255 characters or fewer.",
            "error"
        )
        return redirect(url_for("teacher_dashboard"))

    if video_link:
        parsed = urlparse(video_link)

        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            flash(
                "Please enter a valid video URL beginning with http:// or https://.",
                "error"
            )
            return redirect(url_for("teacher_dashboard"))

    try:
        columns = get_columns("study_materials")

        requested_values = {
            "subject": subject,
            "topic": topic,
            "title": title,
            "description": description,
            "lesson_content": lesson_content,
            "video_link": video_link or None,
            "material_link": video_link or None
        }

        values = {
            column: value
            for column, value in requested_values.items()
            if column in columns
        }

        if "title" not in values:
            raise ValueError(
                "The study_materials table needs a title column."
            )

        comparison_columns = [
            column
            for column in (
                "subject",
                "topic",
                "title",
                "description",
                "lesson_content"
            )
            if column in columns and column in values
        ]

        if comparison_columns:
            conditions = " AND ".join(
                f"`{column}` <=> %s"
                for column in comparison_columns
            )

            comparison_values = tuple(
                values[column]
                for column in comparison_columns
            )

            existing = fetch_one(
                f"""
                SELECT id
                FROM study_materials
                WHERE {conditions}
                LIMIT 1
                """,
                comparison_values
            )

            if existing:
                flash(
                    "This study material already exists. "
                    "No duplicate was added.",
                    "error"
                )
                return redirect(url_for("teacher_dashboard"))

        column_sql = ", ".join(
            f"`{column}`" for column in values
        )
        placeholders = ", ".join(
            ["%s"] * len(values)
        )

        execute_query(
            f"""
            INSERT INTO study_materials ({column_sql})
            VALUES ({placeholders})
            """,
            tuple(values.values())
        )

        flash(
            "Lesson saved successfully! Students can now open it inside SmartEdu.",
            "success"
        )

    except Exception as error:
        print("Add material error:", repr(error))
        flash(
            "Could not save the lesson. Check the Flask terminal.",
            "error"
        )

    return redirect(url_for("teacher_dashboard"))


# --------------------------------------------------
# ADD QUIZ
# --------------------------------------------------

@app.route("/add-quiz", methods=["POST"])
@login_required("teacher")
def add_quiz():
    title = (
        request.form.get("quiz_title")
        or request.form.get("title")
        or ""
    ).strip()

    topic = (
        request.form.get("topic")
        or request.form.get("quiz_topic")
        or ""
    ).strip()

    subject = (
        request.form.get("subject") or "Engineering Mathematics"
    ).strip()

    try:
        num_questions = int(
            request.form.get("num_questions")
            or request.form.get("number_of_questions")
            or request.form.get("question_count")
            or 0
        )
        duration = int(request.form.get("duration") or 0)

    except ValueError:
        flash(
            "Question count and duration must be numbers.",
            "error"
        )
        return redirect(url_for("teacher_dashboard"))

    if not title or not topic or num_questions < 1 or duration < 1:
        flash("Please fill in all quiz fields correctly.", "error")
        return redirect(url_for("teacher_dashboard"))

    try:
        columns = get_columns("quizzes")

        title_column = first_existing(
            columns, ["quiz_title", "title"]
        )
        count_column = first_existing(
            columns,
            ["num_questions", "number_of_questions", "question_count"]
        )

        requested = {
            title_column: title,
            "topic": topic,
            count_column: num_questions,
            "duration": duration,
            "subject": subject
        }

        values = {
            column: value
            for column, value in requested.items()
            if column and column in columns
        }

        if not title_column:
            raise ValueError(
                "The quizzes table needs a title column."
            )

        column_sql = ", ".join(
            f"`{column}`" for column in values
        )
        placeholders = ", ".join(["%s"] * len(values))

        execute_query(
            f"""
            INSERT INTO quizzes ({column_sql})
            VALUES ({placeholders})
            """,
            tuple(values.values())
        )

        flash("Quiz created successfully.", "success")

    except Exception as error:
        print("Add quiz error:", repr(error))
        flash(
            "Could not create the quiz. Check the Flask terminal.",
            "error"
        )

    return redirect(url_for("teacher_dashboard"))


# --------------------------------------------------
# DELETE QUIZ
# --------------------------------------------------

@app.route("/delete-quiz/<int:quiz_id>", methods=["POST"])
@login_required("teacher")
def delete_quiz(quiz_id):
    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        cursor.execute(
            "SELECT id FROM quizzes WHERE id = %s",
            (quiz_id,)
        )

        if not cursor.fetchone():
            flash("Quiz not found.", "error")
            return redirect(url_for("teacher_dashboard"))

        cursor.execute("SHOW TABLES")
        tables = {
            list(row.values())[0]
            for row in cursor.fetchall()
        }

        attempt_ids = []

        if "quiz_attempts" in tables:
            cursor.execute("SHOW COLUMNS FROM quiz_attempts")
            attempt_columns = {
                row["Field"] for row in cursor.fetchall()
            }

            if {"id", "quiz_id"}.issubset(attempt_columns):
                cursor.execute(
                    "SELECT id FROM quiz_attempts WHERE quiz_id = %s",
                    (quiz_id,)
                )
                attempt_ids = [
                    row["id"] for row in cursor.fetchall()
                ]

        if attempt_ids and "quiz_attempt_answers" in tables:
            cursor.execute(
                "SHOW COLUMNS FROM quiz_attempt_answers"
            )
            answer_columns = {
                row["Field"] for row in cursor.fetchall()
            }

            if "attempt_id" in answer_columns:
                placeholders = ", ".join(
                    ["%s"] * len(attempt_ids)
                )

                cursor.execute(
                    f"""
                    DELETE FROM quiz_attempt_answers
                    WHERE attempt_id IN ({placeholders})
                    """,
                    tuple(attempt_ids)
                )

        if "quiz_attempts" in tables:
            cursor.execute(
                "DELETE FROM quiz_attempts WHERE quiz_id = %s",
                (quiz_id,)
            )

        if "quiz_questions" in tables:
            cursor.execute(
                "DELETE FROM quiz_questions WHERE quiz_id = %s",
                (quiz_id,)
            )

        cursor.execute(
            "DELETE FROM quizzes WHERE id = %s",
            (quiz_id,)
        )

        connection.commit()
        flash("Quiz deleted successfully.", "success")

    except Exception as error:
        if connection:
            connection.rollback()

        print("Delete quiz error:", repr(error))
        flash(
            "Quiz could not be deleted. Check the Flask terminal.",
            "error"
        )

    finally:
        if cursor:
            cursor.close()

        if connection:
            connection.close()

    return redirect(url_for("teacher_dashboard"))


# --------------------------------------------------
# QUIZ LISTS
# --------------------------------------------------

@app.route("/teacher-quizzes")
@login_required("teacher")
def teacher_quizzes():
    quizzes = fetch_all(
        "SELECT * FROM quizzes ORDER BY id DESC"
    )

    for quiz in quizzes:
        normalize_quiz(quiz)

    return render_template(
        "teacher_quizzes.html",
        quizzes=quizzes,
        session=session
    )


@app.route("/student-quizzes")
@login_required("student")
def student_quizzes():
    quizzes = fetch_all(
        "SELECT * FROM quizzes ORDER BY id DESC"
    )

    for quiz in quizzes:
        normalize_quiz(quiz)

    return render_template(
        "student_quizzes.html",
        quizzes=quizzes,
        session=session
    )


# --------------------------------------------------
# TEACHER: ADD QUIZ QUESTIONS
# --------------------------------------------------

@app.route(
    "/teacher-quiz-questions/<int:quiz_id>",
    methods=["GET", "POST"]
)
@login_required("teacher")
def teacher_quiz_questions(quiz_id):
    quiz = fetch_one(
        "SELECT * FROM quizzes WHERE id = %s",
        (quiz_id,)
    )

    if not quiz:
        flash("Quiz not found.", "error")
        return redirect(url_for("teacher_quizzes"))

    normalize_quiz(quiz)

    if request.method == "POST":
        question_text = (
            request.form.get("question_text")
            or request.form.get("question")
            or ""
        ).strip()

        option_a = (request.form.get("option_a") or "").strip()
        option_b = (request.form.get("option_b") or "").strip()
        option_c = (request.form.get("option_c") or "").strip()
        option_d = (request.form.get("option_d") or "").strip()

        correct_option = (
            request.form.get("correct_option") or ""
        ).strip().upper()

        if not all([
            question_text, option_a, option_b,
            option_c, option_d, correct_option
        ]):
            flash(
                "Fill in the question, all four options, and the correct answer.",
                "error"
            )
            return redirect(
                url_for("teacher_quiz_questions", quiz_id=quiz_id)
            )

        if correct_option not in ("A", "B", "C", "D"):
            flash("Select a valid correct option.", "error")
            return redirect(
                url_for("teacher_quiz_questions", quiz_id=quiz_id)
            )

        try:
            execute_query(
                """
                INSERT INTO quiz_questions
                    (quiz_id, question_text, option_a, option_b,
                     option_c, option_d, correct_option)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    quiz_id,
                    question_text,
                    option_a,
                    option_b,
                    option_c,
                    option_d,
                    correct_option
                )
            )

            flash("Question added successfully!", "success")

        except Exception as error:
            print("Add question error:", repr(error))
            flash(
                "Could not save the question. Check the Flask terminal.",
                "error"
            )

        return redirect(
            url_for("teacher_quiz_questions", quiz_id=quiz_id)
        )

    questions = fetch_all(
        """
        SELECT id, quiz_id, question_text,
               option_a, option_b, option_c, option_d
        FROM quiz_questions
        WHERE quiz_id = %s
        ORDER BY id
        """,
        (quiz_id,)
    )

    return render_template(
        "teacher_quiz_questions.html",
        quiz=quiz,
        questions=questions,
        session=session
    )


# --------------------------------------------------
# STUDENT: TAKE QUIZ AND SAVE ANSWERS
# --------------------------------------------------

@app.route("/take-quiz/<int:quiz_id>", methods=["GET", "POST"])
@login_required("student")
def take_quiz(quiz_id):
    quiz_template_path = TEMPLATE_DIR / "take_quiz.html"

    quiz = fetch_one(
        "SELECT * FROM quizzes WHERE id = %s",
        (quiz_id,)
    )

    if not quiz:
        flash("Quiz not found.", "error")
        return redirect(url_for("student_quizzes"))

    normalize_quiz(quiz)

    questions = fetch_all(
        """
        SELECT id, quiz_id, question_text,
               option_a, option_b, option_c, option_d, correct_option
        FROM quiz_questions
        WHERE quiz_id = %s
        ORDER BY id
        """,
        (quiz_id,)
    )

    if request.method == "POST":
        if not questions:
            flash("This quiz has no questions yet.", "error")
            return redirect(url_for("student_quizzes"))

        student_id = get_student_id()
        score = 0
        answers_to_save = []

        for question in questions:
            selected = (
                request.form.get(str(question["id"])) or ""
            ).strip().upper()

            if selected not in ("A", "B", "C", "D"):
                flash(
                    "Please answer every question before submitting.",
                    "error"
                )
                return redirect(
                    url_for("take_quiz", quiz_id=quiz_id)
                )

            correct = (
                question.get("correct_option") or ""
            ).strip().upper()

            if correct not in ("A", "B", "C", "D"):
                flash(
                    f"Question {question['id']} has an invalid correct answer.",
                    "error"
                )
                return redirect(
                    url_for("take_quiz", quiz_id=quiz_id)
                )

            is_correct_answer = int(selected == correct)
            score += is_correct_answer

            answers_to_save.append({
                "question_id": question["id"],
                "selected_option": selected,
                "is_correct": is_correct_answer
            })

        total_questions = len(questions)
        percentage = round(
            score * 100 / total_questions, 2
        )

        connection = None
        cursor = None

        try:
            connection = get_connection()
            cursor = connection.cursor()

            attempt_columns = get_columns("quiz_attempts")

            attempt_values = {
                "student_id": student_id,
                "quiz_id": quiz_id,
                "score": score,
                "total_questions": total_questions,
                "percentage": percentage
            }

            missing = set(attempt_values) - attempt_columns

            if missing:
                raise ValueError(
                    "quiz_attempts is missing columns: "
                    + ", ".join(sorted(missing))
                )

            names = list(attempt_values.keys())

            column_sql = ", ".join(
                f"`{name}`" for name in names
            )
            placeholders = ", ".join(["%s"] * len(names))

            cursor.execute(
                f"""
                INSERT INTO quiz_attempts ({column_sql})
                VALUES ({placeholders})
                """,
                tuple(attempt_values[name] for name in names)
            )

            attempt_id = cursor.lastrowid

            answer_columns = get_columns("quiz_attempt_answers")

            required_answer_columns = {
                "attempt_id",
                "question_id",
                "selected_option",
                "is_correct"
            }

            missing_answers = (
                required_answer_columns - answer_columns
            )

            if missing_answers:
                raise ValueError(
                    "quiz_attempt_answers is missing columns: "
                    + ", ".join(sorted(missing_answers))
                )

            for answer in answers_to_save:
                cursor.execute(
                    """
                    INSERT INTO quiz_attempt_answers
                        (attempt_id, question_id,
                         selected_option, is_correct)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (
                        attempt_id,
                        answer["question_id"],
                        answer["selected_option"],
                        answer["is_correct"]
                    )
                )

            connection.commit()

            return redirect(
                url_for("quiz_result", attempt_id=attempt_id)
            )

        except Exception as error:
            if connection:
                connection.rollback()

            print("Quiz submission error:", repr(error))
            flash(
                "Could not save the quiz attempt. Check the Flask terminal.",
                "error"
            )

        finally:
            if cursor:
                cursor.close()

            if connection:
                connection.close()

    student_questions = [
        {
            "id": question["id"],
            "quiz_id": question["quiz_id"],
            "question_text": question["question_text"],
            "option_a": question["option_a"],
            "option_b": question["option_b"],
            "option_c": question["option_c"],
            "option_d": question["option_d"]
        }
        for question in questions
    ]

    if not quiz_template_path.is_file():
        flash("The quiz page template is missing.", "error")
        return redirect(url_for("student_quizzes"))

    return render_template(
        "take_quiz.html",
        quiz=quiz,
        questions=student_questions,
        session=session
    )


# --------------------------------------------------
# QUIZ RESULT
# --------------------------------------------------

@app.route("/quiz-result/<int:attempt_id>")
@login_required("student")
def quiz_result(attempt_id):
    student_id = get_student_id()

    try:
        attempt_columns = get_columns("quiz_attempts")
        quiz_columns = get_columns("quizzes")

        if not {"id", "quiz_id", "student_id"}.issubset(
            attempt_columns
        ):
            raise ValueError(
                "quiz_attempts needs id, quiz_id, and student_id."
            )

        title_column = first_existing(
            quiz_columns, ["quiz_title", "title"]
        )

        title_select = (
            f"q.`{title_column}` AS quiz_title"
            if title_column else "'Quiz' AS quiz_title"
        )

        attempt = fetch_one(
            f"""
            SELECT a.*, {title_select}
            FROM quiz_attempts a
            JOIN quizzes q ON q.id = a.quiz_id
            WHERE a.id = %s AND a.student_id = %s
            """,
            (attempt_id, student_id)
        )

    except Exception as error:
        print("Quiz result error:", repr(error))
        attempt = None

    if not attempt:
        flash("Quiz result not found.", "error")
        return redirect(url_for("student_quizzes"))

    attempt["quiz_title"] = attempt.get("quiz_title") or "Quiz"

    if attempt.get("total_questions"):
        attempt["percentage"] = round(
            float(attempt.get("score", 0)) * 100
            / attempt["total_questions"]
        )
    else:
        attempt["percentage"] = 0

    return render_template(
        "quiz_result.html",
        attempt=attempt,
        session=session
    )


# --------------------------------------------------
# ERROR HANDLERS
# --------------------------------------------------

@app.errorhandler(404)
def page_not_found(error):
    return "Page not found. Check the URL and route name.", 404


@app.errorhandler(500)
def internal_error(error):
    return "An internal error occurred. Check the Flask terminal.", 500


# --------------------------------------------------
# START APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True)