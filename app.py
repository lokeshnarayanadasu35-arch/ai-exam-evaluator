import os
import re
import time
import fitz
import json
import zipfile
from io import BytesIO
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from gtts import gTTS

from src.gemini_service import (
    analyze_question_file,
    read_answer_file,
    evaluate_answers,
    chat_with_ai,
    transcribe_audio,
)
from src.reporting import build_report_pdf

load_dotenv()

st.set_page_config(
    page_title="AI Exam Evaluator",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def safe_filename(value: str) -> str:
    """Create a safe filename from a student name or uploaded filename."""
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    return value.strip("._") or "student"


def answer_in_language(text: str, language_name: str) -> str:
    return (
        f"Respond in {language_name}. "
        f"Keep technical terms and question IDs accurate.\n\n{text}"
    )


def make_audio(text: str, lang_name: str):
    codes = {
        "English": "en",
        "Hindi": "hi",
        "Telugu": "te",
        "Marathi": "mr",
        "Tamil": "ta",
        "Kannada": "kn",
        "Bengali": "bn",
        "Gujarati": "gu",
        "Urdu": "ur",
    }
    code = codes.get(lang_name, "en")
    try:
        audio = BytesIO()
        gTTS(text=str(text)[:4500], lang=code).write_to_fp(audio)
        audio.seek(0)
        return audio.getvalue()
    except Exception:
        return None


def evaluate_one_student(
    uploaded_file,
    student_name: str,
    questions: dict,
    api_key: str,
    model: str,
    language: str,
    rubric: str,
) -> dict:
    """
    Reuses the project's existing read_answer_file() and evaluate_answers()
    functions. Each student's file is read and evaluated independently.
    """
    file_bytes = uploaded_file.getvalue()
    if not file_bytes:
        raise ValueError("The uploaded answer sheet is empty.")

    extracted = read_answer_file(
        file_bytes,
        uploaded_file.type,
        api_key,
        model,
        language,
    )

    result = evaluate_answers(
        questions,
        extracted,
        api_key,
        model,
        answer_in_language(
            rubric or "No additional rubric supplied.",
            language,
        ),
    )

    if not isinstance(result, dict):
        raise ValueError(
            "evaluate_answers() did not return a dictionary. "
            "Check src/gemini_service.py."
        )

    result["student_name"] = student_name
    result["source_file"] = uploaded_file.name

    # Ensure the report has a predictable evaluations list.
    if not isinstance(result.get("evaluations", []), list):
        result["evaluations"] = []

    return result


def inspect_diagrams_with_gemini(
    uploaded_file,
    questions: dict,
    api_key: str,
    model: str,
    language: str,
    max_pages: int = 12,
) -> list:
    """
    Supplemental visual inspection of answer-sheet pages.

    This produces teacher-review observations only. It does not add marks,
    because the existing evaluator's question-to-page mapping and marking
    rubric must be verified before diagram marks can safely be combined.
    """
    try:
        import fitz  # PyMuPDF
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "Diagram inspection requires PyMuPDF and google-genai. "
            "Install them with: pip install pymupdf google-genai"
        ) from exc

    file_bytes = uploaded_file.getvalue()
    mime_type = (uploaded_file.type or "").lower()
    pages = []

    if mime_type == "application/pdf" or uploaded_file.name.lower().endswith(".pdf"):
        document = fitz.open(stream=file_bytes, filetype="pdf")
        try:
            total = min(len(document), max_pages)
            for page_index in range(total):
                page = document.load_page(page_index)
                pix = page.get_pixmap(
                    matrix=fitz.Matrix(1.8, 1.8),
                    alpha=False,
                )
                pages.append((page_index + 1, pix.tobytes("png"), "image/png"))
        finally:
            document.close()
    elif mime_type in ("image/png", "image/jpeg", "image/webp"):
        pages.append((1, file_bytes, mime_type))
    else:
        raise ValueError(f"Unsupported file type for diagram inspection: {mime_type}")

    if not pages:
        return []

    client = genai.Client(api_key=api_key)

    question_context = json.dumps(
        questions,
        ensure_ascii=False,
        indent=2,
    )
    prompt = f"""
You are assisting a teacher reviewing a student's handwritten examination.

Question paper structure:
{question_context}

Inspect this one answer-sheet page visually. Respond in {language}.
Identify visible diagrams, charts, graphs, circuits, flowcharts, or labelled
drawings. Do not invent details and do not assume a diagram is correct merely
because it resembles a familiar diagram.

For each visible diagram, report:
- likely question ID, only if reasonably identifiable
- diagram type
- visible components and labels
- missing or unclear components, only when assessable
- visible structural or labelling issues
- concise teacher-review explanation
- confidence: high, medium, or low
- whether teacher review is needed

If no diagram is visible, say so.

Return only valid JSON:
{{
  "page_number": 1,
  "diagrams": [
    {{
      "question_id": "",
      "diagram_type": "",
      "components_identified": [],
      "labels_identified": [],
      "missing_or_unclear_components": [],
      "possible_issues": [],
      "explanation": "",
      "confidence": "low",
      "needs_teacher_review": true
    }}
  ],
  "page_notes": ""
}}
"""

    observations = []
    for page_number, image_bytes, page_mime in pages:
        response = client.models.generate_content(
            model=model,
            contents=[
                prompt,
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type=page_mime,
                ),
            ],
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )

        raw = response.text or "{}"
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                parsed = {
                    "page_number": page_number,
                    "diagrams": [],
                    "page_notes": "Gemini returned an unreadable response.",
                    "needs_teacher_review": True,
                }
            else:
                parsed = json.loads(match.group())

        parsed["page_number"] = page_number
        observations.append(parsed)

    return observations


def calculate_totals(result: dict) -> tuple[float, float]:
    rows = result.get("evaluations", [])
    total = sum(
        float(item.get("awarded_marks", 0) or 0)
        for item in rows
    )
    maximum = sum(
        float(item.get("max_marks", 0) or 0)
        for item in rows
        if item.get("status") != "not_attempted"
    )
    result["total_marks"] = total
    result["maximum_attempted_marks"] = maximum
    return total, maximum


def build_class_dataframe(batch_results: list) -> pd.DataFrame:
    rows = []
    for entry in batch_results:
        result = entry.get("result", {})
        if entry.get("status") != "Success":
            continue

        total, maximum = calculate_totals(result)
        percentage = (total / maximum * 100) if maximum > 0 else 0.0

        rows.append({
            "Student": result.get("student_name", entry.get("student_name", "Student")),
            "Total Marks": round(total, 2),
            "Maximum Marks": round(maximum, 2),
            "Percentage": round(percentage, 2),
            "Status": "Evaluated",
        })

    df = pd.DataFrame(
        rows,
        columns=[
            "Student",
            "Total Marks",
            "Maximum Marks",
            "Percentage",
            "Status",
        ],
    )

    if not df.empty:
        df = df.sort_values(
            by=["Percentage", "Total Marks"],
            ascending=[False, False],
        ).reset_index(drop=True)
        df.insert(0, "Rank", range(1, len(df) + 1))

    return df


def build_reports_zip(batch_results: list) -> bytes:
    """Create a ZIP containing one PDF report per successfully evaluated student."""
    memory_file = BytesIO()
    with zipfile.ZipFile(
        memory_file,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        for index, entry in enumerate(batch_results, start=1):
            if entry.get("status") != "Success":
                continue

            result = entry.get("result", {})
            pdf_bytes = build_report_pdf(result)
            name = safe_filename(result.get("student_name", f"student_{index}"))
            archive.writestr(f"{name}_exam_report.pdf", pdf_bytes)

    memory_file.seek(0)
    return memory_file.getvalue()


# ---------------------------------------------------------------------
# Top Navbar & Theme
# ---------------------------------------------------------------------

model = "gemini-3.5-flash-lite"


def _load_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key:
        return key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


api_key = _load_api_key()

nav_left, nav_theme, nav_lang = st.columns([3.6, 1.2, 1.4], vertical_alignment="center")

with nav_left:
    st.markdown(
        """
        <div class="nav-brand">
            <span class="nav-logo">🧠</span>
            <div>
                <div class="nav-title">AI-Based Exam Evaluator</div>
                <div class="nav-subtitle">Analyze question papers, grade handwritten answers, inspect diagrams &amp; export reports</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with nav_theme:
    theme = st.selectbox("Appearance", ["Dark", "Light"], index=0)

with nav_lang:
    language = st.selectbox(
        "AI response language",
        [
            "English", "Hindi", "Telugu", "Marathi", "Tamil",
            "Kannada", "Bengali", "Gujarati", "Urdu", "Other",
        ],
    )
    if language == "Other":
        language = st.text_input("Enter language", "English")

st.markdown('<div class="nav-divider"></div>', unsafe_allow_html=True)

if theme == "Dark":
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
        [data-testid="stHeader"] { background: transparent !important; }
        .block-container { padding-top: 4rem !important; padding-bottom: 2.5rem; max-width: 1280px; }
        .stApp {
            background: radial-gradient(circle at top right, #172036 0%, #0b1120 55%, #090d16 100%);
            color: #f1f5f9;
        }
        .nav-brand { display: flex; align-items: center; gap: 0.85rem; padding: 0.25rem 0; }
        .nav-logo {
            font-size: 1.75rem;
            background: linear-gradient(135deg, #3b82f6, #8b5cf6);
            padding: 0.45rem 0.65rem;
            border-radius: 12px;
            line-height: 1;
            box-shadow: 0 4px 14px rgba(59, 130, 246, 0.25);
        }
        .nav-title { font-size: 1.45rem; font-weight: 700; letter-spacing: -0.02em; color: #f8fafc; }
        .nav-subtitle { font-size: 0.85rem; color: #94a3b8; margin-top: 0.1rem; }
        .nav-divider {
            height: 1px;
            background: linear-gradient(90deg, rgba(59,130,246,0.45), rgba(148,163,184,0.18), transparent);
            margin: 0.65rem 0 1.25rem 0;
        }
        [data-testid="stHorizontalBlock"]:first-of-type {
            background: rgba(18, 26, 45, 0.85);
            border: 1px solid #23304c;
            border-radius: 14px;
            padding: 0.75rem 1.1rem;
            align-items: center;
        }
        [data-testid="stHorizontalBlock"]:first-of-type [data-testid="stSelectbox"] {
            margin-bottom: 0 !important;
        }
        [data-testid="stSelectbox"] > div > div {
            background-color: #151e32;
            border: 1px solid #2a3958;
            border-radius: 10px;
        }
        .stTabs [data-baseweb="tab-list"] {
            display: flex;
            flex-wrap: nowrap;
            justify-content: space-between;
            gap: 0.5rem;
            background: #121a2d;
            padding: 0.4rem;
            border-radius: 12px;
            border: 1px solid #23304c;
            overflow-x: auto;
        }
        .stTabs [data-baseweb="tab"] {
            flex: 1 1 0;
            justify-content: center;
            white-space: nowrap;
            border-radius: 8px;
            padding: 0.55rem 1rem;
            font-weight: 600;
            color: #94a3b8;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #2563eb, #4f46e5) !important;
            color: #ffffff !important;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #2563eb, #4f46e5);
            border: none;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.5rem 1.2rem;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.3);
        }
        .stButton > button { border-radius: 10px; }
        [data-testid="stFileUploaderDropzone"] {
            background: #11192b;
            border: 1.5px dashed #33476b;
            border-radius: 12px;
        }
        [data-testid="stChatMessage"] {
            background: #121a2d;
            border: 1px solid #263450;
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
        [data-testid="stHeader"] { background: transparent !important; }
        .block-container { padding-top: 4rem !important; padding-bottom: 2.5rem; max-width: 1280px; }
        .stApp {
            background: linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%) !important;
            color: #0f172a !important;
        }
        .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
        [data-testid="stWidgetLabel"] p, [data-testid="stCaptionContainer"] {
            color: #0f172a !important;
        }
        [data-testid="stSelectbox"] > div > div {
            background-color: #ffffff !important;
            color: #0f172a !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 10px;
        }
        [data-testid="stSelectbox"] svg { fill: #0f172a !important; }
        [data-testid="stTextInput"] input {
            background-color: #ffffff !important;
            color: #0f172a !important;
            border: 1px solid #cbd5e1 !important;
        }
        [data-testid="stFileUploaderDropzone"] * { color: #334155 !important; }
        .stButton > button[kind="primary"] * { color: #ffffff !important; }
        .nav-brand { display: flex; align-items: center; gap: 0.85rem; padding: 0.25rem 0; }
        .nav-logo {
            font-size: 1.75rem;
            background: linear-gradient(135deg, #2563eb, #6366f1);
            padding: 0.45rem 0.65rem;
            border-radius: 12px;
            line-height: 1;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.2);
        }
        .nav-title { font-size: 1.45rem; font-weight: 700; letter-spacing: -0.02em; color: #0f172a; }
        .nav-subtitle { font-size: 0.85rem; color: #475569; margin-top: 0.1rem; }
        .nav-divider {
            height: 1px;
            background: linear-gradient(90deg, rgba(37,99,235,0.35), rgba(148,163,184,0.3), transparent);
            margin: 0.65rem 0 1.25rem 0;
        }
        [data-testid="stHorizontalBlock"]:first-of-type {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 0.75rem 1.1rem;
            align-items: center;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stHorizontalBlock"]:first-of-type [data-testid="stSelectbox"] {
            margin-bottom: 0 !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            display: flex;
            flex-wrap: nowrap;
            justify-content: space-between;
            gap: 0.5rem;
            background: #ffffff;
            padding: 0.4rem;
            border-radius: 12px;
            border: 1px solid #e2e8f0;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            overflow-x: auto;
        }
        .stTabs [data-baseweb="tab"] {
            flex: 1 1 0;
            justify-content: center;
            white-space: nowrap;
            border-radius: 8px;
            padding: 0.55rem 1rem;
            font-weight: 600;
            color: #475569;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #2563eb, #4f46e5) !important;
            color: #ffffff !important;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #2563eb, #4f46e5);
            border: none;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.5rem 1.2rem;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.22);
        }
        .stButton > button { border-radius: 10px; }
        [data-testid="stFileUploaderDropzone"] {
            background: #ffffff;
            border: 1.5px dashed #cbd5e1;
            border-radius: 12px;
        }
        [data-testid="stChatMessage"] {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def require_key():
    if not api_key:
        st.error(
            "GEMINI_API_KEY is not configured. Add it to your .env file "
            "or Streamlit App settings → Secrets."
        )
        st.stop()


# ---------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------

defaults = {
    "questions": None,
    "results": None,
    "student_name": "Student",
    "chat_history": [],
    "last_audio_text": "",
    "batch_results": [],
    "selected_batch_student": None,
    "rubric_text": "",
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "1 · Question paper",
    "2 · Answer sheets",
    "3 · Results & reports",
    "4 · AI chat & voice",
])


# ---------------------------------------------------------------------
# Tab 1: Question paper
# ---------------------------------------------------------------------

with tab1:
    st.subheader("Upload and analyze the question paper")

    qp = st.file_uploader(
        "Question paper (PDF or image)",
        type=["pdf", "png", "jpg", "jpeg", "webp"],
        key="qp_upload",
    )

    if qp and st.button("Analyze question paper", type="primary"):
        require_key()
        try:
            with st.spinner("Reading and structuring the question paper..."):
                questions = analyze_question_file(
                    qp.getvalue(),
                    qp.type,
                    api_key,
                    model,
                    language,
                )

            if not isinstance(questions, dict):
                raise ValueError("Question analysis did not return a JSON object.")

            st.session_state.questions = questions
            st.session_state.results = None
            st.session_state.batch_results = []
            st.success("Question structure extracted. Review it before grading.")
        except Exception as exc:
            st.error(f"Could not analyze the question paper: {exc}")

    if st.session_state.questions:
        st.markdown("### Review extracted questions")

        edited = st.text_area(
            "Editable question JSON",
            value=json.dumps(
                st.session_state.questions,
                ensure_ascii=False,
                indent=2,
            ),
            height=420,
            key="question_json_editor",
        )

        left, right = st.columns(2)

        with left:
            if st.button("Save verified questions"):
                try:
                    data = json.loads(edited)
                    if (
                        not isinstance(data, dict)
                        or not isinstance(data.get("questions"), list)
                    ):
                        raise ValueError(
                            "Expected an object containing a 'questions' array."
                        )
                    st.session_state.questions = data
                    st.success("Verified question structure saved.")
                except Exception as exc:
                    st.error(f"Invalid JSON: {exc}")

        with right:
            st.download_button(
                "Download question JSON",
                data=edited,
                file_name="question_structure.json",
                mime="application/json",
            )


# ---------------------------------------------------------------------
# Tab 2: Single and multiple student evaluation
# ---------------------------------------------------------------------

with tab2:
    st.subheader("Upload student answer sheets")

    if not st.session_state.questions:
        st.info("Analyze and save a question paper in Step 1 first.")
    else:
        rubric = st.text_area(
            "Additional marking guidance (optional)",
            value=st.session_state.rubric_text,
            placeholder=(
                "Example: Award 1 mark for each correct law and "
                "2 marks for a relevant example."
            ),
            height=90,
            key="rubric_input",
        )
        st.session_state.rubric_text = rubric

        st.markdown("### Evaluate one student")
        single_col1, single_col2 = st.columns(2)

        with single_col1:
            student = st.text_input(
                "Student name / ID",
                value=st.session_state.student_name,
                key="single_student_name",
            )

        with single_col2:
            single_file = st.file_uploader(
                "One answer sheet (PDF or image)",
                type=["pdf", "png", "jpg", "jpeg", "webp"],
                key="single_answer_upload",
            )

        diagram_single = st.checkbox(
            "Also run separate Gemini Vision diagram inspection",
            value=False,
            key="diagram_single",
            help=(
                "Adds visual observations for teacher review. "
                "It does not automatically change marks."
            ),
        )

        if single_file and st.button(
            "Read and evaluate this student",
            type="primary",
            key="evaluate_single",
        ):
            require_key()
            student_name = student.strip() or "Student"
            st.session_state.student_name = student_name

            try:
                with st.spinner("Reading and evaluating the answer sheet..."):
                    result = evaluate_one_student(
                        single_file,
                        student_name,
                        st.session_state.questions,
                        api_key,
                        model,
                        language,
                        rubric,
                    )

                if diagram_single:
                    with st.spinner("Inspecting diagrams with Gemini Vision..."):
                        result["diagram_analysis"] = inspect_diagrams_with_gemini(
                            single_file,
                            st.session_state.questions,
                            api_key,
                            model,
                            language,
                        )

                st.session_state.results = result
                st.success(
                    "Evaluation draft generated. Review every mark before publishing."
                )
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")

        st.divider()
        st.markdown("### Evaluate multiple students")

        batch_files = st.file_uploader(
            "Select multiple student answer sheets",
            type=["pdf", "png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            key="batch_answer_upload",
            help="Each uploaded file is treated as a separate student submission.",
        )

        batch_diagrams = st.checkbox(
            "Run separate diagram inspection for every student",
            value=False,
            key="batch_diagram_inspection",
            help=(
                "This makes additional Gemini requests for each page and may "
                "increase processing time and API usage."
            ),
        )

        if batch_files:
            st.info(f"{len(batch_files)} student file(s) selected.")

            preview_rows = [
                {
                    "Student name (from filename)": os.path.splitext(f.name)[0],
                    "File": f.name,
                    "Size (KB)": round(len(f.getvalue()) / 1024, 1),
                }
                for f in batch_files
            ]
            st.dataframe(
                pd.DataFrame(preview_rows),
                use_container_width=True,
                hide_index=True,
            )

        if batch_files and st.button(
            "🚀 Evaluate all students",
            type="primary",
            key="evaluate_batch",
        ):
            require_key()
            batch_results = []
            progress = st.progress(0)
            status = st.empty()

            for index, uploaded_file in enumerate(batch_files):
                if index > 0:
                    time.sleep(3)

                student_name = os.path.splitext(uploaded_file.name)[0]
                status.info(
                    f"Evaluating student {index + 1}/{len(batch_files)}: "
                    f"{student_name}"
                )

                try:
                    result = evaluate_one_student(
                        uploaded_file,
                        student_name,
                        st.session_state.questions,
                        api_key,
                        model,
                        language,
                        rubric,
                    )

                    if batch_diagrams:
                        result["diagram_analysis"] = inspect_diagrams_with_gemini(
                            uploaded_file,
                            st.session_state.questions,
                            api_key,
                            model,
                            language,
                        )

                    batch_results.append({
                        "student_name": student_name,
                        "file_name": uploaded_file.name,
                        "status": "Success",
                        "result": result,
                        "error": None,
                    })

                except Exception as exc:
                    batch_results.append({
                        "student_name": student_name,
                        "file_name": uploaded_file.name,
                        "status": "Failed",
                        "result": {},
                        "error": str(exc),
                    })

                progress.progress((index + 1) / len(batch_files))

            st.session_state.batch_results = batch_results
            successful = sum(
                item["status"] == "Success" for item in batch_results
            )
            status.success(
                f"Batch complete: {successful} successful, "
                f"{len(batch_results) - successful} failed."
            )


# ---------------------------------------------------------------------
# Tab 3: Results, teacher review, class dashboard, reports
# ---------------------------------------------------------------------

with tab3:
    st.subheader("Teacher review and downloadable reports")

    # Single student result
    result = st.session_state.results

    if result:
        st.markdown("## Individual student result")
        st.warning(
            "AI marks are suggestions, not final grades. Check uncertain "
            "handwriting, answer mapping, diagrams, and optional-question rules."
        )
        st.write(f"**Student:** {result.get('student_name', 'Student')}")

        rows = result.get("evaluations", [])

        if rows:
            st.dataframe(
                pd.DataFrame(rows),
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("### Review and override marks")

            for i, item in enumerate(rows):
                with st.expander(
                    f"{item.get('question_id', 'Question')} · "
                    f"{item.get('awarded_marks', 0)}/"
                    f"{item.get('max_marks', 0)}"
                ):
                    st.write("**Question:**", item.get("question_text", ""))
                    st.write(
                        "**Recognized answer:**",
                        item.get("recognized_answer", ""),
                    )
                    st.write("**AI explanation:**", item.get("explanation", ""))
                    st.write("**Feedback:**", item.get("feedback", ""))

                    maximum = max(
                        0.0,
                        float(item.get("max_marks", 0) or 0),
                    )
                    current = float(item.get("awarded_marks", 0) or 0)
                    current = min(max(current, 0.0), maximum)

                    item["awarded_marks"] = st.number_input(
                        "Teacher-approved marks",
                        min_value=0.0,
                        max_value=maximum,
                        value=current,
                        step=0.5,
                        key=f"single_mark_{i}",
                    )
                    item["teacher_reviewed"] = True

            total, maximum_attempted = calculate_totals(result)
            st.metric(
                "Total marks (attempted questions)",
                f"{total:g} / {maximum_attempted:g}",
            )

            st.session_state.results = result

            try:
                pdf_bytes = build_report_pdf(result)
                st.download_button(
                    "📄 Download student report PDF",
                    data=pdf_bytes,
                    file_name=(
                        f"{safe_filename(result.get('student_name', 'student'))}"
                        "_exam_report.pdf"
                    ),
                    mime="application/pdf",
                    type="primary",
                    key="single_pdf_download",
                )
            except Exception as exc:
                st.error(f"Could not build student PDF report: {exc}")

            st.download_button(
                "Download evaluation JSON",
                data=json.dumps(result, ensure_ascii=False, indent=2),
                file_name="evaluation_result.json",
                mime="application/json",
                key="single_json_download",
            )

            st.download_button(
                "Download evaluation CSV",
                data=pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"),
                file_name="evaluation_result.csv",
                mime="text/csv",
                key="single_csv_download",
            )
        else:
            st.info(
                "No question-level evaluations were returned. "
                "Check the extraction output."
            )
    else:
        st.info("No single-student result yet. Evaluate an answer sheet in Step 2.")

    # Diagram observations
    if result and result.get("diagram_analysis"):
        st.divider()
        st.markdown("## Diagram inspection")
        st.caption(
            "These are Gemini Vision observations for teacher review; "
            "they do not automatically alter the awarded marks."
        )

        for page_result in result["diagram_analysis"]:
            with st.expander(
                f"Answer-sheet page {page_result.get('page_number', '?')}"
            ):
                diagrams = page_result.get("diagrams", [])
                if not diagrams:
                    st.info("No diagram was identified on this page.")
                for diagram_index, diagram in enumerate(diagrams, start=1):
                    st.markdown(
                        f"**Diagram {diagram_index}:** "
                        f"{diagram.get('diagram_type', 'Unidentified')}"
                    )
                    st.write(
                        "**Question ID:**",
                        diagram.get("question_id") or "Not confidently identified",
                    )
                    st.write(
                        "**Components identified:**",
                        diagram.get("components_identified", []),
                    )
                    st.write(
                        "**Labels identified:**",
                        diagram.get("labels_identified", []),
                    )
                    st.write(
                        "**Missing / unclear components:**",
                        diagram.get("missing_or_unclear_components", []),
                    )
                    st.write(
                        "**Possible issues:**",
                        diagram.get("possible_issues", []),
                    )
                    st.write("**Explanation:**", diagram.get("explanation", ""))
                    st.write("**Confidence:**", diagram.get("confidence", "unknown"))
                    if diagram.get("needs_teacher_review", True):
                        st.warning("Teacher review recommended.")

    # Multiple student results
    batch_results = st.session_state.batch_results

    if batch_results:
        st.divider()
        st.markdown("## Class performance dashboard")

        successful = [
            item for item in batch_results
            if item.get("status") == "Success"
        ]
        failed = [
            item for item in batch_results
            if item.get("status") != "Success"
        ]

        df = build_class_dataframe(batch_results)

        metric1, metric2, metric3, metric4 = st.columns(4)
        metric1.metric("Uploaded", len(batch_results))
        metric2.metric("Successful", len(successful))
        metric3.metric("Failed", len(failed))
        average = float(df["Percentage"].mean()) if not df.empty else 0.0
        metric4.metric("Class average", f"{average:.2f}%")

        if not df.empty:
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "📊 Download class results CSV",
                data=df.to_csv(index=False).encode("utf-8-sig"),
                file_name="class_results.csv",
                mime="text/csv",
                key="class_csv_download",
            )

            student_options = [
                item["student_name"]
                for item in successful
            ]
            selected_name = st.selectbox(
                "View an individual student's evaluation",
                student_options,
                key="batch_student_select",
            )

            selected_entry = next(
                item for item in successful
                if item["student_name"] == selected_name
            )
            selected_result = selected_entry["result"]

            st.markdown(f"### {selected_name}")
            selected_rows = selected_result.get("evaluations", [])
            if selected_rows:
                st.dataframe(
                    pd.DataFrame(selected_rows),
                    use_container_width=True,
                    hide_index=True,
                )

            try:
                selected_pdf = build_report_pdf(selected_result)
                st.download_button(
                    "Download selected student's PDF report",
                    data=selected_pdf,
                    file_name=f"{safe_filename(selected_name)}_exam_report.pdf",
                    mime="application/pdf",
                    key="batch_selected_pdf",
                )
            except Exception as exc:
                st.error(f"Could not build selected student's report: {exc}")

            try:
                zip_bytes = build_reports_zip(batch_results)
                st.download_button(
                    "📦 Download all individual PDF reports (ZIP)",
                    data=zip_bytes,
                    file_name="all_student_exam_reports.zip",
                    mime="application/zip",
                    type="primary",
                    key="batch_zip_download",
                )
            except Exception as exc:
                st.error(f"Could not create ZIP reports: {exc}")

        if failed:
            st.markdown("### Failed evaluations")
            for item in failed:
                st.error(
                    f"{item.get('student_name', 'Student')}: "
                    f"{item.get('error', 'Unknown error')}"
                )


# ---------------------------------------------------------------------
# Tab 4: AI chat and voice
# ---------------------------------------------------------------------

with tab4:
    st.subheader("Chat with your exam assistant")
    st.caption(
        "Ask about grading, concepts, exam preparation, or the current "
        "evaluation. The assistant replies in your selected language."
    )

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask your exam assistant...")

    if prompt:
        require_key()
        st.session_state.chat_history.append({
            "role": "user",
            "content": prompt,
        })

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    history = st.session_state.chat_history[-16:]
                    response = chat_with_ai(
                        history,
                        api_key,
                        model,
                        language,
                        st.session_state.questions,
                        st.session_state.results,
                    )
                    st.markdown(response)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response,
                    })
                except Exception as exc:
                    st.error(f"Chat failed: {exc}")

    st.divider()
    st.markdown("#### 🎤 Talk to the assistant")

    audio_input = st.audio_input("Record your question")

    if audio_input and st.button("Transcribe and ask AI"):
        require_key()
        try:
            with st.spinner("Transcribing audio..."):
                spoken_text = transcribe_audio(
                    audio_input.getvalue(),
                    audio_input.type,
                    api_key,
                    model,
                    language,
                )

            st.session_state.last_audio_text = spoken_text
            st.info(f"Recognized: {spoken_text}")

            with st.spinner("Generating answer..."):
                response = chat_with_ai(
                    [{"role": "user", "content": spoken_text}],
                    api_key,
                    model,
                    language,
                    st.session_state.questions,
                    st.session_state.results,
                )

            st.session_state.chat_history.extend([
                {"role": "user", "content": spoken_text},
                {"role": "assistant", "content": response},
            ])

            st.markdown(response)

            speech = make_audio(response, language)
            if speech:
                st.audio(speech, format="audio/mp3")
            else:
                st.warning(
                    "Text-to-speech was unavailable for this language "
                    "or network connection."
                )

        except Exception as exc:
            st.error(f"Voice interaction failed: {exc}")

    if st.session_state.chat_history:
        st.download_button(
            "Download chat history",
            data=json.dumps(
                st.session_state.chat_history,
                ensure_ascii=False,
                indent=2,
            ),
            file_name="exam_assistant_chat.json",
            mime="application/json",
        )

        if st.button("Clear chat history"):
            st.session_state.chat_history = []
            st.rerun()
