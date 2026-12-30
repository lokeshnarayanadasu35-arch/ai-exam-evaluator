import time
import random
import json
import re
import fitz

from google import genai
from google.genai import types


SUPPORTED_IMAGE_TYPES = {
    "image/png",
    "image/jpeg",
    "image/webp"
}

MAX_PDF_PAGES = 80


# -----------------------------------------
# 1. GEMINI CLIENT WITH RETRIES
# -----------------------------------------

def _client(api_key):

    if not api_key:
        raise ValueError("Gemini API key is missing.")

    retry_options = types.HttpRetryOptions(
        attempts=6,
        initial_delay=4.0,
        max_delay=65.0,
        http_status_codes=[
            408, 429, 500, 502, 503, 504
        ]
    )

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=120000,
            retry_options=retry_options
        )
    )


def _close_client(client):

    if client is not None:
        try:
            client.close()
        except Exception:
            pass


# -----------------------------------------
# 2. SAFE JSON EXTRACTION
# -----------------------------------------

def _json_from_text(text):

    if not text:
        raise ValueError("Gemini returned an empty response.")

    text = text.strip()

    # Remove Markdown code fences
    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(r"\s*```$", "", text)

    # First try normal JSON parsing
    try:
        result = json.loads(text)

        if isinstance(result, dict):
            return result

    except json.JSONDecodeError:
        pass

    # Try extracting JSON object from surrounding text
    decoder = json.JSONDecoder()

    for index, character in enumerate(text):

        if character == "{":

            try:
                result, _ = decoder.raw_decode(text[index:])

                if isinstance(result, dict):
                    return result

            except json.JSONDecodeError:
                continue

    raise ValueError(
        "Gemini did not return valid JSON. "
        "Please try again or upload a clearer document."
    )


# -----------------------------------------
# 3. GEMINI JSON GENERATION
# -----------------------------------------

def _retry_delay_seconds(error_text, attempt):
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", error_text, flags=re.IGNORECASE)
    if match:
        return min(float(match.group(1)) + 2.0, 65.0)
    return min(10.0 * (attempt + 1) + random.uniform(0.5, 2.5), 65.0)


def _generate_json(client, model, contents, attempts=4):
    for attempt in range(attempts):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1
                )
            )
            if not response.text:
                raise ValueError(
                    "Gemini returned an empty response. Please try again."
                )
            return _json_from_text(response.text)
        except Exception as e:
            error = str(e).upper()
            temporary_errors = (
                "429",
                "RESOURCE_EXHAUSTED",
                "503",
                "UNAVAILABLE",
                "504",
                "DEADLINE_EXCEEDED",
            )
            if not any(code in error for code in temporary_errors) or attempt == attempts - 1:
                raise
            time.sleep(_retry_delay_seconds(str(e), attempt))

def _generate_with_retry(client, model, contents, attempts=3):

    for attempt in range(attempts):

        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.1
                )
            )

        except Exception as e:

            error = str(e).upper()

            temporary_errors = [
                "503",
                "UNAVAILABLE",
                "429",
                "RESOURCE_EXHAUSTED",
                "504",
                "DEADLINE_EXCEEDED"
            ]

            if not any(code in error for code in temporary_errors):
                raise

            if attempt == attempts - 1:
                raise RuntimeError(
                    "Gemini is temporarily overloaded. "
                    "Please try again later."
                ) from e

            delay = min(5 * (2 ** attempt), 30)
            time.sleep(delay + random.uniform(0, 2))



# -----------------------------------------
# 4. PDF AND IMAGE PROCESSING
# -----------------------------------------

def _file_parts(file_bytes, mime_type):

    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    mime_type = (mime_type or "").lower().split(";")[0].strip()

    if mime_type == "application/pdf":

        doc = None

        try:

            doc = fitz.open(
                stream=file_bytes,
                filetype="pdf"
            )

            if len(doc) == 0:
                raise ValueError("The PDF contains no pages.")

            if len(doc) > MAX_PDF_PAGES:
                raise ValueError(
                    f"This version supports a maximum of "
                    f"{MAX_PDF_PAGES} PDF pages."
                )

            parts = []

            for page in doc:

                pix = page.get_pixmap(
                    matrix=fitz.Matrix(1.7, 1.7),
                    alpha=False
                )

                image_bytes = pix.tobytes("png")

                parts.append(
                    types.Part.from_bytes(
                        data=image_bytes,
                        mime_type="image/png"
                    )
                )

            return parts

        except ValueError:
            raise

        except Exception as e:

            raise ValueError(
                f"Could not process PDF: {str(e)}"
            ) from e

        finally:

            if doc is not None:
                doc.close()

    elif mime_type in SUPPORTED_IMAGE_TYPES:

        return [
            types.Part.from_bytes(
                data=file_bytes,
                mime_type=mime_type
            )
        ]

    else:

        raise ValueError(
            "Unsupported file. Upload PDF, PNG, JPG or WEBP."
        )


# -----------------------------------------
# 5. QUESTION PAPER ANALYSIS
# -----------------------------------------

def analyze_question_file(
    file_bytes,
    mime_type,
    api_key,
    model,
    language="English"
):

    prompt = f"""
You are an expert examination-paper parser.

Read all supplied page images in their original order.

The document may be printed or scanned and may contain
multiple languages.

Extract every section, instruction, question,
sub-question and alternative.

Preserve question IDs exactly as printed.

Identify maximum marks per item.

Interpret section-level instructions carefully.

For choices, set choice_group to a shared identifier
and choice_limit to the number of alternatives a student
must answer.

Do not assume both alternatives are to be graded.

Return valid JSON only with this structure:

{{
 "exam_title": "string",
 "subject": "string",
 "total_marks_printed": null,
 "general_instructions": [],
 "sections": [
   {{
     "section_id": "string",
     "title": "string",
     "instructions": []
   }}
 ],
 "questions": [
   {{
     "question_id": "string",
     "section_id": null,
     "text": "string",
     "max_marks": null,
     "type": "Objective",
     "optional": false,
     "choice_group": null,
     "choice_limit": null,
     "subparts": [],
     "expected_topics": []
   }}
 ],
 "parsing_warnings": []
}}

Question types must be one of:

Objective, Short answer, Descriptive, Long answer,
Diagram-based, Numerical, Other.

Write explanatory text in {language}.

Keep original question wording and IDs.

If marks are unclear, use null and explain in
parsing_warnings.

Never invent missing marks.

Return one complete JSON object.
"""

    client = None

    try:

        parts = _file_parts(
            file_bytes,
            mime_type
        )

        client = _client(api_key)

        return _generate_json(
            client,
            model,
            [prompt] + parts
        )

    finally:

        _close_client(client)


# -----------------------------------------
# 6. STUDENT ANSWER SHEET RECOGNITION
# -----------------------------------------

def read_answer_file(
    file_bytes,
    mime_type,
    api_key,
    model,
    language="English"
):

    client = None

    try:

        parts = _file_parts(
            file_bytes,
            mime_type
        )

        client = _client(api_key)

        all_pages = []

        prompt = f"""
Read this scanned answer-sheet page.

It may contain:

- Handwriting
- Crossed-out text
- Question numbers
- Multiple answers
- Mathematical work
- Tables
- Diagrams

Transcribe faithfully.

Do not silently correct the student's science
or spelling.

Preserve equations as readable text where possible.

Describe diagrams and labels separately.

Identify the question number written by the student.

If unclear, set question_id to null.

Return valid JSON only:

{{
 "page_number": 1,
 "student_name_or_id": null,
 "answers": [
   {{
     "question_id": null,
     "answer_text": "string",
     "diagram_description": null,
     "work_or_calculation": null,
     "confidence": "high",
     "uncertainty_notes": null
   }}
 ]
}}

Confidence must be high, medium or low.

Use {language} for uncertainty notes.

If no answer is visible, return an empty answers array.

Do not invent missing answers.
"""

        for index, part in enumerate(parts, start=1):

            page_prompt = prompt.replace(
                '"page_number": 1',
                f'"page_number": {index}'
            )

            result = _generate_json(
                client,
                model,
                [page_prompt, part]
            )

            result["page_number"] = index

            all_pages.append(result)

        return {
            "pages": all_pages
        }

    finally:

        _close_client(client)


# -----------------------------------------
# 7. AUTOMATIC ANSWER EVALUATION
# -----------------------------------------


def evaluate_answers(
    question_data,
    extracted_data,
    api_key,
    model,
    extra_rubric=""
):
    prompt = f"""
You are an expert examination evaluator.

Evaluate every student answer fairly.

RULES:
1. Award partial marks fairly.
2. Never exceed maximum marks.
3. Never award negative marks.
4. Respect OR choices.
5. Do not invent answers.
6. Flag uncertain handwriting for teacher review.
7. Use exact question IDs.
8. Mark unanswered questions as not_attempted.
9. If marks are missing, flag for review.
10. Evaluate scientific concepts accurately.

TEACHER RUBRIC:
{extra_rubric or "No additional rubric."}

QUESTION PAPER:
{json.dumps(question_data, ensure_ascii=False)}

STUDENT ANSWERS:
{json.dumps(extracted_data, ensure_ascii=False)}

Return ONLY valid JSON in this structure:

{{
  "student_name_or_id": null,
  "evaluations": [
    {{
      "question_id": "Q1",
      "question_text": "Question text",
      "recognized_answer": "Student answer",
      "awarded_marks": 0,
      "max_marks": 5,
      "status": "evaluated",
      "explanation": "Explanation",
      "feedback": "Feedback",
      "strengths": [],
      "missing_or_incorrect_points": [],
      "review_flags": []
    }}
  ],
  "choice_group_notes": [],
  "overall_feedback": "Overall feedback",
  "teacher_review_required": false
}}

IMPORTANT:
- evaluations MUST be a JSON array.
- Include one row per parsed question.
- Use exact question IDs.
- Allowed statuses:
  evaluated, not_attempted, needs_review, choice_conflict.
- Do not grade both sides of an OR choice as compulsory.
- Return no Markdown outside JSON.
"""

    client = None

    try:
        client = _client(api_key)

        # Generate evaluation with retry handling
        response = _generate_with_retry(
            client,
            model,
            prompt
        )

        if not response.text:
            raise ValueError(
                "Gemini returned an empty evaluation."
            )

        try:
            result = _json_from_text(response.text)

        except (ValueError, json.JSONDecodeError):
            result = {}

        # Check evaluation structure
        if not isinstance(result.get("evaluations"), list):

            repair_prompt = f"""
Convert the following response into the required
valid JSON evaluation structure.

Required fields:
student_name_or_id, evaluations, choice_group_notes,
overall_feedback, teacher_review_required.

Each evaluation must contain:
question_id, question_text, recognized_answer,
awarded_marks, max_marks, status, explanation,
feedback, strengths, missing_or_incorrect_points,
review_flags.

Do not invent marks or answers.
Return ONLY valid JSON.

Original response:
{response.text}
"""

            repair_response = _generate_with_retry(
                client,
                model,
                repair_prompt
            )

            if not repair_response.text:
                raise ValueError(
                    "Gemini returned an empty repaired response."
                )

            result = _json_from_text(
                repair_response.text
            )

        # Validate final structure
        if not isinstance(result, dict):
            raise ValueError("Invalid evaluation response.")

        if not isinstance(result.get("evaluations"), list):
            raise ValueError(
                "Gemini repeatedly returned an invalid evaluation structure."
            )

        # Validate individual evaluation rows
        for item in result["evaluations"]:

            if not isinstance(item, dict):
                continue

            try:
                awarded = float(item.get("awarded_marks", 0))
                maximum = float(item.get("max_marks", 0))

                if maximum < 0:
                    raise ValueError("Invalid maximum marks.")

                item["awarded_marks"] = max(
                    0,
                    min(awarded, maximum)
                )

            except (ValueError, TypeError):

                item["awarded_marks"] = 0
                item["status"] = "needs_review"

                flags = item.get("review_flags", [])

                if not isinstance(flags, list):
                    flags = []

                flags.append(
                    "Marks require teacher verification."
                )

                item["review_flags"] = flags

        # Ensure required overall fields exist
        result.setdefault("student_name_or_id", None)
        result.setdefault("choice_group_notes", [])
        result.setdefault("overall_feedback", "")
        result.setdefault("teacher_review_required", False)

        return result

    finally:
        _close_client(client)

# -----------------------------------------
# 8. AI CHATBOT
# -----------------------------------------

def chat_with_ai(
    history,
    api_key,
    model,
    language,
    questions=None,
    results=None
):

    context = ""

    if questions:

        context += (
            "\nEXAM QUESTIONS:\n"
            + json.dumps(
                questions,
                ensure_ascii=False
            )
        )

    if results:

        context += (
            "\nEVALUATION RESULTS:\n"
            + json.dumps(
                results,
                ensure_ascii=False
            )
        )

    system_prompt = (
        f"You are a helpful AI exam assistant. "
        f"Reply in {language}. "
        "Use the exam context when relevant. "
        "Give clear, educational explanations. "
        "If information is missing, say so rather "
        "than inventing it. "
        + context
    )

    contents = [system_prompt]

    for item in history[-16:]:

        role = item.get("role", "user")
        message = item.get("content", "")

        if role not in ("user", "assistant"):
            continue

        contents.append(
            f"{role.upper()}: {message}"
        )

    client = None

    try:

        client = _client(api_key)

        response = client.models.generate_content(
            model=model,
            contents="\n\n".join(contents),
            config=types.GenerateContentConfig(
                temperature=0.4
            )
        )

        answer = (response.text or "").strip()

        if not answer:

            return (
                "I couldn't generate a response. "
                "Please try again."
            )

        return answer

    finally:

        _close_client(client)


# -----------------------------------------
# 9. VOICE INPUT / AUDIO TRANSCRIPTION
# -----------------------------------------

def transcribe_audio(
    audio_bytes,
    mime_type,
    api_key,
    model,
    language="English"
):

    if not audio_bytes:

        raise ValueError(
            "No audio received. Please record again."
        )

    safe_type = (
        (mime_type or "")
        .lower()
        .split(";")[0]
        .strip()
    )

    if not safe_type.startswith("audio/"):

        safe_type = "audio/webm"

    prompt = (
        f"Transcribe the spoken audio accurately. "
        f"The speaker may use {language} or mix languages. "
        "Return only the transcription. "
        "Preserve the language used. "
        "Do not answer the question. "
        "Do not add explanations."
    )

    client = None

    try:

        client = _client(api_key)

        response = client.models.generate_content(
            model=model,
            contents=[
                prompt,
                types.Part.from_bytes(
                    data=audio_bytes,
                    mime_type=safe_type
                )
            ]
        )

        transcription = (
            response.text or ""
        ).strip()

        if not transcription:

            raise ValueError(
                "No speech was recognized. "
                "Please record again."
            )

        return transcription

    finally:

        _close_client(client)
