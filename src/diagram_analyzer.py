
import json
import re
from google.genai import types


DIAGRAM_PROMPT = """
You are an expert examination diagram evaluator.

You will receive:
1. The original examination question.
2. The expected marking criteria.
3. The student's answer-sheet page image.

Analyze the image carefully.

Tasks:
1. Detect whether a diagram is present.
2. Identify the diagram type.
3. Identify visible components.
4. Check labels, arrows, connections and structure.
5. Compare the diagram with the question.
6. Identify missing or incorrect components.
7. Award fair partial marks.
8. Never assume that an invisible component exists.
9. If the image is unclear, request teacher review.

Return ONLY valid JSON in this format:

{
  "diagram_detected": true,
  "diagram_type": "",
  "components_identified": [],
  "missing_components": [],
  "incorrect_components": [],
  "diagram_marks": 0,
  "max_diagram_marks": 0,
  "explanation": "",
  "needs_teacher_review": false
}
"""


def analyze_diagram(
    client,
    model,
    image_bytes,
    question,
    marking_criteria="",
    max_marks=5,
    mime_type="image/png"
):
    """
    Analyze a student diagram using Gemini Vision.

    client: Existing Gemini client
    model: Your configured Gemini model name
    image_bytes: Image bytes of the answer-sheet page
    question: Original examination question
    marking_criteria: Expected diagram components
    max_marks: Maximum marks allocated to diagram
    mime_type: Actual image MIME type
    """

    if not image_bytes:
        raise ValueError("No diagram image was provided.")

    prompt = f"""
    QUESTION:
    {question}

    EXPECTED MARKING CRITERIA:
    {marking_criteria}

    MAXIMUM DIAGRAM MARKS:
    {max_marks}

    Evaluate the diagram in the supplied image.
    The awarded marks must not exceed {max_marks}.
    """

    response = client.models.generate_content(
        model=model,
        contents=[
            DIAGRAM_PROMPT,
            prompt,
            types.Part.from_bytes(
                data=image_bytes,
                mime_type=mime_type
            )
        ],
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json"
        )
    )

    raw = response.text or "{}"

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)

        if not match:
            raise ValueError("Gemini did not return valid diagram JSON.")

        result = json.loads(match.group())

    marks = float(result.get("diagram_marks", 0))
    marks = max(0, min(marks, float(max_marks)))

    result["diagram_marks"] = marks
    result["max_diagram_marks"] = float(max_marks)

    return result
