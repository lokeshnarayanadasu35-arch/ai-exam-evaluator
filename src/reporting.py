from io import BytesIO
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
from xml.sax.saxutils import escape

def build_report_pdf(result):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=16*mm, leftMargin=16*mm,
                            topMargin=16*mm, bottomMargin=16*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8, leading=10))
    story = [
        Paragraph("AI-Based Exam Evaluation Report", styles["Title"]),
        Spacer(1, 5*mm),
        Paragraph(f"<b>Student:</b> {escape(str(result.get('student_name','Student')))}", styles["BodyText"]),
        Paragraph(f"<b>Total:</b> {result.get('total_marks', 0)} / {result.get('maximum_attempted_marks', 0)} (attempted-question maximum)", styles["BodyText"]),
        Spacer(1, 5*mm),
    ]
    data = [["Question", "Marks", "Status"]]
    for item in result.get("evaluations", []):
        data.append([
            str(item.get("question_id", "")),
            f"{item.get('awarded_marks', 0)} / {item.get('max_marks', 0)}",
            str(item.get("status", "")),
        ])
    table = Table(data, colWidths=[35*mm, 35*mm, 95*mm], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#26364A")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("GRID", (0,0), (-1,-1), 0.4, colors.grey),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("PADDING", (0,0), (-1,-1), 6),
    ]))
    story.extend([table, Spacer(1, 6*mm), Paragraph("Question-wise feedback", styles["Heading2"])])
    for item in result.get("evaluations", []):
        block = [
            Paragraph(f"<b>{escape(str(item.get('question_id','Question')))} — {item.get('awarded_marks',0)}/{item.get('max_marks',0)}</b>", styles["BodyText"]),
            Paragraph(f"<b>Explanation:</b> {escape(str(item.get('explanation','')))}", styles["Small"]),
            Paragraph(f"<b>Feedback:</b> {escape(str(item.get('feedback','')))}", styles["Small"]),
        ]
        if item.get("review_flags"):
            block.append(Paragraph(f"<b>Review flags:</b> {escape('; '.join(map(str,item['review_flags'])))}", styles["Small"]))
        story.append(KeepTogether(block))
        story.append(Spacer(1, 3*mm))
    story += [Spacer(1, 3*mm), Paragraph("Overall feedback", styles["Heading2"]),
              Paragraph(escape(str(result.get("overall_feedback", ""))), styles["BodyText"]),
              Spacer(1, 3*mm),
              Paragraph("Important: AI-generated scores are provisional. Final marks must be checked and approved by a qualified teacher.", styles["Small"])]
    doc.build(story)
    return buffer.getvalue()
