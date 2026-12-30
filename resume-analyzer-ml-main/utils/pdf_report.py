"""
pdf_report.py
-------------
Generates a clean, professionally styled ResumeIQ PDF Analysis Report using ReportLab.
Includes headings, tables, spacing, purple/violet brand colors, and page numbers.
"""

import io
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)

PRIMARY = colors.HexColor("#5B21B6")
ACCENT = colors.HexColor("#7C3AED")
LIGHT_BG = colors.HexColor("#F5F3FF")
TEXT_DARK = colors.HexColor("#1E1B4B")
TEXT_MUTED = colors.HexColor("#64748B")
BORDER_COLOR = colors.HexColor("#DDD6FE")


def _add_page_number(canvas, doc):
    canvas.saveState()
    page_num = canvas.getPageNumber()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawString(0.6 * inch, 0.4 * inch, "ResumeIQ — AI-Powered Resume Intelligence Platform")
    canvas.drawRightString(A4[0] - 0.6 * inch, 0.4 * inch, f"Page {page_num}")
    canvas.restoreState()


def build_pdf_report(filename: str, results: dict, jd_comparison: dict | None = None) -> bytes:
    """Build and return the ResumeIQ PDF report as raw bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.65 * inch,
        title=f"ResumeIQ Report - {filename}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleStyle", parent=styles["Heading1"],
        fontSize=22, textColor=PRIMARY, spaceAfter=4, fontName="Helvetica-Bold"
    )
    subtitle_style = ParagraphStyle(
        "SubTitleStyle", parent=styles["Normal"],
        fontSize=10, textColor=TEXT_MUTED, spaceAfter=10
    )
    h2_style = ParagraphStyle(
        "H2Style", parent=styles["Heading2"],
        fontSize=13, textColor=PRIMARY, spaceBefore=14, spaceAfter=6, fontName="Helvetica-Bold"
    )
    body_style = ParagraphStyle(
        "BodyStyle", parent=styles["Normal"],
        fontSize=9.5, textColor=TEXT_DARK, leading=14, spaceAfter=4
    )
    small_style = ParagraphStyle(
        "SmallStyle", parent=styles["Normal"],
        fontSize=8.5, textColor=TEXT_MUTED, leading=12
    )

    story = []

    # Header
    story.append(Paragraph("ResumeIQ Analysis Report", title_style))
    story.append(Paragraph(
        f"File: <b>{filename}</b> &nbsp;|&nbsp; Generated: {datetime.now().strftime('%B %d, %Y %I:%M %p')}",
        subtitle_style,
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=ACCENT, spaceAfter=12))

    # Executive Summary Table
    summary_data = [
        ["Predicted Job Category", "Model Confidence", "ATS Compatibility Score", "Skill Match"],
        [
            results.get("predicted_category", "N/A"),
            f"{results.get('confidence', 0)}%",
            f"{results.get('ats_score', 0)} / 100 ({results.get('ats_label', '')})",
            f"{results.get('match_percentage', 0)}%",
        ],
    ]
    summary_table = Table(summary_data, colWidths=[1.9 * inch, 1.3 * inch, 2.0 * inch, 1.1 * inch])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("BACKGROUND", (0, 1), (-1, 1), LIGHT_BG),
        ("TEXTCOLOR", (0, 1), (-1, 1), TEXT_DARK),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 1), (-1, 1), 10),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(summary_table)

    # Top 3 Job Role Matches
    top_roles = results.get("top_job_matches", [])
    if top_roles:
        story.append(Paragraph("Top 3 Job Role Matches", h2_style))
        role_rows = [["Role", "Combined Score", "ML Prob.", "Text Sim.", "Matched Skills"]]
        for r in top_roles:
            role_rows.append([
                r["role"],
                f"{r['combined_score']}%",
                f"{r['ml_probability']}%",
                f"{r['similarity_score']}%",
                str(len(r["matched_skills"])),
            ])
        role_table = Table(role_rows, colWidths=[2.0 * inch, 1.15 * inch, 1.0 * inch, 1.0 * inch, 1.15 * inch])
        role_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(role_table)

    # ATS Breakdown
    breakdown = results.get("ats_breakdown", {})
    if breakdown:
        story.append(Paragraph("ATS Score Breakdown", h2_style))
        b_rows = [["Factor", "Score (out of 100)"]] + [
            [k.replace("_", " ").title(), f"{v}%"] for k, v in breakdown.items()
        ]
        b_table = Table(b_rows, colWidths=[4.2 * inch, 2.1 * inch])
        b_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(b_table)

    # Skills
    story.append(Paragraph("Skill Gap Analysis", h2_style))
    matched_str = ", ".join(s.title() for s in results.get("matched_skills", [])) or "None detected"
    missing_str = ", ".join(s.title() for s in results.get("missing_skills", [])) or "None"
    story.append(Paragraph(f"<b>Matched Skills:</b> {matched_str}", body_style))
    story.append(Paragraph(f"<b>Missing Skills:</b> {missing_str}", body_style))

    # Improvement Suggestions
    improvements = results.get("improvements", {})
    actions = improvements.get("priority_actions", [])
    if actions:
        story.append(Paragraph("Resume Improvement Suggestions", h2_style))
        for item in actions:
            story.append(Paragraph(f"• {item}", body_style))

    # Section-Wise Feedback
    ai_feedback = results.get("ai_feedback", {})
    sections = ai_feedback.get("sections", [])
    if sections:
        story.append(Paragraph(
            f"Section-Wise Feedback ({ai_feedback.get('source', 'Analysis')})", h2_style
        ))
        fb_rows = [["Section", "Status", "Key Suggestion"]]
        for sec in sections:
            fb_rows.append([
                sec.get("section", ""),
                sec.get("status", ""),
                Paragraph(sec.get("suggestions", ""), small_style),
            ])
        fb_table = Table(fb_rows, colWidths=[1.6 * inch, 1.0 * inch, 3.7 * inch])
        fb_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(fb_table)

    # Optional JD Comparison
    if jd_comparison:
        story.append(Paragraph("Job Description Comparison", h2_style))
        story.append(Paragraph(
            f"<b>Overall JD Match Score:</b> {jd_comparison.get('overall_match_score', 0)}% &nbsp;|&nbsp; "
            f"<b>Skill Overlap:</b> {jd_comparison.get('skill_match_percentage', 0)}% &nbsp;|&nbsp; "
            f"<b>Text Similarity:</b> {jd_comparison.get('text_similarity', 0)}%",
            body_style,
        ))
        jd_matched = ", ".join(s.title() for s in jd_comparison.get("matched_skills", [])) or "None"
        jd_missing = ", ".join(s.title() for s in jd_comparison.get("missing_skills", [])) or "None"
        story.append(Paragraph(f"<b>Matched JD Skills:</b> {jd_matched}", body_style))
        story.append(Paragraph(f"<b>Missing JD Skills:</b> {jd_missing}", body_style))

    # Course Recommendations
    courses = results.get("course_recommendations", [])
    if courses:
        story.append(Paragraph("Recommended Learning Resources", h2_style))
        for rec in courses[:6]:
            story.append(Paragraph(
                f"<b>{rec['skill'].title()}:</b> " + "; ".join(rec["courses"]),
                body_style,
            ))

    doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes