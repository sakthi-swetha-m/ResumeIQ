"""
resume_improver.py
------------------
Rule-based NLP module that analyzes a resume and produces specific, actionable
improvement suggestions WITHOUT inventing fictional qualifications or achievements.
"""

import re
from utils.skills_data import WEAK_VERBS_MAP, SECTION_HEADERS

EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
PHONE_RE = re.compile(r"(\+?\d[\d\-\s()]{7,}\d)")
LINKEDIN_RE = re.compile(r"linkedin\.com", re.IGNORECASE)
GITHUB_RE = re.compile(r"github\.com", re.IGNORECASE)
NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
BULLET_RE = re.compile(r"^[\s]*[•\-\*\u2022]", re.MULTILINE)


def _find_weak_verbs(raw_text_lower: str) -> list:
    found = []
    for weak, alternatives in WEAK_VERBS_MAP.items():
        pattern = rf"\b{re.escape(weak)}\b"
        if re.search(pattern, raw_text_lower):
            found.append({
                "weak_phrase": weak,
                "alternatives": alternatives,
            })
    return found


def _evaluate_projects_section(raw_text: str) -> list:
    suggestions = []
    lower = raw_text.lower()
    if "project" not in lower:
        suggestions.append(
            "Add a dedicated Projects section detailing 2–3 relevant projects, "
            "the tools/technologies you used, and the outcome or scope."
        )
        return suggestions

    match = re.search(r"projects?[:\s\n]+(.*?)(?=\n(?:education|experience|skills|certifications|achievements|summary)\b|\Z)", raw_text, re.IGNORECASE | re.DOTALL)
    if match:
        snippet = match.group(1).strip()
        words = len(snippet.split())
        if words < 40:
            suggestions.append(
                "Your Projects section looks brief. Expand each project with the problem solved, "
                "your specific role, tech stack used, and measurable results."
            )
        if not NUMBER_RE.search(snippet):
            suggestions.append(
                "Consider adding real metrics to your project descriptions (e.g., dataset size, "
                "accuracy achieved, users served, or time saved)."
            )
    return suggestions


def generate_improvements(
    raw_text: str,
    missing_skills: list,
    ats_breakdown: dict,
    predicted_category: str,
) -> dict:
    """
    Analyze the resume text and return categorized, actionable suggestions.
    """
    raw_lower = raw_text.lower()
    word_count = len(raw_text.split())

    missing_info = []
    section_issues = []
    summary_tips = []
    achievement_tips = []
    project_tips = _evaluate_projects_section(raw_text)
    weak_verbs = _find_weak_verbs(raw_lower)
    skill_tips = []

    # 1. Contact & essential info
    if not EMAIL_RE.search(raw_text):
        missing_info.append("Email address is missing — add a professional contact email at the top.")
    if not PHONE_RE.search(raw_text):
        missing_info.append("Phone number not detected — include a reachable phone number.")
    if not LINKEDIN_RE.search(raw_text):
        missing_info.append("No LinkedIn profile URL found — adding one improves recruiter trust.")
    if predicted_category in {"Data Science", "Web Development", "Android Development", "Software Engineering", "DevOps Engineering"} and not GITHUB_RE.search(raw_text):
        missing_info.append("No GitHub/portfolio link detected — link your repositories or live projects.")

    # 2. Core sections
    present_sections = {h for h in SECTION_HEADERS if h in raw_lower}
    if not ({"summary", "objective"} & present_sections):
        section_issues.append("Missing a Professional Summary section at the top of your resume.")
        summary_tips.append(
            f"Add a 2–3 line summary stating your background, core strengths for {predicted_category}, "
            "and the type of role you are targeting."
        )
    else:
        summary_tips.append(
            "Ensure your summary immediately highlights your target role, top 3–4 verified technical skills, "
            "and years of experience or key academic focus—avoid generic phrases like 'hardworking team player'."
        )

    if not ({"experience", "work experience"} & present_sections):
        section_issues.append("No Work Experience / Internship section detected.")
    if "education" not in present_sections:
        section_issues.append("Education section was not clearly detected.")
    if "skills" not in present_sections:
        section_issues.append("Add a clearly labeled 'Technical Skills' or 'Skills' section for ATS parsing.")
    if "certifications" not in present_sections:
        section_issues.append("Consider adding a Certifications section if you hold relevant credentials.")

    # 3. Formatting & length
    if not BULLET_RE.search(raw_text):
        section_issues.append("Bullet points were not detected — use concise bullet points instead of dense paragraphs.")
    if word_count < 300:
        section_issues.append(f"Resume is quite short ({word_count} words). Aim for 400–800 words for a 1–2 page resume.")
    elif word_count > 1100:
        section_issues.append(f"Resume is lengthy ({word_count} words). Trim less-relevant details to keep it focused.")

    # 4. Measurable achievements
    if ats_breakdown.get("quantified_achievements", 0) < 50:
        achievement_tips.append(
            "Add concrete numbers to your actual experience (percentages, counts, latency reductions, "
            "revenue, or project scale) instead of listing duties alone."
        )
    achievement_tips.append(
        "Use the STAR/XYZ formula for experience bullets: 'Accomplished [X] as measured by [Y], by doing [Z]'."
    )

    # 5. Missing technical skills
    if missing_skills:
        top_missing = ", ".join(s.title() for s in missing_skills[:6])
        skill_tips.append(
            f"For {predicted_category}, key missing skills include: {top_missing}. "
            "Only add skills you have actually practiced or studied."
        )
    else:
        skill_tips.append(f"Your resume covers the core skill set tracked for {predicted_category}.")

    # Overall priority action list
    priority_actions = (missing_info + section_issues + project_tips + achievement_tips[:1] + skill_tips)[:8]

    return {
        "missing_info": missing_info,
        "section_issues": section_issues,
        "summary_tips": summary_tips,
        "weak_verbs": weak_verbs,
        "achievement_tips": achievement_tips,
        "project_tips": project_tips,
        "skill_tips": skill_tips,
        "priority_actions": priority_actions,
    }