"""
ai_feedback.py
--------------
Section-wise resume feedback module covering 7 sections:
1. Professional Summary
2. Technical Skills
3. Work Experience
4. Projects
5. Education
6. Certifications
7. Achievements

Uses an OpenAI-compatible LLM API ONLY if OPENAI_API_KEY is configured in the
environment. Otherwise falls back to meaningful local rule-based analysis and
clearly labels the feedback source.
"""

import os
import re
import json
import requests

SECTIONS = [
    ("Professional Summary", ["summary", "objective", "profile", "about"]),
    ("Technical Skills", ["technical skills", "skills", "technologies", "tools"]),
    ("Work Experience", ["work experience", "experience", "employment", "internship"]),
    ("Projects", ["projects", "project work", "academic projects"]),
    ("Education", ["education", "academic", "qualification"]),
    ("Certifications", ["certifications", "certificates", "licenses"]),
    ("Achievements", ["achievements", "awards", "honors", "accomplishments"]),
]


def _extract_section_snippet(raw_text: str, keywords: list) -> str:
    """Roughly extract text belonging to a section header for observation."""
    all_headers = [kw for _, kws in SECTIONS for kw in kws]
    header_pattern = "|".join(re.escape(h) for h in keywords)
    stop_pattern = "|".join(re.escape(h) for h in all_headers)
    match = re.search(
        rf"(?:^|\n)\s*(?:{header_pattern})\s*[:\-]?\s*\n(.*?)(?=\n\s*(?:{stop_pattern})\s*[:\-]?\s*\n|\Z)",
        raw_text,
        re.IGNORECASE | re.DOTALL,
    )
    if match:
        return match.group(1).strip()[:500]
    return ""


def _local_rule_based_feedback(raw_text: str, found_skills: list, predicted_category: str) -> dict:
    """Deterministic, local section-by-section feedback fallback."""
    sections_output = []
    lower = raw_text.lower()

    for name, keywords in SECTIONS:
        snippet = _extract_section_snippet(raw_text, keywords)
        present = bool(snippet) or any(kw in lower for kw in keywords)
        word_count = len(snippet.split()) if snippet else 0

        if not present:
            sections_output.append({
                "section": name,
                "status": "Missing",
                "observations": f"No dedicated '{name}' section was detected in your resume.",
                "problems": f"Recruiters and ATS parsers expect a clear '{name}' heading.",
                "suggestions": f"Add a '{name}' section using only your real background and qualifications.",
                "example_wording": f"Add heading: '{name}' followed by concise, factual bullet points relevant to {predicted_category}.",
            })
            continue

        if name == "Professional Summary":
            skills_sample = ", ".join(s.title() for s in found_skills[:3]) or "your core skills"
            sections_output.append({
                "section": name,
                "status": "Needs Polish" if word_count < 25 else "Present",
                "observations": f"Section detected ({word_count} words extracted)." if word_count else "Heading detected.",
                "problems": "Very short or missing specific technical focus." if word_count < 25 else "Check that it avoids generic buzzwords.",
                "suggestions": f"Mention your target role ({predicted_category}), verified skills, and key strengths in 2–3 sentences.",
                "example_wording": f"Motivated {predicted_category} candidate with hands-on experience in {skills_sample}, seeking to contribute to impactful engineering and analytical projects.",
            })
        elif name == "Technical Skills":
            sections_output.append({
                "section": name,
                "status": "Strong" if len(found_skills) >= 8 else "Needs Polish",
                "observations": f"Detected {len(found_skills)} recognized technical/domain skill(s) across the resume.",
                "problems": "Few recognized skills extracted." if len(found_skills) < 6 else "Ensure skills are grouped logically (Languages, Frameworks, Tools).",
                "suggestions": "Group skills into categories so recruiters can scan your stack in under 5 seconds.",
                "example_wording": "Languages: Python, SQL | Frameworks & Tools: Flask, Scikit-learn, Git, Docker (adjust to your actual stack).",
            })
        elif name == "Work Experience":
            has_numbers = bool(re.search(r"\b\d+%?\b", snippet))
            sections_output.append({
                "section": name,
                "status": "Strong" if has_numbers else "Needs Polish",
                "observations": f"Section detected ({word_count} words)." if word_count else "Heading detected.",
                "problems": "No numerical metrics detected in this section." if not has_numbers else "Review bullets for strong action verbs.",
                "suggestions": "Start every bullet with an action verb and include real metrics (scale, time saved, accuracy, or volume).",
                "example_wording": "Developed [system/feature] using [actual tool], resulting in [real measurable outcome].",
            })
        elif name == "Projects":
            has_numbers = bool(re.search(r"\b\d+%?\b", snippet))
            sections_output.append({
                "section": name,
                "status": "Strong" if (word_count >= 40 and has_numbers) else "Needs Polish",
                "observations": f"Section detected ({word_count} words)." if word_count else "Heading detected.",
                "problems": "Brief description or missing measurable outcome." if (word_count < 40 or not has_numbers) else "Looks detailed; verify GitHub/demo links are included.",
                "suggestions": "State the problem, tech stack used, your role, and the result for each project.",
                "example_wording": "Built [Project Name] using [actual stack] to solve [problem]; tested on [real scope/outcome].",
            })
        else:
            sections_output.append({
                "section": name,
                "status": "Present",
                "observations": f"Section detected ({word_count} words)." if word_count else "Heading detected.",
                "problems": "None critical detected automatically.",
                "suggestions": "Keep formatting consistent (dates aligned right, most recent items listed first).",
                "example_wording": f"List your actual {name.lower()} items in reverse chronological order with dates and issuing institutions.",
            })

    return {
        "source": "Local Rule-Based Analysis",
        "is_ai_generated": False,
        "note": "Generated locally without an external LLM API. Set OPENAI_API_KEY in your environment to enable AI-powered feedback.",
        "sections": sections_output,
    }


def _try_llm_feedback(raw_text: str, predicted_category: str) -> dict | None:
    """Call OpenAI-compatible API if OPENAI_API_KEY is configured."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None

    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")

    prompt = (
        f"Analyze the following resume for the target role '{predicted_category}'. "
        "Provide section-wise feedback for: Professional Summary, Technical Skills, "
        "Work Experience, Projects, Education, Certifications, Achievements. "
        "Do NOT invent any fictional qualifications or achievements. "
        "Return ONLY valid JSON as a list of objects with keys: "
        "section, status, observations, problems, suggestions, example_wording.\n\n"
        f"Resume:\n{raw_text[:4000]}"
    )

    try:
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": "You are a concise, factual resume coach."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.3,
            },
            timeout=25,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"].strip()
        # Strip markdown fences if present
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE)
        sections = json.loads(content)
        if isinstance(sections, list):
            return {
                "source": f"AI-Generated ({model})",
                "is_ai_generated": True,
                "note": "Feedback generated via configured LLM API based on your uploaded resume text.",
                "sections": sections,
            }
    except Exception:
        return None

    return None


def generate_section_feedback(raw_text: str, found_skills: list, predicted_category: str) -> dict:
    """Return LLM feedback if configured and reachable, otherwise local rule-based feedback."""
    ai_result = _try_llm_feedback(raw_text, predicted_category)
    if ai_result is not None:
        return ai_result
    return _local_rule_based_feedback(raw_text, found_skills, predicted_category)