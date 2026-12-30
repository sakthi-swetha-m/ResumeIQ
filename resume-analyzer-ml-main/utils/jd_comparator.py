"""
jd_comparator.py
----------------
Compares an extracted resume against a pasted or uploaded Job Description (JD).
Uses skill extraction + TF-IDF cosine similarity for a transparent match score.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils.skill_extractor import extract_skills


def compare_resume_with_jd(resume_text: str, jd_text: str) -> dict:
    """
    Compare resume text with job description text.
    Returns matched/missing skills, similarity score, overall match score, and alignment tips.
    """
    resume_skills = set(extract_skills(resume_text))
    jd_skills = set(extract_skills(jd_text))

    matched_skills = sorted(resume_skills & jd_skills)
    missing_skills = sorted(jd_skills - resume_skills)
    extra_resume_skills = sorted(resume_skills - jd_skills)

    skill_match_pct = round((len(matched_skills) / len(jd_skills)) * 100, 1) if jd_skills else 0.0

    # TF-IDF cosine similarity between full documents
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf = vectorizer.fit_transform([resume_text, jd_text])
    text_similarity = round(float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]) * 100, 1)

    # Clear, explainable weighted match score
    if jd_skills:
        overall_match = round(0.65 * skill_match_pct + 0.35 * text_similarity, 1)
    else:
        overall_match = text_similarity

    # Alignment suggestions
    suggestions = []
    if missing_skills:
        top_missing = ", ".join(s.title() for s in missing_skills[:6])
        suggestions.append(
            f"Address missing JD skills where you have genuine experience: {top_missing}."
        )
    if text_similarity < 35:
        suggestions.append(
            "Mirror key terminology and role phrases from the job description in your summary and experience bullets."
        )
    if overall_match >= 75:
        suggestions.append("Strong alignment! Tailor your top 3 bullets to highlight the most relevant achievements for this role.")
    elif overall_match >= 50:
        suggestions.append("Moderate alignment. Emphasize matching projects and clarify transferable experience.")
    else:
        suggestions.append("Low alignment with this specific JD. Review whether the required skills match your target role.")

    return {
        "overall_match_score": overall_match,
        "skill_match_percentage": skill_match_pct,
        "text_similarity": text_similarity,
        "jd_skills_count": len(jd_skills),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "extra_resume_skills": extra_resume_skills[:12],
        "suggestions": suggestions,
        "formula_note": (
            "Weighted score = 65% required skill overlap + 35% TF-IDF text similarity "
            "(or 100% text similarity when no known skills are extracted from the JD)."
        ),
    }