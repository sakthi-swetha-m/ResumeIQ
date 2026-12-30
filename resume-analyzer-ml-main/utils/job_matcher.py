"""
job_matcher.py
--------------
Top 3 Job Role Matching module.

Combines:
1. Trained ML model probabilities (from app.py's Logistic Regression classifier)
2. TF-IDF cosine similarity between the resume text and each role's profile + skills

Scores are transparently labeled as a combined match score rather than presenting
arbitrary percentages as pure model probabilities.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils.skills_data import CATEGORY_SKILLS, ROLE_PROFILES
from utils.skill_extractor import compare_with_category


def _compute_role_similarity(resume_text: str) -> dict:
    """Compute TF-IDF cosine similarity between the resume and each job role profile."""
    roles = list(CATEGORY_SKILLS.keys())
    role_docs = [
        f"{role} {ROLE_PROFILES.get(role, '')} {' '.join(CATEGORY_SKILLS[role])}"
        for role in roles
    ]
    corpus = [resume_text] + role_docs
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(corpus)
    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    return {role: round(float(score) * 100, 1) for role, score in zip(roles, similarities)}


def _build_explanation(role: str, matched: list, missing: list, model_prob: float, sim_score: float) -> str:
    """Generate a concise, factual explanation of why a role was recommended."""
    if matched:
        sample = ", ".join(s.title() for s in matched[:4])
        extra = f" and {len(matched) - 4} more" if len(matched) > 4 else ""
        return (
            f"Matches {len(matched)} core {role} skill(s) ({sample}{extra}). "
            f"ML classifier probability is {model_prob:.1f}% and text similarity is {sim_score:.1f}%."
        )
    return (
        f"Recommended based on overall resume wording "
        f"(ML probability: {model_prob:.1f}%, text similarity: {sim_score:.1f}%). "
        f"Consider adding core skills like {', '.join(s.title() for s in missing[:3])}."
    )


def get_top_job_matches(
    raw_text: str,
    found_skills: list,
    confidence_by_category: dict,
    top_n: int = 3,
) -> list:
    """
    Return the top N most suitable job roles with matched/missing skills,
    ML probability, TF-IDF similarity, and explanation.
    """
    similarities = _compute_role_similarity(raw_text)
    ranked = []

    for role in CATEGORY_SKILLS:
        model_prob = float(confidence_by_category.get(role, 0.0))
        sim_score = similarities.get(role, 0.0)
        comp = compare_with_category(found_skills, role)
        # Combined indicator: 45% ML probability + 35% skill overlap + 20% TF-IDF similarity
        combined = round(0.45 * model_prob + 0.35 * comp["match_percentage"] + 0.20 * sim_score, 1)

        ranked.append({
            "role": role,
            "combined_score": combined,
            "ml_probability": round(model_prob, 1),
            "similarity_score": sim_score,
            "skill_match_percentage": comp["match_percentage"],
            "matched_skills": comp["matched_skills"],
            "missing_skills": comp["missing_skills"],
            "explanation": _build_explanation(
                role, comp["matched_skills"], comp["missing_skills"], model_prob, sim_score
            ),
        })

    ranked.sort(key=lambda x: x["combined_score"], reverse=True)
    return ranked[:top_n]