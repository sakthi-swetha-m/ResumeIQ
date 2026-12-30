"""
app.py
------
Flask backend for ResumeIQ — AI-Powered Resume Intelligence Platform.
"""

import io
import os
import uuid
import joblib
from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, jsonify, send_file, session
)
from werkzeug.utils import secure_filename

from utils.text_extraction import extract_text, TextExtractionError
from utils.preprocessing import preprocess
from utils.skill_extractor import extract_skills, compare_with_category
from utils.ats_score import calculate_ats_score, score_label
from utils.course_recommender import recommend_courses
from utils.skills_data import JOB_CATEGORIES
from utils.job_matcher import get_top_job_matches
from utils.resume_improver import generate_improvements
from utils.jd_comparator import compare_resume_with_jd
from utils.ai_feedback import generate_section_feedback
from utils.pdf_report import build_pdf_report

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
MODEL_PATH = os.path.join(BASE_DIR, "model", "resume_classifier.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "model", "tfidf_vectorizer.pkl")

ALLOWED_EXTENSIONS = {"pdf", "docx"}
MAX_CONTENT_LENGTH = 5 * 1024 * 1024  # 5 MB

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# In-memory cache mapping report_token -> {"filename", "raw_text", "results", "jd_comparison"}
_ANALYSIS_CACHE: dict[str, dict] = {}
_MAX_CACHE_ITEMS = 50

# Load ML model & vectorizer once at startup
_model = None
_vectorizer = None
_model_load_error = None

try:
    _model = joblib.load(MODEL_PATH)
    _vectorizer = joblib.load(VECTORIZER_PATH)
except Exception as exc:  # noqa: BLE001
    _model_load_error = str(exc)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_category(clean_text: str):
    """Predict job category + per-category confidence scores."""
    vec = _vectorizer.transform([clean_text])
    predicted = _model.predict(vec)[0]
    probabilities = _model.predict_proba(vec)[0]
    confidence_by_category = {
        category: round(float(prob) * 100, 1)
        for category, prob in zip(_model.classes_, probabilities)
    }
    confidence_by_category = dict(
        sorted(confidence_by_category.items(), key=lambda kv: kv[1], reverse=True)
    )
    top_confidence = confidence_by_category[predicted]
    return predicted, top_confidence, confidence_by_category


def run_analysis(raw_text: str) -> dict:
    """Run the complete ResumeIQ analysis pipeline."""
    clean = preprocess(raw_text)

    predicted_category, confidence, confidence_by_category = predict_category(clean)

    found_skills = extract_skills(raw_text)
    skill_comparison = compare_with_category(found_skills, predicted_category)

    ats = calculate_ats_score(raw_text, skill_comparison["match_percentage"])
    courses = recommend_courses(skill_comparison["missing_skills"])

    top_job_matches = get_top_job_matches(raw_text, found_skills, confidence_by_category, top_n=3)
    improvements = generate_improvements(
        raw_text, skill_comparison["missing_skills"], ats["breakdown"], predicted_category
    )
    ai_feedback = generate_section_feedback(raw_text, found_skills, predicted_category)

    return {
        "predicted_category": predicted_category,
        "confidence": confidence,
        "confidence_by_category": confidence_by_category,
        "found_skills": found_skills,
        "matched_skills": skill_comparison["matched_skills"],
        "missing_skills": skill_comparison["missing_skills"],
        "match_percentage": skill_comparison["match_percentage"],
        "total_required_skills": skill_comparison["total_required"],
        "ats_score": ats["overall_score"],
        "ats_label": score_label(ats["overall_score"]),
        "ats_breakdown": ats["breakdown"],
        "has_bullet_points": ats["has_bullet_points"],
        "course_recommendations": courses,
        "word_count": len(raw_text.split()),
        "top_job_matches": top_job_matches,
        "improvements": improvements,
        "ai_feedback": ai_feedback,
    }


def _cache_analysis(filename: str, raw_text: str, results: dict) -> str:
    if len(_ANALYSIS_CACHE) >= _MAX_CACHE_ITEMS:
        oldest_key = next(iter(_ANALYSIS_CACHE))
        _ANALYSIS_CACHE.pop(oldest_key, None)
    token = uuid.uuid4().hex
    _ANALYSIS_CACHE[token] = {
        "filename": filename,
        "raw_text": raw_text,
        "results": results,
        "jd_comparison": None,
    }
    return token


@app.route("/")
def index():
    if _model_load_error:
        flash(
            "The ML model isn't trained yet. Run `python train_model.py` "
            "before analyzing resumes.",
            "warning",
        )
    return render_template("index.html", categories=JOB_CATEGORIES)


@app.route("/analyze", methods=["POST"])
def analyze():
    if _model is None or _vectorizer is None:
        flash("Model not available. Please train the model first.", "danger")
        return redirect(url_for("index"))

    if "resume" not in request.files:
        flash("No file was uploaded.", "danger")
        return redirect(url_for("index"))

    file = request.files["resume"]
    if file.filename == "":
        flash("No file selected.", "danger")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Unsupported file type. Please upload a PDF or DOCX file.", "danger")
        return redirect(url_for("index"))

    filename = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex}_{filename}"
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(file_path)

    try:
        raw_text = extract_text(file_path)
        results = run_analysis(raw_text)
        report_token = _cache_analysis(filename, raw_text, results)
        session["report_token"] = report_token
    except TextExtractionError as exc:
        flash(f"Could not read the resume: {exc}", "danger")
        return redirect(url_for("index"))
    except Exception as exc:  # noqa: BLE001
        flash(f"Something went wrong while analyzing the resume: {exc}", "danger")
        return redirect(url_for("index"))
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

    # Shape dictionary to match result.html's `result.*` references
    template_result = {
        "filename": filename,
        "word_count": results["word_count"],
        "predicted_category": results["predicted_category"],
        "confidence": results["confidence"],
        "all_probabilities": results["confidence_by_category"],
        "skill_match_pct": results["match_percentage"],
        "matched_skills": results["matched_skills"],
        "missing_skills": results["missing_skills"],
        "ats": {
            "ats_score": results["ats_score"],
            "ats_label": results["ats_label"],
            "breakdown": results["ats_breakdown"],
        },
        "top_roles": results["top_job_matches"],
        "recommendations": results["course_recommendations"],
        "improvements": results["improvements"],
        "ai_feedback": results["ai_feedback"],
    }

    return render_template(
        "result.html",
        result=template_result,
        filename=filename,
        report_token=report_token,
        jd_comparison=None,
        **results,
    )


@app.route("/compare-jd", methods=["POST"])
def compare_jd():
    """AJAX/JSON endpoint to compare the cached resume against a pasted or uploaded JD."""
    token = request.form.get("report_token", "").strip() or session.get("report_token", "")
    entry = _ANALYSIS_CACHE.get(token)
    if not entry:
        return jsonify({"error": "Analysis session expired. Please re-upload your resume."}), 404

    jd_text = request.form.get("jd_text", "").strip()

    if not jd_text and "jd_file" in request.files:
        jd_file = request.files["jd_file"]
        if jd_file and jd_file.filename and allowed_file(jd_file.filename):
            safe_name = secure_filename(jd_file.filename)
            temp_path = os.path.join(app.config["UPLOAD_FOLDER"], f"jd_{uuid.uuid4().hex}_{safe_name}")
            jd_file.save(temp_path)
            try:
                jd_text = extract_text(temp_path)
            except TextExtractionError as exc:
                return jsonify({"error": f"Could not read JD file: {exc}"}), 422
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)

    if not jd_text:
        return jsonify({"error": "Please paste a job description or upload a PDF/DOCX file."}), 400

    comparison = compare_resume_with_jd(entry["raw_text"], jd_text)
    entry["jd_comparison"] = comparison
    return jsonify(comparison)


@app.route("/download-report", methods=["GET", "POST"])
def download_report():
    """Generate and stream a downloadable PDF report for the analyzed resume."""
    token = (
        request.form.get("report_token", "").strip()
        or request.args.get("report_token", "").strip()
        or session.get("report_token", "")
    )
    entry = _ANALYSIS_CACHE.get(token)
    if not entry:
        flash("Report session expired. Please upload and analyze your resume again.", "warning")
        return redirect(url_for("index"))

    pdf_bytes = build_pdf_report(
        filename=entry["filename"],
        results=entry["results"],
        jd_comparison=entry.get("jd_comparison"),
    )
    safe_base = os.path.splitext(entry["filename"])[0]
    download_name = f"ResumeIQ_Report_{safe_base}.pdf"
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=download_name,
    )


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """JSON API version of the analysis pipeline."""
    if _model is None or _vectorizer is None:
        return jsonify({"error": "Model not available. Train it first."}), 503

    if "resume" not in request.files:
        return jsonify({"error": "No file uploaded under field name 'resume'."}), 400

    file = request.files["resume"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Invalid or unsupported file. Use PDF or DOCX."}), 400

    filename = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex}_{filename}"
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(file_path)

    try:
        raw_text = extract_text(file_path)
        results = run_analysis(raw_text)
    except TextExtractionError as exc:
        return jsonify({"error": str(exc)}), 422
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 500
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

    return jsonify(results)


@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": _model is not None,
    })


@app.errorhandler(413)
def file_too_large(_error):
    flash("File is too large. Maximum upload size is 5 MB.", "danger")
    return redirect(url_for("index"))


@app.errorhandler(404)
def not_found(_error):
    return render_template("index.html", categories=JOB_CATEGORIES), 404


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=debug_mode)