"""
train_model.py
---------------
Trains and evaluates the ResumeIQ job-category classifier:
    raw resume text -> preprocess -> TF-IDF vectorize -> Logistic Regression

Key academic & ML integrity features:
- Stratified 80/20 train/test split
- TF-IDF fitted strictly on training data (no data leakage)
- 5-fold Stratified Cross-Validation using a scikit-learn Pipeline
- Saves genuine evaluation metrics (accuracy, precision, recall, F1) to model/metrics.json
"""

import os
import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

from utils.preprocessing import preprocess
from generate_dataset import build_dataset, save_dataset

DATA_PATH = "data/resume_dataset.csv"
VECTORIZER_PATH = "model/tfidf_vectorizer.pkl"
MODEL_PATH = "model/resume_classifier.pkl"
METRICS_PATH = "model/metrics.json"


def load_or_create_dataset() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        print("No dataset found — generating synthetic dataset...")
        rows = build_dataset(samples_per_category=60)
        save_dataset(rows, DATA_PATH)
    return pd.read_csv(DATA_PATH)


def train():
    df = load_or_create_dataset()
    num_samples = len(df)
    num_categories = int(df["category"].nunique())
    print(f"Loaded {num_samples} resume samples across {num_categories} categories.")

    print("Preprocessing text...")
    df["clean_text"] = df["resume_text"].apply(preprocess)

    X = df["clean_text"]
    y = df["category"]

    # 1. Stratified 80/20 holdout split (no data leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Vectorizing with TF-IDF (fit on training split only)...")
    vectorizer = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Training Logistic Regression classifier...")
    model = LogisticRegression(
        max_iter=1000,
        C=5.0,
        solver="lbfgs",
    )
    model.fit(X_train_vec, y_train)

    # 2. Holdout test evaluation
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    precision_m, recall_m, f1_m, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )

    print(f"\nHoldout Test Accuracy   : {acc:.4f}")
    print(f"Weighted Precision / F1 : {precision_w:.4f} / {f1_w:.4f}")
    print(f"Macro Precision / F1    : {precision_m:.4f} / {f1_m:.4f}\n")
    print(classification_report(y_test, y_pred, zero_division=0))

    # 3. 5-fold Stratified Cross-Validation (using Pipeline to prevent leakage)
    print("Running 5-fold Stratified Cross-Validation...")
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, C=5.0, solver="lbfgs")),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
    print(f"5-Fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # 4. Save artifacts and evaluation metrics
    os.makedirs("model", exist_ok=True)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(model, MODEL_PATH)

    metrics = {
        "algorithm": "TF-IDF (unigrams + bigrams, sublinear TF) + Logistic Regression (L-BFGS, C=5.0)",
        "dataset_samples": num_samples,
        "num_categories": num_categories,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "holdout_accuracy": round(float(acc), 4),
        "weighted_precision": round(float(precision_w), 4),
        "weighted_recall": round(float(recall_w), 4),
        "weighted_f1": round(float(f1_w), 4),
        "macro_precision": round(float(precision_m), 4),
        "macro_recall": round(float(recall_m), 4),
        "macro_f1": round(float(f1_m), 4),
        "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
        "cv_std_accuracy": round(float(cv_scores.std()), 4),
        "classes": list(model.classes_),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=model.classes_).tolist(),
        "note": (
            "If trained on generate_dataset.py's synthetic data, expect higher scores than "
            "on noisy real-world resumes. For production generalization, train on anonymized "
            "real resumes (e.g., 200+ varied resumes per category)."
        ),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved vectorizer -> {VECTORIZER_PATH}")
    print(f"Saved model      -> {MODEL_PATH}")
    print(f"Saved metrics    -> {METRICS_PATH}")


if __name__ == "__main__":
    train()