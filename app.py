"""
Fake Review Detector — Flask app.

Serves a domain-neutral, entity-debiased Dual-Expert ensemble:
  - Expert 1: Traditional & legacy bot detector (cross-domain discourse/evaluative
    TF-IDF + stylometry, trained across Ott et al. hotels and Salminen et al. products)
  - Expert 2: Modern LLM stylometry detector (length-invariant, proper-noun-free
    stylistic & AI-pattern features)
  - Calibrated stacker + exact lexical & stylometric SHAP attribution.
"""
import os
import pickle

import numpy as np
from flask import Flask, jsonify, render_template, request
from scipy.sparse import csr_matrix, hstack
import shap

from features import (
    LLM_COL_IDX,
    STYLE_FEATURE_LABELS,
    STYLE_FEATURE_NAMES,
    extract_highlight_spans,
    extract_style_features,
    is_content_term,
    mask_entities,
)

app = Flask(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model_files")
BUNDLE_PATH = os.path.join(MODEL_DIR, "detector_bundle.pkl")

with open(BUNDLE_PATH, "rb") as f:
    bundle = pickle.load(f)

vectorizer = bundle["vectorizer"]
scaler = bundle["scaler"]
exp1_xgb = bundle["exp1_xgb"]
exp1_lr = bundle["exp1_lr"]
exp1_mean = bundle["exp1_mean"]
exp2_xgb = bundle["exp2_xgb"]
exp2_lr = bundle["exp2_lr"]
exp2_mean = bundle["exp2_mean"]
stacker = bundle["stacker"]

feature_names = np.array(vectorizer.get_feature_names_out())
n_vocab = len(feature_names)
exp1_explainer = shap.TreeExplainer(exp1_xgb)
exp2_explainer = shap.TreeExplainer(exp2_xgb)


def _format_style_value(name: str, raw_val: float) -> str:
    if name in ("short_sent_ratio", "long_sent_ratio", "long_word_ratio", "bigram_repeat_ratio", "caps_word_ratio"):
        return f"{round(raw_val * 100)}%"
    if name in ("participle_per_100w", "concession_per_100w", "cliche_per_100w", "discourse_adv_per_100w", "casual_slang_per_100w", "superlative_to_contrast_ratio"):
        unlogged = max(np.expm1(raw_val), 0.0)
        return f"{unlogged:.2f}x" if name == "superlative_to_contrast_ratio" else f"{unlogged:.1f}/100w"
    if name.endswith("_per_100w"):
        return f"{raw_val:.1f}/100w"
    if name == "avg_word_len":
        return f"{raw_val:.2f} chars"
    return f"{raw_val:.2f}"


def analyze_review(text: str) -> dict:
    """Predict fake probability and compute lexical + stylometric SHAP explanations."""
    masked = mask_entities(text)
    X_tfidf = vectorizer.transform([masked])
    raw_style = extract_style_features([text])
    X_style_sc = scaler.transform(raw_style)

    Xb = hstack([X_tfidf, csr_matrix(X_style_sc)]).tocsr()
    Xs = X_style_sc[:, LLM_COL_IDX]

    p_trad = float(
        0.6 * exp1_xgb.predict_proba(Xb)[0, 1] + 0.4 * exp1_lr.predict_proba(Xb)[0, 1]
    )
    p_llm = float(
        0.45 * exp2_xgb.predict_proba(Xs)[0, 1] + 0.55 * exp2_lr.predict_proba(Xs)[0, 1]
    )
    X_st = np.array([[p_trad, p_llm, max(p_trad, p_llm)]], dtype=np.float64)
    p_fake = float(stacker.predict_proba(X_st)[0, 1])

    if p_fake >= 0.60:
        verdict = "fake"
        confidence = p_fake
    elif p_fake <= 0.40:
        verdict = "real"
        confidence = 1.0 - p_fake
    else:
        verdict = "uncertain"
        confidence = max(p_fake, 1.0 - p_fake)

    # Combined SHAP in log-odds across both experts
    sv1_xgb = np.asarray(exp1_explainer.shap_values(Xb)).reshape(-1)
    sv1_lr = (Xb.toarray()[0] - exp1_mean) * exp1_lr.coef_[0]
    sv1 = 0.6 * sv1_xgb + 0.4 * sv1_lr

    sv2_xgb = np.asarray(exp2_explainer.shap_values(Xs)).reshape(-1)
    sv2_lr = (Xs[0] - exp2_mean) * exp2_lr.coef_[0]
    sv2 = 0.45 * sv2_xgb + 0.55 * sv2_lr

    w_t, w_l, w_m = stacker.coef_[0]
    eff_t = w_t + (w_m if p_trad >= p_llm else 0.0)
    eff_l = w_l + (w_m if p_llm > p_trad else 0.0)
    denom = max(eff_t + eff_l, 1e-9)
    alpha_1 = float(eff_t / denom)
    alpha_2 = float(eff_l / denom)

    # Lexical / discourse signals (only tokens actually present in the review)
    nonzero_idx = np.where(X_tfidf.toarray()[0] != 0)[0]
    lex_contribs = sorted(
        [
            (str(feature_names[i]), float(alpha_1 * sv1[i]))
            for i in nonzero_idx
            if is_content_term(str(feature_names[i]))
        ],
        key=lambda x: abs(x[1]),
        reverse=True,
    )
    top_lex = [c for c in lex_contribs if abs(c[1]) >= 0.005][:10]
    top_fake_signals = [{"word": w, "shap": round(v, 4)} for w, v in top_lex if v > 0]
    top_real_signals = [{"word": w, "shap": round(v, 4)} for w, v in top_lex if v < 0]

    # Stylometric & structural signals
    style_shap = alpha_1 * sv1[n_vocab:]
    for idx_in_llm, full_idx in enumerate(LLM_COL_IDX):
        style_shap[full_idx] += alpha_2 * sv2[idx_in_llm]

    style_contribs = sorted(
        [
            {
                "feature": STYLE_FEATURE_NAMES[i],
                "label": STYLE_FEATURE_LABELS[STYLE_FEATURE_NAMES[i]],
                "value": _format_style_value(STYLE_FEATURE_NAMES[i], float(raw_style[0, i])),
                "shap": round(float(style_shap[i]), 4),
            }
            for i in range(len(STYLE_FEATURE_NAMES))
            if abs(style_shap[i]) >= 0.01
        ],
        key=lambda x: abs(x["shap"]),
        reverse=True,
    )[:6]

    highlight_spans = extract_highlight_spans(
        text,
        fake_terms=[s["word"] for s in top_fake_signals],
        real_terms=[s["word"] for s in top_real_signals],
        include_structural=True,
    )

    return {
        "prediction": verdict,
        "p_fake": round(p_fake, 4),
        "confidence": round(confidence, 3),
        "signals_breakdown": {
            "traditional_bot": round(p_trad, 3),
            "llm_style": round(p_llm, 3),
        },
        "top_fake_signals": top_fake_signals,
        "top_real_signals": top_real_signals,
        "style_signals": style_contribs,
        "highlight_spans": highlight_spans,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_version": bundle.get("version", 2)})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()

    if not text:
        return jsonify({"error": "Please provide review text."}), 400
    if len(text.split()) < 8:
        return jsonify(
            {"error": "Text is very short — predictions are unreliable under ~8 words."}
        ), 400

    return jsonify(analyze_review(text))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    app.run(host="0.0.0.0", port=port, debug=False)
