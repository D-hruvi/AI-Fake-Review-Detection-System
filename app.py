"""
Fake Review Detector — Flask app.

Serves an entity-debiased Dual-Expert ensemble for HOTEL reviews:
  - Expert 1: Traditional deception detector (discourse/evaluative TF-IDF + stylometry,
    trained on Ott et al. truthful vs human-written deceptive hotel reviews)
  - Expert 2: Modern LLM stylometry detector (length-invariant, proper-noun-free
    stylistic & AI-pattern features; real hotel reviews vs GPT-4 + Claude fakes)
  - Calibrated stacker + exact lexical & stylometric SHAP attribution.
"""
import os
import pickle

import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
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
from summarizer import summarize_hotel

app = Flask(__name__)
# The browser extension calls the API from its background service worker
# (origin chrome-extension://<id>). Allow extension origins + local dev only.
CORS(
    app,
    resources={r"/api/*": {"origins": [r"chrome-extension://.*", r"moz-extension://.*", r"http://localhost(:\d+)?"]}},
)

MAX_BATCH = 200
MAX_REVIEW_CHARS = 5000
MIN_WORDS = 8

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
# Blend weights and decision cut-offs are chosen at training time (defaults = version-2 bundle)
W1_XGB, W1_LR = bundle.get("exp1_blend", (0.6, 0.4))
W2_XGB, W2_LR = bundle.get("exp2_blend", (0.45, 0.55))
FAKE_T = bundle.get("fake_threshold", 0.60)
REAL_T = bundle.get("real_threshold", 0.40)
REPUTATION_CUTOFFS = tuple(bundle.get("reputation_cutoffs", (75, 55)))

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
        W1_XGB * exp1_xgb.predict_proba(Xb)[0, 1] + W1_LR * exp1_lr.predict_proba(Xb)[0, 1]
    )
    p_llm = float(
        W2_XGB * exp2_xgb.predict_proba(Xs)[0, 1] + W2_LR * exp2_lr.predict_proba(Xs)[0, 1]
    )
    X_st = np.array([[p_trad, p_llm, max(p_trad, p_llm)]], dtype=np.float64)
    p_fake = float(stacker.predict_proba(X_st)[0, 1])

    if p_fake >= FAKE_T:
        verdict = "fake"
        confidence = p_fake
    elif p_fake <= REAL_T:
        verdict = "real"
        confidence = 1.0 - p_fake
    else:
        verdict = "uncertain"
        confidence = max(p_fake, 1.0 - p_fake)

    # Combined SHAP in log-odds across both experts
    sv1_xgb = np.asarray(exp1_explainer.shap_values(Xb)).reshape(-1)
    sv1_lr = (Xb.toarray()[0] - exp1_mean) * exp1_lr.coef_[0]
    sv1 = W1_XGB * sv1_xgb + W1_LR * sv1_lr

    sv2_xgb = np.asarray(exp2_explainer.shap_values(Xs)).reshape(-1)
    sv2_lr = (Xs[0] - exp2_mean) * exp2_lr.coef_[0]
    sv2 = W2_XGB * sv2_xgb + W2_LR * sv2_lr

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
    return jsonify({"status": "ok", "model_version": bundle.get("version", 2), "domain": bundle.get("domain", "hotel"), "llm_summary": bool(os.environ.get("GROQ_API_KEY"))})


def _compact_reasons(res: dict, k: int = 3) -> list[str]:
    """Short, human-readable reasons for an in-page tooltip."""
    reasons = []
    push_fake = res["prediction"] != "real"
    for s in res["style_signals"]:
        if (s["shap"] > 0) == push_fake:
            reasons.append(f"{s['label']} ({s['value']})")
    words = res["top_fake_signals"] if push_fake else res["top_real_signals"]
    if words:
        reasons.append("Phrases: " + ", ".join(f"'{w['word']}'" for w in words[:3]))
    return reasons[:k]


def _parse_rating(val):
    try:
        r = float(val)
    except (TypeError, ValueError):
        return None
    return r if 0 < r <= 5 else None


def _parse_signals(val):
    val = val if isinstance(val, dict) else {}
    return {k: float(val[k]) for k in ("llm_style", "traditional_bot")
            if isinstance(val.get(k), (int, float)) and not isinstance(val[k], bool)}


@app.route("/api/analyze_batch", methods=["POST"])
def analyze_batch():
    """
    Body: {"hotel_name": str?, "summarize": bool?, "use_llm": bool?,
           "reviews": [{"id": str, "text": str, "rating": float?}, ...]}
    Returns per-review verdicts + an optional trust-weighted hotel summary.
    """
    data = request.get_json(silent=True) or {}
    reviews = data.get("reviews")
    if not isinstance(reviews, list) or not reviews:
        return jsonify({"error": "Provide a non-empty 'reviews' list."}), 400
    if len(reviews) > MAX_BATCH:
        return jsonify({"error": f"At most {MAX_BATCH} reviews per request."}), 413

    out = []
    for i, r in enumerate(reviews):
        if not isinstance(r, dict):
            continue
        rid = str(r.get("id", i))
        text = str(r.get("text") or "").strip()[:MAX_REVIEW_CHARS]
        rating = _parse_rating(r.get("rating"))
        if len(text.split()) < MIN_WORDS:
            out.append({"id": rid, "text": text, "rating": rating, "prediction": "too_short"})
            continue
        res = analyze_review(text)
        out.append({
            "id": rid,
            "text": text,
            "rating": rating,
            "prediction": res["prediction"],
            "p_fake": res["p_fake"],
            "confidence": res["confidence"],
            "signals_breakdown": res["signals_breakdown"],
            "reasons": _compact_reasons(res),
        })

    payload = {"results": [{k: v for k, v in r.items() if k != "text"} for r in out]}
    if data.get("summarize", True):
        payload["summary"] = summarize_hotel(
            out, hotel_name=str(data.get("hotel_name") or "")[:200], use_llm=bool(data.get("use_llm", True)),
            cutoffs=REPUTATION_CUTOFFS,
        )
    return jsonify(payload)


@app.route("/api/summarize", methods=["POST"])
def summarize():
    """
    Body: {"hotel_name": str?, "use_llm": bool?,
           "reviews": [{"text": str, "prediction": str, "rating": float?, "signals_breakdown": {...}?}, ...]}
    Used by the extension once incremental analysis is done, so reviews loaded
    lazily (infinite scroll, "load more") are folded into one summary.
    """
    data = request.get_json(silent=True) or {}
    reviews = data.get("reviews")
    if not isinstance(reviews, list) or not reviews:
        return jsonify({"error": "Provide a non-empty 'reviews' list."}), 400
    if len(reviews) > 1000:
        return jsonify({"error": "At most 1000 reviews per summary."}), 413
    allowed = {"real", "uncertain", "fake", "too_short"}
    clean = [
        {
            "text": str(r.get("text") or "")[:MAX_REVIEW_CHARS],
            "prediction": r.get("prediction") if r.get("prediction") in allowed else "too_short",
            "rating": _parse_rating(r.get("rating")),
            "signals_breakdown": _parse_signals(r.get("signals_breakdown")),
        }
        for r in reviews
        if isinstance(r, dict)
    ]
    return jsonify(
        summarize_hotel(
            clean,
            hotel_name=str(data.get("hotel_name") or "")[:200],
            use_llm=bool(data.get("use_llm", False)),
            cutoffs=REPUTATION_CUTOFFS,
        )
    )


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
