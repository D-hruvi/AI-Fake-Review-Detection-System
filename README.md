# Fake Review Detector — Review Forensics

Flask app serving a domain-neutral, entity-debiased Dual-Expert ensemble with per-prediction SHAP explanations (both discourse/word signals and stylometric/structural forensics).

## What Changed & Why

Previously, the classifier trained raw English-stopword-filtered TF-IDF on a single Chicago hotel corpus (Ott et al.) plus 90 Claude reviews. That caused:
- **Spurious entity leakage** (`chicago`, `millennium`, `michigan`, hotel names) acting as fake-review shortcuts
- **Single-generator overfitting** (`honestly`, `genuinely`) that failed to generalize to unseen LLMs or non-hotel reviews
- **Broken bigram highlighting** in the UI

The updated pipeline (`features.py`, `scripts/train_model.py`, `app.py`, `templates/index.html`) fixes this via:
1. **Entity & domain debiasing**: Masks known city/hotel/platform entities and restricts TF-IDF strictly to cross-domain discourse/evaluative terms shared across both Ott et al. (hotels) and Salminen et al. (10 product categories), excluding domain-specific nouns.
2. **23 length-invariant stylometric & AI-pattern features**: Sentence burstiness (`sent_len_cv`, short/long ratios), proper-noun-stripped word complexity, Herdan's lexical diversity, participial clause framing (`, making / offering ...`), balanced concessions (`While ..., ...`), promotional/AI clichés, discourse adverbs, superlative-to-contrast imbalance, contractions, and pronouns.
3. **Dual-Expert Calibrated Stacker**:
   - **Expert 1 (Traditional & Bot Discourse)**: XGBoost + Logistic Regression on cross-domain TF-IDF + stylometry.
   - **Expert 2 (Modern LLM Stylometry)**: XGBoost + Logistic Regression on 17 pure-stylometry & AI-pattern features (no topic nouns or single-word lexical tics).
   - **Meta-Stacker**: Logistic Regression calibrated via 3-fold out-of-fold probabilities, outputting a 3-tier verdict (`real`, `uncertain`, `fake`).
4. **Faithful SHAP & Span Highlighting**: Combines `TreeExplainer` + exact linear SHAP across both experts and computes exact non-overlapping character `highlight_spans` on the backend.

## Run locally

```bash
pip install -r requirements.txt
python app.py
# open http://localhost:5001
```

## Retrain the model

```bash
python scripts/train_model.py --data-dir "/path/to/data"
```

## Run tests

```bash
python3 -m unittest discover -s tests -v
```

## Deploy on Render

- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --timeout 60` (configured in `Procfile`)
- Bundle size: `model_files/detector_bundle.pkl` (~772 KB), CPU-only.

## API example

```bash
curl -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "We stayed here for two nights in Chicago. The room was small but spotless, though street noise near the window kept me up until midnight."}'
```
