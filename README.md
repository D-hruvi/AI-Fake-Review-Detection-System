# Fake Review Detector — Review Forensics

Flask app serving an entity-debiased Dual-Expert ensemble for **hotel reviews**, with per-prediction SHAP explanations (both discourse/word signals and stylometric/structural forensics), plus a Chrome extension for MakeMyTrip.

## Training data (hotel reviews only)

| Dataset | What it contributes | File |
|---|---|---|
| **Ott et al.** Deceptive Opinion Spam corpus (2011, 2013) | 800 truthful + 800 human-written deceptive reviews of 20 Chicago hotels, positive and negative | `data/deceptive-opinion.csv` (not in repo, see below) |
| **MAiDE-up** (Ignat et al., NAACL 2025, MIT licence) | ~900 real + ~1,000 **GPT-4-generated** English hotel reviews from 10 cities (incl. New Delhi) | `data/maide_english.csv` (included) |
| Own LLM set | Multi-style **Claude-generated** hotel reviews | `data/llm_fake_reviews.json` (not in repo) |

Using two different generators (GPT-4 and Claude) for the LLM expert reduces single-generator overfitting.

## How the model works
1. **Entity debiasing**: masks known city/hotel/platform names (Chicago hotels, the 10 MAiDE-up cities, booking platforms) before TF-IDF, and excludes hotel topic nouns ("room", "lobby", "breakfast") from the vocabulary, so the model learns *how* a review is written rather than *what* it mentions.
2. **23 length-invariant stylometric & AI-pattern features**: sentence burstiness (`sent_len_cv`, short/long ratios), proper-noun-stripped word complexity, Herdan's lexical diversity, participial clause framing (`, making / offering ...`), balanced concessions (`While ..., ...`), promotional/AI clichés, discourse adverbs, superlative-to-contrast imbalance, contractions, and pronouns.
3. **Dual-Expert Calibrated Stacker**:
   - **Expert 1 (Traditional deception)**: XGBoost + Logistic Regression on TF-IDF + stylometry, trained on Ott truthful vs deceptive.
   - **Expert 2 (Modern LLM style)**: XGBoost + Logistic Regression on 17 pure-stylometry features, trained on real hotel reviews (Ott + MAiDE-up) vs LLM fakes (GPT-4 + Claude).
   - **Meta-Stacker**: Logistic Regression calibrated on 3-fold out-of-fold probabilities, outputting a 3-tier verdict (`real`, `uncertain`, `fake`).
4. **Faithful SHAP & span highlighting**: `TreeExplainer` + exact linear SHAP across both experts, with exact non-overlapping character `highlight_spans` computed on the backend.

## Browser extension API (new)

The `review-forensics-extension/` Chrome extension shows travellers an aggregate **reputation** (Reliable / Somewhat reliable / Questionable) and what real guests experience. It never labels individual reviews. It calls two JSON endpoints (CORS-restricted to extension origins and localhost):

| Endpoint | Body | Returns |
|---|---|---|
| `POST /api/analyze_batch` | `{"reviews":[{"id","text","rating?"}], "summarize?":true, "hotel_name?"}` (max 200) | per-review `prediction` / `p_fake` / `confidence` / `signals_breakdown` / `reasons`, plus optional `summary` |
| `POST /api/summarize` | `{"reviews":[{"text","prediction","rating?"}], "hotel_name?", "use_llm?":false}` | `reputation` (level/label/message), `highlights` (loves/complaints with quotes), real-guest rating, aspect breakdown, verdict |

**Summary logic (`summarizer.py`)** only uses reviews the detector trusts: genuine weight 1.0, uncertain 0.4, likely-fake 0. It tags sentences with 10 hotel aspects (cleanliness, staff, location, room, food, value, noise, Wi-Fi, amenities, check-in), scores them with a negation-aware lexicon, and surfaces the strongest pro/con quote per aspect. It also returns:
- `trust_score` = (genuine + 0.5 × uncertain) / analysed × 100, mapped to a reputation level: ≥75 Reliable, 55–74 Somewhat reliable, <55 Questionable, <5 reviews Not enough reviews
- `highlights`: reviews are split at but/though so each quote makes one point, and topics are ranked by how many guests agree
- `genuine_only_avg` rating vs `all_reviews_avg`, showing how much fakes inflate the headline score

**Optional AI summary:** set `GROQ_API_KEY` (and optionally `GROQ_MODEL`, default `llama-3.3-70b-versatile`) and the panel shows a "Write AI summary" button. Only genuine reviews go to the LLM. Without a key, the extractive verdict is used.

## Run locally

```bash
pip install -r requirements.txt
python app.py
# open http://localhost:5001
```

## Retrain the model

Put `deceptive-opinion.csv` (Kaggle "Deceptive Opinion Spam Corpus") and your `llm_fake_reviews.json` in `data/` next to `maide_english.csv`, then:

```bash
python scripts/train_model.py --data-dir data
```

The script:
1. **Picks a configuration automatically** on a validation split carved from the training data (the test sets are never touched). It compares keeping vs removing hotel topic words and pronouns in the vocabulary (names are always masked), and training Expert 1 on Ott only vs Ott + Booking-style real reviews. Selection rewards accuracy and heavily penalises real reviews flagged as fake, because a false flag makes an honest hotel look worse in the extension.
2. Refits the chosen configuration on all training data.
3. Prints held-out accuracy/F1/recall/AUC per test set (Ott human fakes, MAiDE-up GPT-4 fakes, held-out Claude fakes), the false-flag rate on real reviews per source, sanity-check verdicts on hand-written examples, and an entity-invariance check.
4. Saves `model_files/detector_bundle.pkl` (version 3, with the chosen config and metrics stored inside).

Data citation: Ott, Choi, Cardie & Hancock (ACL 2011); Ott, Cardie & Hancock (NAACL 2013); Ignat, Xu & Mihalcea, *MAiDE-up: Multilingual Deception Detection of AI-generated Hotel Reviews* (Findings of NAACL 2025).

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
