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
1. **Entity debiasing**: city/hotel/platform names (Chicago hotels, the 10 MAiDE-up cities, booking platforms) are masked before TF-IDF and excluded from the vocabulary, so the model learns *how* a review is written rather than *which hotel* it mentions.
2. **Expert 1 (human-written deception)**: TF-IDF unigrams+bigrams with a vocabulary built from Ott only, keeping hotel topic words and pronouns (concrete details and self-focus are the classic deception cues). Logistic Regression-led blend (0.85 LR / 0.15 XGBoost). Trained on words only; style is Expert 2's job (adding style features here dropped Ott CV accuracy from 88% to 83%).
3. **Expert 2 (modern LLM style)**: XGBoost + LR on 17 length-invariant stylometric features (burstiness, participial clauses, concession openers, clichés, discourse adverbs, hype-to-tradeoff ratio…). Deliberately **no word features**: they raised GPT-4 recall but dropped recall on an unseen generator (Claude) from 62% to 26%, i.e. they memorise one model's vocabulary.
4. **Calibrated stacker**: LR on 3-fold out-of-fold expert probabilities.
5. **Decision cut-offs chosen on validation data** so at most ~5% of real reviews are counted as fake (currently fake ≥ 0.81, real ≤ 0.61, uncertain in between), stored in the bundle and read by `app.py`.
6. **Reputation levels calibrated on simulated hotels** (30 held-out reviews each, known fake share): Mostly trustworthy ≥ 82, Hard to trust < 65.
7. **Faithful SHAP & span highlighting**: `TreeExplainer` + exact linear SHAP across both experts, blended with the same weights as the prediction.

## Results (held-out test sets, never used for training or tuning)

| Test | Accuracy | AUC |
|---|---|---|
| Ott: truthful vs human-written fakes | 84.4% | 0.932 |
| MAiDE-up: real vs GPT-4 fakes | 86.0% | 0.919 |
| Ott truthful vs held-out Claude fakes | 85.4% | 0.933 |

At the product cut-off: **3.1% / 3.9%** of real reviews (Ott / Booking-style) are counted as fake; 66% / 62% / 51% of human / GPT-4 / Claude fakes are flagged outright, with most of the rest landing in "uncertain".

Hotel-level reputation (simulated hotels of 30 reviews):

| Fake share | Trust score | Reputation shown |
|---|---|---|
| 0% | ~93 | Mostly trustworthy 99% |
| 10% | ~86 | Mostly trustworthy 81% |
| 30% | ~73 | Partly trustworthy 92% |
| 50% | ~61 | Hard to trust 75% |
| 70% | ~48 | Hard to trust 99% |

## Browser extension API (new)

The `review-forensics-extension/` Chrome extension shows travellers an aggregate **reputation** (Mostly trustworthy / Partly trustworthy / Hard to trust) and what real guests experience. It never labels individual reviews. It calls two JSON endpoints (CORS-restricted to extension origins and localhost):

| Endpoint | Body | Returns |
|---|---|---|
| `POST /api/analyze_batch` | `{"reviews":[{"id","text","rating?"}], "summarize?":true, "hotel_name?"}` (max 200) | per-review `prediction` / `p_fake` / `confidence` / `signals_breakdown` / `reasons`, plus optional `summary` |
| `POST /api/summarize` | `{"reviews":[{"text","prediction","rating?","signals_breakdown?"}], "hotel_name?", "use_llm?":false}` | `reputation` (level/label/message), `recommendation` (level/label/pros/cons), `authenticity_reasons` (hotel-level counts), `highlights`, real-guest rating, aspect breakdown (guest counts, quotes), verdict |

**Summary logic (`summarizer.py`)** only uses reviews the detector trusts: genuine weight 1.0, uncertain 0.4, likely-fake 0. It tags sentences with 11 hotel aspects (cleanliness, staff, location, room, food, value, noise, Wi-Fi, amenities, check-in, safety), scores them with a negation-aware lexicon, and surfaces the strongest pro/con quote per aspect. It also returns:
- `trust_score` = (genuine + 0.5 × uncertain) / analysed × 100, mapped to a reputation level with cut-offs calibrated per model and stored in the bundle (v3: ≥82 Mostly trustworthy, 65–81 Partly trustworthy, <65 Hard to trust; <5 reviews Not enough reviews)
- `recommendation`: rule-based (`recommendation()`), from trusted reviews only. "Worth considering" needs 10+ genuine reviews averaging ≥ 4.0 and no topic of concern; a topic needs 3+ guests with an opinion. These cut-offs are judgement calls, not calibrated
- `highlights`: reviews are split at but/though so each quote makes one point, and topics are ranked by how many guests agree
- `genuine_only_avg` rating vs `all_reviews_avg`, showing how much fakes inflate the headline score

**Promotional reviews (`promo.py`):** the detector targets AI-written and template fakes, so on live MakeMyTrip pages it missed the glowing reviews hotels ask guests for (effusive wording, a "special mention" of a named staff member, no complaints). A transparent rule-based score catches these: effusive phrases per 100 words, staff praised by name, length, exclamations and a 5★ rating, minus complaint markers; 2+ complaint markers or a rating ≤3 rules it out; reviews under 40 words are skipped. A promotional review moves one step down (real → uncertain, uncertain → fake), so it counts for less in the rating, quotes and trust score but is never shown as fake, and the panel counts it among the hotel-level reasons in the authenticity breakdown. Threshold 6.0, from `scripts/eval_promo.py`:

| Set | Flagged |
|---|---|
| Ott truthful positive (real) | 1.0% |
| MAiDE-up real positive | 0.7% |
| Ott negative reviews | 0.0% |
| Ott deceptive positive ("write as the hotel's marketing team", 2011) | 3.0% (the detector already catches 66% of these) |
| Live MakeMyTrip, 370 reviews from 37 hotels in 10 cities (Dec 2026) | 6.2%, read by hand: almost all effusive 5★ staff-praise reviews, one starting "Here's a warm and positive hotel review:" |

There is no labelled set of solicited Indian hotel reviews, so recall is unmeasured; the labelled sets bound the false-flag rate.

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
