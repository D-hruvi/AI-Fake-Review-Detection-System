"""
Train and evaluate the hotel-review Fake Review Detection bundle.

Data (hotel reviews only):
  - Ott et al. (2011, 2013) Deceptive Opinion Spam corpus — data/deceptive-opinion.csv
      800 truthful + 800 deceptive (Mechanical Turk) reviews of 20 Chicago hotels,
      positive and negative polarity. Human-written fakes.
  - MAiDE-up (Ignat et al., NAACL 2025, MIT licence) — data/maide_english.csv
      English Booking.com-style reviews from 10 cities: real reviews and
      GPT-4-generated fakes. Modern-LLM fakes from a different generator.
  - Your own LLM hotel fakes — data/llm_fake_reviews.json
      Multi-style Claude-generated reviews ({"text", "prompt_style", ...}).

Architecture:
  1. Entity & domain debiasing: city/hotel/platform names are masked before
     TF-IDF, and hotel topic nouns are excluded from the vocabulary.
  2. Expert 1 (traditional deception): XGBoost + LR on TF-IDF + 23 stylometric
     features, trained on Ott truthful vs deceptive.
  3. Expert 2 (modern LLM style): XGBoost + LR on 17 length-invariant stylometric
     features, trained on real hotel reviews (Ott + MAiDE) vs LLM fakes
     (MAiDE GPT-4 + your Claude set) — two generators, to avoid overfitting to one.
  4. Calibrated stacker: LR on 3-fold out-of-fold expert probabilities.

Usage:
  python scripts/train_model.py --data-dir data
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from features import (  # noqa: E402
    DOMAIN_STOP_BLACKLIST,
    LLM_COL_IDX,
    LLM_STYLE_COLS,
    STYLE_FEATURE_NAMES,
    extract_style_features,
    is_content_term,
    mask_entities,
)

RANDOM_STATE = 42
COLS = ["text", "label", "group"]


# ----------------------------------------------------------------------------- data
def load_ott(path: Path) -> pd.DataFrame:
    """Accepts the Kaggle CSV (header: deceptive,hotel,polarity,source,text with
    'truthful'/'deceptive' labels) or the older header-less numeric export."""
    df = pd.read_csv(path)
    if "deceptive" in df.columns and not pd.api.types.is_numeric_dtype(df["deceptive"]):
        is_fake = df["deceptive"].str.strip().str.lower().eq("deceptive")
    else:
        df = pd.read_csv(path, header=None, names=["deceptive", "hotel", "polarity", "source", "text"])
        # Legacy export used by earlier versions of this project: 1 = truthful, 0 = deceptive.
        is_fake = df["deceptive"].astype(int).eq(0)
    df["label"] = is_fake.astype(int)
    df["group"] = np.where(is_fake, "ott_fake", "ott_real")
    return df[COLS].dropna()


def load_maide(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df[COLS + ["city"]].dropna(subset=["text"])


def load_llm(path: Path) -> pd.DataFrame:
    with open(path) as f:
        df = pd.DataFrame(json.load(f))
    df["label"] = 1
    df["group"] = "llm_fake"
    if "prompt_style" not in df:
        df["prompt_style"] = "unknown"
    return df[COLS + ["prompt_style"]].dropna(subset=["text"])


def split(df, test_size, stratify_col=None):
    strat = df[stratify_col] if stratify_col and df[stratify_col].nunique() > 1 else None
    return train_test_split(df, test_size=test_size, random_state=RANDOM_STATE, stratify=strat)




# ----------------------------------------------------------------------------- model
# Names only (never topic words): excluded from the vocabulary in every configuration.
ENTITY_TOKENS = {
    "chicago", "michigan", "ave", "avenue", "millennium", "magnificent", "navy", "pier", "wacker", "palmer",
    "ambassador", "knickerbocker", "swissotel", "affinia", "allegro", "amalfi", "talbott", "sofitel",
    "intercontinental", "fairmont", "conrad", "homewood", "hyatt", "regency", "hilton", "sheraton", "monaco",
    "omni", "james", "priceline", "hotwire", "tripadvisor", "expedia", "amazon", "kindle", "booking", "ankara",
    "beijing", "berlin", "bucharest", "madrid", "delhi", "paris", "rome", "seoul", "washington",
}

SANITY = [
    ("fake", "Honestly, I had such an amazing stay here! The staff went above and beyond to make us feel welcome, "
             "and the atmosphere felt like a true home away from home. Everything was spotless and I genuinely cannot "
             "recommend this place enough."),
    ("fake", "Absolutely amazing stay! Everything was perfect and the staff were exceptional. Seamless check-in, "
             "stunning rooms and fantastic food. Highly recommend this wonderful hotel for an incredible and memorable vacation."),
    ("fake", "From the moment we arrived, the attentive staff went above and beyond to make us feel welcome. The rooms "
             "were spotless and stunning, and every meal was bursting with flavor. Truly a hidden gem that exceeded all "
             "our expectations. I cannot recommend this hotel enough!"),
    ("fake", "While the property is modestly sized, its thoughtfully designed rooms and attentive service make it an "
             "excellent choice for travelers seeking comfort without breaking the bank. Additionally, the breakfast spread "
             "consistently delivers fresh, flavorful options, ensuring a delightful start to every day."),
    ("real", "Booked for 2 nights for a family function. Room was clean but the AC took ages to cool and the bathroom tap "
             "leaked. Front desk staff were polite and arranged a cab quickly. Breakfast was average, same menu both days."),
    ("real", "Location is great, close to the market and the beach. But the room smelled damp and the wifi kept dropping "
             "in the evening. We waited almost 40 mins at check-in because the room wasn't ready."),
    ("real", "Stayed at the Palmer House Hilton in Chicago on Michigan Ave for a conference. Room 1402 had a leaky faucet "
             "and slow elevator, but the lobby is gorgeous and walking distance to Millennium Park."),
    ("real", "Good location near metro. Staff friendly. Room small and shower pressure weak, breakfast ok for the price."),
]

CONFIGS = [
    {"name": "A: names masked only, Expert1 on Ott", "full_vocab": True, "e1_maide_real": False},
    {"name": "B: names masked only, Expert1 on Ott+MAiDE real", "full_vocab": True, "e1_maide_real": True},
    {"name": "C: topic words removed, Expert1 on Ott", "full_vocab": False, "e1_maide_real": False},
    {"name": "D: topic words removed, Expert1 on Ott+MAiDE real", "full_vocab": False, "e1_maide_real": True},
]


def xgb1(n):
    return xgb.XGBClassifier(n_estimators=n, max_depth=5, learning_rate=0.06, subsample=0.85,
                             colsample_bytree=0.75, reg_lambda=2.0, min_child_weight=3, tree_method="hist",
                             eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=2)


def xgb2():
    return xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, reg_lambda=4.0, min_child_weight=5, tree_method="hist",
                             eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=2)


def balance(y):
    pos, neg = (y == 1).sum(), (y == 0).sum()
    return np.where(y == 1, neg / max(pos, 1), 1.0)


def fit_detector(train_all: pd.DataFrame, cfg: dict) -> dict:
    """Fit vectorizer, scaler, both experts and the stacker for one configuration."""
    train_all = train_all.reset_index(drop=True)
    e1_groups = ["ott_real", "ott_fake"] + (["maide_real"] if cfg["e1_maide_real"] else [])
    e2_groups = ["ott_real", "maide_real", "maide_gpt4", "llm_fake"]
    blocked = ENTITY_TOKENS if cfg["full_vocab"] else DOMAIN_STOP_BLACKLIST

    # Vocabulary: names always excluded; topic words and pronouns kept in full_vocab mode
    # (in Ott et al., concrete hotel details and pronoun use are key deception cues).
    masked_all = [mask_entities(t) for t in train_all["text"]]
    probe = TfidfVectorizer(ngram_range=(1, 2), min_df=8, token_pattern=r"(?u)\b[a-z']+\b").fit(masked_all)
    vocab = sorted(
        t for t in probe.vocabulary_
        if not any(tok in blocked for tok in t.split()) and (cfg["full_vocab"] or is_content_term(t))
    )
    assert "chicago" not in vocab and "paris" not in vocab, "Entity leaked into vocabulary!"
    vec = TfidfVectorizer(vocabulary=vocab, ngram_range=(1, 2), token_pattern=r"(?u)\b[a-z']+\b", sublinear_tf=True)
    vec.fit(masked_all)
    scaler = StandardScaler().fit(extract_style_features(train_all["text"]))

    def feat_both(texts):
        texts = list(texts)
        return hstack([vec.transform([mask_entities(t) for t in texts]),
                       csr_matrix(scaler.transform(extract_style_features(texts)))]).tocsr()

    def feat_llm(texts):
        return scaler.transform(extract_style_features(list(texts)))[:, LLM_COL_IDX]

    Xb, Xs = feat_both(train_all["text"]), feat_llm(train_all["text"])
    y, g = train_all["label"].values.astype(int), train_all["group"].values

    def fit_e1(idx):
        w = balance(y[idx])
        return (xgb1(300).fit(Xb[idx], y[idx], sample_weight=w),
                LogisticRegression(C=1.2, max_iter=3000).fit(Xb[idx], y[idx], sample_weight=w))

    def fit_e2(idx):
        w = balance(y[idx])
        return (xgb2().fit(Xs[idx], y[idx], sample_weight=w),
                LogisticRegression(C=0.4, max_iter=3000).fit(Xs[idx], y[idx], sample_weight=w))

    # Same blend weights as app.py uses at inference
    p1 = lambda m, X: 0.6 * m[0].predict_proba(X)[:, 1] + 0.4 * m[1].predict_proba(X)[:, 1]
    p2 = lambda m, X: 0.45 * m[0].predict_proba(X)[:, 1] + 0.55 * m[1].predict_proba(X)[:, 1]

    # Out-of-fold expert probabilities -> calibrated stacker
    oof_t, oof_l = np.zeros(len(y)), np.zeros(len(y))
    for tr, va in StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE).split(Xb, g):
        m1 = fit_e1(tr[np.isin(g[tr], e1_groups)])
        m2 = fit_e2(tr[np.isin(g[tr], e2_groups)])
        oof_t[va], oof_l[va] = p1(m1, Xb[va]), p2(m2, Xs[va])
    stacker = LogisticRegression(C=1.0).fit(np.column_stack([oof_t, oof_l, np.maximum(oof_t, oof_l)]), y,
                                            sample_weight=balance(y))

    i1, i2 = np.where(np.isin(g, e1_groups))[0], np.where(np.isin(g, e2_groups))[0]
    m1, m2 = fit_e1(i1), fit_e2(i2)

    def predict(texts):
        texts = list(texts)
        pt, pl = p1(m1, feat_both(texts)), p2(m2, feat_llm(texts))
        return stacker.predict_proba(np.column_stack([pt, pl, np.maximum(pt, pl)]))[:, 1]

    return {
        "predict": predict, "vectorizer": vec, "scaler": scaler, "stacker": stacker,
        "exp1_xgb": m1[0], "exp1_lr": m1[1], "exp1_mean": np.asarray(Xb[i1].mean(axis=0)).ravel(),
        "exp2_xgb": m2[0], "exp2_lr": m2[1], "exp2_mean": Xs[i2].mean(axis=0),
    }


def score(predict, df):
    """Selection score: accuracy per fake type, minus a heavy penalty for real reviews flagged fake."""
    p, y, g = predict(df["text"]), df["label"].values.astype(int), df["group"].values
    acc = lambda groups: float(((p[np.isin(g, groups)] >= 0.5) == y[np.isin(g, groups)]).mean())
    parts = {"ott_acc": acc(["ott_real", "ott_fake"]), "maide_acc": acc(["maide_real", "maide_gpt4"])}
    if (g == "llm_fake").any():
        parts["claude_recall"] = float((p[g == "llm_fake"] >= 0.5).mean())
    fpr = float((p[np.isin(g, ["ott_real", "maide_real"])] >= 0.6).mean())
    sc = float(np.mean(list(parts.values()))) - 1.5 * fpr
    return sc, " ".join(f"{k}={v:.3f}" for k, v in parts.items()) + f" false_flags={fpr:.3f}"


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("DATA_DIR", ROOT_DIR / "data")))
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "model_files" / "detector_bundle.pkl")
    args = parser.parse_args()
    d = args.data_dir

    missing = [n for n in ("deceptive-opinion.csv", "maide_english.csv") if not (d / n).exists()]
    if missing:
        raise FileNotFoundError(f"Missing in {d}: {', '.join(missing)}")

    ott = load_ott(d / "deceptive-opinion.csv")
    maide = load_maide(d / "maide_english.csv")
    llm = load_llm(d / "llm_fake_reviews.json") if (d / "llm_fake_reviews.json").exists() else pd.DataFrame(columns=COLS)
    if llm.empty:
        print("WARNING: data/llm_fake_reviews.json not found — LLM expert uses MAiDE GPT-4 fakes only.")
    print("Loaded:", {**ott.group.value_counts().to_dict(), **maide.group.value_counts().to_dict(), "llm_fake": len(llm)})

    # Held-out test sets: never used for training or for choosing the configuration
    ott_real_tr, ott_real_te = split(ott[ott.group == "ott_real"], 0.2)
    ott_fake_tr, ott_fake_te = split(ott[ott.group == "ott_fake"], 0.2)
    m_real_tr, m_real_te = split(maide[maide.group == "maide_real"], 0.2, "city")
    m_gpt_tr, m_gpt_te = split(maide[maide.group == "maide_gpt4"], 0.2, "city")
    llm_tr, llm_te = split(llm, 0.3, "prompt_style") if len(llm) else (llm, llm)

    pool = pd.concat([ott_real_tr, ott_fake_tr, m_real_tr, m_gpt_tr, llm_tr], ignore_index=True)[COLS]
    pool["label"] = pool["label"].astype(int)

    # 1. Choose the configuration on a validation split carved from training data
    fit_df, val_df = train_test_split(pool, test_size=0.15, random_state=RANDOM_STATE, stratify=pool["group"])
    print("\n=== CHOOSING CONFIGURATION (validation split) ===")
    best = None
    for cfg in CONFIGS:
        sc, info = score(fit_detector(fit_df, cfg)["predict"], val_df)
        print(f"{cfg['name']:52s} | score={sc:.3f} | {info}", flush=True)
        if best is None or sc > best[0]:
            best = (sc, cfg)
    cfg = best[1]
    print(f"Chosen: {cfg['name']}")

    # 2. Refit the chosen configuration on all training data
    model = fit_detector(pool, cfg)
    predict = model["predict"]

    # 3. Held-out test evaluation
    print("\n=== HELD-OUT TEST EVALUATION (threshold 0.5) ===")
    tests = [("Ott: truthful vs human-written fake", pd.concat([ott_real_te, ott_fake_te])),
             ("MAiDE: real vs GPT-4 fake", pd.concat([m_real_te, m_gpt_te]))]
    if len(llm_te):
        tests.append(("Ott truthful vs held-out Claude fakes", pd.concat([ott_real_te, llm_te])))
    metrics = {"config": cfg["name"]}
    for name, sub in tests:
        p, y = predict(sub["text"]), sub["label"].astype(int).values
        pred = (p >= 0.5).astype(int)
        metrics[name] = dict(acc=accuracy_score(y, pred), f1=f1_score(y, pred), rec=recall_score(y, pred),
                             auc=roc_auc_score(y, p))
        m = metrics[name]
        print(f"{name:40s} | acc={m['acc']:.3f} f1={m['f1']:.3f} rec={m['rec']:.3f} auc={m['auc']:.3f}")

    print("\nReal reviews flagged 'fake' (p>=0.6, what the extension counts as fake):")
    for name, sub in [("Ott truthful", ott_real_te), ("MAiDE real (Booking-style)", m_real_te)]:
        metrics[f"false_flags {name}"] = fpr = float((predict(sub["text"]) >= 0.6).mean())
        print(f"  {name:28s} {fpr:.1%} of {len(sub)}")

    print("\nSanity checks [expected]:")
    for label, txt in SANITY:
        p = float(predict([txt])[0])
        v = "fake" if p >= 0.6 else "real" if p <= 0.4 else "uncertain"
        print(f"  [{label}] -> {v:9s} {p:.2f}  {txt[:58]}…")

    # Entity invariance: same sentence with vs without proper nouns
    base_txt = list(ott_real_te["text"].iloc[:50])
    p_plain = predict([t + " Stayed at the hotel near the park, booked it online." for t in base_txt])
    p_named = predict([t + " Stayed at Palmer House Hilton near Millennium Park, booked it on Booking.com." for t in base_txt])
    print(f"\nEntity-injection mean |delta p_fake|: {np.mean(np.abs(p_plain - p_named)):.4f} "
          f"(max {np.max(np.abs(p_plain - p_named)):.4f})")

    bundle = {k: v for k, v in model.items() if k != "predict"}
    bundle.update({
        "version": 3,
        "domain": "hotel",
        "trained_on": ["ott_deceptive_opinion", "maide_up_english", *(["llm_fake_reviews"] if len(llm) else [])],
        "metrics": metrics,
        "style_feature_names": STYLE_FEATURE_NAMES,
        "llm_style_cols": LLM_STYLE_COLS,
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\nSaved detector bundle to {args.out} ({args.out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
