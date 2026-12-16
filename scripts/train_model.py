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

    # Splits (held-out test sets are never seen in training)
    ott_real_tr, ott_real_te = split(ott[ott.group == "ott_real"], 0.2)
    ott_fake_tr, ott_fake_te = split(ott[ott.group == "ott_fake"], 0.2)
    m_real_tr, m_real_te = split(maide[maide.group == "maide_real"], 0.2, "city")
    m_gpt_tr, m_gpt_te = split(maide[maide.group == "maide_gpt4"], 0.2, "city")
    if len(llm):
        llm_tr, llm_te = split(llm, 0.3, "prompt_style")
    else:
        llm_tr = llm_te = llm

    train_all = pd.concat([ott_real_tr, ott_fake_tr, m_real_tr, m_gpt_tr, llm_tr], ignore_index=True)[COLS]
    train_all["label"] = train_all["label"].astype(int)

    # 1. Hotel vocabulary: masked entities, no hotel topic nouns, no pure function-word terms
    masked_all = [mask_entities(t) for t in train_all["text"]]
    probe = TfidfVectorizer(ngram_range=(1, 2), min_df=10, token_pattern=r"(?u)\b[a-z']+\b").fit(masked_all)
    vocab = sorted(
        t for t in probe.vocabulary_
        if not any(tok in DOMAIN_STOP_BLACKLIST for tok in t.split()) and is_content_term(t)
    )
    assert "chicago" not in vocab and "paris" not in vocab, "Entity leaked into vocabulary!"
    vec = TfidfVectorizer(vocabulary=vocab, ngram_range=(1, 2), token_pattern=r"(?u)\b[a-z']+\b", sublinear_tf=True)
    vec.fit(masked_all)
    print(f"Vocabulary size: {len(vec.vocabulary_)}")

    # 2. Stylometric scaler
    scaler = StandardScaler().fit(extract_style_features(train_all["text"]))

    def feat_both(texts):
        texts = list(texts)
        return hstack([vec.transform([mask_entities(t) for t in texts]),
                       csr_matrix(scaler.transform(extract_style_features(texts)))]).tocsr()

    def feat_llm(texts):
        return scaler.transform(extract_style_features(list(texts)))[:, LLM_COL_IDX]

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

    # Expert 1 trains on Ott (human deception); Expert 2 on real vs LLM-generated.
    E1_GROUPS = ["ott_real", "ott_fake"]
    E2_GROUPS = ["ott_real", "maide_real", "maide_gpt4", "llm_fake"]

    # 3. Out-of-fold expert probabilities -> calibrated stacker
    meta = train_all.reset_index(drop=True)
    Xb_meta, Xs_meta = feat_both(meta["text"]), feat_llm(meta["text"])
    y_meta, g_meta = meta["label"].values, meta["group"].values
    oof_trad, oof_llm = np.zeros(len(meta)), np.zeros(len(meta))

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(Xb_meta, g_meta), 1):
        print(f"Calibrating stacker fold {fold}/3...", flush=True)
        i1 = tr_idx[np.isin(g_meta[tr_idx], E1_GROUPS)]
        m1x, m1l = xgb1(260).fit(Xb_meta[i1], y_meta[i1]), LogisticRegression(C=1.2, max_iter=2000).fit(Xb_meta[i1], y_meta[i1])
        oof_trad[va_idx] = 0.6 * m1x.predict_proba(Xb_meta[va_idx])[:, 1] + 0.4 * m1l.predict_proba(Xb_meta[va_idx])[:, 1]

        i2 = tr_idx[np.isin(g_meta[tr_idx], E2_GROUPS)]
        w2 = balance(y_meta[i2])
        m2x = xgb2().fit(Xs_meta[i2], y_meta[i2], sample_weight=w2)
        m2l = LogisticRegression(C=0.4, max_iter=2000).fit(Xs_meta[i2], y_meta[i2], sample_weight=w2)
        oof_llm[va_idx] = 0.45 * m2x.predict_proba(Xs_meta[va_idx])[:, 1] + 0.55 * m2l.predict_proba(Xs_meta[va_idx])[:, 1]

    X_stack = np.column_stack([oof_trad, oof_llm, np.maximum(oof_trad, oof_llm)])
    stacker = LogisticRegression(C=1.0).fit(X_stack, y_meta, sample_weight=balance(y_meta))

    # 4. Final experts on all training data
    e1 = meta[np.isin(g_meta, E1_GROUPS)]
    X1, y1 = feat_both(e1["text"]), e1["label"].values
    exp1_xgb = xgb1(320).fit(X1, y1)
    exp1_lr = LogisticRegression(C=1.2, max_iter=2000).fit(X1, y1)
    exp1_mean = np.asarray(X1.mean(axis=0)).ravel()

    e2 = meta[np.isin(g_meta, E2_GROUPS)]
    X2, y2 = feat_llm(e2["text"]), e2["label"].values
    w2 = balance(y2)
    exp2_xgb = xgb2().fit(X2, y2, sample_weight=w2)
    exp2_lr = LogisticRegression(C=0.4, max_iter=2000).fit(X2, y2, sample_weight=w2)
    exp2_mean = X2.mean(axis=0)

    def predict(texts):
        texts = list(texts)
        Xb, Xs = feat_both(texts), feat_llm(texts)
        pt = 0.6 * exp1_xgb.predict_proba(Xb)[:, 1] + 0.4 * exp1_lr.predict_proba(Xb)[:, 1]
        pl = 0.45 * exp2_xgb.predict_proba(Xs)[:, 1] + 0.55 * exp2_lr.predict_proba(Xs)[:, 1]
        return stacker.predict_proba(np.column_stack([pt, pl, np.maximum(pt, pl)]))[:, 1]

    # 5. Held-out evaluation
    print("\n=== HELD-OUT EVALUATION (threshold 0.5) ===")
    tests = [
        ("Ott: truthful vs human-written fake", pd.concat([ott_real_te, ott_fake_te])),
        ("MAiDE: real vs GPT-4 fake", pd.concat([m_real_te, m_gpt_te])),
    ]
    if len(llm_te):
        tests.append(("Ott truthful vs held-out Claude fakes", pd.concat([ott_real_te, llm_te])))
    metrics = {}
    for name, sub in tests:
        p = predict(sub["text"])
        y = sub["label"].astype(int).values
        pred = (p >= 0.5).astype(int)
        metrics[name] = dict(acc=accuracy_score(y, pred), f1=f1_score(y, pred), rec=recall_score(y, pred), auc=roc_auc_score(y, p))
        print(f"{name:40s} | acc={metrics[name]['acc']:.3f} f1={metrics[name]['f1']:.3f} "
              f"rec={metrics[name]['rec']:.3f} auc={metrics[name]['auc']:.3f}")

    real_te = pd.concat([ott_real_te, m_real_te])
    fp = (predict(real_te["text"]) >= 0.6).mean()
    print(f"\nReal reviews flagged 'fake' (p>=0.6): {fp:.1%} of {len(real_te)}")

    # Entity invariance: same sentence with vs without proper nouns (isolates the names'
    # effect from the general effect of appending a sentence).
    base_txt = list(ott_real_te["text"].iloc[:50])
    p_plain = predict([t + " Stayed at the hotel near the park, booked it online." for t in base_txt])
    p_named = predict([t + " Stayed at Palmer House Hilton near Millennium Park, booked it on Booking.com." for t in base_txt])
    print(f"Entity-injection mean |delta p_fake|: {np.mean(np.abs(p_plain - p_named)):.4f} "
          f"(max {np.max(np.abs(p_plain - p_named)):.4f})")

    bundle = {
        "version": 3,
        "domain": "hotel",
        "trained_on": ["ott_deceptive_opinion", "maide_up_english", *(["llm_fake_reviews"] if len(llm) else [])],
        "metrics": metrics,
        "vectorizer": vec,
        "scaler": scaler,
        "exp1_xgb": exp1_xgb,
        "exp1_lr": exp1_lr,
        "exp1_mean": exp1_mean,
        "exp2_xgb": exp2_xgb,
        "exp2_lr": exp2_lr,
        "exp2_mean": exp2_mean,
        "stacker": stacker,
        "style_feature_names": STYLE_FEATURE_NAMES,
        "llm_style_cols": LLM_STYLE_COLS,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\nSaved detector bundle to {args.out} ({args.out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
