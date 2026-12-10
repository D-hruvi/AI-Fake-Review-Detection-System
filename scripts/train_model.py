"""
Train and evaluate the domain-neutral, entity-debiased Fake Review Detection bundle.

Architecture:
  1. Entity & domain debiasing:
     - Masks known city/hotel/platform entities before TF-IDF.
     - Restricts lexical TF-IDF strictly to tokens appearing across BOTH hotel
       (Ott et al.) and product (Salminen et al.) domains, excluding domain nouns.
  2. Dual-Expert Ensemble + Calibrated Stacker:
     - Expert 1 (Traditional & Bot): XGBoost + LogisticRegression on cross-domain
       discourse/evaluative TF-IDF + 23 stylometric features.
     - Expert 2 (Modern LLM Stylometry): XGBoost + LogisticRegression on 17
       length-invariant, proper-noun-free stylometric & AI-pattern features.
     - Calibrated Stacker: LogisticRegression fit on 3-fold out-of-fold expert
       probabilities.

Usage:
  python scripts/train_model.py --data-dir "/path/to/data"
"""
import argparse
import io
import json
import os
import pickle
import subprocess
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

from features import (
    DOMAIN_STOP_BLACKLIST,
    LLM_COL_IDX,
    LLM_STYLE_COLS,
    STYLE_FEATURE_NAMES,
    extract_style_features,
    is_content_term,
    mask_entities,
)

RANDOM_STATE = 42


def load_datasets(data_dir: Path):
    ott_path = data_dir / "deceptive-opinion.csv"
    llm_path = data_dir / "llm_fake_reviews.json"
    sal_path = data_dir / "salminen_reviews.csv"

    if not ott_path.exists() or not llm_path.exists():
        raise FileNotFoundError(
            f"Expected deceptive-opinion.csv and llm_fake_reviews.json in {data_dir}"
        )

    ott = pd.read_csv(
        ott_path, header=None, names=["deceptive", "hotel", "polarity", "source", "text"]
    )
    ott["group"] = ott["deceptive"].map({1: "real", 0: "trad_fake"})
    ott["label"] = ott["deceptive"].map({1: 0, 0: 1})
    ott["domain"] = "hotel"

    with open(llm_path) as f:
        llm = pd.DataFrame(json.load(f))
    llm["group"] = "llm_fake"
    llm["label"] = 1
    llm["domain"] = "hotel"

    if sal_path.exists():
        sal = pd.read_csv(sal_path)
    else:
        raw = subprocess.check_output(
            ["git", "show", "82b8ab2a30c73d9bddb55e30fd1b24a357f24e49:backend/model/train_reviews.csv"],
            cwd=str(ROOT_DIR),
        )
        sal = pd.read_csv(io.BytesIO(raw))

    sal = sal.dropna(subset=["text_", "label"]).copy()
    sal["words"] = sal["text_"].str.split().str.len()
    # Filter out GPT-2 mid-sentence truncations so the model doesn't cheat on missing trailing periods
    sal["ends_punct"] = sal["text_"].str.strip().str.endswith((".", "!", "?"))
    sal = sal[sal["ends_punct"] & (sal["words"] >= 20)].copy()
    sal["text"] = (
        sal["text_"]
        .str.replace(r"\s+", " ", regex=True)
        .str.replace(r"\.([A-Z])", r". \1", regex=True)
        .str.strip()
    )
    sal["label"] = (sal["label"] == "CG").astype(int)
    sal["group"] = sal["label"].map({0: "sal_real", 1: "sal_cg"})
    sal["domain"] = "product"

    return ott, llm, sal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("DATA_DIR", ROOT_DIR / "data")),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT_DIR / "model_files" / "detector_bundle.pkl",
    )
    args = parser.parse_args()

    ott, llm, sal = load_datasets(args.data_dir)

    real_ott = ott[ott.group == "real"].reset_index(drop=True)
    trad_ott = ott[ott.group == "trad_fake"].reset_index(drop=True)
    real_tr, real_te = train_test_split(real_ott, test_size=0.2, random_state=RANDOM_STATE)
    trad_tr, trad_te = train_test_split(trad_ott, test_size=0.2, random_state=RANDOM_STATE)
    llm_tr, llm_te = train_test_split(
        llm, test_size=0.4, random_state=RANDOM_STATE, stratify=llm["prompt_style"]
    )

    sal_real_tr, sal_real_te = train_test_split(
        sal[sal.label == 0], test_size=0.15, random_state=RANDOM_STATE
    )
    sal_cg_tr, sal_cg_te = train_test_split(
        sal[sal.label == 1], test_size=0.15, random_state=RANDOM_STATE
    )

    sal_tr_bal = pd.concat(
        [
            sal_real_tr.sample(2500, random_state=RANDOM_STATE),
            sal_cg_tr.sample(2500, random_state=RANDOM_STATE),
        ],
        ignore_index=True,
    )
    n_sal_te = min(len(sal_real_te), len(sal_cg_te), 700)
    sal_te_bal = pd.concat(
        [
            sal_real_te.sample(n_sal_te, random_state=RANDOM_STATE),
            sal_cg_te.sample(n_sal_te, random_state=RANDOM_STATE),
        ],
        ignore_index=True,
    )

    # 1. Build cross-domain debiased vocabulary
    tr_all = pd.concat([real_tr, trad_tr, llm_tr, sal_tr_bal], ignore_index=True)
    hotel_masked = [mask_entities(t) for t in tr_all[tr_all["domain"] == "hotel"]["text"]]
    prod_masked = [mask_entities(t) for t in tr_all[tr_all["domain"] == "product"]["text"]]

    vh = TfidfVectorizer(ngram_range=(1, 2), min_df=12, token_pattern=r"(?u)\b[a-z']+\b").fit(
        hotel_masked
    )
    vp = TfidfVectorizer(ngram_range=(1, 2), min_df=20, token_pattern=r"(?u)\b[a-z']+\b").fit(
        prod_masked
    )
    shared_vocab = sorted(
        term
        for term in (set(vh.vocabulary_) & set(vp.vocabulary_))
        if not any(tok in DOMAIN_STOP_BLACKLIST for tok in term.split())
        and is_content_term(term)
    )
    assert "chicago" not in shared_vocab, "Spurious entity leaked into vocabulary!"

    vec = TfidfVectorizer(
        vocabulary=shared_vocab,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[a-z']+\b",
        sublinear_tf=True,
    )
    all_masked = [mask_entities(t) for t in tr_all["text"]]
    vec.fit(all_masked)
    print(f"Cross-domain debiased vocabulary size: {len(vec.vocabulary_)}")

    # 2. Fit stylometric scaler
    scaler = StandardScaler().fit(extract_style_features(tr_all["text"]))

    def feat_both(texts):
        masked = [mask_entities(t) for t in texts]
        return hstack(
            [vec.transform(masked), csr_matrix(scaler.transform(extract_style_features(texts)))]
        ).tocsr()

    def feat_llm_style(texts):
        return scaler.transform(extract_style_features(texts))[:, LLM_COL_IDX]

    # 3. 3-fold OOF predictions for calibrated meta-stacker
    meta_df = pd.concat(
        [
            real_tr[["text", "label", "group"]],
            trad_tr[["text", "label", "group"]],
            llm_tr[["text", "label", "group"]],
            sal_tr_bal.sample(1500, random_state=RANDOM_STATE)[["text", "label", "group"]],
        ],
        ignore_index=True,
    ).reset_index(drop=True)

    Xb_meta = feat_both(meta_df["text"])
    Xs_meta = feat_llm_style(meta_df["text"])
    y_meta = meta_df["label"].values
    g_meta = meta_df["group"].values

    oof_trad = np.zeros(len(meta_df))
    oof_llm = np.zeros(len(meta_df))

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(Xb_meta, g_meta), 1):
        print(f"Calibrating stacker fold {fold}/3...", flush=True)
        idx1 = tr_idx[g_meta[tr_idx] != "llm_fake"]
        w1 = np.array([3.0 if g_meta[i] in ("real", "trad_fake") else 1.0 for i in idx1])
        x1_xgb = xgb.XGBClassifier(
            n_estimators=260, max_depth=5, learning_rate=0.06,
            subsample=0.85, colsample_bytree=0.75, reg_lambda=2.0, min_child_weight=3,
            tree_method="hist", eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1,
        ).fit(Xb_meta[idx1], y_meta[idx1], sample_weight=w1)
        x1_lr = LogisticRegression(C=1.2, max_iter=1000, random_state=RANDOM_STATE).fit(
            Xb_meta[idx1], y_meta[idx1], sample_weight=w1
        )
        oof_trad[va_idx] = (
            0.6 * x1_xgb.predict_proba(Xb_meta[va_idx])[:, 1]
            + 0.4 * x1_lr.predict_proba(Xb_meta[va_idx])[:, 1]
        )

        idx2 = tr_idx[np.isin(g_meta[tr_idx], ["real", "sal_real", "llm_fake"])]
        nr = (y_meta[idx2] == 0).sum()
        nl = (y_meta[idx2] == 1).sum()
        w2 = np.where(y_meta[idx2] == 1, 0.5 * nr / max(nl, 1), 1.0)
        x2_xgb = xgb.XGBClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=4.0, min_child_weight=5,
            tree_method="hist", eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1,
        ).fit(Xs_meta[idx2], y_meta[idx2], sample_weight=w2)
        x2_lr = LogisticRegression(C=0.4, max_iter=1000, random_state=RANDOM_STATE).fit(
            Xs_meta[idx2], y_meta[idx2], sample_weight=w2
        )
        oof_llm[va_idx] = (
            0.45 * x2_xgb.predict_proba(Xs_meta[va_idx])[:, 1]
            + 0.55 * x2_lr.predict_proba(Xs_meta[va_idx])[:, 1]
        )

    X_stack = np.column_stack([oof_trad, oof_llm, np.maximum(oof_trad, oof_llm)])
    w_stack = np.array(
        [2.5 if g == "llm_fake" else 1.5 if g in ("real", "trad_fake") else 1.0 for g in g_meta]
    )
    stacker = LogisticRegression(C=1.0, random_state=RANDOM_STATE).fit(
        X_stack, y_meta, sample_weight=w_stack
    )

    # 4. Fit final Expert 1 & Expert 2
    trad_df = pd.concat([real_tr, trad_tr, sal_tr_bal], ignore_index=True)
    w1_full = trad_df["group"].map(
        {"real": 3.0, "trad_fake": 3.0, "sal_real": 1.0, "sal_cg": 1.0}
    ).values
    X1_full = feat_both(trad_df["text"])
    y1_full = trad_df["label"].values
    exp1_xgb = xgb.XGBClassifier(
        n_estimators=320, max_depth=5, learning_rate=0.06,
        subsample=0.85, colsample_bytree=0.75, reg_lambda=2.0, min_child_weight=3,
        tree_method="hist", eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1,
    ).fit(X1_full, y1_full, sample_weight=w1_full)
    exp1_lr = LogisticRegression(C=1.2, max_iter=1000, random_state=RANDOM_STATE).fit(
        X1_full, y1_full, sample_weight=w1_full
    )
    exp1_mean = np.asarray(X1_full.mean(axis=0)).ravel()

    llm_df = pd.concat(
        [
            real_tr[["text", "label", "group"]],
            sal_real_tr.sample(700, random_state=RANDOM_STATE)[["text", "label", "group"]],
            llm_tr[["text", "label", "group"]],
        ],
        ignore_index=True,
    )
    nr = (llm_df["label"] == 0).sum()
    nl = (llm_df["label"] == 1).sum()
    w2_full = np.where(llm_df["label"] == 1, 0.5 * nr / nl, 1.0)
    X2_full = feat_llm_style(llm_df["text"])
    y2_full = llm_df["label"].values
    exp2_xgb = xgb.XGBClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=4.0, min_child_weight=5,
        tree_method="hist", eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1,
    ).fit(X2_full, y2_full, sample_weight=w2_full)
    exp2_lr = LogisticRegression(C=0.4, max_iter=1000, random_state=RANDOM_STATE).fit(
        X2_full, y2_full, sample_weight=w2_full
    )
    exp2_mean = np.asarray(X2_full.mean(axis=0)).ravel()

    def predict_probs(texts):
        Xb = feat_both(texts)
        Xs = feat_llm_style(texts)
        p_trad = 0.6 * exp1_xgb.predict_proba(Xb)[:, 1] + 0.4 * exp1_lr.predict_proba(Xb)[:, 1]
        p_llm = 0.45 * exp2_xgb.predict_proba(Xs)[:, 1] + 0.55 * exp2_lr.predict_proba(Xs)[:, 1]
        X_st = np.column_stack([p_trad, p_llm, np.maximum(p_trad, p_llm)])
        return stacker.predict_proba(X_st)[:, 1]

    print("\n=== HELD-OUT EVALUATION ===")
    test_A = pd.concat([real_te, trad_te], ignore_index=True)
    test_B = pd.concat([real_te, llm_te], ignore_index=True)
    for name, sub in [
        ("Ott Test A (real + trad fake)", test_A),
        ("Ott Test B (real + held-out LLM)", test_B),
        ("Salminen Held-out (OR + CG)", sal_te_bal),
    ]:
        p = predict_probs(sub["text"])
        preds = (p >= 0.5).astype(int)
        y = sub["label"].values
        print(
            f"{name:34s} | acc={accuracy_score(y, preds):.3f} | "
            f"f1={f1_score(y, preds):.3f} | rec={recall_score(y, preds):.3f} | "
            f"auc={roc_auc_score(y, p):.3f}"
        )

    # Entity-invariance check on held-out real reviews
    p_orig = predict_probs(real_te["text"].iloc[:50])
    p_chi = predict_probs(
        [
            t + " Stayed at Palmer House Hilton in Chicago on Michigan Ave near Millennium Park."
            for t in real_te["text"].iloc[:50]
        ]
    )
    print(f"\nEntity-injection max |delta p_fake| across 50 real reviews: {np.max(np.abs(p_orig - p_chi)):.4f}")

    bundle = {
        "version": 2,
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
