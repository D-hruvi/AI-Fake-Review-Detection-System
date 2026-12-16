"""Calibrate and evaluate promo.py (promotional-review signal).

Positives: Ott et al. deceptive POSITIVE reviews (MTurk workers asked to write a review
           "as if they worked for the hotel's marketing department").
Negatives: Ott truthful positive (TripAdvisor), MAiDE-up real positive (Booking-style),
           and all negative-polarity reviews (should never be flagged).
Run:  python3 scripts/eval_promo.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import promo  # noqa: E402


def scores(texts, rating=None):
    out = []
    for t in texts:
        r = promo.promo_score(t, rating)
        long_enough = len(t.split()) >= promo.MIN_WORDS
        out.append(r["score"] if long_enough else -99)
    return np.array(out)


def main():
    ott = pd.read_csv(ROOT / "data/deceptive-opinion.csv", header=None,
                      names=["deceptive", "hotel", "polarity", "source", "text"])
    maide = pd.read_csv(ROOT / "data/maide_english.csv")
    sets = {
        "Ott deceptive positive (target)": scores(ott[(ott.source == "MTurk") & (ott.polarity == "positive")].text),
        "Ott truthful positive": scores(ott[(ott.source == "TripAdvisor")].text),
        "MAiDE real positive": scores(maide[(maide.group == "maide_real") & (maide.sentiment == "POS")].text),
        "MAiDE GPT-4 positive": scores(maide[(maide.group == "maide_gpt4") & (maide.sentiment == "POS")].text),
        "Ott negative (all)": scores(ott[ott.polarity == "negative"].text),
    }
    ths = [3, 4, 5, 6, 7, 8, 9]
    print(f"{'set':34s} " + " ".join(f"t={t:<4}" for t in ths))
    for name, s in sets.items():
        print(f"{name:34s} " + " ".join(f"{100 * np.mean(s >= t):5.1f}%" for t in ths))
    print(f"\ncurrent threshold = {promo.PROMO_THRESHOLD}")


if __name__ == "__main__":
    main()
