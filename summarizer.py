"""
Trust-weighted hotel summary built ONLY from reviews the detector considers genuine.

Two layers:
  1. Extractive, aspect-based summary (always available, no external calls):
     sentence-level aspect tagging + lexicon sentiment with negation handling.
  2. Optional abstractive summary via Groq (set GROQ_API_KEY). Falls back to the
     extractive verdict if the key is missing or the call fails.
"""
from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from collections import defaultdict

from promo import promo_score

ASPECTS = {
    "Cleanliness": r"clean|dirty|filth|spotless|hygien|stain|dust|smell|stink|odou?r|cockroach|bug|mould|mold|tidy|neat|unclean",
    "Staff & Service": r"staff|service|reception|receptionist|manager|front desk|employee|helpful|rude|polite|courteous|friendly|hospitality|concierge|housekeeping",
    "Location": r"location|located|walking distance|nearby|near the|close to|far from|metro|station|airport|beach|market|area|neighbou?rhood|connectivity",
    "Room & Comfort": r"room|bed|mattress|pillow|bathroom|washroom|toilet|shower|ac\b|air ?condition|spacious|cramped|comfortable|linen|towel|balcony",
    "Food": r"food|breakfast|buffet|dinner|lunch|restaurant|meal|dish|taste|tasty|menu|chef|cuisine",
    "Value for Money": r"value|price|priced|money|worth|expensive|cheap|overpriced|afford|budget|cost|charge|refund",
    "Noise": r"noise|noisy|quiet|loud|peaceful|disturb|traffic sound",
    "Wi-Fi": r"wi-?fi|internet|network",
    "Amenities": r"pool|gym\b|spa\b|parking|lift\b|elevator|amenit|facilit|geyser|hot water|power backup|tv\b",
    "Check-in": r"check-?in|check-?out|early check|late check|booking|reservation|wait(?:ed|ing)? for",
    "Safety": r"safe\b|safely|safety|unsafe|secur(?:e|ity)|cctv|theft|stolen",
}
MIN_OPINIONS = 3  # guests with an opinion before a topic is called positive, mixed or a concern
ASPECT_RE = {k: re.compile(r"\b(?:" + v + r")", re.I) for k, v in ASPECTS.items()}

POS_WORDS = set("""
good great excellent amazing awesome nice clean spotless friendly helpful polite courteous
comfortable spacious tasty delicious fresh quiet peaceful beautiful lovely perfect superb
convenient prompt quick fast best wonderful fantastic pleasant cozy cosy well-maintained
worth affordable recommend recommended smooth decent satisfied happy enjoyed love loved
responsive professional hospitable safe value
""".split())
NEG_WORDS = set("""
bad poor dirty filthy rude unhelpful uncomfortable small cramped noisy loud smelly stinky
worst terrible horrible awful disappointing disappointed slow broken leaking leaky stained
overpriced expensive unprofessional cold tasteless bland stale delay delayed waited worn
dated old issue issues problem problems complaint not-working nonfunctional unclean unsafe
pathetic mediocre average cockroach cockroaches bugs mould mold rat rats damp unhygienic
refused cancelled canceled hidden
""".split())
NEGATORS = {"not", "no", "never", "n't", "hardly", "barely", "didn't", "wasn't", "isn't",
            "weren't", "don't", "doesn't", "couldn't", "wouldn't", "without"}
INTENSIFIERS = {"very", "really", "extremely", "super", "so", "too", "quite", "highly"}

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
# Split "X was great but Y was bad" into separate opinions so each quote makes one point.
CLAUSE_SPLIT = re.compile(r",?\s+(?:but|though|although|however|whereas|except)\s+|;\s*|\s+-\s+", re.I)
TOKEN_RE = re.compile(r"[a-z]+(?:[-'][a-z]+)?")


def sentence_sentiment(sentence: str) -> float:
    """Lexicon score in roughly [-3, 3] with simple 3-token negation scope."""
    toks = TOKEN_RE.findall(sentence.lower())
    score = 0.0
    for i, tok in enumerate(toks):
        val = 1.0 if tok in POS_WORDS else -1.0 if tok in NEG_WORDS else 0.0
        if not val:
            continue
        window = toks[max(0, i - 3):i]
        if any(w in NEGATORS or w.endswith("n't") for w in window):
            val = -val * 0.8
        if i > 0 and toks[i - 1] in INTENSIFIERS:
            val *= 1.5
        score += val
    return max(-3.0, min(3.0, score))


def _clean_snippet(s: str, max_len: int = 160) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= max_len else s[: max_len - 1].rsplit(" ", 1)[0] + "…"


def aspect_breakdown(texts_with_weight):
    """texts_with_weight: list of (text, weight) or (text, weight, star rating).

    Returns per-aspect stats. positive_guests / negative_guests count reviews, not sentences,
    and "sentiment" is "limited" below MIN_OPINIONS, so one unhappy guest is not a pattern.
    """
    stats = defaultdict(lambda: {"pos": 0.0, "neg": 0.0, "mentions": 0, "pros": [], "cons": [],
                                 "pos_guests": 0, "neg_guests": 0, "guests": 0})
    ratings = {}  # snippet -> star rating of the review it came from
    for text, w, *rest in texts_with_weight:
        rating = rest[0] if rest else None
        seen, liked, disliked = set(), set(), set()
        clauses = [c for sent in SENT_SPLIT.split(text) for c in CLAUSE_SPLIT.split(sent)]
        for sent in clauses:
            sent = sent.strip(" ,.")
            if len(sent.split()) < 4:  # too short to be a useful quote
                continue
            sent = re.sub(r"^(?:but|and|so|also|though|plus|then)\s+", "", sent, flags=re.I)
            sent = sent[0].upper() + sent[1:]
            if not re.search(r"[.!?…]$", sent):
                sent += "."
            sc = sentence_sentiment(sent)
            n_aspects = sum(1 for rx in ASPECT_RE.values() if rx.search(sent))
            # Quote quality: strong opinion, about one topic, short enough to scan.
            focus = abs(sc) / n_aspects / (1 + max(0, len(sent.split()) - 16) / 8) if n_aspects else 0
            for aspect, rx in ASPECT_RE.items():
                if not rx.search(sent):
                    continue
                st = stats[aspect]
                if aspect not in seen:
                    st["mentions"] += 1
                    seen.add(aspect)
                if sc:
                    ratings.setdefault(_clean_snippet(sent), rating)
                if sc > 0:
                    liked.add(aspect)
                    st["pos"] += w
                    st["pros"].append((focus * w, _clean_snippet(sent)))
                elif sc < 0:
                    disliked.add(aspect)
                    st["neg"] += w
                    st["cons"].append((focus * w, _clean_snippet(sent)))
        for aspect in liked | disliked:
            stats[aspect]["guests"] += 1
            stats[aspect]["pos_guests"] += aspect in liked
            stats[aspect]["neg_guests"] += aspect in disliked

    out = []
    for aspect, st in stats.items():
        total = st["pos"] + st["neg"]
        if st["mentions"] == 0 or total == 0:
            continue
        score = st["pos"] / total  # share of positive opinion
        pros = _dedupe([s for _, s in sorted(st["pros"], key=lambda x: -x[0])])[:3]
        cons = _dedupe([s for _, s in sorted(st["cons"], key=lambda x: -x[0])])[:3]
        sentiment = "positive" if score >= 0.65 else "negative" if score <= 0.4 else "mixed"
        if st["guests"] < MIN_OPINIONS:
            sentiment = "limited"
        out.append({
            "aspect": aspect,
            "mentions": st["mentions"],
            "positive_share": round(score, 3),
            "sentiment": sentiment,
            "guests": st["guests"],
            "positive_guests": st["pos_guests"],
            "negative_guests": st["neg_guests"],
            "top_pro": pros,
            "top_con": cons,
            "quotes": [{"text": q, "tone": tone, "rating": ratings.get(q)}
                       for tone, qs in (("negative", cons), ("positive", pros)) for q in qs],
        })
    out.sort(key=lambda a: -a["mentions"])
    return out


def _dedupe(snips):
    seen, res = set(), []
    for s in snips:
        key = s.lower()[:60]
        if key not in seen:
            seen.add(key)
            res.append(s)
    return res


def _avg(vals):
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 2) if vals else None


def star_counts(vals):
    """How many reviews gave each star rating, 1 to 5 (4.5 counts as 5)."""
    counts = {str(s): 0 for s in range(1, 6)}
    for v in vals:
        if v is not None:
            counts[str(min(5, max(1, math.floor(v + 0.5))))] += 1
    return counts


def build_extractive_verdict(aspects, stats):
    """Plain-language verdict about what real guests experience (no fake counts)."""
    strengths = [a["aspect"] for a in aspects if a["sentiment"] == "positive"][:3]
    weaknesses = [a["aspect"] for a in aspects if a["sentiment"] == "negative"][:3]
    mixed = [a["aspect"] for a in aspects if a["sentiment"] == "mixed"][:2]

    parts = []
    if strengths:
        parts.append("Guests consistently like the " + _join(strengths) + ".")
    if weaknesses:
        parts.append("The most common complaints are about " + _join(weaknesses) + ".")
    if mixed:
        parts.append("Experiences with " + _join(mixed) + " vary.")
    if not parts:
        parts.append("There aren't enough detailed guest reviews yet to say what stands out.")
    return " ".join(parts)


def reputation(stats, cutoffs=(75, 55)):
    """Turn the trust score into a level a traveller can act on.

    cutoffs = (reliable_at_or_above, questionable_below). They are calibrated per model
    by scripts/train_model.py (simulated hotels with known fake shares) and stored in
    the bundle; app.py passes them in.
    """
    hi, lo = cutoffs
    n, t = stats["analyzed"], stats["trust_score"]
    if n < 5 or t is None:
        return {"level": "unknown", "label": "Not enough reviews",
                "message": "Open the full review list and scroll so more reviews can be checked."}
    if t >= hi:
        return {"level": "high", "label": "Mostly trustworthy",
                "message": "Most of the reviews we checked look authentic."}
    if t >= lo:
        return {"level": "medium", "label": "Partly trustworthy",
                "message": "Some reviews were unclear or suspicious, so treat the rating as approximate."}
    return {"level": "low", "label": "Hard to trust",
            "message": "Many reviews were unclear or suspicious. Look at the complaints more than the rating."}


MIN_CONFIDENT_N = 25   # about 3 review pages
CONFIDENCE_Z = 1.64    # see scripts/sim_stopping.py


def verdict_confidence(stats, cutoffs=(75, 55)):
    """Is the trust score clearly on one side of the nearest cut-off, given the sample size?

    The extension keeps reading pages until "confident" is true or it reaches its page limit.
    "near" names the neighbouring level, for a close call.
    """
    n, t = stats["analyzed"], stats["trust_score"]
    if not n:
        return {"confident": False, "near": None}
    mean = (stats["genuine"] + 0.5 * stats["uncertain"]) / n
    mean_sq = (stats["genuine"] + 0.25 * stats["uncertain"]) / n
    sd = math.sqrt(max(mean_sq - mean * mean, 0.0) * n / max(n - 1, 1))
    # Floor: a perfect small sample is not proof of a perfect hotel.
    margin = CONFIDENCE_Z * max(100 * sd / math.sqrt(n), 50 / n)
    hi, lo = cutoffs
    edge = hi if abs(t - hi) <= abs(t - lo) else lo
    if edge == hi:
        near = "Partly trustworthy" if t >= hi else "Mostly trustworthy"
    else:
        near = "Hard to trust" if t >= lo else "Partly trustworthy"
    return {"confident": n >= MIN_CONFIDENT_N and abs(100 * mean - edge) > margin, "near": near}


SIGNAL_CUTOFF = 0.6  # one expert model alone leans clearly towards "fake"


def authenticity_reasons(flagged):
    """Why reviews were flagged or left unclear, counted across the hotel. Never per review."""
    counts = {"promo": 0, "ai": 0, "known": 0, "weak": 0}
    for r in flagged:
        sig = r.get("signals_breakdown") or {}
        hits = [k for k, hit in (
            ("promo", r.get("promotional")),
            ("ai", (sig.get("llm_style") or 0) >= SIGNAL_CUTOFF),
            ("known", (sig.get("traditional_bot") or 0) >= SIGNAL_CUTOFF),
        ) if hit]
        for k in hits or ["weak"]:
            counts[k] += 1
    text = {
        "promo": "Unusually promotional: very effusive, often praising staff by name, no real complaint",
        "ai": "Polished, generic writing similar to AI-written reviews",
        "known": "Wording similar to known fake hotel reviews",
        "weak": "Several weaker signals together, none decisive",
    }
    return [{"reason": text[k], "count": c} for k, c in sorted(counts.items(), key=lambda x: -x[1]) if c]


def recommendation(rep_level, stats, ratings, aspects):
    """Rule-based booking guidance from trusted reviews: their rating plus topic patterns.

    The cut-offs are judgement calls, not calibrated: 4.0 is roughly "very good" on booking
    sites. Hotels whose reviews are hard to trust never get a positive recommendation.
    """
    pros = sorted((a for a in aspects if a["sentiment"] == "positive"), key=lambda a: -a["positive_guests"])
    cons = sorted((a for a in aspects if a["sentiment"] in ("negative", "mixed")),
                  key=lambda a: (a["sentiment"] != "negative", -a["negative_guests"]))
    concerns = [a for a in cons if a["sentiment"] == "negative"]
    rating = ratings["genuine_only_avg"]
    if rep_level == "unknown" or stats["genuine"] < 10 or rating is None:
        level, label = "unsure", "Not enough evidence to say"
    elif rep_level == "low" or rating < 3.3 or len(concerns) >= 3:
        level, label = "caution", "Look closely before booking"
    elif rating >= 4.0 and not concerns:
        level, label = "yes", "Worth considering"
    else:
        level, label = "mixed", "Worth considering, with some concerns"
    return {"level": level, "label": label,
            "pros": [a["aspect"] for a in pros[:3]], "cons": [a["aspect"] for a in cons[:3]]}


def highlights(aspects, k=3):
    """Top things guests love / complain about, ranked by how many guests agree, one quote each."""
    used = set()

    def pick(cands, quotes_key):
        out = []
        for a, _ in cands:
            q = next((q for q in a[quotes_key] if q not in used), None)
            if not q:
                continue
            used.add(q)
            out.append({"aspect": a["aspect"], "quote": q})
            if len(out) == k:
                break
        return out

    love_c = sorted(((a, a["positive_share"] * a["mentions"]) for a in aspects if a["sentiment"] == "positive"),
                    key=lambda x: -x[1])
    comp_c = sorted(((a, (1 - a["positive_share"]) * a["mentions"]) for a in aspects if a["sentiment"] in ("negative", "mixed")),
                    key=lambda x: -x[1])
    return {"loves": pick(love_c, "top_pro"), "complaints": pick(comp_c, "top_con")}


def _join(items):
    items = [i.lower() for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def llm_summary(hotel_name: str, genuine_texts, aspects) -> str | None:
    """Optional Groq abstractive summary over genuine reviews only."""
    key = os.environ.get("GROQ_API_KEY")
    if not key or not genuine_texts:
        return None
    model = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
    corpus = "\n".join(f"- {_clean_snippet(t, 600)}" for t in genuine_texts[:40])
    prompt = (
        f"You are summarising verified-genuine guest reviews for the hotel '{hotel_name or 'this hotel'}'. "
        "Write a neutral 2-3 sentence summary for a traveller deciding whether to book: "
        "main strengths, main weaknesses, and who the hotel suits. Plain, simple English. Use only facts in the reviews; "
        "do not invent amenities. No marketing language.\n\nReviews:\n" + corpus
    )
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 260,
    }).encode()
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read())
        return data["choices"][0]["message"]["content"].strip()
    except Exception:
        return None


def summarize_hotel(results, hotel_name: str = "", use_llm: bool = True, cutoffs=(75, 55)) -> dict:
    """
    results: list of dicts with keys text, prediction (real/uncertain/fake/too_short),
             p_fake, rating (optional float).
    Genuine reviews get weight 1.0, uncertain 0.4, fake 0.0.

    A review that reads as promotional (promo.py: effusive, praises staff by name, no
    complaint) moves one step down: real -> uncertain, uncertain -> fake. These are often
    real guests whom the hotel asked for a review, so they count for less rather than nothing.
    The genuine/uncertain/fake counts in stats are after this adjustment.
    """
    step_down = {"real": "uncertain", "uncertain": "fake", "fake": "fake"}
    scored, n_promo = [], 0
    for r in results:
        pred = r.get("prediction")
        if pred not in ("real", "uncertain", "fake"):
            continue
        promo = promo_score(r.get("text", ""), r.get("rating"), hotel_name)["promotional"]
        if promo:
            n_promo += 1
            pred = step_down[pred]
        scored.append({**r, "prediction": pred, "promotional": promo})
    n = len(scored)
    n_real = sum(r["prediction"] == "real" for r in scored)
    n_fake = sum(r["prediction"] == "fake" for r in scored)
    n_unc = n - n_real - n_fake

    weights = {"real": 1.0, "uncertain": 0.4, "fake": 0.0}
    weighted = [(r["text"], weights[r["prediction"]], r.get("rating")) for r in scored if weights[r["prediction"]] > 0]
    aspects = aspect_breakdown(weighted)

    stats = {
        "analyzed": n,
        "genuine": n_real,
        "uncertain": n_unc,
        "fake": n_fake,
        "promotional": n_promo,
        "skipped_short": sum(r.get("prediction") == "too_short" for r in results),
        "suspicious_pct": round(100.0 * n_fake / n, 1) if n else 0.0,
        "trust_score": round(100.0 * (n_real + 0.5 * n_unc) / n) if n else None,
    }

    all_ratings = [r.get("rating") for r in results]
    genuine_ratings = [r.get("rating") for r in scored if r["prediction"] == "real"]
    ratings = {
        "all_reviews_avg": _avg(all_ratings),
        "genuine_only_avg": _avg(genuine_ratings),
        "genuine_counts": star_counts(genuine_ratings),
    }

    genuine_texts = [r["text"] for r in scored if r["prediction"] == "real"]
    ai_text = llm_summary(hotel_name, genuine_texts, aspects) if use_llm else None

    rep = {**reputation(stats, cutoffs), **verdict_confidence(stats, cutoffs)}
    return {
        "hotel_name": hotel_name,
        "reputation": rep,
        "recommendation": recommendation(rep["level"], stats, ratings, aspects),
        "authenticity_reasons": authenticity_reasons([r for r in scored if r["prediction"] != "real"]),
        "highlights": highlights(aspects),
        "stats": stats,
        "ratings": ratings,
        "aspects": aspects,
        "verdict": ai_text or build_extractive_verdict(aspects, stats),
        "verdict_source": "llm" if ai_text else "extractive",
    }
