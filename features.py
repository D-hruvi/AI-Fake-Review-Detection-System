"""
Domain-neutral feature extraction, entity masking, and forensic span matching
for the Fake Review Detection System.

Shared by both `scripts/train_model.py` and `app.py` to guarantee zero
train/inference skew.
"""
import re
import numpy as np

# Known dataset-leakage entities (Ott et al. Chicago hotels, MAiDE-up cities, landmarks, platforms).
# Masked before lexical vectorization and word-length stylometry so proper nouns
# like "Chicago" or "Palmer House Hilton" cannot act as spurious shortcuts.
ENTITY_PATTERNS = [
    r"\bchicago(?:'s)?\b",
    r"\bmichigan\s+ave(?:nue)?\b",
    r"\bmagnificent\s+mile\b",
    r"\bmillennium\s+park\b",
    r"\bmillennium\b",
    r"\bnavy\s+pier\b",
    r"\bwater\s+tower\b",
    r"\bgrant\s+park\b",
    r"\bpump\s+room\b",
    r"\briver\s*walk\b",
    r"\bwacker\b",
    r"\bstate\s+st(?:reet)?\b",
    r"\bthe\s+loop\b",
    r"\bpalmer\s+house\b",
    r"\bambassador\s+east\b",
    r"\bknickerbocker\b",
    r"\bswissotel\b",
    r"\baffinia\b",
    r"\ballegro\b",
    r"\bamalfi\b",
    r"\btalbott\b",
    r"\bsofitel\b",
    r"\bintercontinental\b",
    r"\bfairmont\b",
    r"\bconrad\b",
    r"\bhard\s+rock\b",
    r"\bhomewood\s+suites?\b",
    r"\bhyatt(?:\s+regency)?\b",
    r"\bhilton\b",
    r"\bsheraton\b",
    r"\bmonaco\b",
    r"\bomni\b",
    r"\bjames\s+hotel\b",
    r"\bpriceline\b",
    r"\bhotwire\b",
    r"\btripadvisor\b",
    r"\bexpedia\b",
    r"\bbooking(?:\.com)?\b",
    # MAiDE-up cities (hotel reviews from 10 cities) — masked for the same reason as Chicago.
    r"\bankara\b",
    r"\bbeijing\b",
    r"\bberlin\b",
    r"\bbucharest\b",
    r"\bmadrid\b",
    r"\bnew\s+delhi\b",
    r"\bdelhi\b",
    r"\bparis\b",
    r"\brome\b",
    r"\bseoul\b",
    r"\bwashington(?:\s+d\.?c\.?)?\b",
]
ENTITY_RE = re.compile("|".join(ENTITY_PATTERNS), re.I)

# Domain-specific nouns/entities excluded from the lexical vocabulary so the
# classifier relies on discourse, hedging, framing, and evaluative style rather
# than topic nouns ("room", "elevator", "chicago").
DOMAIN_STOP_BLACKLIST = {
    "chicago", "michigan", "ave", "avenue", "millennium", "magnificent", "mile",
    "navy", "pier", "water", "tower", "grant", "park", "pump", "loop", "wacker",
    "palmer", "house", "ambassador", "east", "knickerbocker", "swissotel", "affinia",
    "allegro", "amalfi", "talbott", "sofitel", "intercontinental", "fairmont", "conrad",
    "hard", "rock", "homewood", "suites", "hyatt", "regency", "hilton", "sheraton",
    "monaco", "omni", "james", "priceline", "hotwire", "tripadvisor", "expedia",
    "booking", "ankara", "beijing", "berlin", "bucharest", "madrid", "delhi", "paris", "rome",
    "seoul", "washington", "hotel", "hotels", "room", "rooms", "bed", "beds", "lobby",
    "elevator", "elevators", "concierge", "bathroom", "shower", "towels", "sheets",
    "floor", "desk", "breakfast", "pool", "valet", "parking", "suite", "stay", "stayed",
    "staying", "night", "nights", "book", "books", "movie", "movies", "film", "author",
    "read", "reading", "story", "characters", "dog", "cat", "puppy", "pet", "toy",
    "kitchen", "pillow", "coffee", "restaurant", "restaurants", "dinner", "lunch",
    "food", "city", "downtown", "location", "view", "views", "trip", "vacation",
    "product", "item", "buy", "bought", "purchase", "purchased", "seller", "shipping",
    "size", "fit", "color", "wear", "shirt", "shoes", "router", "tv", "phone",
    "husband", "wife", "kids", "family", "daughter", "son",
}

# Pure grammatical glue words. A term made ONLY of these (e.g. "the", "had",
# "of the", "had a") says nothing a human can interpret, so it is dropped from
# the vocabulary at training time and from SHAP explanations at inference time.
# Negations ("not", "no") and contrast words ("but", "however") are kept on
# purpose because they carry real evaluative meaning.
FUNCTION_WORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with",
    "by", "from", "as", "is", "was", "were", "are", "be", "been", "being", "am",
    "had", "has", "have", "having", "do", "did", "does", "it", "its", "this",
    "that", "these", "those", "i", "me", "my", "we", "us", "our", "you", "your",
    "he", "she", "they", "them", "their", "there", "here", "so", "if", "then",
    "than", "would", "could", "will", "can", "up", "out", "about", "into",
    "over", "which", "who", "what", "when", "all", "one", "get", "got",
}


def is_content_term(term: str) -> bool:
    """True if the term has at least one token that is not a function word."""
    return any(tok not in FUNCTION_WORDS for tok in term.split())


PARTICIPLE_RE = re.compile(
    r",\s+(?:making|offering|giving|leaving|ensuring|creating|adding|letting|"
    r"allowing|providing|turning|helping|bringing|keeping|putting|showing|setting|"
    r"enhancing|delivering|resulting|highlighting|steering|seeking)\b",
    re.I,
)
CONCESSION_RE = re.compile(
    r"(?:^|[.!?]\s+)(?:While|Although|Though|Despite|Even\s+though)\b[^.!?]{5,160},",
)
CLICHE_RE = re.compile(
    r"\b(?:from the moment|from start to finish|exceeded (?:my |our )?expectations|"
    r"can(?:not|'t) recommend (?:it |this |them |the \w+ )?enough|"
    r"home away from home|left something to be desired|lived up to|fell short|"
    r"without hesitation|hidden gem|true gem|above and beyond|attention to detail|"
    r"top-notch|worth noting|that being said|having said that|every single time|"
    r"set(?:s|ting)? (?:a |the )?(?:\w+ )?tone|nice touch|went out of (?:their|his|her) way|"
    r"must-visit|game changer|delivers on|worth every penny|second to none|"
    r"bursting with|attentive service|warm ambiance|thoughtfully (?:plated|designed|curated)|"
    r"completely transformed|standout|seamless|for the price point|breaking the bank|"
    r"an?\s+(?:excellent|great|wonderful|solid|lovely|ideal|practical|memorable|fantastic|stylish)\s+"
    r"(?:choice|option|pick|spot|place|fit|addition|investment)\s+for)\b",
    re.I,
)
SUPERLATIVE_RE = re.compile(
    r"\b(?:amazing|incredible|unforgettable|outstanding|exceptional|phenomenal|"
    r"flawless|spectacular|stunning|gorgeous|fantastic|wonderful|excellent|"
    r"perfect|awesome|delighted|thrilled|blown away|spotless|seamless|remarkable|"
    r"extraordinary|magnificent|impressive|elevated|sleek|vibrant|sturdy|consistent)\b",
    re.I,
)
HEDGING_CONTRAST_RE = re.compile(
    r"\b(?:but|however|though|although|except|unfortunately|downside|issue|"
    r"problem|complaint|wish|lacked|missing|broken|noisy|slow|dated|worn|"
    r"overpriced|cramped|loud|tight|wait|waiting|stuck|popped|dry|leaky|meh)\b",
    re.I,
)
CONTRACTION_RE = re.compile(
    r"\b(?:don't|didn't|wasn't|weren't|isn't|aren't|can't|couldn't|wouldn't|"
    r"shouldn't|haven't|hasn't|hadn't|won't|i'm|i've|i'd|i'll|we're|we've|"
    r"we'd|they're|they've|it's|that's|there's|you're|you'll|you'd|what's)\b",
    re.I,
)
FIRST_SG_RE = re.compile(r"\b(?:i|me|my|mine|myself)\b", re.I)
FIRST_PL_RE = re.compile(r"\b(?:we|us|our|ours|ourselves)\b", re.I)
SECOND_P_RE = re.compile(r"\b(?:you|your|yours|yourself)\b", re.I)
DISCOURSE_ADV_RE = re.compile(
    r"\b(?:additionally|furthermore|moreover|consequently|nevertheless|"
    r"particularly|significantly|consistently|exceptionally|thoughtfully|"
    r"remarkably|surprisingly|ultimately|essentially|specifically|primarily|"
    r"genuinely|thoroughly|undoubtedly|seamlessly|effortlessly)\b",
    re.I,
)
CASUAL_SLANG_RE = re.compile(
    r"\b(?:lol|tbh|ngl|imo|imho|def|kinda|sorta|gonna|wanna|meh|vibe|slapped|clutch|scam)\b|"
    r"\bnot gonna lie\b|\bno notes\b",
    re.I,
)

STYLE_FEATURE_NAMES = [
    "sent_len_cv",
    "short_sent_ratio",
    "long_sent_ratio",
    "avg_word_len",
    "long_word_ratio",
    "lexical_diversity",
    "bigram_repeat_ratio",
    "participle_per_100w",
    "concession_per_100w",
    "cliche_per_100w",
    "superlative_per_100w",
    "contrast_per_100w",
    "contraction_per_100w",
    "first_sg_per_100w",
    "first_pl_per_100w",
    "second_p_per_100w",
    "discourse_adv_per_100w",
    "casual_slang_per_100w",
    "comma_per_100w",
    "exclaim_per_100w",
    "digit_per_100w",
    "caps_word_ratio",
    "superlative_to_contrast_ratio",
]

# Subset used by the pure-stylometry Modern LLM detector (excludes prompt-specific
# pronouns/slang that could overfit to a single prompt template).
LLM_STYLE_COLS = [
    "sent_len_cv",
    "short_sent_ratio",
    "long_sent_ratio",
    "avg_word_len",
    "long_word_ratio",
    "lexical_diversity",
    "bigram_repeat_ratio",
    "participle_per_100w",
    "concession_per_100w",
    "cliche_per_100w",
    "superlative_per_100w",
    "contrast_per_100w",
    "discourse_adv_per_100w",
    "comma_per_100w",
    "exclaim_per_100w",
    "caps_word_ratio",
    "superlative_to_contrast_ratio",
]
LLM_COL_IDX = [STYLE_FEATURE_NAMES.index(c) for c in LLM_STYLE_COLS]

STYLE_FEATURE_LABELS = {
    "sent_len_cv": "Sentence length variation (burstiness)",
    "short_sent_ratio": "Short punchy sentences (<=7 words)",
    "long_sent_ratio": "Long complex sentences (>=28 words)",
    "avg_word_len": "Average word length (complexity)",
    "long_word_ratio": "Long/formal words (>=7 letters)",
    "lexical_diversity": "Vocabulary diversity (Herdan's C)",
    "bigram_repeat_ratio": "Repeated phrasing rate",
    "participle_per_100w": "Participial clause framing (', making/offering...')",
    "concession_per_100w": "Balanced concession openers ('While..., ...')",
    "cliche_per_100w": "Promotional / AI template clichés",
    "superlative_per_100w": "Superlative hype density",
    "contrast_per_100w": "Concrete trade-offs & friction words",
    "contraction_per_100w": "Natural contractions (didn't, it's, I'm)",
    "first_sg_per_100w": "First-person singular pronouns (I, my, me)",
    "first_pl_per_100w": "First-person plural pronouns (we, our)",
    "second_p_per_100w": "Second-person address (you, your)",
    "discourse_adv_per_100w": "Formal discourse adverbs (remarkably, thoughtfully)",
    "casual_slang_per_100w": "Casual filler / slang markers",
    "comma_per_100w": "Comma density",
    "exclaim_per_100w": "Exclamation mark density",
    "digit_per_100w": "Numeric specifics (prices, dates, counts)",
    "caps_word_ratio": "All-caps emphasis words",
    "superlative_to_contrast_ratio": "Hype-to-tradeoff imbalance",
}


def mask_entities(text: str) -> str:
    """Mask known hotel/city/platform proper nouns before lexical vectorization."""
    cleaned = ENTITY_RE.sub(" ", str(text))
    return re.sub(r"\s+", " ", cleaned).strip()


def strip_mid_sentence_proper_nouns(text: str) -> str:
    """Remove known entities and mid-sentence capitalized proper nouns for word-length stats."""
    t2 = ENTITY_RE.sub(" ", str(text))
    t2 = re.sub(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]{2,}\b", " ", t2)
    return re.sub(r"\s+", " ", t2).strip()


def extract_style_features(texts) -> np.ndarray:
    """Extract 23 domain-agnostic stylometric & AI-pattern features per review."""
    rows = []
    for raw in texts:
        t = str(raw).strip()
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if len(s.strip().split()) >= 1]
        if not sents:
            sents = [t]
        slens = [len(s.split()) for s in sents]
        words = re.findall(r"[A-Za-z']+", t)
        words_low = [w.lower() for w in words]
        nw = max(len(words), 1)

        t_no_pn = strip_mid_sentence_proper_nouns(t)
        words_np = re.findall(r"[A-Za-z']+", t_no_pn) or words

        sent_mean = float(np.mean(slens))
        sent_std = float(np.std(slens)) if len(slens) > 1 else 0.0
        sent_cv = sent_std / max(sent_mean, 1.0)
        short_ratio = float(np.mean([l <= 7 for l in slens]))
        long_ratio = float(np.mean([l >= 28 for l in slens]))

        avg_wlen = float(np.mean([len(w) for w in words_np]))
        long_w_ratio = float(np.mean([len(w) >= 7 for w in words_np]))
        n_uniq = max(len(set(words_low)), 1)
        herdan_c = float(np.log(n_uniq) / np.log(max(nw, 2))) if nw > 2 else 1.0

        if len(words_low) >= 4:
            bigrams = list(zip(words_low[:-1], words_low[1:]))
            bigram_rep = 1.0 - (len(set(bigrams)) / len(bigrams))
        else:
            bigram_rep = 0.0

        caps_words = sum(1 for w in t.split() if len(w) > 1 and w.isupper()) / nw
        sup_rate = len(SUPERLATIVE_RE.findall(t)) / nw * 100.0
        con_rate = len(HEDGING_CONTRAST_RE.findall(t)) / nw * 100.0
        sup_to_con = (sup_rate + 0.2) / (con_rate + 0.5)

        rows.append([
            sent_cv,
            short_ratio,
            long_ratio,
            avg_wlen,
            long_w_ratio,
            herdan_c,
            bigram_rep,
            float(np.log1p(len(PARTICIPLE_RE.findall(t)) / nw * 100.0)),
            float(np.log1p(len(CONCESSION_RE.findall(t)) / nw * 100.0)),
            float(np.log1p(len(CLICHE_RE.findall(t)) / nw * 100.0)),
            sup_rate,
            con_rate,
            len(CONTRACTION_RE.findall(t)) / nw * 100.0,
            len(FIRST_SG_RE.findall(t)) / nw * 100.0,
            len(FIRST_PL_RE.findall(t)) / nw * 100.0,
            len(SECOND_P_RE.findall(t)) / nw * 100.0,
            float(np.log1p(len(DISCOURSE_ADV_RE.findall(t)) / nw * 100.0)),
            float(np.log1p(len(CASUAL_SLANG_RE.findall(t)) / nw * 100.0)),
            t.count(",") / nw * 100.0,
            t.count("!") / nw * 100.0,
            len(re.findall(r"\d", t)) / nw * 100.0,
            caps_words,
            float(np.log1p(sup_to_con)),
        ])
    return np.array(rows, dtype=np.float64)


def extract_highlight_spans(text: str, fake_terms, real_terms, include_structural: bool = True):
    """
    Find exact non-overlapping character spans in `text` for matched SHAP terms
    and structural forensic patterns (clichés, participial clauses, contrast cues).
    """
    candidates = []

    def add_term_matches(terms, kind):
        for term in terms:
            # Exact word-boundary match for unigrams/bigrams
            parts = [re.escape(p) for p in term.split()]
            pattern = r"\b" + r"\s+".join(parts) + r"\b"
            for m in re.finditer(pattern, text, flags=re.I):
                candidates.append({
                    "start": m.start(),
                    "end": m.end(),
                    "kind": kind,
                    "priority": 2 if " " in term else 1,
                    "reason": f"{'Fake' if kind == 'fake' else 'Real'}-leaning phrase: '{term}'",
                })

    add_term_matches(fake_terms, "fake")
    add_term_matches(real_terms, "real")

    if include_structural:
        for m in CLICHE_RE.finditer(text):
            candidates.append({
                "start": m.start(),
                "end": m.end(),
                "kind": "fake",
                "priority": 4,
                "reason": "AI / promotional template cliché",
            })
        for m in PARTICIPLE_RE.finditer(text):
            candidates.append({
                "start": m.start(),
                "end": m.end(),
                "kind": "fake",
                "priority": 3,
                "reason": "Participial clause structure (common in LLM prose)",
            })
        for m in DISCOURSE_ADV_RE.finditer(text):
            candidates.append({
                "start": m.start(),
                "end": m.end(),
                "kind": "fake",
                "priority": 2,
                "reason": "Formal discourse adverb",
            })
        for m in HEDGING_CONTRAST_RE.finditer(text):
            candidates.append({
                "start": m.start(),
                "end": m.end(),
                "kind": "real",
                "priority": 1,
                "reason": "Concrete trade-off / friction cue",
            })

    # Resolve overlaps: higher priority first, then longer span
    candidates.sort(key=lambda c: (-c["priority"], -(c["end"] - c["start"]), c["start"]))
    selected = []
    for cand in candidates:
        overlaps = any(
            not (cand["end"] <= s["start"] or cand["start"] >= s["end"])
            for s in selected
        )
        if not overlaps:
            selected.append(cand)

    selected.sort(key=lambda c: c["start"])
    return selected
