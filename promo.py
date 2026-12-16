"""
Promotional-review signal: reviews that read like the hotel asked for them.

The detector (app.py) targets AI-written and template-style fakes. It does not catch the
other common problem on Indian booking sites: glowing reviews the hotel solicited from
guests (often at check-out, often naming the staff member who asked) or wrote itself.
Those reviews are usually by real people, so the question is not "fake or real" but
"how much should this review move the rating?".

The signal is deliberately rule-based and transparent:
  * effusive language per 100 words ("exceeded our expectations", "went above and beyond",
    "won our hearts", "unforgettable", "highly recommended", ...)
  * praise of a named staff member ("special mention to Shakshi", "Vikas bhai was very helpful")
  * no complaint anywhere in the review
  * long, 5-star, exclamation-heavy

It is used only at the hotel level (summarizer.py): a promotional review counts like an
"uncertain" one (weight 0.4, left out of the real-guest rating). Individual reviews are
never labelled. Cut-off calibrated in scripts/eval_promo.py against Ott et al.'s deceptive
positive reviews (written as if for the hotel's marketing team) vs. truthful positive ones.
"""
from __future__ import annotations

import re

MIN_WORDS = 40          # shorter reviews cannot carry the pattern reliably
PROMO_THRESHOLD = 6.0   # calibrated in scripts/eval_promo.py (see README)

EFFUSIVE = [
    r"absolutely", r"exceptional(?:ly)?", r"wonderful", r"amazing", r"fantastic", r"outstanding",
    r"impeccabl[ey]", r"memorable", r"unforgettable", r"heart-?warming", r"delightful",
    r"magnificent", r"phenomenal", r"extraordinary", r"flawless(?:ly)?", r"perfect(?:ly|ion)?",
    r"truly", r"superb", r"breathtaking", r"stunning", r"luxurious", r"exquisite", r"lovely",
    r"top[- ]notch", r"(?:top|first|world)[- ]class", r"second to none",
    r"above and beyond", r"(?:exceeded|surpassed|beyond) (?:all |our |my )?expectations?",
    r"won (?:our|my) hearts?", r"home away from home", r"special mention", r"special thanks",
    r"made (?:us|me|our stay) feel (?:so |very |truly )?(?:special|welcome|at home|like family)",
    r"(?:can'?t|cannot) wait to (?:come|go|be) back", r"would (?:love|definitely) (?:to )?(?:visit|come|stay)",
    r"will (?:definitely|surely|certainly) (?:be back|come back|return|visit|stay)",
    r"highly recommend(?:ed)?", r"strongly recommend(?:ed)?", r"must[- ](?:stay|visit)",
    r"(?:one of )?the best (?:hotels?|stays?|experiences?|propert(?:y|ies)|places?|breakfasts?)",
    r"warm(?:est)? (?:welcome|hospitality)", r"every (?:little )?detail", r"every need",
    r"from the moment we", r"(?:a )?hidden gem", r"thank you so much", r"10/10", r"five stars?",
]
EFFUSIVE_RE = re.compile(r"\b(?:" + "|".join(EFFUSIVE) + r")\b", re.I)

# Complaint markers. Two or more mean a real complaint, which a solicited review rarely has
# (one alone is often harmless: "small but cute").
COMPLAINT_RE = re.compile(
    r"\b(?:but|however|although|though|except|only (?:issue|problem|downside|drawback|thing|con|negative)"
    r"|could (?:be|have been) better|needs? (?:to )?improv\w*|improvement|disappoint\w*|not (?:good|great|clean|working|available|worth)"
    r"|dirty|rude|slow|broken|smell\w*|noisy|poor|bad|worst|average|overpriced|expensive|issue|problem|complain\w*"
    r"|didn'?t|did not|wasn'?t|was not|no (?:hot water|wifi|towels?|response))\b",
    re.I,
)

HONORIFIC = r"(?:Mr|Ms|Mrs|Miss)\.?"
NAME = r"[A-Z][a-z]{2,}"
STAFF_PATTERNS = [
    re.compile(rf"\bspecial (?:mention|thanks?)\b", re.I),
    re.compile(rf"\b(?:[Tt]hanks?|[Tt]hank you|[Kk]udos|[Ss]hout ?out|[Gg]ratitude)(?: so much)? to {HONORIFIC}? ?({NAME})"),
    re.compile(rf"\b({NAME}) (?:bhai|bhaiya|ji|sir|ma'?am|madam)\b"),
    re.compile(rf"\b{HONORIFIC} ({NAME})"),
    re.compile(rf"\b(?:by|from|of|to|with) ({NAME})[.,]?\s+(?:[Ww]ho|[Ss]he|[Hh]e|from|at|and (?:his|her))\b"),
    re.compile(
        rf"\b({NAME})(?: and {NAME})? (?:was|were|is|went|made|took|ensured|helped|handled|arranged|looked after)"
        r"(?: (?:very|extremely|so|really|exceptionally|super|truly|always|incredibly))? "
        r"(?:helpful|kind|courteous|attentive|polite|warm|amazing|wonderful|excellent|great|professional|sweet"
        r"|above|out of|care|sure|us|our)"
    ),
]

# Capitalised words that are not people's names.
NOT_NAMES = set("""
the this that these those they their there then our we us my you your he she his her it its
hotel hotels resort property room rooms staff service food breakfast dinner lunch location
team management manager reception restaurant everything everyone overall stay pool spa
also very really highly great good nice excellent amazing wonderful special thanks thank
from when what where which while who would will with without from after before during
first last next every each one two three all both some any many much more most such
goa india indian mumbai delhi jaipur udaipur bangalore bengaluru chennai kolkata shimla manali
kochi kerala rishikesh agra hyderabad pune chandigarh lake beach palace fort city station
airport market road street mall temple church hill hills valley river garden gardens
monday tuesday wednesday thursday friday saturday sunday january february march april may
june july august september october november december diwali christmas new year
makemytrip mmt booking google tripadvisor taj itc oberoi marriott hyatt hilton radisson
leela trident ibis novotel lemon tree treebo oyo fabhotel ginger vivanta crowne plaza
chef housekeeping concierge driver guide sir madam family kids friends husband wife
""".split())


def _staff_named(text: str, hotel_name: str = "") -> bool:
    hotel_tokens = {t.lower() for t in re.findall(r"[A-Za-z]+", hotel_name or "")}
    for pat in STAFF_PATTERNS:
        for m in pat.finditer(text):
            if not m.groups():          # "special mention" needs no name
                return True
            name = m.group(1)
            low = name.lower()
            if low in NOT_NAMES or low in hotel_tokens:
                continue
            return True
    return False


def promo_score(text: str, rating: float | None = None, hotel_name: str = "") -> dict:
    """Return {"score", "promotional", "cues"} for one review. Pure function, no model."""
    text = text or ""
    n_words = len(text.split())
    effusive = [m.group(0).lower() for m in EFFUSIVE_RE.finditer(text)]
    density = 100.0 * len(effusive) / max(n_words, 1)
    complaints = len(COMPLAINT_RE.findall(text))
    staff = _staff_named(text, hotel_name)
    exclaims = text.count("!")

    score = min(density, 8.0)                       # effusive words per 100 words, capped
    score += 3.0 if staff else 0.0
    score += 1.0 if n_words >= 120 else 0.0
    score += 0.5 * min(exclaims, 4)
    score += 1.0 if rating is not None and rating >= 5 else 0.0
    score -= 2.5 * min(complaints, 2)
    if (rating is not None and rating <= 3) or complaints >= 2:
        score = 0.0                                  # a lukewarm rating or real complaints is not promotion

    cues = []
    if density >= 3:
        cues.append("very effusive wording")
    if staff:
        cues.append("praises a staff member by name")
    if complaints == 0:
        cues.append("no complaint at all")

    promotional = n_words >= MIN_WORDS and score >= PROMO_THRESHOLD
    return {"score": round(score, 2), "promotional": promotional, "cues": cues if promotional else []}
