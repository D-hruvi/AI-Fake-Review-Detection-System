import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from promo import promo_score  # noqa: E402
from summarizer import summarize_hotel  # noqa: E402

GUSHING = (
    "An Exceptional Stay with Wonderful Hospitality! We had an absolutely wonderful stay and everything "
    "exceeded our expectations. The breakfast was one of the best breakfasts we have had, truly fantastic. "
    "A special mention goes to Priya. She went above and beyond to make our anniversary memorable, with a "
    "surprise cake and a lovely room decoration. Such heartwarming gestures! The hotel has won our hearts "
    "and we would love to visit again. Highly recommended for anyone looking for an unforgettable stay!"
)
HAPPY_PLAIN = (
    "Good hotel close to the railway station. Rooms were clean and the bed was comfortable. Breakfast had "
    "enough options and the staff helped us book a cab to the fort. Parking is limited, so come early if "
    "you drive. Would stay again for a short trip."
)
GUSHING_WITH_COMPLAINT = GUSHING + " But the wifi was slow and the pool was dirty on the second day."


class PromoScoreTest(unittest.TestCase):
    def test_gushing_staff_praise_is_promotional(self):
        r = promo_score(GUSHING, 5)
        self.assertTrue(r["promotional"])
        self.assertIn("praises a staff member by name", r["cues"])

    def test_plain_positive_review_is_not(self):
        self.assertFalse(promo_score(HAPPY_PLAIN, 5)["promotional"])

    def test_a_complaint_clears_it(self):
        self.assertFalse(promo_score(GUSHING_WITH_COMPLAINT, 5)["promotional"])

    def test_low_rating_is_never_promotional(self):
        self.assertFalse(promo_score(GUSHING, 3)["promotional"])

    def test_short_reviews_are_skipped(self):
        self.assertFalse(promo_score("Absolutely wonderful, truly amazing, highly recommended!", 5)["promotional"])

    def test_common_words_are_not_staff_names(self):
        text = ("Hotel was helpful in every way. Breakfast was amazing and Location is great. " * 4)
        self.assertNotIn("praises a staff member by name", promo_score(text, 4)["cues"])


class PromoInSummaryTest(unittest.TestCase):
    def test_promotional_review_steps_down_and_is_counted(self):
        reviews = [{"text": HAPPY_PLAIN, "prediction": "real", "rating": 4}] * 8 + [
            {"text": GUSHING, "prediction": "real", "rating": 5},
            {"text": GUSHING, "prediction": "uncertain", "rating": 5},
        ]
        s = summarize_hotel(reviews, use_llm=False)
        self.assertEqual(s["stats"]["promotional"], 2)
        self.assertEqual((s["stats"]["genuine"], s["stats"]["uncertain"], s["stats"]["fake"]), (8, 1, 1))
        self.assertEqual(s["ratings"]["genuine_only_avg"], 4.0)  # the 5-star promo reviews are left out


class QuotePunctuationTest(unittest.TestCase):
    def test_no_full_stop_after_exclamation(self):
        from summarizer import aspect_breakdown
        quotes = [q for a in aspect_breakdown([("The hospitality and the staff were worth it!!", 1.0)])
                  for q in a["top_pro"]]
        self.assertTrue(quotes)
        self.assertFalse(any(q.endswith("!.") for q in quotes), quotes)

if __name__ == "__main__":
    unittest.main()
