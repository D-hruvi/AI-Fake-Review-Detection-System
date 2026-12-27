import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import app  # noqa: E402
from summarizer import sentence_sentiment, summarize_hotel  # noqa: E402

GENUINE = (
    "Stayed 2 nights for a wedding. Room was clean but the AC was noisy and the bathroom tap leaked. "
    "Staff at reception were helpful and quick. Breakfast buffet was average, limited options after 9:30."
)
LLM = (
    "While the property is modestly sized, its thoughtfully designed rooms and attentive service make it "
    "an excellent choice for travelers seeking comfort without breaking the bank. Additionally, the breakfast "
    "spread consistently delivers fresh, flavorful options, ensuring a delightful start to every day."
)


class ExtensionApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()

    def test_batch_verdicts_and_summary(self):
        res = self.client.post("/api/analyze_batch", json={
            "hotel_name": "Test Inn",
            "reviews": [
                {"id": "a", "text": GENUINE, "rating": 4},
                {"id": "b", "text": LLM, "rating": 5},
                {"id": "c", "text": "nice hotel"},
            ],
        })
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        by_id = {r["id"]: r for r in data["results"]}
        self.assertEqual(by_id["a"]["prediction"], "real")
        self.assertEqual(by_id["b"]["prediction"], "fake")
        self.assertEqual(by_id["c"]["prediction"], "too_short")
        self.assertNotIn("text", by_id["a"])  # don't echo review text back
        s = data["summary"]
        self.assertEqual(s["stats"]["skipped_short"], 1)
        self.assertEqual(s["ratings"]["genuine_only_avg"], 4.0)
        self.assertEqual(s["ratings"]["all_reviews_avg"], 4.5)

    def test_batch_validation(self):
        self.assertEqual(self.client.post("/api/analyze_batch", json={}).status_code, 400)
        too_many = [{"id": str(i), "text": GENUINE} for i in range(201)]
        self.assertEqual(self.client.post("/api/analyze_batch", json={"reviews": too_many}).status_code, 413)

    def test_cors_allows_extension_origin_only(self):
        ok = self.client.post("/api/analyze_batch", json={"reviews": [{"id": "1", "text": GENUINE}]},
                              headers={"Origin": "chrome-extension://abcdef"})
        self.assertEqual(ok.headers.get("Access-Control-Allow-Origin"), "chrome-extension://abcdef")
        bad = self.client.post("/api/analyze_batch", json={"reviews": [{"id": "1", "text": GENUINE}]},
                               headers={"Origin": "https://evil.example"})
        self.assertIsNone(bad.headers.get("Access-Control-Allow-Origin"))

    def test_summary_excludes_fake_reviews(self):
        fake_praise = "The rooftop infinity pool was spectacular and absolutely perfect, amazing pool."
        s = summarize_hotel([
            {"text": "The pool was dirty and closed for two days. Staff were rude about it.", "prediction": "real"},
            {"text": fake_praise, "prediction": "fake"},
        ], use_llm=False)
        snippets = " ".join(p for a in s["aspects"] for p in a["top_pro"] + a["top_con"])
        self.assertNotIn("rooftop", snippets)
        self.assertEqual(s["verdict_source"], "extractive")

    def test_summarize_endpoint_sanitises_predictions(self):
        res = self.client.post("/api/summarize", json={"reviews": [
            {"text": GENUINE, "prediction": "real", "rating": 4},
            {"text": GENUINE, "prediction": "bogus"},
        ], "use_llm": False})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["stats"]["analyzed"], 1)

    def test_reputation_levels_and_no_fake_counts_in_verdict(self):
        real = {"text": GENUINE, "prediction": "real"}
        fake = {"text": LLM, "prediction": "fake"}
        self.assertEqual(summarize_hotel([real] * 2, use_llm=False)["reputation"]["level"], "unknown")
        self.assertEqual(summarize_hotel([real] * 9 + [fake], use_llm=False)["reputation"]["level"], "high")
        self.assertEqual(summarize_hotel([real] * 6 + [fake] * 4, use_llm=False)["reputation"]["level"], "medium")
        low = summarize_hotel([real] * 3 + [fake] * 7, use_llm=False)
        self.assertEqual(low["reputation"]["level"], "low")
        self.assertNotIn("%", low["verdict"])  # customers see reputation, not fake percentages

    def test_highlights_have_quotes(self):
        s = summarize_hotel([{"text": GENUINE, "prediction": "real"}] * 3, use_llm=False)
        for h in s["highlights"]["loves"] + s["highlights"]["complaints"]:
            self.assertTrue(h["aspect"] and h["quote"])

    def test_negation_flips_sentiment(self):
        self.assertGreater(sentence_sentiment("The room was clean and comfortable."), 0)
        self.assertLess(sentence_sentiment("The bed was not comfortable at all."), 0)


class VerdictConfidenceTest(unittest.TestCase):
    def rep(self, real, fake):
        reviews = [{"text": GENUINE, "prediction": "real"}] * real + [{"text": GENUINE, "prediction": "fake"}] * fake
        return summarize_hotel(reviews, use_llm=False, cutoffs=(82, 65))["reputation"]

    def test_clear_hotels_are_confident(self):
        self.assertTrue(self.rep(39, 1)["confident"])
        self.assertTrue(self.rep(15, 25)["confident"])

    def test_small_samples_never_are(self):
        self.assertFalse(self.rep(10, 0)["confident"])

    def test_close_call_names_the_neighbouring_level(self):
        above, below = self.rep(42, 8), self.rep(40, 10)
        self.assertEqual((above["label"], above["confident"], above["near"]), ("Mostly trustworthy", False, "Partly trustworthy"))
        self.assertEqual((below["label"], below["confident"], below["near"]), ("Partly trustworthy", False, "Mostly trustworthy"))


class DecisionSupportTest(unittest.TestCase):
    GOOD = "The staff were friendly and helpful. The location is convenient and great for us."
    DIRTY = "The bathroom was dirty and the sheets were stained. We complained twice about it."

    def summary(self, reviews):
        return summarize_hotel(reviews, use_llm=False, cutoffs=(82, 65))

    def rev(self, text, rating, prediction="real", **kw):
        return {"text": text, "rating": rating, "prediction": prediction, **kw}

    def test_good_hotel_is_worth_considering(self):
        r = self.summary([self.rev(self.GOOD, 5)] * 12)["recommendation"]
        self.assertEqual(r["level"], "yes")
        self.assertIn("Staff & Service", r["pros"])

    def test_repeated_concern_lowers_the_recommendation(self):
        s = self.summary([self.rev(self.GOOD, 5)] * 12 + [self.rev(self.DIRTY, 3)] * 4)
        self.assertEqual(s["recommendation"]["level"], "mixed")
        self.assertIn("Cleanliness", s["recommendation"]["cons"])

    def test_one_complaint_is_not_a_pattern(self):
        s = self.summary([self.rev(self.GOOD, 5)] * 12 + [self.rev(self.DIRTY, 3)])
        clean = next(a for a in s["aspects"] if a["aspect"] == "Cleanliness")
        self.assertEqual((clean["sentiment"], clean["negative_guests"]), ("limited", 1))
        self.assertEqual(s["recommendation"]["level"], "yes")

    def test_untrustworthy_reviews_never_get_a_yes(self):
        s = self.summary([self.rev(self.GOOD, 5)] * 12 + [self.rev(self.GOOD, 5, "fake")] * 20)
        self.assertEqual(s["recommendation"]["level"], "caution")

    def test_few_reviews_give_no_recommendation(self):
        self.assertEqual(self.summary([self.rev(self.GOOD, 5)] * 6)["recommendation"]["level"], "unsure")

    def test_star_counts_only_include_passed_reviews(self):
        s = self.summary([self.rev(self.GOOD, 5)] * 3 + [self.rev(self.GOOD, 4.5), self.rev(self.DIRTY, 2),
                         self.rev(self.GOOD, None), self.rev(self.GOOD, 1, "fake")])
        self.assertEqual(s["ratings"]["genuine_counts"], {"1": 0, "2": 1, "3": 0, "4": 0, "5": 4})

    def test_reasons_are_hotel_level_counts(self):
        s = self.summary([self.rev(self.GOOD, 5)] * 8 + [
            self.rev(self.GOOD, 5, "fake", signals_breakdown={"llm_style": 0.9, "traditional_bot": 0.2}),
            self.rev(self.GOOD, 5, "uncertain", signals_breakdown={"llm_style": 0.5, "traditional_bot": 0.5}),
        ])
        self.assertEqual([x["count"] for x in s["authenticity_reasons"]], [1, 1])
        self.assertEqual({frozenset(x) for x in s["authenticity_reasons"]}, {frozenset(("reason", "count"))})


if __name__ == "__main__":
    unittest.main()
