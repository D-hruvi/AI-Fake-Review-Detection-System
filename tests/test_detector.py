import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import analyze_review, app


class FakeReviewDetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()

    def test_health_endpoint(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertGreaterEqual(data["model_version"], 2)

    def test_index_renders(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Review Forensics", res.data)

    def test_validation_rejects_empty_and_short_text(self):
        r1 = self.client.post("/predict", json={"text": "   "})
        self.assertEqual(r1.status_code, 400)

        r2 = self.client.post("/predict", json={"text": "Great hotel loved it."})
        self.assertEqual(r2.status_code, 400)

    def test_chicago_and_entity_invariance(self):
        base = (
            "We stayed here for two nights in Seattle. The room was small but spotless, "
            "though the street noise near the window kept me up until midnight. "
            "Breakfast had good coffee and fresh fruit, and front desk held our bags after checkout."
        )
        chicago = base.replace("Seattle", "Chicago")
        r_base = analyze_review(base)
        r_chi = analyze_review(chicago)

        self.assertEqual(r_base["prediction"], "real")
        self.assertEqual(r_chi["prediction"], "real")
        self.assertLess(abs(r_base["p_fake"] - r_chi["p_fake"]), 0.02)

        # Ensure "chicago" never appears in SHAP lexical signals
        all_words = {
            s["word"] for s in r_chi["top_fake_signals"] + r_chi["top_real_signals"]
        }
        self.assertNotIn("chicago", all_words)

    def test_real_chicago_hotel_review_not_flagged_fake(self):
        text = (
            "Stayed at the Palmer House Hilton in Chicago on Michigan Ave for a conference. "
            "Room 1402 had a leaky faucet and slow elevator, but the lobby is gorgeous "
            "and walking distance to Millennium Park."
        )
        res = analyze_review(text)
        self.assertEqual(res["prediction"], "real")
        self.assertLess(res["p_fake"], 0.40)

    def test_real_hotel_reviews_from_other_cities(self):
        delhi = (
            "Booked for 2 nights for a family function. Room was clean but the AC took ages to cool and the "
            "bathroom tap leaked. Front desk staff were polite and arranged a cab quickly. Breakfast was average, "
            "same menu both days. Metro station is a 10 min walk."
        )
        goa = (
            "Location is great, close to the market and the beach. But the room smelled damp and the wifi kept "
            "dropping in the evening. We waited almost 40 mins at check-in because the room wasn't ready."
        )
        self.assertEqual(analyze_review(delhi)["prediction"], "real")
        self.assertEqual(analyze_review(goa)["prediction"], "real")

    def test_modern_llm_hotel_fakes_detected(self):
        llm_hotel = (
            "Honestly, I had such an amazing stay here! The staff went above and beyond "
            "to make us feel welcome, and the atmosphere felt like a true home away from home. "
            "Everything was spotless and I genuinely cannot recommend this place enough."
        )
        llm_formal = (
            "While the property is modestly sized, its thoughtfully designed rooms and attentive service make it "
            "an excellent choice for travelers seeking comfort without breaking the bank. Additionally, the breakfast "
            "spread consistently delivers fresh, flavorful options, ensuring a delightful start to every day."
        )
        for name, txt in [("llm_hotel", llm_hotel), ("llm_formal", llm_formal)]:
            with self.subTest(case=name):
                res = analyze_review(txt)
                self.assertEqual(res["prediction"], "fake", msg=f"{name} -> {res['p_fake']}")
                self.assertGreaterEqual(res["p_fake"], 0.60)

    def test_predict_endpoint_schema_and_non_overlapping_spans(self):
        text = (
            "From start to finish, this hotel exceeded my expectations, offering effortless "
            "check-in every single time. While the lobby is slightly small, the staff are remarkably attentive."
        )
        res = self.client.post("/predict", json={"text": text})
        self.assertEqual(res.status_code, 200)
        data = res.get_json()

        for key in (
            "prediction",
            "p_fake",
            "confidence",
            "signals_breakdown",
            "top_fake_signals",
            "top_real_signals",
            "style_signals",
            "highlight_spans",
        ):
            self.assertIn(key, data)

        spans = data["highlight_spans"]
        for i in range(len(spans) - 1):
            self.assertLessEqual(spans[i]["end"], spans[i + 1]["start"])


if __name__ == "__main__":
    unittest.main()
