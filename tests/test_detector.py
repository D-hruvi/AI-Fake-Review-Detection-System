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
        self.assertEqual(data["model_version"], 2)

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

    def test_real_product_and_restaurant_reviews(self):
        prod = (
            "Bought this 6 months ago for my apartment. Works fine for frozen berries if you "
            "add enough liquid, otherwise the blades get stuck. Lid rubber ring popped out "
            "twice in the dishwasher so I hand wash it now. Loud on high setting but good for the $45 price."
        )
        rest = (
            "Came on a Friday at 7pm without a reservation and waited 25 mins for a table. "
            "Tacos were solid, especially the carnitas, though the rice was a little dry. "
            "Parking behind the strip mall is tight so give yourself a few extra minutes."
        )
        self.assertEqual(analyze_review(prod)["prediction"], "real")
        self.assertEqual(analyze_review(rest)["prediction"], "real")

    def test_modern_llm_fakes_detected_across_domains(self):
        llm_hotel = (
            "Honestly, I had such an amazing stay here! The staff went above and beyond "
            "to make us feel welcome, and the atmosphere felt like a true home away from home. "
            "Everything was spotless and I genuinely cannot recommend this place enough."
        )
        llm_product = (
            "I recently purchased this blender and it has completely transformed my morning routine. "
            "The build quality feels remarkably sturdy, the motor runs surprisingly quiet, and cleanup "
            "takes less than thirty seconds. Whether you are making smoothies or soups, it delivers "
            "consistent results every single time."
        )
        llm_restaurant = (
            "An unforgettable dining experience from start to finish. From the moment we walked "
            "through the door, the warm ambiance and attentive service set the tone for the evening. "
            "Every dish arrived bursting with flavor and thoughtfully plated. Definitely a must-visit spot!"
        )
        llm_balanced = (
            "We booked this coffee maker hoping for café-quality espresso at home, and it delivered "
            "on most fronts. While the water reservoir is slightly smaller than expected, the extraction "
            "pressure and stainless build make it an excellent choice for daily drinkers seeking "
            "reliability without breaking the bank."
        )

        for name, txt in [
            ("llm_hotel", llm_hotel),
            ("llm_product", llm_product),
            ("llm_restaurant", llm_restaurant),
            ("llm_balanced", llm_balanced),
        ]:
            with self.subTest(case=name):
                res = analyze_review(txt)
                self.assertEqual(res["prediction"], "fake", msg=f"{name} -> {res['p_fake']}")
                self.assertGreaterEqual(res["p_fake"], 0.60)

    def test_predict_endpoint_schema_and_non_overlapping_spans(self):
        text = (
            "From start to finish, this blender exceeded my expectations, offering effortless "
            "performance every single time. While the cord is slightly short, the motor is remarkably quiet."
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
