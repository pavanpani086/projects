"""Check the packaged models and controls without downloading training data."""

import unittest
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

from examples import SAMPLES
from inference import infer, load_bundle


class DemoTests(unittest.TestCase):
    def test_examples(self):
        expected = {
            "default": [0.290199, 0.999193, 0.127552],
            "score_reduced": [618.26, 669.80, 509.44],
            "score_compact": [608.92, 648.55, 546.54],
            "approval": [0.95035, 0.22634, 0.49889],
        }
        for model, scenarios in SAMPLES.items():
            bundle = load_bundle(model)
            for i, (name, values) in enumerate(scenarios.items()):
                with self.subTest(model=model, name=name):
                    pred = infer(bundle, values)
                    if model.startswith("score"):
                        self.assertAlmostEqual(
                            pred["value"], expected[model][i], delta=0.01
                        )
                    else:
                        self.assertAlmostEqual(
                            pred["value"], expected[model][i], delta=0.0001
                        )
                        self.assertEqual(
                            pred["label"],
                            int(expected[model][i] >= bundle["threshold"]),
                        )

    def test_validation(self):
        row = SAMPLES["default"]["Personal loan"]
        bundle = load_bundle("default")
        for patch in (
            {"person_income": 0},
            {"person_emp_length": 60},
            {"cb_person_cred_hist_length": 18},
            {"person_age": None},
            {"extra": 2},
        ):
            with self.assertRaises(ValueError):
                infer(bundle, {**row, **patch})

    def test_profile_edits_and_reset(self):
        app = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=20).run()
        self.assertFalse(app.exception)
        app.selectbox(key="sample_default").select("Larger medical loan").run()
        self.assertEqual(app.number_input(key="default_loan_amnt").value, 19500)
        app.number_input(key="default_person_income").set_value(100000).run()
        self.assertEqual(app.number_input(key="default_loan_amnt").value, 19500)
        app.button(key="reset_default").click().run()
        self.assertEqual(app.number_input(key="default_person_income").value, 42000)
        app.number_input(key="default_person_emp_length").set_value(60).run()
        self.assertIn("Employment exceeds", app.warning[0].value)
        self.assertFalse(app.exception)

    def test_views(self):
        app = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=20).run()
        app.radio(key="mode").set_value("Credit score").run()
        self.assertEqual(len(app.number_input), 9)
        app.radio(key="score_mode").set_value("score_compact").run()
        self.assertEqual(len(app.number_input), 3)
        app.radio(key="mode").set_value("Loan approval").run()
        self.assertEqual(app.number_input(key="approval_credit_score").value, 746)
        app.radio(key="mode").set_value("Results").run()
        for task in ("Credit score", "Loan approval", "Default risk"):
            app.selectbox(key="study").select(task).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox(key="study").value, task)


if __name__ == "__main__":
    unittest.main()
