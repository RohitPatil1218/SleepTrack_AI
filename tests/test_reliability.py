"""Focused tests for training-support checks and non-persisted scenario inference."""
import hashlib
import unittest
from copy import deepcopy
from pathlib import Path

from src.pipeline import SleepForecastingPipeline
from src.reliability import TrainingSupportChecker


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestPredictionReliability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = SleepForecastingPipeline()
        if not cls.pipeline.load_artifacts():
            raise RuntimeError("Saved model artifacts are required for these tests.")
        raw_data = cls.pipeline.preprocessor.load_data()
        cleaned_data = cls.pipeline.preprocessor.clean_and_engineer(raw_data)
        cls.checker = TrainingSupportChecker(
            cleaned_data,
            cls.pipeline.preprocessor
        )
        cls.valid_input = {
            "Gender": "Female",
            "Age": 30,
            "Occupation": "Doctor",
            "Sleep Duration": 7.0,
            "Physical Activity Level": 60,
            "Stress Level": 5,
            "BMI Category": "Normal",
            "Systolic_BP": 120,
            "Diastolic_BP": 80,
            "Heart Rate": 70,
            "Daily Steps": 8000
        }

    def test_supported_profile_passes_both_model_checks(self):
        for task in ("classification", "regression"):
            with self.subTest(task=task):
                result = self.checker.assess(self.valid_input, task)
                self.assertTrue(result["supported"], result["issues"])
                self.assertEqual(result["issues"], [])
                self.assertIn("Within observed training support", result["status"])

    def test_missing_non_numeric_and_out_of_range_values_are_flagged(self):
        missing_input = dict(self.valid_input)
        missing_input.pop("Age")
        result = self.checker.assess(missing_input, "regression")
        self.assertFalse(result["supported"])
        self.assertTrue(any("Missing required input: Age" in issue for issue in result["issues"]))

        invalid_input = {**self.valid_input, "Stress Level": float("nan")}
        result = self.checker.assess(invalid_input, "classification")
        self.assertFalse(result["supported"])
        self.assertTrue(any("Stress Level must be a finite number" in issue for issue in result["issues"]))

        out_of_range = {
            **self.valid_input,
            "Sleep Duration": 24.0,
            "Occupation": "Unseen occupation"
        }
        result = self.checker.assess(out_of_range, "regression")
        self.assertFalse(result["supported"])
        self.assertTrue(any("outside its observed model-training range" in issue for issue in result["issues"]))
        self.assertTrue(any("was not observed during model training" in issue for issue in result["issues"]))

    def test_scenario_prediction_does_not_mutate_input_or_saved_models(self):
        model_paths = [
            PROJECT_ROOT / "models" / "classification_models.joblib",
            PROJECT_ROOT / "models" / "regression_models.joblib"
        ]
        before_hashes = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in model_paths
        }
        baseline_input = deepcopy(self.valid_input)
        baseline_output = self.pipeline.predict_personalized(
            baseline_input,
            save_to_db=False
        )
        scenario_input = {**baseline_input, "Sleep Duration": 7.5, "Stress Level": 4}
        scenario_output = self.pipeline.predict_personalized(
            scenario_input,
            save_to_db=False
        )

        repeated_baseline = self.pipeline.predict_personalized(
            baseline_input,
            save_to_db=False
        )
        self.assertEqual(baseline_input, self.valid_input)
        self.assertEqual(
            baseline_output["disorder_classification"],
            repeated_baseline["disorder_classification"]
        )
        self.assertEqual(
            baseline_output["sleep_quality_regression"],
            repeated_baseline["sleep_quality_regression"]
        )
        self.assertNotEqual(scenario_input, baseline_input)
        self.assertIn("shap_explainability", scenario_output)
        self.assertEqual(
            before_hashes,
            {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in model_paths}
        )

    def test_supported_saved_models_use_actual_shap_explainers(self):
        self.pipeline.explainability_manager.initialize_tree_explainers(
            self.pipeline.classifier_suite.best_model,
            self.pipeline.regression_suite.best_model
        )
        output = self.pipeline.predict_personalized(
            self.valid_input,
            save_to_db=False
        )
        expected_classification_method = (
            "heuristic"
            if self.pipeline.classifier_suite.best_model.__class__.__name__ == "MLPClassifier"
            else "SHAP"
        )
        expected_regression_method = (
            "heuristic"
            if self.pipeline.regression_suite.best_model.__class__.__name__ in {"Ridge", "ElasticNet"}
            else "SHAP"
        )
        self.assertEqual(
            output["shap_explainability"]["methods"]["classification"],
            expected_classification_method
        )
        self.assertEqual(
            output["shap_explainability"]["methods"]["regression"],
            expected_regression_method
        )


if __name__ == "__main__":
    unittest.main()
