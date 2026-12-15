"""
Unit Tests for Personalized Sleep Forecasting System.
Validates Preprocessing, Classification Suite, Regression Suite,
K-Means Clustering, SHAP Explainability, and End-to-End Pipeline.
"""
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import unittest
import numpy as np
import pandas as pd

from src.data_preprocessing import SleepDataPreprocessor
from src.classification_models import DisorderClassifierSuite
from src.regression_models import SleepQualityRegressionSuite
from src.clustering_models import UserLifestyleProfiler
from src.pipeline import SleepForecastingPipeline
from src.config import DISORDER_CLASSES


class TestSleepForecastingSystem(unittest.TestCase):
    """Test suite covering all functional modules."""

    @classmethod
    def setUpClass(cls):
        cls.preprocessor = SleepDataPreprocessor()
        cls.preprocessor.load_data()
        cls.cleaned_df = cls.preprocessor.clean_and_engineer()

    def test_01_data_cleaning_and_engineering(self):
        """Verifies dataset cleaning and feature engineering."""
        self.assertIsNotNone(self.cleaned_df)
        self.assertEqual(len(self.cleaned_df), 374, "Should have 374 dataset instances.")
        self.assertIn("Systolic_BP", self.cleaned_df.columns)
        self.assertIn("Diastolic_BP", self.cleaned_df.columns)
        self.assertIn("Pulse_Pressure", self.cleaned_df.columns)
        self.assertNotIn("Person ID", self.cleaned_df.columns)
        
        # Verify disorder labels
        disorders = self.cleaned_df["Sleep Disorder"].unique()
        for d in disorders:
            self.assertIn(d, DISORDER_CLASSES)

    def test_02_classification_data_preparation(self):
        """Verifies classification data split and SMOTE resampling."""
        X_train, X_test, y_train, y_test, feat_names, label_enc = self.preprocessor.get_classification_data(use_smote=True)
        self.assertGreater(len(X_train), 0)
        self.assertGreater(len(X_test), 0)
        self.assertEqual(X_train.shape[1], len(feat_names))
        
        # SMOTE should balance classes in training set
        unique_classes, counts = np.unique(y_train, return_counts=True)
        self.assertEqual(len(unique_classes), 3)
        self.assertTrue(all(c == counts[0] for c in counts), "Classes should be balanced in training set.")

    def test_03_regression_data_preparation(self):
        """Verifies regression data split without leakage."""
        X_train, X_test, y_train, y_test, feat_names = self.preprocessor.get_regression_data()
        self.assertGreater(len(X_train), 0)
        self.assertGreater(len(X_test), 0)
        self.assertEqual(X_train.shape[1], len(feat_names))
        self.assertTrue(all(1.0 <= y <= 10.0 for y in y_train))

    def test_04_classification_suite(self):
        """Tests training and prediction across classification models."""
        X_train, X_test, y_train, y_test, feat_names, _ = self.preprocessor.get_classification_data(use_smote=True)
        suite = DisorderClassifierSuite()
        res_df = suite.train_and_evaluate(X_train, X_test, y_train, y_test, feat_names)
        
        self.assertFalse(res_df.empty)
        self.assertIn(suite.best_model_name, suite.models)
        
        # Test predict
        preds, probas = suite.predict(X_test[:2])
        self.assertEqual(len(preds), 2)
        if probas is not None:
            self.assertEqual(probas.shape[1], 3)

    def test_05_regression_suite(self):
        """Tests training and prediction across regression models."""
        X_train, X_test, y_train, y_test, feat_names = self.preprocessor.get_regression_data()
        suite = SleepQualityRegressionSuite()
        res_df = suite.train_and_evaluate(X_train, X_test, y_train, y_test, feat_names)
        
        self.assertFalse(res_df.empty)
        self.assertIn(suite.best_model_name, suite.models)
        
        # Test predict
        preds = suite.predict(X_test[:2])
        self.assertEqual(len(preds), 2)
        self.assertTrue(all(1.0 <= p <= 10.0 for p in preds))

    def test_06_clustering_and_profiling(self):
        """Tests K-Means lifestyle clustering and persona assignment."""
        X_scaled, df_raw, feat_names = self.preprocessor.get_clustering_data()
        profiler = UserLifestyleProfiler(n_clusters=3)
        res = profiler.fit_and_evaluate(X_scaled, df_raw, feat_names)
        
        self.assertGreater(res["silhouette_avg"], 0.25)
        self.assertEqual(len(res["personas"]), 3)
        
        # Test single assignment
        cid, persona = profiler.predict_cluster(X_scaled[:1])
        self.assertIn(cid, [0, 1, 2])
        self.assertIn("title", persona)

    def test_07_end_to_end_pipeline(self):
        """Tests full personalized prediction flow."""
        pipe = SleepForecastingPipeline()
        if not pipe.is_trained:
            pipe.run_training_pipeline(save_artifacts=False)
            
        sample_input = {
            "Gender": "Female",
            "Age": 28,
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
        
        out = pipe.predict_personalized(sample_input)
        self.assertIn("disorder_classification", out)
        self.assertIn("sleep_quality_regression", out)
        self.assertIn("lifestyle_profiling", out)
        self.assertIn("shap_explainability", out)
        self.assertIn("personalized_interventions", out)
        
        self.assertIn(out["disorder_classification"]["predicted_class"], DISORDER_CLASSES)
        self.assertGreaterEqual(out["sleep_quality_regression"]["predicted_score"], 1.0)
        self.assertLessEqual(out["sleep_quality_regression"]["predicted_score"], 10.0)

    def test_08_database_persistence(self):
        """Tests SQLite database persistence of individual patient records."""
        from src.database import SleepDatabaseManager
        db = SleepDatabaseManager()
        initial_count = db.get_record_count()

        sample_input = {
            "Gender": "Male",
            "Age": 40,
            "Occupation": "Teacher",
            "Sleep Duration": 6.8,
            "Physical Activity Level": 50,
            "Stress Level": 6,
            "BMI Category": "Normal",
            "Systolic_BP": 125,
            "Diastolic_BP": 82,
            "Heart Rate": 72,
            "Daily Steps": 7000
        }

        mock_forecast = {
            "disorder_classification": {"predicted_class": "No Disorder", "confidence": 0.88, "probabilities": {}},
            "sleep_quality_regression": {"predicted_score": 7.4},
            "lifestyle_profiling": {"cluster_id": 0, "persona_title": "Optimal Healthy Sleepers", "risk_level": "Low"},
            "personalized_interventions": {"key_recommendations": ["Maintain rhythm"]},
            "shap_explainability": {"classification_contributions": [{"feature": "Sleep Duration", "shap_value": -0.2}]}
        }

        rec_id = db.save_forecast(sample_input, mock_forecast, user_name="Test Person 01")
        self.assertGreater(rec_id, 0)
        self.assertEqual(db.get_record_count(), initial_count + 1)

        history_df = db.get_all_records(limit=10)
        self.assertFalse(history_df.empty)
        self.assertEqual(history_df.iloc[0]["user_name"], "Test Person 01")

    def test_09_admin_delete_user(self):
        """Tests admin authority to delete a patient profile and associated records."""
        from src.database import SleepDatabaseManager
        db = SleepDatabaseManager()

        # 1. Register test patient
        ok, msg = db.register_user(
            username="temp_test_user",
            password="temppassword123",
            full_name="Temp Test Patient",
            role="user",
            gender="Female",
            age=29,
            occupation="Accountant"
        )
        self.assertTrue(ok)

        # 2. Add forecast records for this user
        sample_input = {
            "Gender": "Female", "Age": 29, "Occupation": "Accountant",
            "Sleep Duration": 7.0, "Physical Activity Level": 40, "Stress Level": 5,
            "BMI Category": "Normal", "Systolic_BP": 120, "Diastolic_BP": 80,
            "Heart Rate": 70, "Daily Steps": 6000
        }
        mock_forecast = {
            "disorder_classification": {"predicted_class": "No Disorder", "confidence": 0.90, "probabilities": {}},
            "sleep_quality_regression": {"predicted_score": 7.5},
            "lifestyle_profiling": {"cluster_id": 0, "persona_title": "Optimal Healthy Sleepers", "risk_level": "Low"},
            "personalized_interventions": {"key_recommendations": []},
            "shap_explainability": {"classification_contributions": []}
        }
        db.save_forecast(sample_input, mock_forecast, user_name="Temp Test Patient")

        # Verify user and records exist
        user_auth = db.authenticate_user("temp_test_user", "temppassword123")
        self.assertIsNotNone(user_auth)
        user_recs = db.get_all_records(user_name="Temp Test Patient")
        self.assertGreaterEqual(len(user_recs), 1)

        # 3. Test safeguard: admin cannot delete their own active admin account
        fail_ok, fail_msg = db.delete_user("admin", admin_username="admin")
        self.assertFalse(fail_ok)
        self.assertIn("own active", fail_msg)

        # 4. Admin deletes the test patient
        del_ok, del_msg = db.delete_user("temp_test_user", admin_username="admin")
        self.assertTrue(del_ok)
        self.assertIn("Successfully deleted", del_msg)

        # 5. Verify user and records are completely gone
        self.assertIsNone(db.authenticate_user("temp_test_user", "temppassword123"))
        deleted_recs = db.get_all_records(user_name="Temp Test Patient")
        self.assertEqual(len(deleted_recs), 0)


if __name__ == "__main__":
    unittest.main()

