"""
Unified End-to-End Pipeline for Personalized Sleep Forecasting.
Connects Preprocessing, SMOTE, Multi-Model Classification, Multi-Model Regression,
K-Means Clustering, SHAP Explainability, and Personalized Recommendation.
"""
import os
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple

from src.config import (
    RAW_DATA_PATH,
    CLEANED_DATA_PATH,
    MODELS_DIR,
    REPORTS_DIR,
    DISORDER_CLASSES,
    PROJECT_METADATA
)
from src.data_preprocessing import SleepDataPreprocessor
from src.classification_models import DisorderClassifierSuite
from src.regression_models import SleepQualityRegressionSuite
from src.clustering_models import UserLifestyleProfiler
from src.explainability import SleepExplainabilityManager
from src.recommender import PersonalizedSleepRecommender
from src.database import SleepDatabaseManager


class SleepForecastingPipeline:
    """
    Main controller for training, evaluating, and serving the personalized sleep system.
    """

    def __init__(self):
        self.preprocessor = SleepDataPreprocessor()
        self.classifier_suite = DisorderClassifierSuite()
        self.regression_suite = SleepQualityRegressionSuite()
        self.profiler = UserLifestyleProfiler()
        self.explainability_manager = SleepExplainabilityManager()
        self.db_manager = SleepDatabaseManager()
        self.is_trained = False

        # Evaluation results caches
        self.clf_results_df: pd.DataFrame = pd.DataFrame()
        self.reg_results_df: pd.DataFrame = pd.DataFrame()
        self.clustering_results: Dict[str, Any] = {}

    def run_training_pipeline(self, save_artifacts: bool = True) -> Dict[str, Any]:
        """
        Executes the full training, evaluation, and explanation pipeline.
        """
        print("=" * 70)
        print("PERSONALIZED SLEEP FORECASTING USING MULTI-MODEL MACHINE LEARNING")
        print("=" * 70)

        # 1. Preprocessing & Feature Engineering
        print("\n[Step 1/6] Loading, cleaning, and engineering features...")
        raw_df = self.preprocessor.load_data()
        cleaned_df = self.preprocessor.clean_and_engineer(raw_df)
        self.preprocessor.save_cleaned_data()
        print(f" -> Processed {len(cleaned_df)} records with {cleaned_df.shape[1]} engineered features.")

        # 2. Classification Pipeline (SMOTE + 4 Models)
        print("\n[Step 2/6] Training Classification Suite (Random Forest, XGBoost, LightGBM, ANN/MLP)...")
        (
            X_clf_train, X_clf_test, y_clf_train, y_clf_test,
            clf_feature_names, label_enc
        ) = self.preprocessor.get_classification_data(use_smote=True)
        
        self.clf_results_df = self.classifier_suite.train_and_evaluate(
            X_clf_train, X_clf_test, y_clf_train, y_clf_test, clf_feature_names
        )
        print("Classification Benchmark Results:")
        print(self.clf_results_df.to_string(index=False))
        print(f" -> Best Classification Model: {self.classifier_suite.best_model_name}")

        # 3. Regression Pipeline (4 Models)
        print("\n[Step 3/6] Training Regression Suite (RF, XGBoost, Ridge, ElasticNet)...")
        (
            X_reg_train, X_reg_test, y_reg_train, y_reg_test,
            reg_feature_names
        ) = self.preprocessor.get_regression_data()
        
        self.reg_results_df = self.regression_suite.train_and_evaluate(
            X_reg_train, X_reg_test, y_reg_train, y_reg_test, reg_feature_names
        )
        print("Regression Benchmark Results:")
        print(self.reg_results_df.to_string(index=False))
        print(f" -> Best Regression Model: {self.regression_suite.best_model_name}")

        # 4. Clustering & User Profiling (K-Means)
        print("\n[Step 4/6] Executing K-Means Lifestyle & Physiological Profiling...")
        X_cluster_scaled, df_cluster_raw, cluster_feature_names = self.preprocessor.get_clustering_data()
        self.clustering_results = self.profiler.fit_and_evaluate(
            X_cluster_scaled, df_cluster_raw, cluster_feature_names
        )
        print(f" -> Silhouette Score: {self.clustering_results['silhouette_avg']:.4f}")
        for cid, pdata in self.clustering_results["personas"].items():
            print(f"    Cluster {cid}: {pdata['title']} (Risk: {pdata['risk_level']})")

        # 5. SHAP Explainability Fitting
        print("\n[Step 5/6] Fitting SHAP Explainers for Local & Global Interpretability...")
        self.explainability_manager.fit_explainers(
            clf_model=self.classifier_suite.best_model,
            reg_model=self.regression_suite.best_model,
            X_train_clf=X_clf_train,
            X_train_reg=X_reg_train,
            clf_feature_names=clf_feature_names,
            reg_feature_names=reg_feature_names
        )
        print(" -> SHAP Explainability Engine ready.")

        # 6. Save Artifacts
        if save_artifacts:
            print("\n[Step 6/6] Saving all trained models, preprocessors, and metrics...")
            self.preprocessor.save_preprocessors()
            self.classifier_suite.save_models()
            self.regression_suite.save_models()
            self.profiler.save_model()
            self.explainability_manager.save_manager()

            # Save summary CSV reports
            self.clf_results_df.to_csv(REPORTS_DIR / "classification_metrics.csv", index=False)
            self.reg_results_df.to_csv(REPORTS_DIR / "regression_metrics.csv", index=False)
            print(" -> All artifacts serialized to disk successfully.")

        self.is_trained = True
        return {
            "classification_results": self.clf_results_df,
            "regression_results": self.reg_results_df,
            "clustering_results": self.clustering_results,
            "best_classifier": self.classifier_suite.best_model_name,
            "best_regressor": self.regression_suite.best_model_name
        }

    def load_artifacts(self) -> bool:
        """Loads all serialized models and preprocessors from disk."""
        try:
            self.preprocessor.load_preprocessors()
            self.classifier_suite.load_models()
            self.regression_suite.load_models()
            self.profiler.load_model()
            self.explainability_manager.load_manager()
            if self.classifier_suite.metrics:
                self.clf_results_df = pd.DataFrame([
                    {
                        "Model": name,
                        "Accuracy": round(metrics["accuracy"], 4),
                        "Precision (Macro)": round(metrics["precision_macro"], 4),
                        "Recall (Macro)": round(metrics["recall_macro"], 4),
                        "F1-Score (Macro)": round(metrics["f1_macro"], 4),
                        "F1-Score (Weighted)": round(metrics["f1_weighted"], 4),
                        "ROC-AUC (Macro)": (
                            round(metrics["roc_auc"], 4)
                            if metrics["roc_auc"] is not None else "N/A"
                        )
                    }
                    for name, metrics in self.classifier_suite.metrics.items()
                ]).sort_values(
                    by="F1-Score (Macro)",
                    ascending=False
                ).reset_index(drop=True)
            if self.regression_suite.metrics:
                self.reg_results_df = pd.DataFrame([
                    {
                        "Model": name,
                        "MAE": round(metrics["mae"], 4),
                        "MSE": round(metrics["mse"], 4),
                        "RMSE": round(metrics["rmse"], 4),
                        "R² Score": round(metrics["r2"], 4)
                    }
                    for name, metrics in self.regression_suite.metrics.items()
                ]).sort_values(
                    by="R² Score",
                    ascending=False
                ).reset_index(drop=True)
            self.is_trained = True
            return True
        except Exception as e:
            print(f"Error loading artifacts: {e}")
            return False

    def predict_personalized(
        self,
        user_input: Dict[str, Any],
        save_to_db: bool = True,
        user_name: str = "Anonymous User"
    ) -> Dict[str, Any]:
        """
        Executes unified prediction across all 5 modules for an individual user:
        User -> Classification -> Regression -> Profiling -> SHAP -> Recommendation -> DB Persistence
        """
        if not self.is_trained:
            if not self.load_artifacts():
                self.run_training_pipeline()

        # 1. Transform single inputs
        X_clf = self.preprocessor.transform_single_input(user_input, task="classification")
        X_reg = self.preprocessor.transform_single_input(user_input, task="regression")
        X_clt = self.preprocessor.transform_single_input(user_input, task="clustering")

        # 2. Disorder Classification
        clf_preds, clf_probas = self.classifier_suite.predict(X_clf)
        class_idx = int(clf_preds[0])
        disorder_label = DISORDER_CLASSES[class_idx]
        
        # Format class probabilities
        proba_dict = {}
        if clf_probas is not None:
            for idx, cname in enumerate(DISORDER_CLASSES):
                proba_dict[cname] = float(clf_probas[0][idx])
            top_proba = float(np.max(clf_probas[0]))
        else:
            top_proba = 1.0
            proba_dict = {disorder_label: 1.0}

        # 3. Sleep Quality Score Regression
        reg_preds = self.regression_suite.predict(X_reg)
        predicted_quality = round(float(reg_preds[0]), 2)

        # 4. User Lifestyle Profiling (K-Means)
        cluster_id, persona = self.profiler.predict_cluster(X_clt)

        # 5. SHAP Explainability
        explanation = self.explainability_manager.explain_individual_prediction(
            X_clf_single=X_clf,
            X_reg_single=X_reg,
            predicted_class_idx=class_idx,
            predicted_quality=predicted_quality,
            user_input_dict=user_input
        )

        # 6. Personalized Interventions & Action Plan
        recommendations = PersonalizedSleepRecommender.generate_recommendations(
            disorder_class=disorder_label,
            disorder_proba=top_proba,
            sleep_quality=predicted_quality,
            cluster_persona=persona,
            shap_contributions=explanation["classification_contributions"],
            user_input=user_input
        )

        output = {
            "disorder_classification": {
                "predicted_class": disorder_label,
                "confidence": round(top_proba, 4),
                "probabilities": proba_dict,
                "best_model_used": self.classifier_suite.best_model_name
            },
            "sleep_quality_regression": {
                "predicted_score": predicted_quality,
                "scale": "1 - 10",
                "best_model_used": self.regression_suite.best_model_name
            },
            "lifestyle_profiling": {
                "cluster_id": cluster_id,
                "persona_title": persona.get("title", ""),
                "risk_level": persona.get("risk_level", ""),
                "summary": persona.get("summary", ""),
                "recommendation": persona.get("recommendation", "")
            },
            "shap_explainability": explanation,
            "personalized_interventions": recommendations
        }

        # 7. Persist to Database if requested
        if save_to_db:
            try:
                record_id = self.db_manager.save_forecast(user_input, output, user_name=user_name)
                output["saved_record_id"] = record_id
            except Exception as e:
                output["db_save_warning"] = str(e)

        return output
