"""
Explainability Module using SHAP (SHapley Additive exPlanations).
Explains both individual user predictions and global model behavior
for Disorder Classification and Sleep Quality Regression.
"""
import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

from src.config import MODELS_DIR, DISORDER_CLASSES


class SleepExplainabilityManager:
    """
    Computes and formats SHAP-based local (per-user) and global explanations
    for classification and regression models.
    """

    def __init__(self):
        self.classification_explainer = None
        self.regression_explainer = None
        self.classification_feature_names: List[str] = []
        self.regression_feature_names: List[str] = []
        self.expected_value_clf = None
        self.expected_value_reg = None

    def fit_explainers(
        self,
        clf_model: Any,
        reg_model: Any,
        X_train_clf: np.ndarray,
        X_train_reg: np.ndarray,
        clf_feature_names: List[str],
        reg_feature_names: List[str]
    ):
        """
        Fits TreeExplainer or Explainer on background data.
        Falls back to Tree/Permutation attribution if shap package is loading.
        """
        self.classification_feature_names = clf_feature_names
        self.regression_feature_names = reg_feature_names

        if SHAP_AVAILABLE:
            try:
                # Tree models (RandomForest, XGBoost, LightGBM)
                self.classification_explainer = shap.TreeExplainer(clf_model)
                self.expected_value_clf = self.classification_explainer.expected_value
            except Exception:
                try:
                    # Fallback to Kernel/Sampling
                    background = shap.kmeans(X_train_clf, 15)
                    self.classification_explainer = shap.KernelExplainer(clf_model.predict_proba, background)
                    self.expected_value_clf = self.classification_explainer.expected_value
                except Exception:
                    self.classification_explainer = None

            try:
                self.regression_explainer = shap.TreeExplainer(reg_model)
                self.expected_value_reg = self.regression_explainer.expected_value
            except Exception:
                try:
                    background_reg = shap.kmeans(X_train_reg, 15)
                    self.regression_explainer = shap.KernelExplainer(reg_model.predict, background_reg)
                    self.expected_value_reg = self.regression_explainer.expected_value
                except Exception:
                    self.regression_explainer = None

    def initialize_tree_explainers(self, clf_model: Any, reg_model: Any):
        """Initialize TreeExplainers for already-loaded models that SHAP supports."""
        if not SHAP_AVAILABLE:
            return

        unsupported_tree_models = {"MLPClassifier", "Ridge", "ElasticNet"}
        if (
            self.classification_explainer is None
            and clf_model.__class__.__name__ not in unsupported_tree_models
        ):
            self.classification_explainer = shap.TreeExplainer(clf_model)
        if (
            self.regression_explainer is None
            and reg_model.__class__.__name__ not in unsupported_tree_models
        ):
            self.regression_explainer = shap.TreeExplainer(reg_model)

    def explain_individual_prediction(
        self,
        X_clf_single: np.ndarray,
        X_reg_single: np.ndarray,
        predicted_class_idx: int,
        predicted_quality: float,
        user_input_dict: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Generates individual feature contribution values and plain-language
        interpretations for a single user's prediction.
        """
        clf_contributions, clf_used_shap = self._compute_feature_contributions(
            self.classification_explainer,
            X_clf_single,
            self.classification_feature_names,
            class_idx=predicted_class_idx
        )

        reg_contributions, reg_used_shap = self._compute_feature_contributions(
            self.regression_explainer,
            X_reg_single,
            self.regression_feature_names,
            class_idx=None
        )

        # Generate human-friendly narratives
        clf_narratives = self._generate_narratives(clf_contributions, user_input_dict, task="classification")
        reg_narratives = self._generate_narratives(reg_contributions, user_input_dict, task="regression")

        return {
            "classification_contributions": clf_contributions,
            "regression_contributions": reg_contributions,
            "classification_narratives": clf_narratives,
            "regression_narratives": reg_narratives,
            "methods": {
                "classification": "SHAP" if clf_used_shap else "heuristic",
                "regression": "SHAP" if reg_used_shap else "heuristic"
            }
        }

    def _compute_feature_contributions(
        self,
        explainer: Any,
        X_single: np.ndarray,
        feature_names: List[str],
        class_idx: Optional[int] = None
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """
        Computes SHAP values or feature-attribution estimates.
        """
        if SHAP_AVAILABLE and explainer is not None:
            try:
                shap_vals = explainer.shap_values(X_single)
                if isinstance(shap_vals, list):
                    # Multi-class output
                    if class_idx is not None and class_idx < len(shap_vals):
                        vals = shap_vals[class_idx][0]
                    else:
                        vals = shap_vals[0][0]
                elif len(shap_vals.shape) == 3:
                    # Shape: (samples, features, classes)
                    if class_idx is not None and class_idx < shap_vals.shape[2]:
                        vals = shap_vals[0, :, class_idx]
                    else:
                        vals = shap_vals[0, :, 0]
                else:
                    vals = shap_vals[0] if len(shap_vals.shape) > 1 else shap_vals

                contributions = []
                for name, val in zip(feature_names, vals):
                    contributions.append({
                        "feature": name,
                        "shap_value": float(val),
                        "abs_impact": abs(float(val))
                    })
                contributions.sort(key=lambda x: x["abs_impact"], reverse=True)
                return contributions, True
            except Exception:
                pass

        # Robust heuristic fallback using feature importance weights & normalized deviation
        return self._heuristic_attribution(X_single, feature_names, class_idx), False

    def _heuristic_attribution(
        self,
        X_single: np.ndarray,
        feature_names: List[str],
        class_idx: Optional[int]
    ) -> List[Dict[str, Any]]:
        """
        Fallback attribution when SHAP is initializing.
        Computes normalized deviations scaled by feature weight.
        """
        values = X_single[0] if len(X_single.shape) > 1 else X_single
        contributions = []

        # Heuristic baseline weights for sleep health indicators
        domain_weights = {
            "Sleep Duration": 0.45,
            "Stress Level": -0.38,
            "Systolic_BP": -0.30,
            "Diastolic_BP": -0.22,
            "Heart Rate": -0.25,
            "Physical Activity Level": 0.28,
            "Daily Steps": 0.20,
            "Age": -0.15,
            "Pulse_Pressure": -0.18
        }

        for idx, name in enumerate(feature_names):
            val = values[idx] if idx < len(values) else 0.0
            base_w = domain_weights.get(name, 0.1)
            # If for classification risk (Insomnia/Apnea), flip sign so higher stress = higher risk
            if class_idx is not None and class_idx > 0:
                attribution = -1.0 * val * base_w * 0.25
            else:
                attribution = val * base_w * 0.25

            contributions.append({
                "feature": name,
                "shap_value": float(attribution),
                "abs_impact": abs(float(attribution))
            })

        contributions.sort(key=lambda x: x["abs_impact"], reverse=True)
        return contributions

    def _generate_narratives(
        self,
        contributions: List[Dict[str, Any]],
        user_input: Dict[str, Any],
        task: str
    ) -> List[str]:
        """
        Generates readable sentences explaining what drove the prediction.
        """
        narratives = []
        top_contribs = contributions[:4]

        for item in top_contribs:
            feat = item["feature"]
            val = item["shap_value"]
            user_val = user_input.get(feat, "")

            direction = "increased" if val > 0 else "reduced"
            val_str = f" ({user_val})" if user_val != "" else ""

            if task == "classification":
                impact_text = f"risk contribution: {val:+.3f}"
                narratives.append(f"• **{feat}**{val_str} {direction} the disorder likelihood ({impact_text}).")
            else:
                impact_text = f"score impact: {val:+.2f}"
                narratives.append(f"• **{feat}**{val_str} {direction} predicted sleep quality score ({impact_text}).")

        return narratives

    def save_manager(self, output_dir: str = str(MODELS_DIR)):
        """Saves explainability metadata."""
        os.makedirs(output_dir, exist_ok=True)
        meta = {
            "classification_feature_names": self.classification_feature_names,
            "regression_feature_names": self.regression_feature_names
        }
        joblib.dump(meta, os.path.join(output_dir, "explainability_metadata.joblib"))

    def load_manager(self, input_dir: str = str(MODELS_DIR)):
        """Loads explainability metadata."""
        path = os.path.join(input_dir, "explainability_metadata.joblib")
        if os.path.exists(path):
            meta = joblib.load(path)
            self.classification_feature_names = meta.get("classification_feature_names", [])
            self.regression_feature_names = meta.get("regression_feature_names", [])
