"""
Classification Models Module for Sleep Disorder Prediction.
Implements Random Forest, XGBoost, LightGBM, and ANN/MLP.
Evaluates Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.
"""
import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# Optional XGBoost & LightGBM imports with graceful fallbacks
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

from src.config import RANDOM_STATE, MODELS_DIR, DISORDER_CLASSES


class DisorderClassifierSuite:
    """
    Trains, benchmarks, and serves multi-model classifiers for Sleep Disorder:
    - Random Forest Classifier
    - XGBoost Classifier
    - LightGBM Classifier
    - ANN / MLP (Multi-Layer Perceptron)
    """

    def __init__(self):
        self.models: Dict[str, Any] = {}
        self.metrics: Dict[str, Dict[str, Any]] = {}
        self.best_model_name: str = ""
        self.best_model: Any = None
        self._initialize_models()

    def _initialize_models(self):
        """Initializes model instances as specified in PPT."""
        # 1. Random Forest
        self.models["Random Forest"] = RandomForestClassifier(
            n_estimators=150,
            max_depth=8,
            min_samples_split=4,
            random_state=RANDOM_STATE,
            class_weight="balanced"
        )

        # 2. XGBoost
        if XGBOOST_AVAILABLE:
            self.models["XGBoost"] = xgb.XGBClassifier(
                n_estimators=120,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="mlogloss",
                random_state=RANDOM_STATE
            )
        else:
            self.models["XGBoost (HistGradientBoosting)"] = HistGradientBoostingClassifier(
                max_iter=120,
                max_depth=5,
                learning_rate=0.08,
                random_state=RANDOM_STATE
            )

        # 3. LightGBM
        if LIGHTGBM_AVAILABLE:
            self.models["LightGBM"] = lgb.LGBMClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.08,
                num_leaves=31,
                random_state=RANDOM_STATE,
                verbose=-1
            )
        else:
            self.models["LightGBM (GradientBoosting)"] = HistGradientBoostingClassifier(
                max_iter=100,
                max_leaf_nodes=31,
                learning_rate=0.08,
                random_state=RANDOM_STATE + 1
            )

        # 4. ANN / MLP (Multi-Layer Perceptron)
        self.models["ANN/MLP"] = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.001,
            max_iter=500,
            early_stopping=True,
            n_iter_no_change=20,
            random_state=RANDOM_STATE
        )

    def train_and_evaluate(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        feature_names: list
    ) -> pd.DataFrame:
        """
        Trains all models, evaluates metrics, and selects the best performer.
        """
        results_list = []

        for name, model in self.models.items():
            # Train
            model.fit(X_train, y_train)
            
            # Predict
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
            
            # Calculate Metrics
            acc = accuracy_score(y_test, y_pred)
            prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
            rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
            f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
            f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)
            
            # ROC-AUC if multi-class proba available
            roc_auc = None
            if y_proba is not None:
                try:
                    roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
                except Exception:
                    roc_auc = None

            cm = confusion_matrix(y_test, y_pred)

            self.metrics[name] = {
                "accuracy": acc,
                "precision_macro": prec_macro,
                "recall_macro": rec_macro,
                "f1_macro": f1_macro,
                "f1_weighted": f1_weighted,
                "roc_auc": roc_auc,
                "confusion_matrix": cm,
                "classification_report": classification_report(
                    y_test, y_pred, target_names=DISORDER_CLASSES, output_dict=True, zero_division=0
                )
            }

            results_list.append({
                "Model": name,
                "Accuracy": round(acc, 4),
                "Precision (Macro)": round(prec_macro, 4),
                "Recall (Macro)": round(rec_macro, 4),
                "F1-Score (Macro)": round(f1_macro, 4),
                "F1-Score (Weighted)": round(f1_weighted, 4),
                "ROC-AUC (Macro)": round(roc_auc, 4) if roc_auc is not None else "N/A"
            })

        results_df = pd.DataFrame(results_list).sort_values(by="F1-Score (Macro)", ascending=False).reset_index(drop=True)
        
        # Best model is top ranked by F1-Score (Macro)
        self.best_model_name = results_df.iloc[0]["Model"]
        self.best_model = self.models[self.best_model_name]

        return results_df

    def predict(self, X: np.ndarray, model_name: str = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predicts disorder class and probabilities using the specified model (or best model).
        """
        selected_model = self.models.get(model_name) if model_name else self.best_model
        if selected_model is None:
            raise ValueError("No trained model available. Call train_and_evaluate() first.")

        preds = selected_model.predict(X)
        probas = selected_model.predict_proba(X) if hasattr(selected_model, "predict_proba") else None
        return preds, probas

    def save_models(self, output_dir: str = str(MODELS_DIR)):
        """Saves trained classification models and metrics to disk."""
        os.makedirs(output_dir, exist_ok=True)
        joblib.dump(self.models, os.path.join(output_dir, "classification_models.joblib"))
        joblib.dump(self.metrics, os.path.join(output_dir, "classification_metrics.joblib"))
        joblib.dump(self.best_model_name, os.path.join(output_dir, "best_classification_model_name.joblib"))

    def load_models(self, input_dir: str = str(MODELS_DIR)):
        """Loads trained classification models and metrics from disk."""
        models_file = os.path.join(input_dir, "classification_models.joblib")
        metrics_file = os.path.join(input_dir, "classification_metrics.joblib")
        best_name_file = os.path.join(input_dir, "best_classification_model_name.joblib")
        
        if os.path.exists(models_file):
            self.models = joblib.load(models_file)
        if os.path.exists(metrics_file):
            self.metrics = joblib.load(metrics_file)
        if os.path.exists(best_name_file):
            self.best_model_name = joblib.load(best_name_file)
            self.best_model = self.models.get(self.best_model_name)
