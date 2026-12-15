"""
Regression Models Module for Sleep Quality Score Prediction.
Implements Random Forest Regressor, XGBoost Regressor, Ridge, and ElasticNet.
Evaluates MAE, MSE, RMSE, and R² Score.
"""
import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple

from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from src.config import RANDOM_STATE, MODELS_DIR


class SleepQualityRegressionSuite:
    """
    Trains, benchmarks, and serves regression models for Sleep Quality (scale 1 - 10):
    - Random Forest Regressor
    - XGBoost Regressor
    - Ridge Regression
    - ElasticNet Regression
    """

    def __init__(self):
        self.models: Dict[str, Any] = {}
        self.metrics: Dict[str, Dict[str, Any]] = {}
        self.best_model_name: str = ""
        self.best_model: Any = None
        self._initialize_models()

    def _initialize_models(self):
        """Initializes 4 regression models as specified in PPT."""
        # 1. Random Forest Regressor
        self.models["Random Forest Regressor"] = RandomForestRegressor(
            n_estimators=150,
            max_depth=8,
            min_samples_split=4,
            random_state=RANDOM_STATE
        )

        # 2. XGBoost Regressor
        if XGBOOST_AVAILABLE:
            self.models["XGBoost Regressor"] = xgb.XGBRegressor(
                n_estimators=120,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_STATE
            )
        else:
            self.models["XGBoost Regressor (HistGradientBoosting)"] = HistGradientBoostingRegressor(
                max_iter=120,
                max_depth=5,
                learning_rate=0.08,
                random_state=RANDOM_STATE
            )

        # 3. Ridge Regression
        self.models["Ridge Regression"] = Ridge(
            alpha=1.0,
            random_state=RANDOM_STATE
        )

        # 4. ElasticNet Regression
        self.models["ElasticNet Regression"] = ElasticNet(
            alpha=0.1,
            l1_ratio=0.5,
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
        Trains all 4 regressors and evaluates on test set.
        Ranks by R² Score (descending) and RMSE (ascending).
        """
        results_list = []

        for name, model in self.models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Clip predictions within valid range [1.0, 10.0]
            y_pred = np.clip(y_pred, 1.0, 10.0)

            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)

            self.metrics[name] = {
                "mae": mae,
                "mse": mse,
                "rmse": rmse,
                "r2": r2,
                "y_pred": y_pred,
                "y_test": y_test
            }

            results_list.append({
                "Model": name,
                "MAE": round(mae, 4),
                "MSE": round(mse, 4),
                "RMSE": round(rmse, 4),
                "R² Score": round(r2, 4)
            })

        results_df = pd.DataFrame(results_list).sort_values(by="R² Score", ascending=False).reset_index(drop=True)
        
        # Best model has highest R²
        self.best_model_name = results_df.iloc[0]["Model"]
        self.best_model = self.models[self.best_model_name]

        return results_df

    def predict(self, X: np.ndarray, model_name: str = None) -> np.ndarray:
        """
        Predicts sleep quality score using specified or best model.
        """
        selected_model = self.models.get(model_name) if model_name else self.best_model
        if selected_model is None:
            raise ValueError("No trained model available. Call train_and_evaluate() first.")

        preds = selected_model.predict(X)
        return np.clip(preds, 1.0, 10.0)

    def save_models(self, output_dir: str = str(MODELS_DIR)):
        """Saves trained regression models and metrics."""
        os.makedirs(output_dir, exist_ok=True)
        joblib.dump(self.models, os.path.join(output_dir, "regression_models.joblib"))
        joblib.dump(self.metrics, os.path.join(output_dir, "regression_metrics.joblib"))
        joblib.dump(self.best_model_name, os.path.join(output_dir, "best_regression_model_name.joblib"))

    def load_models(self, input_dir: str = str(MODELS_DIR)):
        """Loads trained regression models and metrics."""
        models_file = os.path.join(input_dir, "regression_models.joblib")
        metrics_file = os.path.join(input_dir, "regression_metrics.joblib")
        best_name_file = os.path.join(input_dir, "best_regression_model_name.joblib")
        
        if os.path.exists(models_file):
            self.models = joblib.load(models_file)
        if os.path.exists(metrics_file):
            self.metrics = joblib.load(metrics_file)
        if os.path.exists(best_name_file):
            self.best_model_name = joblib.load(best_name_file)
            self.best_model = self.models.get(self.best_model_name)
