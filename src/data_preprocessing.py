"""
Data Preprocessing Pipeline for Personalized Sleep Forecasting.
Implements data cleaning, missing value imputation, feature engineering,
categorical encoding, feature scaling, and SMOTE class balancing.
"""
import os
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional

try:
    from imblearn.over_sampling import SMOTE
    IMBLEARN_AVAILABLE = True
except ImportError:
    IMBLEARN_AVAILABLE = False

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer

from src.config import (
    RAW_DATA_PATH,
    CLEANED_DATA_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    DISORDER_CLASSES
)


class SleepDataPreprocessor:
    """
    Handles end-to-end data preparation including cleaning, feature engineering,
    transformations, scaling, and train-test splits with SMOTE balancing.
    """

    def __init__(self, raw_data_path: str = str(RAW_DATA_PATH)):
        self.raw_data_path = raw_data_path
        self.df: Optional[pd.DataFrame] = None
        self.cleaned_df: Optional[pd.DataFrame] = None
        
        # Encoders & Scalers
        self.classification_preprocessor: Optional[ColumnTransformer] = None
        self.regression_preprocessor: Optional[ColumnTransformer] = None
        self.clustering_scaler: Optional[StandardScaler] = None
        self.disorder_label_encoder = LabelEncoder()
        
        # Mappings
        self.disorder_mapping = {
            "None": "No Disorder",
            "none": "No Disorder",
            "No Disorder": "No Disorder",
            "Insomnia": "Insomnia",
            "Sleep Apnea": "Sleep Apnea"
        }
        
    def load_data(self) -> pd.DataFrame:
        """Loads raw dataset from CSV."""
        if not os.path.exists(self.raw_data_path):
            raise FileNotFoundError(f"Raw data file not found at: {self.raw_data_path}")
        self.df = pd.read_csv(self.raw_data_path)
        return self.df

    def clean_and_engineer(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Cleans raw data and engineers new physiological and behavioral features.
        - Fixes BMI Category labels ('Normal Weight' -> 'Normal')
        - Splits 'Blood Pressure' into 'Systolic_BP' and 'Diastolic_BP'
        - Computes 'Pulse_Pressure' (Systolic - Diastolic)
        - Computes 'Sleep_To_Activity_Ratio'
        - Imputes missing Sleep Disorder with 'No Disorder'
        """
        if df is None:
            if self.df is None:
                self.load_data()
            df = self.df.copy()
        else:
            df = df.copy()

        # 1. Clean column names
        df.columns = [c.strip() for c in df.columns]

        # 2. Drop Person ID if present
        if "Person ID" in df.columns:
            df = df.drop(columns=["Person ID"])

        # 3. Clean Target Disorder label (NaN or 'None' -> 'No Disorder')
        if "Sleep Disorder" in df.columns:
            df["Sleep Disorder"] = df["Sleep Disorder"].fillna("No Disorder")
            df["Sleep Disorder"] = df["Sleep Disorder"].replace({
                "None": "No Disorder",
                "none": "No Disorder"
            })
            # Ensure only standard classes
            df["Sleep Disorder"] = df["Sleep Disorder"].apply(
                lambda x: x if x in DISORDER_CLASSES else "No Disorder"
            )

        # 4. Standardize BMI Category
        if "BMI Category" in df.columns:
            df["BMI Category"] = df["BMI Category"].replace({
                "Normal Weight": "Normal"
            })

        # 5. Split Blood Pressure into Systolic and Diastolic
        if "Blood Pressure" in df.columns:
            bp_split = df["Blood Pressure"].astype(str).str.split("/", expand=True)
            df["Systolic_BP"] = pd.to_numeric(bp_split[0], errors="coerce").fillna(120).astype(int)
            df["Diastolic_BP"] = pd.to_numeric(bp_split[1], errors="coerce").fillna(80).astype(int)
            df = df.drop(columns=["Blood Pressure"])
        else:
            if "Systolic_BP" not in df.columns:
                df["Systolic_BP"] = 120
            if "Diastolic_BP" not in df.columns:
                df["Diastolic_BP"] = 80

        # 6. Feature Engineering
        # Pulse Pressure = Systolic - Diastolic (vascular stiffness indicator)
        df["Pulse_Pressure"] = df["Systolic_BP"] - df["Diastolic_BP"]
        
        # Activity to steps factor
        df["Steps_Per_Activity_Min"] = (df["Daily Steps"] / (df["Physical Activity Level"] + 1e-5)).round(1)

        # Ensure correct data types
        numeric_cols = [
            "Age", "Sleep Duration", "Quality of Sleep", "Physical Activity Level",
            "Stress Level", "Heart Rate", "Daily Steps", "Systolic_BP",
            "Diastolic_BP", "Pulse_Pressure", "Steps_Per_Activity_Min"
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Keep all dataset instances (374 records)
        self.cleaned_df = df.reset_index(drop=True)
        return df

    def save_cleaned_data(self, output_path: str = str(CLEANED_DATA_PATH)):
        """Saves cleaned DataFrame to CSV."""
        if self.cleaned_df is None:
            self.clean_and_engineer()
        self.cleaned_df.to_csv(output_path, index=False)

    def get_classification_data(
        self,
        use_smote: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list, LabelEncoder]:
        """
        Prepares training and testing sets for Sleep Disorder Multi-Class Classification.
        Predicts: 'No Disorder' (0), 'Insomnia' (1), 'Sleep Apnea' (2)
        Input features: All demographic, physiological, and lifestyle metrics.
        """
        if self.cleaned_df is None:
            self.clean_and_engineer()
            
        df = self.cleaned_df.copy()
        
        # Target
        y_raw = df["Sleep Disorder"]
        self.disorder_label_encoder.fit(DISORDER_CLASSES)
        y = self.disorder_label_encoder.transform(y_raw)

        # Features (exclude target)
        X_df = df.drop(columns=["Sleep Disorder"])
        
        num_features = [
            "Age", "Sleep Duration", "Quality of Sleep", "Physical Activity Level",
            "Stress Level", "Heart Rate", "Daily Steps", "Systolic_BP",
            "Diastolic_BP", "Pulse_Pressure", "Steps_Per_Activity_Min"
        ]
        cat_features = ["Gender", "Occupation", "BMI Category"]

        # Build Transformer
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_features),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features)
            ]
        )
        
        # Split first to prevent data leakage
        X_train_df, X_test_df, y_train, y_test = train_test_split(
            X_df, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        
        # Fit-transform
        X_train = preprocessor.fit_transform(X_train_df)
        X_test = preprocessor.transform(X_test_df)
        
        self.classification_preprocessor = preprocessor
        
        # Feature names
        cat_names = preprocessor.named_transformers_["cat"].get_feature_names_out(cat_features).tolist()
        feature_names = num_features + cat_names
        
        # SMOTE Balancing on Training Set Only
        if use_smote:
            if IMBLEARN_AVAILABLE:
                smote = SMOTE(random_state=RANDOM_STATE)
                X_train, y_train = smote.fit_resample(X_train, y_train)
            else:
                # Fallback manual balancing if imblearn is absent
                X_train, y_train = self._manual_resample(X_train, y_train)

        return X_train, X_test, y_train, y_test, feature_names, self.disorder_label_encoder

    def get_regression_data(
        self
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]:
        """
        Prepares training and testing sets for Sleep Quality Score Regression.
        Predicts: 'Quality of Sleep' (continuous rating 1 - 10)
        Features exclude 'Quality of Sleep' and 'Sleep Disorder' to prevent leakage.
        """
        if self.cleaned_df is None:
            self.clean_and_engineer()
            
        df = self.cleaned_df.copy()
        
        y = df["Quality of Sleep"].values
        X_df = df.drop(columns=["Quality of Sleep", "Sleep Disorder"])
        
        num_features = [
            "Age", "Sleep Duration", "Physical Activity Level",
            "Stress Level", "Heart Rate", "Daily Steps", "Systolic_BP",
            "Diastolic_BP", "Pulse_Pressure", "Steps_Per_Activity_Min"
        ]
        cat_features = ["Gender", "Occupation", "BMI Category"]
        
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_features),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features)
            ]
        )
        
        X_train_df, X_test_df, y_train, y_test = train_test_split(
            X_df, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        
        X_train = preprocessor.fit_transform(X_train_df)
        X_test = preprocessor.transform(X_test_df)
        
        self.regression_preprocessor = preprocessor
        
        cat_names = preprocessor.named_transformers_["cat"].get_feature_names_out(cat_features).tolist()
        feature_names = num_features + cat_names
        
        return X_train, X_test, y_train, y_test, feature_names

    def get_clustering_data(self) -> Tuple[np.ndarray, pd.DataFrame, list]:
        """
        Prepares normalized features for K-Means User Profiling.
        """
        if self.cleaned_df is None:
            self.clean_and_engineer()
            
        df = self.cleaned_df.copy()
        clustering_features = [
            "Age", "Sleep Duration", "Physical Activity Level",
            "Stress Level", "Heart Rate", "Daily Steps", "Systolic_BP", "Diastolic_BP"
        ]
        
        X_cluster = df[clustering_features].values
        self.clustering_scaler = StandardScaler()
        X_scaled = self.clustering_scaler.fit_transform(X_cluster)
        
        return X_scaled, df, clustering_features

    def transform_single_input(
        self,
        user_input: Dict[str, Any],
        task: str = "classification"
    ) -> np.ndarray:
        """
        Transforms a single user dictionary into the model-ready feature vector.
        """
        input_df = self.prepare_single_input(user_input)

        if task == "classification":
            if self.classification_preprocessor is None:
                raise ValueError("Classification preprocessor is not fitted yet.")
            return self.classification_preprocessor.transform(input_df)
        elif task == "regression":
            if self.regression_preprocessor is None:
                raise ValueError("Regression preprocessor is not fitted yet.")
            clean_reg_df = input_df.copy()
            if "Quality of Sleep" in clean_reg_df.columns:
                clean_reg_df = clean_reg_df.drop(columns=["Quality of Sleep"])
            if "Sleep Disorder" in clean_reg_df.columns:
                clean_reg_df = clean_reg_df.drop(columns=["Sleep Disorder"])
            return self.regression_preprocessor.transform(clean_reg_df)
        elif task == "clustering":
            if self.clustering_scaler is None:
                raise ValueError("Clustering scaler is not fitted yet.")
            clustering_cols = [
                "Age", "Sleep Duration", "Physical Activity Level",
                "Stress Level", "Heart Rate", "Daily Steps", "Systolic_BP", "Diastolic_BP"
            ]
            return self.clustering_scaler.transform(input_df[clustering_cols].values)
        else:
            raise ValueError(f"Unknown task: {task}")

    def prepare_single_input(self, user_input: Dict[str, Any]) -> pd.DataFrame:
        """Applies the shared single-record feature engineering used at inference."""
        input_df = pd.DataFrame([user_input])

        if "BMI Category" in input_df.columns:
            input_df["BMI Category"] = input_df["BMI Category"].replace({"Normal Weight": "Normal"})

        if "Blood Pressure" in input_df.columns and "Systolic_BP" not in input_df.columns:
            bp_split = str(input_df["Blood Pressure"].iloc[0]).split("/")
            input_df["Systolic_BP"] = int(bp_split[0]) if len(bp_split) > 0 else 120
            input_df["Diastolic_BP"] = int(bp_split[1]) if len(bp_split) > 1 else 80

        if "Pulse_Pressure" not in input_df.columns:
            input_df["Pulse_Pressure"] = input_df["Systolic_BP"] - input_df["Diastolic_BP"]

        if "Steps_Per_Activity_Min" not in input_df.columns:
            act = float(input_df.get("Physical Activity Level", [60])[0])
            steps = float(input_df.get("Daily Steps", [6000])[0])
            input_df["Steps_Per_Activity_Min"] = round(steps / (act + 1e-5), 1)

        if "Quality of Sleep" not in input_df.columns:
            sleep_d = float(input_df.get("Sleep Duration", [7.0])[0])
            stress_l = float(input_df.get("Stress Level", [5.0])[0])
            estimated_q = max(1.0, min(10.0, (sleep_d * 1.1) - (stress_l * 0.3) + 1.0))
            input_df["Quality of Sleep"] = round(estimated_q, 1)

        return input_df

    def _manual_resample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Simple random oversampling fallback if SMOTE is not installed."""
        unique_classes, counts = np.unique(y, return_counts=True)
        max_count = np.max(counts)
        X_resampled_list = [X]
        y_resampled_list = [y]
        
        for cls, count in zip(unique_classes, counts):
            if count < max_count:
                diff = max_count - count
                idx = np.where(y == cls)[0]
                random_sample_idx = np.random.choice(idx, size=diff, replace=True)
                X_resampled_list.append(X[random_sample_idx])
                y_resampled_list.append(y[random_sample_idx])
                
        return np.vstack(X_resampled_list), np.concatenate(y_resampled_list)

    def save_preprocessors(self, output_dir: str = str(MODELS_DIR)):
        """Persists fitted preprocessors for inference."""
        os.makedirs(output_dir, exist_ok=True)
        if self.classification_preprocessor is not None:
            joblib.dump(self.classification_preprocessor, os.path.join(output_dir, "classification_preprocessor.joblib"))
        if self.regression_preprocessor is not None:
            joblib.dump(self.regression_preprocessor, os.path.join(output_dir, "regression_preprocessor.joblib"))
        if self.clustering_scaler is not None:
            joblib.dump(self.clustering_scaler, os.path.join(output_dir, "clustering_scaler.joblib"))
        joblib.dump(self.disorder_label_encoder, os.path.join(output_dir, "disorder_label_encoder.joblib"))

    def load_preprocessors(self, input_dir: str = str(MODELS_DIR)):
        """Loads fitted preprocessors from disk."""
        clf_path = os.path.join(input_dir, "classification_preprocessor.joblib")
        reg_path = os.path.join(input_dir, "regression_preprocessor.joblib")
        clt_path = os.path.join(input_dir, "clustering_scaler.joblib")
        enc_path = os.path.join(input_dir, "disorder_label_encoder.joblib")
        
        if os.path.exists(clf_path):
            self.classification_preprocessor = joblib.load(clf_path)
        if os.path.exists(reg_path):
            self.regression_preprocessor = joblib.load(reg_path)
        if os.path.exists(clt_path):
            self.clustering_scaler = joblib.load(clt_path)
        if os.path.exists(enc_path):
            self.disorder_label_encoder = joblib.load(enc_path)
