"""Training-distribution support checks for individual model inputs."""
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DISORDER_CLASSES, RANDOM_STATE, TEST_SIZE


class TrainingSupportChecker:
    """Checks inputs against the training rows and categories used by the models."""

    _DERIVED_FIELDS = {"Pulse_Pressure", "Steps_Per_Activity_Min", "Quality of Sleep"}

    def __init__(
        self,
        cleaned_data: pd.DataFrame,
        data_preprocessor: Any
    ):
        if cleaned_data is None or cleaned_data.empty:
            raise ValueError("Cleaned training data is required for support checks.")

        self._data_preprocessor = data_preprocessor
        self._preprocessors = {
            "classification": data_preprocessor.classification_preprocessor,
            "regression": data_preprocessor.regression_preprocessor
        }
        self._training_frames = {
            "classification": self._get_training_frame(cleaned_data, "classification"),
            "regression": self._get_training_frame(cleaned_data, "regression")
        }

    @staticmethod
    def _get_training_frame(cleaned_data: pd.DataFrame, task: str) -> pd.DataFrame:
        if task == "classification":
            features = cleaned_data.drop(columns=["Sleep Disorder"])
            target = cleaned_data["Sleep Disorder"].map(
                {label: index for index, label in enumerate(DISORDER_CLASSES)}
            )
            training_frame, _, _, _ = train_test_split(
                features,
                target,
                test_size=TEST_SIZE,
                random_state=RANDOM_STATE,
                stratify=target
            )
        else:
            features = cleaned_data.drop(columns=["Quality of Sleep", "Sleep Disorder"])
            target = cleaned_data["Quality of Sleep"]
            training_frame, _, _, _ = train_test_split(
                features,
                target,
                test_size=TEST_SIZE,
                random_state=RANDOM_STATE
            )
        return training_frame

    @staticmethod
    def _feature_groups(preprocessor: Any) -> Tuple[List[str], List[str]]:
        numeric: List[str] = []
        categorical: List[str] = []
        for name, _, columns in preprocessor.transformers_:
            if name == "num":
                numeric = list(columns)
            elif name == "cat":
                categorical = list(columns)
        return numeric, categorical

    def assess(self, user_input: Dict[str, Any], task: str) -> Dict[str, Any]:
        """Return exact training-range/category exceptions without a confidence score."""
        if task not in self._preprocessors:
            raise ValueError(f"Unknown prediction task: {task}")
        if not isinstance(user_input, dict):
            raise TypeError("User input must be a dictionary.")

        preprocessor = self._preprocessors[task]
        if preprocessor is None:
            raise ValueError(f"The {task} preprocessor is not loaded.")
        training_frame = self._training_frames[task]
        numeric_fields, categorical_fields = self._feature_groups(preprocessor)
        expected_fields = list(preprocessor.feature_names_in_)
        required_fields = [
            field for field in expected_fields
            if field not in self._DERIVED_FIELDS
        ]

        issues: List[str] = []
        invalid_input = False
        has_blood_pressure = "Blood Pressure" in user_input

        for field in required_fields:
            if field in ("Systolic_BP", "Diastolic_BP") and has_blood_pressure:
                continue
            if field not in user_input or user_input[field] is None:
                issues.append(f"Missing required input: {field}.")
                invalid_input = True
                continue

        for field in numeric_fields:
            if field not in user_input or user_input[field] is None:
                continue
            value = user_input[field]
            if isinstance(value, bool):
                issues.append(f"{field} must be a finite number.")
                invalid_input = True
                continue
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                issues.append(f"{field} must be a finite number.")
                invalid_input = True
                continue
            if not np.isfinite(numeric_value):
                issues.append(f"{field} must be a finite number.")
                invalid_input = True

        if has_blood_pressure:
            parts = str(user_input["Blood Pressure"]).split("/")
            if len(parts) != 2:
                issues.append("Blood Pressure must use the format systolic/diastolic.")
                invalid_input = True
            else:
                try:
                    if not all(np.isfinite(float(part)) for part in parts):
                        raise ValueError
                except ValueError:
                    issues.append("Blood Pressure must contain finite numeric values.")
                    invalid_input = True

        if invalid_input:
            return {
                "supported": False,
                "status": "Invalid or incomplete input",
                "issues": issues,
                "ranges": {}
            }

        try:
            prepared = self._data_preprocessor.prepare_single_input(user_input).iloc[0]
        except (KeyError, TypeError, ValueError) as exc:
            return {
                "supported": False,
                "status": "Input could not be prepared",
                "issues": [f"Input preparation failed: {exc}"],
                "ranges": {}
            }

        ranges: Dict[str, Dict[str, float]] = {}
        for field in numeric_fields:
            if field not in prepared or field not in training_frame:
                issues.append(f"Required numeric model feature is unavailable: {field}.")
                continue
            value = float(prepared[field])
            training_values = pd.to_numeric(training_frame[field], errors="coerce").dropna()
            lower = float(training_values.min())
            upper = float(training_values.max())
            ranges[field] = {"minimum": lower, "maximum": upper}
            if value < lower or value > upper:
                issues.append(
                    f"{field} ({value:g}) is outside its observed model-training range "
                    f"[{lower:g}, {upper:g}]."
                )

        categorical_transformer = preprocessor.named_transformers_["cat"]
        for field, categories in zip(categorical_fields, categorical_transformer.categories_):
            if field not in prepared:
                issues.append(f"Required categorical model feature is unavailable: {field}.")
                continue
            if prepared[field] not in categories:
                issues.append(
                    f"{field} value {prepared[field]!r} was not observed during model training; "
                    "the one-hot encoder will ignore this category."
                )

        return {
            "supported": not issues,
            "status": (
                "Within observed training support"
                if not issues else "Outside observed training support"
            ),
            "issues": issues,
            "ranges": ranges
        }
