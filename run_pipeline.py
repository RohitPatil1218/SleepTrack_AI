"""
Main Execution Script for Personalized Sleep Forecasting Pipeline.
Run this script to train all models, benchmark performance, fit SHAP explainers,
and verify end-to-end individual prediction.

Usage:
    python run_pipeline.py
"""
import sys
import os
import json
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import SleepForecastingPipeline
from src.config import PROJECT_METADATA


def main():
    print("\n" + "=" * 75)
    print(f" {PROJECT_METADATA['title'].upper()}")
    print(f" {PROJECT_METADATA['subtitle']}")
    print("=" * 75 + "\n")

    pipeline = SleepForecastingPipeline()
    results = pipeline.run_training_pipeline(save_artifacts=True)

    print("\n" + "-" * 75)
    print("DEMONSTRATION: PERSONALIZED INDIVIDUAL INFERENCE & SHAP EXPLANATION")
    print("-" * 75)

    # Sample user profile (e.g. 35-year-old Engineer with elevated stress and moderate sleep)
    sample_user = {
        "Gender": "Male",
        "Age": 35,
        "Occupation": "Software Engineer",
        "Sleep Duration": 6.2,
        "Physical Activity Level": 45,
        "Stress Level": 7,
        "BMI Category": "Overweight",
        "Systolic_BP": 132,
        "Diastolic_BP": 86,
        "Heart Rate": 78,
        "Daily Steps": 5200
    }

    print("\n[Input User Profile]:")
    for k, v in sample_user.items():
        print(f"  {k:25}: {v}")

    print("\n[Generating Personalized Sleep Health Forecast]...")
    prediction_output = pipeline.predict_personalized(sample_user)

    print("\n1. SLEEP DISORDER CLASSIFICATION:")
    clf = prediction_output["disorder_classification"]
    print(f"   Predicted Class  : {clf['predicted_class']}")
    print(f"   Top Model Output : {clf['confidence'] * 100:.2f}% (uncalibrated)")
    print(f"   Raw Class Outputs: {json.dumps(clf['probabilities'], indent=6)}")
    print(f"   Best Model Used  : {clf['best_model_used']}")

    print("\n2. SLEEP QUALITY REGRESSION:")
    reg = prediction_output["sleep_quality_regression"]
    print(f"   Predicted Score  : {reg['predicted_score']} / 10")
    print(f"   Best Model Used  : {reg['best_model_used']}")

    print("\n3. LIFESTYLE COHORT PROFILING (K-MEANS):")
    prof = prediction_output["lifestyle_profiling"]
    print(f"   Cluster Assigned : Cohort #{prof['cluster_id']} - {prof['persona_title']}")
    print(f"   Cohort Risk Level: {prof['risk_level']}")
    print(f"   Cohort Summary   : {prof['summary']}")

    print("\n4. PERSONALIZED SHAP ROOT-CAUSE EXPLANATION:")
    shap_info = prediction_output["shap_explainability"]
    print("   Disorder Risk Factors (Top Drivers):")
    for narrative in shap_info["classification_narratives"]:
        print(f"   {narrative}")
    print("   Sleep Quality Contributors:")
    for narrative in shap_info["regression_narratives"]:
        print(f"   {narrative}")

    print("\n5. TAILORED CLINICAL & LIFESTYLE INTERVENTIONS:")
    rec = prediction_output["personalized_interventions"]
    print(f"   Action Priority  : {rec['urgency']}")
    print(f"   Target Sleep Goal: {rec['target_sleep_window']}")
    print("   Key Strategies:")
    for strat in rec["key_recommendations"]:
        print(f"   • {strat}")
    print("   Action Checklist:")
    for chk in rec["action_checklist"]:
        print(f"   [ ] {chk}")

    print("\n" + "=" * 75)
    print(" PIPELINE EXECUTION & VERIFICATION COMPLETE SUCCESSFULLY!")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
