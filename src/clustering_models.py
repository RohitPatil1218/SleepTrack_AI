"""
Clustering and User Profiling Module for Sleep & Lifestyle Analysis.
Implements K-Means Clustering, Silhouette Score evaluation, Elbow analysis,
and automated cohort persona generation.
"""
import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from src.config import RANDOM_STATE, MODELS_DIR, DEFAULT_K_CLUSTERS


class UserLifestyleProfiler:
    """
    Groups individuals into latent lifestyle cohorts using K-Means clustering.
    Provides silhouette evaluation, persona profiles, and cluster assignment.
    """

    def __init__(self, n_clusters: int = DEFAULT_K_CLUSTERS):
        self.n_clusters = n_clusters
        self.kmeans: KMeans = KMeans(
            n_clusters=n_clusters,
            init="k-means++",
            n_init=10,
            max_iter=300,
            random_state=RANDOM_STATE
        )
        self.silhouette_avg: float = 0.0
        self.elbow_scores: Dict[int, float] = {}
        self.silhouette_scores: Dict[int, float] = {}
        self.cluster_personas: Dict[int, Dict[str, Any]] = {}
        self.cluster_means: pd.DataFrame = pd.DataFrame()
        self.feature_names: List[str] = []

    def fit_and_evaluate(
        self,
        X_scaled: np.ndarray,
        df_raw: pd.DataFrame,
        feature_names: List[str]
    ) -> Dict[str, Any]:
        """
        Runs Elbow analysis across k=2..7, fits K-Means at self.n_clusters,
        calculates silhouette score, and interprets cluster profiles.
        """
        self.feature_names = feature_names

        # 1. Elbow analysis & Silhouette exploration
        for k in range(2, 8):
            km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
            labels = km.fit_predict(X_scaled)
            self.elbow_scores[k] = float(km.inertia_)
            self.silhouette_scores[k] = float(silhouette_score(X_scaled, labels))

        # 2. Fit final KMeans
        self.kmeans.fit(X_scaled)
        labels = self.kmeans.labels_
        self.silhouette_avg = float(silhouette_score(X_scaled, labels))

        # 3. Attach labels to original dataset for profiling
        df_with_clusters = df_raw.copy()
        df_with_clusters["Cluster"] = labels

        # 4. Calculate centroid characteristics in original scale
        self.cluster_means = df_with_clusters.groupby("Cluster")[feature_names].mean()

        # 5. Build persona descriptions based on mean values
        for c in range(self.n_clusters):
            c_data = self.cluster_means.loc[c]
            
            sleep_dur = c_data["Sleep Duration"]
            stress = c_data["Stress Level"]
            steps = c_data["Daily Steps"]
            hr = c_data["Heart Rate"]
            bp_sys = c_data["Systolic_BP"]

            if stress >= 6.5 and sleep_dur <= 6.5:
                persona_title = "High-Stress Sleep-Deprived Cohort"
                risk_level = "High"
                recommendation = "Prioritize stress-reduction practices (mindfulness, scheduled breaks) and expand sleep window."
            elif sleep_dur >= 7.5 and stress <= 4.5:
                persona_title = "Optimal Healthy Sleepers"
                risk_level = "Low"
                recommendation = "Maintain consistent circadian rhythms and current active lifestyle routines."
            else:
                persona_title = "Sedentary / Moderate-Tension Cohort"
                risk_level = "Moderate"
                recommendation = "Incorporate moderate daily cardio or step goals (8,000+ steps) to deepen sleep stages."

            self.cluster_personas[c] = {
                "title": persona_title,
                "risk_level": risk_level,
                "recommendation": recommendation,
                "summary": (
                    f"Cluster {c} averages {sleep_dur:.1f} hrs sleep, {stress:.1f}/10 stress level, "
                    f"{steps:,.0f} daily steps, and resting heart rate {hr:.0f} bpm."
                ),
                "means": c_data.to_dict()
            }

        return {
            "silhouette_avg": self.silhouette_avg,
            "elbow_scores": self.elbow_scores,
            "silhouette_scores": self.silhouette_scores,
            "personas": self.cluster_personas
        }

    def predict_cluster(self, X_scaled_single: np.ndarray) -> Tuple[int, Dict[str, Any]]:
        """
        Assigns a single user vector to the nearest cluster centroid
        and returns persona metadata.
        """
        cluster_id = int(self.kmeans.predict(X_scaled_single)[0])
        persona = self.cluster_personas.get(cluster_id, {
            "title": f"Cohort {cluster_id}",
            "risk_level": "Moderate",
            "recommendation": "Maintain balanced habits.",
            "summary": "Standard cluster member.",
            "means": {}
        })
        return cluster_id, persona

    def save_model(self, output_dir: str = str(MODELS_DIR)):
        """Saves fitted clustering model and persona metadata."""
        os.makedirs(output_dir, exist_ok=True)
        joblib.dump(self.kmeans, os.path.join(output_dir, "kmeans_model.joblib"))
        joblib.dump(self.cluster_personas, os.path.join(output_dir, "cluster_personas.joblib"))
        joblib.dump(self.cluster_means, os.path.join(output_dir, "cluster_means.joblib"))
        joblib.dump({
            "silhouette_avg": self.silhouette_avg,
            "elbow_scores": self.elbow_scores,
            "silhouette_scores": self.silhouette_scores
        }, os.path.join(output_dir, "clustering_metrics.joblib"))

    def load_model(self, input_dir: str = str(MODELS_DIR)):
        """Loads fitted clustering model from disk."""
        km_file = os.path.join(input_dir, "kmeans_model.joblib")
        personas_file = os.path.join(input_dir, "cluster_personas.joblib")
        means_file = os.path.join(input_dir, "cluster_means.joblib")
        metrics_file = os.path.join(input_dir, "clustering_metrics.joblib")

        if os.path.exists(km_file):
            self.kmeans = joblib.load(km_file)
        if os.path.exists(personas_file):
            self.cluster_personas = joblib.load(personas_file)
        if os.path.exists(means_file):
            self.cluster_means = joblib.load(means_file)
        if os.path.exists(metrics_file):
            metrics = joblib.load(metrics_file)
            self.silhouette_avg = metrics.get("silhouette_avg", 0.0)
            self.elbow_scores = metrics.get("elbow_scores", {})
            self.silhouette_scores = metrics.get("silhouette_scores", {})
