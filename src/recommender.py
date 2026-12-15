"""
Personalized Intervention and Recommendation Engine.
Synthesizes Disorder Classification, Sleep Quality Score, K-Means Persona,
and SHAP feature contributions into tailored lifestyle and clinical advice.
"""
from typing import Dict, Any, List


class PersonalizedSleepRecommender:
    """
    Translates multi-model predictions and SHAP root-cause drivers into
    actionable, individualized lifestyle interventions.
    """

    @staticmethod
    def generate_recommendations(
        disorder_class: str,
        disorder_proba: float,
        sleep_quality: float,
        cluster_persona: Dict[str, Any],
        shap_contributions: List[Dict[str, Any]],
        user_input: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Creates comprehensive personalized guidance.
        """
        recommendations = []
        action_plan = []
        urgency = "Standard"

        # 1. Disorder Specific Clinical Insight
        if disorder_class == "Sleep Apnea":
            urgency = "High Priority"
            recommendations.append(
                "**Clinical Consultation Advised**: Indications of Sleep Apnea risk detected. "
                "Consider scheduling a polysomnography (overnight sleep study) or consulting an ENT/pulmonologist."
            )
            action_plan.append("Evaluate sleeping posture (side-sleeping elevation) and avoid alcohol 3 hours prior to sleep.")
        elif disorder_class == "Insomnia":
            urgency = "Moderate Priority"
            recommendations.append(
                "**Sleep Latency Management**: Patterns suggest elevated insomnia vulnerability. "
                "Implement stimulus control therapy: keep bedroom strictly for sleep, avoid clock-watching."
            )
            action_plan.append("Maintain strict sleep restriction window and wind down without digital screens 45 mins prior to bed.")
        else:
            recommendations.append(
                "**Optimal Sleep Stability**: No acute disorder pattern detected. Focus on preserving restorative deep/REM sleep."
            )

        # 2. Physiological & Blood Pressure Advice
        sys_bp = float(user_input.get("Systolic_BP", 120))
        dia_bp = float(user_input.get("Diastolic_BP", 80))
        if sys_bp >= 130 or dia_bp >= 85:
            recommendations.append(
                f"**Cardiovascular Alert**: Elevated Blood Pressure ({int(sys_bp)}/{int(dia_bp)} mmHg) directly strains sleep architecture. "
                "Reduce dietary sodium and engage in daily aerobic walking."
            )
            action_plan.append("Log morning resting blood pressure 3 times a week.")

        # 3. Stress Level Interventions
        stress = float(user_input.get("Stress Level", 5))
        if stress >= 7:
            recommendations.append(
                "**Cortisol Modulation**: High perceived stress is depressing slow-wave sleep. "
                "Incorporate 10 minutes of non-sleep deep rest (NSDR) or physiological sigh breathing before bed."
            )
            action_plan.append("Practice 4-7-8 box breathing or journaling to offload cognitive strain before sleep.")

        # 4. Activity & Step Goals
        steps = float(user_input.get("Daily Steps", 6000))
        activity = float(user_input.get("Physical Activity Level", 45))
        if steps < 6000 or activity < 30:
            recommendations.append(
                "**Adenosine Drive (Sleep Pressure)**: Low physical exertion reduces sleep depth. "
                f"Aim to elevate daily steps from {int(steps):,} to at least 8,500 steps."
            )
            action_plan.append("Take a brisk 20-minute walk after lunch or early evening.")

        # 5. Cohort Persona Insights
        cohort_advice = cluster_persona.get("recommendation", "")
        if cohort_advice:
            recommendations.append(f"**Cohort Profile Strategy**: {cohort_advice}")

        # Summary Metrics
        return {
            "urgency": urgency,
            "overall_status": f"{disorder_class} Risk ({disorder_proba * 100:.1f}%) | Quality: {sleep_quality:.1f}/10",
            "key_recommendations": recommendations,
            "action_checklist": action_plan,
            "cohort_persona": cluster_persona.get("title", "Standard Sleeper"),
            "target_sleep_window": f"{max(7.0, round(float(user_input.get('Sleep Duration', 7)) + 0.5, 1))} Hours / Night"
        }
