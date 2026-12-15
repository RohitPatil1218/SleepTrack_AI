"""
Personalized Sleep Forecasting Using Multi-Model Machine Learning
Interactive Clinical & Personal Sleep Health Dashboard (Streamlit Web Application)
Role-Based Access Control: Authentication, Separate User Portal & Separate Admin Portal
"""
import sys
import os
from copy import deepcopy
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from src.pipeline import SleepForecastingPipeline
from src.config import PROJECT_METADATA, DISORDER_CLASSES
from src.explainability import SHAP_AVAILABLE
from src.reliability import TrainingSupportChecker

# Page Configuration
st.set_page_config(
    page_title="Personalized Sleep Forecasting Platform",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #1E3A8A;
        margin-bottom: 0px;
    }
    .sub-title {
        font-size: 1.0rem;
        color: #4B5563;
        margin-bottom: 15px;
    }
    .portal-banner-user {
        background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%);
        border: 1px solid #BFDBFE;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 20px;
    }
    .portal-banner-admin {
        background: linear-gradient(135deg, #FEF3C7 0%, #FDE68A 100%);
        border: 1px solid #FCD34D;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 20px;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .status-badge {
        font-size: 1.15rem;
        font-weight: 700;
        padding: 6px 14px;
        border-radius: 6px;
        display: inline-block;
    }
    .badge-none { background-color: #D1FAE5; color: #065F46; }
    .badge-insomnia { background-color: #FEF3C7; color: #92400E; }
    .badge-apnea { background-color: #FEE2E2; color: #991B1B; }
    .alert-danger-box {
        background-color: #FEF2F2;
        border-left: 5px solid #EF4444;
        border-radius: 6px;
        padding: 12px 18px;
        margin-bottom: 16px;
        color: #991B1B;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_pipeline():
    """Initializes or loads cached trained pipeline."""
    pipe = SleepForecastingPipeline()
    if not pipe.load_artifacts():
        pipe.run_training_pipeline(save_artifacts=True)
    return pipe


pipeline = get_pipeline()


@st.cache_resource
def get_training_support_checker():
    """Builds training-only range references without fitting or changing models."""
    if pipeline.preprocessor.cleaned_df is None:
        raw_data = pipeline.preprocessor.load_data()
        pipeline.preprocessor.clean_and_engineer(raw_data)
    return TrainingSupportChecker(
        cleaned_data=pipeline.preprocessor.cleaned_df,
        data_preprocessor=pipeline.preprocessor
    )


def reset_simulator(widget_prefix, baseline):
    for field, value in baseline.items():
        widget_key = f"{widget_prefix}_{field}"
        if widget_key in st.session_state:
            st.session_state[widget_key] = value
    st.session_state[f"{widget_prefix}_name"] = "Scenario 1"


# Session State Initialization
if "user" not in st.session_state:
    st.session_state.user = None


# Helper logout function
def do_logout():
    st.session_state.user = None
    st.rerun()


# =========================================================================
# 1. AUTHENTICATION & LOGIN SCREEN (WHEN NOT LOGGED IN)
# =========================================================================
if st.session_state.user is None:
    st.markdown('<div class="main-title">🌙 Personalized Sleep Health Platform</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Multi-Model Machine Learning, Longitudinal Health Analytics & Explainability</div>', unsafe_allow_html=True)
    st.markdown("---")

    col_center1, col_center2, col_center3 = st.columns([1, 2, 1])

    with col_center2:
        st.subheader("🔐 Sign In to Your Portal")
        st.caption("Access role-specific features: Patient Personal Forecast & Tracking or Clinical Administration.")

        # Quick Demo Logins Box
        st.info("⚡ **Quick Demo One-Click Logins:**\nClick any button below to instantly sign in:")
        btn_c1, btn_c2, btn_c3 = st.columns(3)
        with btn_c1:
            if st.button("👤 Alex Morgan\n(Patient)", use_container_width=True):
                user = pipeline.db_manager.authenticate_user("alex", "alex123")
                if user:
                    st.session_state.user = user
                    st.rerun()
        with btn_c2:
            if st.button("🩺 Elena Rostova\n(Patient - Nurse)", use_container_width=True):
                user = pipeline.db_manager.authenticate_user("elena", "elena123")
                if user:
                    st.session_state.user = user
                    st.rerun()
        with btn_c3:
            if st.button("🛡️ Dr. Sarah Admin\n(Clinical Admin)", use_container_width=True, type="primary"):
                user = pipeline.db_manager.authenticate_user("admin", "admin123")
                if user:
                    st.session_state.user = user
                    st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)

        # Standard Credentials Form
        with st.form("login_form"):
            login_user = st.text_input("Username", value="alex")
            login_pass = st.text_input("Password", type="password", value="alex123")
            submitted = st.form_submit_button("Sign In", use_container_width=True, type="primary")

            if submitted:
                user = pipeline.db_manager.authenticate_user(login_user.strip(), login_pass.strip())
                if user:
                    st.session_state.user = user
                    st.success(f"Welcome back, {user['full_name']}!")
                    st.rerun()
                else:
                    st.error("Invalid username or password. Please try again.")

        # Registration Expander
        with st.expander("📝 Need an account? Register New Patient Profile"):
            with st.form("reg_form"):
                reg_name = st.text_input("Full Name", placeholder="e.g. Michael Scott")
                reg_u = st.text_input("Choose Username", placeholder="e.g. michael")
                reg_p = st.text_input("Choose Password", type="password")
                reg_gen = st.selectbox("Gender", ["Male", "Female"])
                reg_age = st.number_input("Age", min_value=18, max_value=85, value=30)
                reg_occ = st.selectbox("Occupation", [
                    "Software Engineer", "Doctor", "Nurse", "Teacher", "Engineer",
                    "Lawyer", "Salesperson", "Accountant", "Scientist", "Manager"
                ])
                reg_submit = st.form_submit_button("Register & Sign In", use_container_width=True)

                if reg_submit:
                    if not reg_name or not reg_u or not reg_p:
                        st.error("Please fill in all registration fields.")
                    else:
                        ok, msg = pipeline.db_manager.register_user(
                            username=reg_u, password=reg_p, full_name=reg_name,
                            role="user", gender=reg_gen, age=int(reg_age), occupation=reg_occ
                        )
                        if ok:
                            user = pipeline.db_manager.authenticate_user(reg_u, reg_p)
                            st.session_state.user = user
                            st.success("Account created successfully!")
                            st.rerun()
                        else:
                            st.error(msg)

    st.stop()


# Current Logged-in User
user = st.session_state.user
is_admin = (user.get("role") == "admin")

# =========================================================================
# TOP NAVIGATION HEADER & LOGOUT
# =========================================================================
head_c1, head_c2 = st.columns([4, 1])

with head_c1:
    if is_admin:
        st.markdown(f"""
        <div class="portal-banner-admin">
            <h3 style="color: #92400E; margin:0;">🛡️ Clinical Administration Portal</h3>
            <p style="color: #78350F; margin:0; font-size:0.9rem;">Logged in as: <strong>{user['full_name']}</strong> ({user['role'].upper()}) | Population Health Surveillance & ML Benchmarking</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="portal-banner-user">
            <h3 style="color: #1E3A8A; margin:0;">👤 Patient Health Portal: {user['full_name']}</h3>
            <p style="color: #1E40AF; margin:0; font-size:0.9rem;">Occupation: <strong>{user.get('occupation', 'Professional')}</strong> | Age: <strong>{user.get('age', 30)}</strong> | Personalized Sleep Health Tracking</p>
        </div>
        """, unsafe_allow_html=True)

with head_c2:
    st.write("")
    if st.button("🚪 Sign Out", use_container_width=True):
        do_logout()


# =========================================================================
# 2. SEPARATE USER / PATIENT PORTAL
# =========================================================================
if not is_admin:
    u_tab1, u_tab2, u_tab3, u_tab4, u_tab5 = st.tabs([
        "🔮 My Sleep Forecast & SHAP",
        "📈 My Daily Sleep Analytics",
        "📋 My Daily Records Log",
        "🧪 Sleep What-If Simulator",
        "🛡️ Prediction Reliability"
    ])

    # ---------------- USER TAB 1: PREDICTOR & SHAP ----------------
    with u_tab1:
        st.subheader(f"Individual Sleep Forecast for {user['full_name']}")
        st.caption("Enter your daily habits and vitals below to generate predictions across all 5 modules and log to your health history.")

        col_inp, col_out = st.columns([1.1, 1.9])

        with col_inp:
            st.markdown("#### ⚙️ Today's Daily Metrics")
            with st.form("user_entry_form"):
                u_sleep = st.slider("Sleep Duration (hours)", 3.5, 11.0, 6.5, step=0.1)
                u_stress = st.slider("Perceived Stress Level (1-10)", 1, 10, 6)
                u_act = st.slider("Physical Activity (min/day)", 10, 150, 45, step=5)
                u_steps = st.slider("Daily Steps", 1000, 20000, 6500, step=500)
                u_bmi = st.selectbox("BMI Category", ["Normal", "Overweight", "Obese"], index=1)
                
                c_bp1, c_bp2 = st.columns(2)
                with c_bp1:
                    u_sys = st.number_input("Systolic BP", 85, 200, 128)
                with c_bp2:
                    u_dia = st.number_input("Diastolic BP", 50, 130, 84)
                u_hr = st.slider("Resting Heart Rate (bpm)", 50, 120, 74)

                submit_forecast = st.form_submit_button("🚀 Run Forecast & Log Entry", use_container_width=True, type="primary")

            user_query = {
                "user_name": user["full_name"],
                "Gender": user.get("gender", "Male"),
                "Age": user.get("age", 32),
                "Occupation": user.get("occupation", "Software Engineer"),
                "Sleep Duration": u_sleep,
                "Physical Activity Level": u_act,
                "Stress Level": u_stress,
                "BMI Category": u_bmi,
                "Systolic_BP": u_sys,
                "Diastolic_BP": u_dia,
                "Heart Rate": u_hr,
                "Daily Steps": u_steps
            }

            if submit_forecast:
                forecast = pipeline.predict_personalized(user_query, save_to_db=True, user_name=user["full_name"])
                st.session_state[f"last_forecast_{user['username']}"] = forecast
                st.success(f"Forecast generated and logged to database for {user['full_name']}!")
            else:
                forecast = st.session_state.get(f"last_forecast_{user['username']}")
                if forecast is None:
                    forecast = pipeline.predict_personalized(user_query, save_to_db=False)

        with col_out:
            clf = forecast["disorder_classification"]
            reg = forecast["sleep_quality_regression"]
            clt = forecast["lifestyle_profiling"]
            rec = forecast["personalized_interventions"]
            shap_info = forecast["shap_explainability"]
            attribution_methods = shap_info.get("methods", {})

            # Top KPI metrics
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.caption("Module 1: Sleep Disorder")
                disorder = clf["predicted_class"]
                badge_class = "badge-none" if disorder == "No Disorder" else ("badge-insomnia" if disorder == "Insomnia" else "badge-apnea")
                st.markdown(f'<div class="status-badge {badge_class}">{disorder}</div>', unsafe_allow_html=True)
                st.metric("Predicted-class model score", f"{clf['confidence']*100:.1f}%")
                st.caption("Uncalibrated model output; not the probability that this prediction is correct.")
                st.markdown('</div>', unsafe_allow_html=True)

            with m2:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.caption("Module 2: Sleep Quality")
                st.markdown(f'<div class="status-badge" style="background:#EFF6FF; color:#1D4ED8;">{reg["predicted_score"]} / 10</div>', unsafe_allow_html=True)
                st.metric("Predicted Quality Score", f"{reg['predicted_score']} / 10")
                st.markdown('</div>', unsafe_allow_html=True)

            with m3:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.caption("Module 3: Lifestyle Cohort")
                st.markdown(f'<div class="status-badge" style="background:#F3E8FF; color:#6B21A8;">Cohort #{clt["cluster_id"]}</div>', unsafe_allow_html=True)
                st.metric("Persona", clt["persona_title"])
                st.markdown('</div>', unsafe_allow_html=True)

            st.markdown("---")

            # Charts Row
            ch_col1, ch_col2 = st.columns(2)
            with ch_col1:
                st.markdown("##### Uncalibrated Disorder Model Outputs")
                proba_df = pd.DataFrame(list(clf["probabilities"].items()), columns=["Disorder Class", "Probability"])
                proba_df["Probability (%)"] = (proba_df["Probability"] * 100).round(1)
                fig_prob, ax_prob = plt.subplots(figsize=(5.5, 3))
                colors = ["#10B981" if c == "No Disorder" else ("#F59E0B" if c == "Insomnia" else "#EF4444") for c in proba_df["Disorder Class"]]
                sns.barplot(data=proba_df, x="Probability (%)", y="Disorder Class", palette=colors, ax=ax_prob)
                ax_prob.set_xlim(0, 100)
                for i, v in enumerate(proba_df["Probability (%)"]):
                    ax_prob.text(v + 1.5, i, f"{v}%", va='center', fontweight='bold', fontsize=8)
                ax_prob.spines[['top', 'right']].set_visible(False)
                st.pyplot(fig_prob)
                plt.close()

            with ch_col2:
                st.markdown(
                    "##### "
                    + attribution_methods.get("classification", "heuristic").title()
                    + " Local Drivers (Per-User)"
                )
                shap_items = shap_info["classification_contributions"][:6]
                shap_df = pd.DataFrame(shap_items)
                shap_df["Impact Direction"] = shap_df["shap_value"].apply(lambda x: "Increases Risk" if x > 0 else "Protective")
                fig_shap, ax_shap = plt.subplots(figsize=(5.5, 3))
                palette = {"Increases Risk": "#EF4444", "Protective": "#10B981"}
                sns.barplot(data=shap_df, x="shap_value", y="feature", hue="Impact Direction", palette=palette, dodge=False, ax=ax_shap)
                ax_shap.axvline(0, color="gray", linestyle="--", linewidth=1)
                ax_shap.spines[['top', 'right']].set_visible(False)
                ax_shap.legend(loc="lower right", fontsize=8)
                st.pyplot(fig_shap)
                plt.close()

            # SHAP Explanatory Narratives
            st.markdown("#### 🔍 Individual Feature-Attribution Insights")
            c_n1, c_n2 = st.columns(2)
            with c_n1:
                st.info(
                    f"**Disorder Risk Key Drivers "
                    f"({attribution_methods.get('classification', 'heuristic').title()}):**\n\n"
                    + "\n".join([f"• {n}" for n in shap_info["classification_narratives"]])
                )
            with c_n2:
                st.success(
                    f"**Sleep Quality Score Contributors "
                    f"({attribution_methods.get('regression', 'heuristic').title()}):**\n\n"
                    + "\n".join([f"• {n}" for n in shap_info["regression_narratives"]])
                )

            # Tailored Recommendations
            st.markdown("#### 💡 My Tailored Sleep & Health Action Plan")
            st.markdown(f"**Action Priority:** `{rec['urgency']}` | **Target Sleep Window:** `{rec['target_sleep_window']}`")
            for strat in rec["key_recommendations"]:
                st.markdown(f"• {strat}")
            st.markdown("**Action Checklist:**")
            for chk in rec["action_checklist"]:
                st.checkbox(chk, value=False, key=f"user_chk_{chk[:15]}")

    # ---------------- USER TAB 2: ANALYTICS & TRENDS ----------------
    with u_tab2:
        st.subheader(f"📈 Longitudinal Analytics: {user['full_name']}")
        analytics_data = pipeline.db_manager.get_analytics_payload(user_name=user["full_name"])
        kpis = analytics_data.get("kpis", {})

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("My Avg Sleep Duration", f"{kpis.get('avg_sleep_duration', '--')} hrs")
        k2.metric("My Avg Sleep Quality", f"{kpis.get('avg_sleep_quality', '--')} / 10")
        k3.metric("My Avg Daily Steps", f"{kpis.get('avg_daily_steps', 0):,}")
        k4.metric("My Avg Stress Level", f"{kpis.get('avg_stress_level', '--')} / 10")

        st.markdown("---")

        ts = analytics_data.get("timeseries", {})
        if ts.get("dates") and len(ts["dates"]) > 0:
            tc1, tc2 = st.columns(2)
            with tc1:
                st.markdown("##### 📅 Sleep Duration vs Quality Trajectory")
                fig_t1, ax_t1 = plt.subplots(figsize=(6, 3.5))
                ax_t1_twin = ax_t1.twinx()
                ax_t1.plot(ts["dates"], ts["sleep_duration"], 'b-o', label="Sleep Duration (hrs)", linewidth=2)
                ax_t1_twin.plot(ts["dates"], ts["quality"], 'g--s', label="Quality Score (1-10)", linewidth=2)
                ax_t1.set_xlabel("Date")
                ax_t1.set_ylabel("Sleep Duration (hrs)", color='b')
                ax_t1_twin.set_ylabel("Sleep Quality (1-10)", color='g')
                ax_t1.set_ylim(4, 10)
                ax_t1_twin.set_ylim(1, 10)
                ax_t1.grid(True, alpha=0.3)
                ax_t1.tick_params(axis='x', rotation=35)
                st.pyplot(fig_t1)
                plt.close()

            with tc2:
                st.markdown("##### ⚡ Daily Stress Level vs Daily Steps")
                fig_t2, ax_t2 = plt.subplots(figsize=(6, 3.5))
                ax_t2_twin = ax_t2.twinx()
                ax_t2.bar(
                    ts["dates"],
                    ts["steps"],
                    color=(124 / 255, 58 / 255, 237 / 255, 0.4),
                    edgecolor="#7C3AED",
                    label="Daily Steps"
                )
                ax_t2_twin.plot(ts["dates"], ts["stress"], 'r-o', label="Stress Level", linewidth=2.2)
                ax_t2.set_xlabel("Date")
                ax_t2.set_ylabel("Daily Steps", color='#7C3AED')
                ax_t2_twin.set_ylabel("Stress Level (1-10)", color='r')
                ax_t2_twin.set_ylim(1, 10)
                ax_t2.tick_params(axis='x', rotation=35)
                st.pyplot(fig_t2)
                plt.close()
        else:
            st.info("No trend records yet. Log daily entries in 'My Sleep Forecast' tab to build your longitudinal graph.")

    # ---------------- USER TAB 3: DAILY RECORDS LOG ----------------
    with u_tab3:
        st.subheader(f"📋 My Daily Sleep Records History")
        df_history = pipeline.db_manager.get_all_records(user_name=user["full_name"], limit=100)
        if not df_history.empty:
            display_cols = [
                "record_date", "sleep_duration", "predicted_quality",
                "stress_level", "daily_steps", "systolic_bp", "diastolic_bp",
                "heart_rate", "predicted_disorder", "persona_title"
            ]
            available_cols = [c for c in display_cols if c in df_history.columns]
            st.dataframe(df_history[available_cols], use_container_width=True)

            csv = df_history.to_csv(index=False).encode('utf-8')
            st.download_button(
                "📥 Download My Sleep History (CSV)",
                data=csv,
                file_name=f"{user['username']}_sleep_records.csv",
                mime="text/csv"
            )
        else:
            st.info("No daily logs found for your account yet. Use the 'My Sleep Forecast & SHAP' tab to log today's metrics.")

    # ---------------- USER TAB 4: WHAT-IF SIMULATOR ----------------
    with u_tab4:
        st.subheader("Sleep What-If Simulator")
        st.warning(
            "These are model-generated hypothetical predictions, not guaranteed health "
            "outcomes or medical advice."
        )
        st.caption(
            "The simulator uses the same saved classification and regression models and "
            "preprocessing as the forecast page. Caffeine is not a feature in this dataset "
            "or either trained model, so it is not offered here."
        )

        scenario_fields = [
            "Gender", "Age", "Occupation", "Sleep Duration",
            "Physical Activity Level", "Stress Level", "BMI Category",
            "Systolic_BP", "Diastolic_BP", "Heart Rate", "Daily Steps"
        ]
        baseline_scenario = {field: user_query[field] for field in scenario_fields}
        simulator_prefix = f"sim_{user['username']}"
        scenarios_key = f"{simulator_prefix}_scenarios"
        results_key = f"{simulator_prefix}_results"
        st.session_state.setdefault(scenarios_key, [])
        st.session_state.setdefault(results_key, None)

        category_transformer = pipeline.preprocessor.classification_preprocessor.named_transformers_["cat"]
        category_fields = list(pipeline.preprocessor.classification_preprocessor.transformers_[1][2])
        categories = dict(zip(category_fields, category_transformer.categories_))
        for field, default in baseline_scenario.items():
            st.session_state.setdefault(f"{simulator_prefix}_{field}", default)
        st.session_state.setdefault(f"{simulator_prefix}_name", "Scenario 1")

        st.markdown("#### Create a hypothetical scenario")
        st.caption(
            "Input controls allow exploring values beyond the observed training ranges; "
            "the Reliability tab flags unsupported values."
        )
        with st.form(f"{simulator_prefix}_form"):
            scenario_name = st.text_input(
                "Scenario name",
                key=f"{simulator_prefix}_name"
            )
            sim_c1, sim_c2, sim_c3 = st.columns(3)
            with sim_c1:
                sim_gender = st.selectbox(
                    "Gender",
                    list(dict.fromkeys([*categories["Gender"], baseline_scenario["Gender"]])),
                    key=f"{simulator_prefix}_Gender"
                )
                sim_age = st.number_input(
                    "Age", min_value=18, max_value=110, step=1,
                    key=f"{simulator_prefix}_Age"
                )
                sim_occupation = st.selectbox(
                    "Occupation",
                    list(dict.fromkeys([*categories["Occupation"], baseline_scenario["Occupation"]])),
                    key=f"{simulator_prefix}_Occupation"
                )
                sim_sleep = st.number_input(
                    "Sleep Duration (hours)", min_value=0.0, max_value=24.0, step=0.1,
                    key=f"{simulator_prefix}_Sleep Duration"
                )
            with sim_c2:
                sim_activity = st.number_input(
                    "Physical Activity (min/day)", min_value=0, max_value=300, step=5,
                    key=f"{simulator_prefix}_Physical Activity Level"
                )
                sim_stress = st.number_input(
                    "Stress Level", min_value=0, max_value=10, step=1,
                    key=f"{simulator_prefix}_Stress Level"
                )
                sim_bmi = st.selectbox(
                    "BMI Category",
                    list(dict.fromkeys([
                        *categories["BMI Category"], baseline_scenario["BMI Category"]
                    ])),
                    key=f"{simulator_prefix}_BMI Category"
                )
                sim_steps = st.number_input(
                    "Daily Steps", min_value=0, max_value=40000, step=500,
                    key=f"{simulator_prefix}_Daily Steps"
                )
            with sim_c3:
                sim_sys = st.number_input(
                    "Systolic BP", min_value=70, max_value=250, step=1,
                    key=f"{simulator_prefix}_Systolic_BP"
                )
                sim_dia = st.number_input(
                    "Diastolic BP", min_value=40, max_value=160, step=1,
                    key=f"{simulator_prefix}_Diastolic_BP"
                )
                sim_hr = st.number_input(
                    "Resting Heart Rate (bpm)", min_value=30, max_value=220, step=1,
                    key=f"{simulator_prefix}_Heart Rate"
                )

            save_scenario = st.form_submit_button("Add or update scenario")

        scenario_input = {
            "Gender": sim_gender,
            "Age": sim_age,
            "Occupation": sim_occupation,
            "Sleep Duration": sim_sleep,
            "Physical Activity Level": sim_activity,
            "Stress Level": sim_stress,
            "BMI Category": sim_bmi,
            "Systolic_BP": sim_sys,
            "Diastolic_BP": sim_dia,
            "Heart Rate": sim_hr,
            "Daily Steps": sim_steps
        }
        if save_scenario:
            if not scenario_name.strip():
                st.error("Enter a name for this scenario.")
            else:
                saved_scenarios = st.session_state[scenarios_key]
                replacement = {
                    "name": scenario_name.strip(),
                    "inputs": deepcopy(scenario_input)
                }
                matching_index = next(
                    (i for i, item in enumerate(saved_scenarios)
                     if item["name"].casefold() == replacement["name"].casefold()),
                    None
                )
                if matching_index is None:
                    saved_scenarios.append(replacement)
                else:
                    saved_scenarios[matching_index] = replacement
                st.session_state[scenarios_key] = saved_scenarios
                st.session_state[results_key] = None
                st.success(f"Saved scenario: {replacement['name']}")

        reset_col, clear_col = st.columns(2)
        with reset_col:
            st.button(
                "Reset editor to current baseline",
                key=f"{simulator_prefix}_reset",
                on_click=reset_simulator,
                args=(simulator_prefix, baseline_scenario)
            )
        with clear_col:
            if st.button("Clear saved scenarios", key=f"{simulator_prefix}_clear"):
                st.session_state[scenarios_key] = []
                st.session_state[results_key] = None

        saved_scenarios = st.session_state[scenarios_key]
        if saved_scenarios:
            st.markdown("#### Saved scenarios")
            st.dataframe(
                pd.DataFrame([
                    {"Scenario": item["name"], **item["inputs"]}
                    for item in saved_scenarios
                ]),
                use_container_width=True,
                hide_index=True
            )

        if st.button(
            "Run baseline and scenario comparison",
            type="primary",
            disabled=not saved_scenarios,
            key=f"{simulator_prefix}_compare"
        ):
            try:
                with st.spinner("Running the saved models for each hypothetical profile..."):
                    if SHAP_AVAILABLE:
                        try:
                            pipeline.explainability_manager.initialize_tree_explainers(
                                pipeline.classifier_suite.best_model,
                                pipeline.regression_suite.best_model
                            )
                        except (AttributeError, NotImplementedError, RuntimeError, TypeError, ValueError) as exc:
                            st.warning(f"SHAP explainers could not be initialized: {exc}")
                    support_checker = get_training_support_checker()
                    baseline_input = deepcopy(user_query)
                    baseline_support = {
                        task: support_checker.assess(baseline_input, task)
                        for task in ("classification", "regression")
                    }
                    baseline_output = pipeline.predict_personalized(
                        baseline_input,
                        save_to_db=False
                    )
                    scenario_results = []
                    for item in saved_scenarios:
                        profile = deepcopy(user_query)
                        profile.update(item["inputs"])
                        profile_support = {
                            task: support_checker.assess(profile, task)
                            for task in ("classification", "regression")
                        }
                        output = pipeline.predict_personalized(profile, save_to_db=False)
                        scenario_results.append({
                            "name": item["name"],
                            "input": profile,
                            "support": profile_support,
                            "output": output
                        })
                    st.session_state[results_key] = {
                        "input": baseline_input,
                        "baseline_support": baseline_support,
                        "baseline": baseline_output,
                        "scenarios": scenario_results
                    }
            except (KeyError, TypeError, ValueError, FileNotFoundError) as exc:
                st.error(f"Could not run the scenario comparison: {exc}")

        comparison = st.session_state[results_key]
        if comparison is not None and comparison["input"] != user_query:
            st.info("The current baseline inputs changed. Re-run the comparison to refresh these results.")
            comparison = None
        if comparison is not None:
            baseline_output = comparison["baseline"]
            baseline_score = baseline_output["sleep_quality_regression"]["predicted_score"]
            baseline_issues = [
                issue
                for assessment in comparison["baseline_support"].values()
                for issue in assessment["issues"]
            ]
            if baseline_issues:
                st.warning(
                    "Current baseline is outside observed model training support:\n\n"
                    + "\n".join(f"- {issue}" for issue in baseline_issues)
                )
            rows = [{
                "Profile": "Current baseline",
                "Predicted sleep-quality score": baseline_score
            }]
            rows.extend({
                "Profile": item["name"],
                "Predicted sleep-quality score": item["output"]["sleep_quality_regression"]["predicted_score"]
            } for item in comparison["scenarios"])
            st.markdown("#### Predicted sleep-quality score comparison")
            st.bar_chart(pd.DataFrame(rows).set_index("Profile"))

            result_columns = st.columns(min(3, len(comparison["scenarios"])))
            for index, item in enumerate(comparison["scenarios"]):
                score = item["output"]["sleep_quality_regression"]["predicted_score"]
                delta = score - baseline_score
                with result_columns[index % len(result_columns)]:
                    st.metric(
                        f"{item['name']} predicted score",
                        f"{score:.2f} / 10",
                        delta=f"{delta:+.2f} vs baseline"
                    )
                    st.write(
                        "Predicted disorder: "
                        f"**{item['output']['disorder_classification']['predicted_class']}**"
                    )
                    flagged_issues = [
                        issue
                        for assessment in item["support"].values()
                        for issue in assessment["issues"]
                    ]
                    if flagged_issues:
                        st.warning(
                            f"{item['name']} is outside observed model training support:\n\n"
                            + "\n".join(f"- {issue}" for issue in flagged_issues)
                        )

            probability_rows = [{
                "Profile": "Current baseline",
                **baseline_output["disorder_classification"]["probabilities"]
            }]
            probability_rows.extend({
                "Profile": item["name"],
                **item["output"]["disorder_classification"]["probabilities"]
            } for item in comparison["scenarios"])
            st.markdown("#### Uncalibrated disorder model outputs")
            st.caption(
                "The model exposes class scores through predict_proba, but these scores "
                "have not been calibrated and are not probabilities that a prediction is correct."
            )
            st.dataframe(
                pd.DataFrame(probability_rows).set_index("Profile").style.format("{:.1%}"),
                use_container_width=True
            )

            explanation_manager = pipeline.explainability_manager
            explanation_sections = [
                (
                    "Classification SHAP contributions",
                    "classification_explainer",
                    "classification_contributions"
                ),
                (
                    "Regression SHAP contributions",
                    "regression_explainer",
                    "regression_contributions"
                )
            ]
            for title, explainer_attribute, contribution_key in explanation_sections:
                method_key = (
                    "classification"
                    if contribution_key == "classification_contributions"
                    else "regression"
                )
                profiles = [("Current baseline", baseline_output)] + [
                    (item["name"], item["output"])
                    for item in comparison["scenarios"]
                ]
                if (
                    SHAP_AVAILABLE
                    and getattr(explanation_manager, explainer_attribute, None) is not None
                    and all(
                        output["shap_explainability"]["methods"][method_key] == "SHAP"
                        for _, output in profiles
                    )
                ):
                    st.markdown(f"#### {title}")
                    contribution_rows = []
                    for profile_name, output in profiles:
                        for contribution in output["shap_explainability"][contribution_key][:5]:
                            contribution_rows.append({
                                "Profile": profile_name,
                                "Feature": contribution["feature"],
                                "SHAP value": contribution["shap_value"]
                            })
                    st.dataframe(
                        pd.DataFrame(contribution_rows),
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info(
                        f"{title} are unavailable for this model. "
                        "Heuristic feature attributions are intentionally not presented as SHAP."
                    )

    # ---------------- USER TAB 5: PREDICTION RELIABILITY ----------------
    with u_tab5:
        st.subheader("Prediction Confidence and Reliability")
        st.warning(
            "Model predictions are not medical diagnoses. Reliability checks describe "
            "input support and dataset-level evaluation, not medical correctness."
        )
        support_checker = get_training_support_checker()
        support_results = {}
        for task, title in (
            ("classification", "Sleep-disorder classification"),
            ("regression", "Sleep-quality regression")
        ):
            assessment = support_checker.assess(user_query, task)
            support_results[task] = assessment
            st.markdown(f"#### {title}")
            if assessment["supported"]:
                st.success(
                    "All checked features are within the observed training ranges and categories. "
                    "This does not establish that the prediction is correct."
                )
            else:
                st.warning("This profile has input issues or values outside observed training support.")
                for issue in assessment["issues"]:
                    st.markdown(f"- {issue}")

        st.markdown("#### Saved model evaluation")
        clf_name = pipeline.classifier_suite.best_model_name
        reg_name = pipeline.regression_suite.best_model_name
        clf_metrics = pipeline.classifier_suite.metrics.get(clf_name, {})
        reg_metrics = pipeline.regression_suite.metrics.get(reg_name, {})
        metric_col1, metric_col2 = st.columns(2)
        with metric_col1:
            st.markdown(f"**Classification model:** {clf_name}")
            if clf_metrics:
                st.write({
                    "Holdout accuracy": clf_metrics.get("accuracy"),
                    "Holdout macro F1": clf_metrics.get("f1_macro"),
                    "Holdout macro ROC-AUC": clf_metrics.get("roc_auc")
                })
        with metric_col2:
            st.markdown(f"**Regression model:** {reg_name}")
            if reg_metrics:
                st.write({
                    "Holdout MAE": reg_metrics.get("mae"),
                    "Holdout RMSE": reg_metrics.get("rmse"),
                    "Holdout R²": reg_metrics.get("r2")
                })
        st.caption(
            "These are the saved held-out evaluation results. The same holdout split was used "
            "to choose the best model, so they are descriptive and are not an independent "
            "reliability estimate for this individual."
        )

        st.markdown("#### Calibration and prediction intervals")
        st.info(
            "The current artifacts do not include an independently validated calibration "
            "mapping or regression interval. Classification outputs are therefore shown only "
            "as uncalibrated model scores; no per-prediction correctness percentage, High/"
            "Moderate/Low label, or regression prediction interval is reported."
        )
        if st.button(
            "Generate current-profile prediction report",
            key=f"reliability_report_{user['username']}"
        ):
            try:
                with st.spinner("Generating a non-persisted prediction report..."):
                    report_output = pipeline.predict_personalized(
                        deepcopy(user_query),
                        save_to_db=False
                    )
                    st.session_state[f"reliability_output_{user['username']}"] = {
                        "input": deepcopy(user_query),
                        "output": report_output
                    }
            except (KeyError, TypeError, ValueError, FileNotFoundError) as exc:
                st.error(f"Could not generate the prediction report: {exc}")

        reliability_output = st.session_state.get(f"reliability_output_{user['username']}")
        if reliability_output and reliability_output["input"] == user_query:
            report_col1, report_col2 = st.columns(2)
            with report_col1:
                st.metric(
                    "Predicted disorder",
                    reliability_output["output"]["disorder_classification"]["predicted_class"]
                )
                st.write(
                    reliability_output["output"]["disorder_classification"]["probabilities"]
                )
                st.caption("Uncalibrated class model outputs; not correctness probabilities.")
            with report_col2:
                st.metric(
                    "Predicted sleep-quality score",
                    f"{reliability_output['output']['sleep_quality_regression']['predicted_score']:.2f} / 10"
                )
                st.caption("No validated prediction interval is available.")


# =========================================================================
# 3. SEPARATE ADMIN / CLINICIAN PORTAL
# =========================================================================
else:
    adm_tab1, adm_tab2, adm_tab3, adm_tab4 = st.tabs([
        "🚨 Patient Triage & Roster",
        "📊 Population Sleep Analytics",
        "🤖 Multi-Model ML Benchmarks",
        "🔍 Underlying Dataset & Global SHAP"
    ])

    admin_metrics = pipeline.db_manager.get_admin_dashboard_metrics()

    # ---------------- ADMIN TAB 1: TRIAGE & ROSTER ----------------
    with adm_tab1:
        st.subheader("Clinical Patient Triage & Master Health Surveillance")

        # Top KPIs
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Registered Patients", admin_metrics.get("total_registered_patients", 0))
        k2.metric("Total Daily Logs", admin_metrics.get("total_records_logged", 0))
        k3.metric("High-Risk Patients", admin_metrics.get("high_risk_count", 0))
        pop_avg = admin_metrics.get("population_averages", {}).get("avg_quality_score", "--")
        k4.metric("Population Avg Quality", f"{pop_avg} / 10")

        # High Risk Alerts
        high_risk_patients = admin_metrics.get("high_risk_patients", [])
        if high_risk_patients:
            names = ", ".join([f"**{p['user_name']}** ({p['disorder']}, BP: {p['bp']})" for p in high_risk_patients])
            st.markdown(f"""
            <div class="alert-danger-box">
                <strong>⚠️ Urgent Clinical Triage Flags ({len(high_risk_patients)} patients):</strong><br>
                {names}
            </div>
            """, unsafe_allow_html=True)

        # Master Patient Roster Table
        st.markdown("#### 📋 Master Patient Roster & Latest Clinical Status")
        roster = admin_metrics.get("patient_roster", [])
        if roster:
            roster_df = pd.DataFrame(roster)
            display_roster = [
                "user_id", "username", "user_name", "occupation", "record_date", "latest_sleep",
                "latest_quality", "stress_level", "blood_pressure",
                "disorder", "cohort", "risk_flag"
            ]
            avail = [c for c in display_roster if c in roster_df.columns]
            st.dataframe(roster_df[avail], use_container_width=True)
        else:
            st.info("No patient records in database yet.")

        # Admin User Management & Deletion Authority
        st.markdown("---")
        st.markdown("#### ⚙️ Administrator Authority: Patient Management & Account Deletion")
        st.caption("As an administrator, you have the authority to permanently delete patient profiles and their associated daily forecast records.")

        all_patient_users = [u for u in pipeline.db_manager.get_all_users() if u["role"] == "user"]
        if all_patient_users:
            del_c1, del_c2 = st.columns([3, 1.2])
            options_dict = {
                f"{u['full_name']} (@{u['username']}) - {u['occupation']} (ID: {u['id']})": u
                for u in all_patient_users
            }
            with del_c1:
                selected_label = st.selectbox(
                    "Select Patient Profile to Delete",
                    list(options_dict.keys()),
                    help="Deleting a patient will purge their user account and all daily health logs from SQLite."
                )
                target_user = options_dict[selected_label]

            with del_c2:
                st.write("")
                st.write("")
                confirm_check = st.checkbox("Confirm Permanent Deletion", key=f"del_confirm_{target_user['id']}")
                if st.button("🗑️ Delete Patient", type="primary", use_container_width=True, disabled=not confirm_check):
                    ok, msg = pipeline.db_manager.delete_user(target_user["username"], admin_username=user["username"])
                    if ok:
                        st.success(f"✅ {msg}")
                        st.rerun()
                    else:
                        st.error(f"❌ {msg}")
        else:
            st.info("No registered patient accounts currently in database.")

    # ---------------- ADMIN TAB 2: POPULATION ANALYTICS ----------------
    with adm_tab2:
        st.subheader("Population Sleep Health Dynamics")

        p_c1, p_c2 = st.columns(2)
        dist = admin_metrics.get("disorder_distribution", {})
        with p_c1:
            st.markdown("##### Population Sleep Disorder Distribution")
            if dist:
                fig_dist, ax_dist = plt.subplots(figsize=(5, 3.5))
                ax_dist.pie(
                    dist.values(),
                    labels=dist.keys(),
                    autopct='%1.1f%%',
                    colors=['#10B981', '#F59E0B', '#EF4444'],
                    startangle=140
                )
                st.pyplot(fig_dist)
                plt.close()

        with p_c2:
            st.markdown("##### Blood Pressure & Cardiovascular Risk Distribution")
            df_clean = pipeline.preprocessor.cleaned_df
            if df_clean is None:
                df_clean = pipeline.preprocessor.clean_and_engineer()
            fig_bp, ax_bp = plt.subplots(figsize=(6, 3.5))
            sns.scatterplot(
                data=df_clean,
                x="Systolic_BP",
                y="Heart Rate",
                hue="Sleep Disorder",
                palette={"No Disorder": "#10B981", "Insomnia": "#F59E0B", "Sleep Apnea": "#EF4444"},
                s=60,
                ax=ax_bp
            )
            ax_bp.axvline(130, color="red", linestyle="--", alpha=0.7, label="Hypertension Cutoff (130 mmHg)")
            ax_bp.legend(fontsize=8)
            ax_bp.spines[['top', 'right']].set_visible(False)
            st.pyplot(fig_bp)
            plt.close()

    # ---------------- ADMIN TAB 3: ML BENCHMARKS ----------------
    with adm_tab3:
        st.subheader("Multi-Model Machine Learning Comparative Benchmarks")
        st.caption("Evaluation across all models specified in Slide 7 of project architecture.")

        bm_c1, bm_c2 = st.columns(2)

        with bm_c1:
            st.markdown("### 1. Sleep Disorder Classification Suite")
            st.caption("Models: Random Forest, XGBoost, LightGBM, ANN/MLP")
            st.dataframe(pipeline.clf_results_df, use_container_width=True)

            fig_clf, ax_clf = plt.subplots(figsize=(6, 3.5))
            sns.barplot(data=pipeline.clf_results_df, x="F1-Score (Macro)", y="Model", palette="Blues_r", ax=ax_clf)
            ax_clf.set_xlim(0.5, 1.0)
            ax_clf.spines[['top', 'right']].set_visible(False)
            for i, v in enumerate(pipeline.clf_results_df["F1-Score (Macro)"]):
                ax_clf.text(v + 0.01, i, f"{v:.3f}", va='center', fontweight='bold', fontsize=8)
            st.pyplot(fig_clf)
            plt.close()

            best_clf = pipeline.classifier_suite.best_model_name
            st.success(f"🏆 **Selected Best Classification Model:** `{best_clf}`")

            if best_clf in pipeline.classifier_suite.metrics:
                cm = pipeline.classifier_suite.metrics[best_clf]["confusion_matrix"]
                fig_cm, ax_cm = plt.subplots(figsize=(4.5, 3.2))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                            xticklabels=DISORDER_CLASSES, yticklabels=DISORDER_CLASSES, ax=ax_cm)
                ax_cm.set_ylabel("True Disorder")
                ax_cm.set_xlabel("Predicted Disorder")
                ax_cm.set_title(f"Confusion Matrix ({best_clf})", fontsize=10)
                st.pyplot(fig_cm)
                plt.close()

        with bm_c2:
            st.markdown("### 2. Sleep Quality Regression Suite")
            st.caption("Models: RF Regressor, XGBoost Regressor, Ridge, ElasticNet")
            st.dataframe(pipeline.reg_results_df, use_container_width=True)

            fig_reg, ax_reg = plt.subplots(figsize=(6, 3.5))
            sns.barplot(data=pipeline.reg_results_df, x="R² Score", y="Model", palette="Greens_r", ax=ax_reg)
            ax_reg.set_xlim(0.85, 1.0)
            ax_reg.spines[['top', 'right']].set_visible(False)
            for i, v in enumerate(pipeline.reg_results_df["R² Score"]):
                ax_reg.text(v + 0.003, i, f"{v:.4f}", va='center', fontweight='bold', fontsize=8)
            st.pyplot(fig_reg)
            plt.close()

            best_reg = pipeline.regression_suite.best_model_name
            st.success(f"🏆 **Selected Best Regression Model:** `{best_reg}`")

            if best_reg in pipeline.regression_suite.metrics:
                m_data = pipeline.regression_suite.metrics[best_reg]
                y_test_sub = m_data["y_test"]
                y_pred_sub = m_data["y_pred"]
                
                fig_scat, ax_scat = plt.subplots(figsize=(4.8, 3.2))
                ax_scat.scatter(y_test_sub, y_pred_sub, color="#059669", alpha=0.6, edgecolors='k')
                ax_scat.plot([4, 10], [4, 10], 'r--', linewidth=1.5, label="Perfect Fit (y=x)")
                ax_scat.set_xlabel("Actual Sleep Quality")
                ax_scat.set_ylabel("Predicted Sleep Quality")
                ax_scat.set_title(f"Actual vs Predicted ({best_reg})", fontsize=10)
                ax_scat.legend(fontsize=8)
                ax_scat.spines[['top', 'right']].set_visible(False)
                st.pyplot(fig_scat)
                plt.close()

    # ---------------- ADMIN TAB 4: DATASET & GLOBAL SHAP ----------------
    with adm_tab4:
        st.subheader("Underlying Benchmark Dataset (N=374) & Global Interpretability")
        df_clean = pipeline.preprocessor.cleaned_df
        if df_clean is None:
            df_clean = pipeline.preprocessor.clean_and_engineer()

        ec1, ec2 = st.columns(2)
        with ec1:
            st.markdown("##### Global Feature Importance Ranking (SHAP / Ensemble)")
            rf_clf = pipeline.classifier_suite.models.get("Random Forest")
            if rf_clf is not None and hasattr(rf_clf, "feature_importances_"):
                feat_names = pipeline.explainability_manager.classification_feature_names
                importances = rf_clf.feature_importances_
                feat_imp_df = pd.DataFrame({
                    "Feature": feat_names[:len(importances)],
                    "Importance": importances
                }).sort_values(by="Importance", ascending=False).head(10)

                fig_imp, ax_imp = plt.subplots(figsize=(6, 4))
                sns.barplot(data=feat_imp_df, x="Importance", y="Feature", palette="viridis", ax=ax_imp)
                ax_imp.spines[['top', 'right']].set_visible(False)
                st.pyplot(fig_imp)
                plt.close()

        with ec2:
            st.markdown("##### Lifestyle Cohort Personas (K-Means)")
            st.dataframe(pipeline.profiler.cluster_means.round(1), use_container_width=True)
            for i in range(3):
                p_info = pipeline.profiler.cluster_personas.get(i, {})
                st.info(f"**Cohort #{i}: {p_info.get('title')}** (Risk: {p_info.get('risk_level')})\n\n"
                        f"{p_info.get('summary')}")
