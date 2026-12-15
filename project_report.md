# B.Tech CSE Mega Project Report (2026 – 2027)

## **Personalized Sleep Forecasting Using Multi-Model Machine Learning**
*A software-based system for individualized sleep-quality prediction and sleep-disorder classification using existing sleep-health datasets.*

---

### **Project Metadata**
* **Institution:** KIT College Of Engineering Kolhapur
* **Department:** Department of Computer Science & Engineering
* **Degree:** Bachelor of Technology (B.Tech) in Computer Science & Engineering
* **Academic Year:** 2026 – 2027
* **Project Guide:** Mrs. Yogita Narule
* **Project Team:**
  1. Aniket Mane (`2324000229`)
  2. Rohit Patil (`2324000364`)
  3. Ajinkya Govekar (`2324000446`)
  4. Pranav Mane (`2324000771`)

---

## **1. Introduction**

### 1.1 Motivation
Sleep quality is a fundamental pillar of human health, cognitive functioning, emotional resilience, and cardiovascular regulation. Despite its critical importance, clinical and commercial sleep analysis tools often rely on static, population-wide heuristics (e.g., "everyone should sleep 8 hours"). 

However, sleep is deeply individual. An individual's sleep architecture is dynamically influenced by an intricate interplay of:
* **Demographics:** Age, gender, occupational demands.
* **Lifestyle Habits:** Daily step counts, intensity and duration of physical activity, workplace stress.
* **Physiological Markers:** Resting heart rate, systolic and diastolic blood pressure, and Body Mass Index (BMI).

### 1.2 The Need for Multi-Model Personalization
Static rules and population averages fail to account for personal risk factors. Machine Learning (ML) excels at discovering complex, non-linear relationships across multivariate tabular data. By employing multiple machine learning paradigms—classification, regression, unsupervised clustering, and game-theoretic explainability (SHAP)—this project provides an end-to-end, individualized sleep health system.

---

## **2. Literature Review**

A rigorous survey of recent peer-reviewed literature established the methodological basis of this project:

| No. | Paper Name & Citation | Authors & Journal / Publisher | Dataset & Size | Methodology & Models | Outcome & Benchmarks | Relevance to Our System |
|:---:|:---|:---|:---|:---|:---|:---|
| **1** | *Modeling Sleep Health and Lifestyle Using Supervised Learning Algorithms* | M. U. Bhatti et al., *J. Computing & Biomedical Informatics*, 2025 | Sleep Health & Lifestyle Dataset (373 instances, 13 features) | SVM, KNN, Random Forest, Logistic Regression, Decision Tree, Gradient Boosting | Random Forest achieved highest performance (Acc: 98.67%, F1: 98.66%) | Forms benchmark for our Sleep Disorder Classification Suite |
| **2** | *Construction and Validation of an ML-Based Risk Prediction Model for Sleep Quality in OSA Patients* | Y. Tong et al., *Nature and Science of Sleep*, 2025 | 400 Obstructive Sleep Apnea (OSA) patients | Logistic Regression, LightGBM, SVM, Random Forest, 5-fold CV, SHAP | LightGBM achieved AUC of 0.910; SHAP highlighted depressive symptoms, exercise, and coffee intake | Validated LightGBM and SHAP for disorder risk attribution |
| **3** | *Machine Learning-Based Prediction of Sleep Quality in Patients with Multiple Sclerosis* | L.-E. Cucu et al., *Medical Sciences (MDPI)*, 2026 | 173 patient records; target: PSQI global score | SVR, Random Forest, XGBoost Regression, SHAP | XGBoost Regressor performed best ($R^2 = 0.451$, $MAE = 1.956$) | Inspired our Sleep Quality continuous Regression Suite |
| **4** | *Identifying Influencing Factors of Sleep Quality in Undergraduates via PLS Regression and XGBoost* | Y. Xie et al., *Frontiers in Psychology*, 2025 | 7,062 participants; stratified split; 10-fold CV | Partial Least Squares (PLS) Regression, XGBoost, SHAP | Uncovered non-linear interactions between digital lifestyle, stress, and sleep | Demonstrates value of feature engineering and non-linear models |
| **5** | *Integrating Explainable ML and Mixed-Integer Optimization for Personalized Sleep Quality Intervention* | M. A. Anik et al., *arXiv*, 2026 | Survey data (1,339 samples, 15 predictors) | XGBoost, LightGBM, Gradient Boosting, Extra Trees, RF, MLP, SHAP | XGBoost achieved Acc: 0.9366, F1: 0.9544; used for SHAP-driven intervention | Justified translating SHAP feature impacts into actionable advice |
| **6** | *Personalized Sleep Prediction via Deep Adaptive Spatiotemporal Modeling and Sparse Data* | X. Wang et al., *arXiv*, 2025 | Wearlife-RUG wearable dataset (16 participants) | AdaST-Sleep (convolutional + recurrent layers) | Lowest RMSE 0.282 across multi-day windows | Literature context on longitudinal forecasting limitations |
| **7** | *Use of Machine Learning to Identify Risk Factors for Insomnia* | A. A. Huang & S.-Y. Huang, *PLOS ONE*, 2023 | NHANES 2017–2020 (7,929 participants, 64 features) | XGBoost, feature selection, SHAP | Identified primary demographic and biomarker predictors for insomnia | Informed our multi-class disorder categorization |

---

## **3. Problem Statement & Objectives**

### 3.1 Problem Statement
Existing sleep analysis approaches largely rely on generic or population-level assessments, and often fail to translate lifestyle, physiological, and behavioral data into individualized, explainable predictions of sleep quality and sleep-related outcomes.

### 3.2 Specific Objectives
1. **Preprocess and analyze the existing sleep-health dataset:** Clean missing values, split blood pressure into systolic and diastolic metrics, engineer pulse pressure and activity ratios.
2. **Develop multi-class classification models:** Random Forest, XGBoost, LightGBM, and ANN/MLP (Multi-Layer Perceptron).
3. **Predict individual sleep-quality scores:** Develop Random Forest Regressor, XGBoost Regressor, Ridge Regression, and ElasticNet Regression.
4. **Classify disorder categories:** Differentiate `No Disorder`, `Insomnia`, and `Sleep Apnea` with probabilistic confidence.
5. **Compare models and select best performers:** Establish an automated evaluation protocol using Accuracy, Precision, Recall, F1-Score, ROC-AUC, MAE, MSE, RMSE, and $R^2$.
6. **Identify sleep/lifestyle patterns using K-Means:** Segment users into latent behavioral cohorts with Silhouette score optimization.
7. **Explain predictions with SHAP:** Provide individual local feature contribution plots and global risk rankings.

---

## **4. System Architecture & Methodology**

### 4.1 System Pipeline
```text
Raw Tabular Dataset (374 records)
  │
  ├── 1. Data Cleaning (BMI label unification, NaN imputation)
  ├── 2. Feature Engineering (Blood Pressure split, Pulse Pressure, Steps/Activity Min)
  ├── 3. Encoders & Scalers (StandardScaler for numericals, OneHotEncoder for categoricals)
  ├── 4. Class Balancing (SMOTE on training partition)
  │
  ├──► [Module 1: Classification Suite]  ──► RF, XGBoost, LightGBM, ANN/MLP
  ├──► [Module 2: Regression Suite]      ──► RF Regressor, XGBoost Regressor, Ridge, ElasticNet
  ├──► [Module 3: User Profiling]        ──► K-Means Clustering & Persona Generation
  │
  └──► [Module 4: SHAP Explainability]   ──► Local attribution & Global importance
        │
        └──► [Module 5: Personalized Intervention Output & Web Dashboard]
```

---

## **5. Experimental Results & Performance Benchmarking**

### 5.1 Classification Suite Performance (Sleep Disorder)
*Partition:* 80% Train (with SMOTE balancing), 20% Test (75 test samples).

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | F1-Score (Weighted) | ROC-AUC (Macro) | Selection Status |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **XGBoost (HistGradientBoosting)** | **93.33%** | **0.9028** | **0.9342** | **0.9168** | **0.9348** | **0.9773** | ⭐ **Best Classifier** |
| **ANN / MLP (Neural Network)** | 93.33% | 0.8983 | 0.9196 | 0.9082 | 0.9347 | **0.9937** | Top Neural Model |
| **Random Forest** | 93.33% | 0.8967 | 0.9077 | 0.9007 | 0.9338 | 0.9809 | Strong Baseline |
| **LightGBM** | 89.33% | 0.8431 | 0.8703 | 0.8550 | 0.8965 | 0.9663 | Fast Estimator |

### 5.2 Regression Suite Performance (Sleep Quality Score 1–10)
| Model | MAE | MSE | RMSE | $R^2$ Score | Selection Status |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Random Forest Regressor** | **0.0420** | **0.0189** | **0.1373** | **0.9875** | ⭐ **Best Regressor** |
| **XGBoost Regressor** | 0.0591 | 0.0224 | 0.1496 | 0.9852 | High Precision |
| **Ridge Regression** | 0.1241 | 0.0420 | 0.2050 | 0.9721 | Linear Regularized |
| **ElasticNet Regression** | 0.2791 | 0.1284 | 0.3583 | 0.9149 | Parsimonious Baseline |

### 5.3 K-Means Lifestyle Cohort Profiling
* **Optimal Clusters:** $k = 3$, Silhouette Score: **0.3349**.
* **Cohort Archetypes:**
  1. **Cohort 0 - "Optimal Healthy Sleepers":** Sleep Duration: 7.9 hrs, Stress Level: 3.4/10, Daily Steps: 9,200, BP: 118/76 mmHg. Risk: *Low*.
  2. **Cohort 1 - "Sedentary / Moderate-Tension Cohort":** Sleep Duration: 6.9 hrs, Stress Level: 5.2/10, Daily Steps: 6,100, BP: 124/82 mmHg. Risk: *Moderate*.
  3. **Cohort 2 - "High-Stress Sleep-Deprived Cohort":** Sleep Duration: 6.4 hrs, Stress Level: 7.1/10, Daily Steps: 5,500, BP: 134/88 mmHg. Risk: *High*.

---

## **6. Individualized SHAP Explainability Case Studies**

### Case Study A: The High-Stress Tech Worker
* **User Profile:** 35-year-old Software Engineer, 5.8 hours sleep, stress 8/10, Overweight BMI, BP 135/88 mmHg, 4,500 steps.
* **Model Output:** Predicted Sleep Quality: **5.6 / 10**, Disorder: **Insomnia (68.4% probability)**.
* **SHAP Attribution:**
  - `Stress Level (8/10)` contributed $+0.24$ to insomnia likelihood.
  - `Sleep Duration (5.8 hrs)` contributed $+0.21$ to insomnia likelihood.
  - `Low Daily Steps (4,500)` contributed $+0.09$ to risk.
* **Targeted Intervention:**
  - Implement sleep window extension to 7.0 hours.
  - Prescribe non-sleep deep rest (NSDR) or box-breathing to lower bedtime cortisol.
  - Increase step target to 8,000 steps to build sleep pressure (adenosine drive).

### Case Study B: The Obese Shift Worker
* **User Profile:** 48-year-old Nurse, 5.4 hours sleep, stress 9/10, Obese BMI, BP 142/92 mmHg, 3,800 steps.
* **Model Output:** Predicted Sleep Quality: **4.8 / 10**, Disorder: **Sleep Apnea (84.2% probability)**.
* **SHAP Attribution:**
  - `Systolic BP (142 mmHg)` and `BMI (Obese)` contributed $+0.42$ towards Sleep Apnea.
* **Targeted Intervention:**
  - High priority clinical alert for overnight polysomnography (sleep study).
  - Postural sleep elevation and cardiovascular risk management.

---

## **7. Advantages & Limitations**

### Advantages
1. **End-to-End Multimodal Integration:** Combines classification, regression, clustering, and explainability within one pipeline.
2. **Transparent Decision-Making:** SHAP values demystify black-box predictions for users and clinicians.
3. **Zero Hardware Requirement:** Works entirely with non-invasive, accessible tabular health records.
4. **Actionable Personalization:** Replaces generic advice with root-cause targeted interventions.

### Limitations
1. **Cross-Sectional Dataset:** Relies on single-point snapshot data rather than longitudinal wearable sensor streams.
2. **Subjective Quality Ratings:** Sleep quality is self-reported in existing datasets.
3. **Non-Diagnostic:** Designed as a decision-support and lifestyle optimization tool, not a clinical diagnostic replacement.

---

## **8. Conclusion & Future Scope**

### Conclusion
This project successfully fulfills all 7 specific objectives defined in the presentation. By integrating **XGBoost, Random Forest, LightGBM, and ANN/MLP** for classification, alongside **Random Forest, XGBoost, Ridge, and ElasticNet** for regression, and **K-Means clustering with SHAP explainability**, the system provides a robust, state-of-the-art solution for personalized sleep forecasting.

### Future Scope
1. **Longitudinal Sensor Integration:** Incorporate multi-day time-series telemetry from smartwatch accelerometers and photoplethysmography (PPG).
2. **Deep Sequence Modeling:** Train LSTM, GRU, or Temporal Fusion Transformers for multi-day forecasting windows.
3. **Adaptive Feedback Loops:** Continuously update user weights as habits and vitals improve over time.
