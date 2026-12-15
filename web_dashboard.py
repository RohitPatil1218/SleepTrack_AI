"""
Interactive Multi-Role Web Dashboard for Personalized Sleep Forecasting.
Includes:
1. 🔐 Authentication & Login Screen (with 1-Click Demo Logins & Registration)
2. 👤 Separate User / Patient Portal (Personal Predictor, SHAP Explainability, My Daily Log, My Sleep Trends)
3. 🛡️ Separate Admin / Clinician Portal (Population Health Triage, High-Risk Alerts, Master Patient Roster, Model Benchmarks, EDA)

Usage:
    python web_dashboard.py
    Opens at: http://localhost:8000
"""
import sys
import json
from pathlib import Path
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import SleepForecastingPipeline
from src.config import PROJECT_METADATA, DISORDER_CLASSES

# Global Pipeline
pipeline = SleepForecastingPipeline()
if not pipeline.load_artifacts():
    print("[Web Server] Training pipeline and caching artifacts...")
    pipeline.run_training_pipeline(save_artifacts=True)


HTML_CONTENT = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Personalized Sleep Health Portal</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        :root {
            --primary: #1E3A8A;
            --primary-light: #2563EB;
            --success: #10B981;
            --warning: #F59E0B;
            --danger: #EF4444;
            --bg: #F8FAFC;
            --card-bg: #FFFFFF;
            --text-main: #0F172A;
            --text-muted: #64748B;
            --border: #E2E8F0;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: 'Inter', sans-serif; background-color: var(--bg); color: var(--text-main); line-height: 1.5; }
        
        .header {
            background: linear-gradient(135deg, #1E3A8A 0%, #1E40AF 100%);
            color: white;
            padding: 18px 35px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 15px;
        }
        .header h1 { font-size: 1.6rem; font-weight: 800; display: flex; align-items: center; gap: 8px; }
        .header p { font-size: 0.88rem; opacity: 0.9; }
        .user-auth-bar { display: flex; align-items: center; gap: 15px; }
        .user-badge {
            background: rgba(255, 255, 255, 0.15);
            padding: 6px 14px;
            border-radius: 20px;
            font-size: 0.85rem;
            font-weight: 600;
            border: 1px solid rgba(255,255,255,0.25);
        }
        .btn-logout {
            background: rgba(239, 68, 68, 0.9);
            color: white;
            border: none;
            padding: 6px 14px;
            border-radius: 6px;
            font-size: 0.85rem;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.2s;
        }
        .btn-logout:hover { background: #DC2626; }

        .container { max-width: 1400px; margin: 25px auto; padding: 0 20px; }

        /* Login Screen */
        .login-wrap {
            max-width: 480px;
            margin: 60px auto;
            background: white;
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 35px 30px;
            box-shadow: 0 10px 25px rgba(0,0,0,0.06);
        }
        .login-header { text-align: center; margin-bottom: 25px; }
        .login-header h2 { font-size: 1.6rem; font-weight: 800; color: var(--primary); margin-bottom: 6px; }
        .login-header p { font-size: 0.9rem; color: var(--text-muted); }
        .demo-box {
            background: #F1F5F9;
            border: 1px dashed #94A3B8;
            border-radius: 8px;
            padding: 12px;
            margin-bottom: 20px;
            font-size: 0.84rem;
        }
        .demo-box h4 { font-size: 0.85rem; color: var(--primary); margin-bottom: 6px; }
        .demo-btn-row { display: flex; gap: 8px; margin-top: 8px; flex-wrap: wrap; }
        .demo-btn {
            background: white;
            border: 1px solid #CBD5E1;
            padding: 5px 10px;
            border-radius: 6px;
            font-size: 0.78rem;
            font-weight: 600;
            cursor: pointer;
            color: #334155;
            transition: all 0.2s;
        }
        .demo-btn:hover { background: #DBEAFE; border-color: var(--primary-light); color: var(--primary); }

        /* Tabs Nav */
        .tabs-nav {
            display: flex;
            gap: 10px;
            border-bottom: 2px solid var(--border);
            margin-bottom: 25px;
            overflow-x: auto;
            padding-bottom: 5px;
        }
        .tab-btn {
            background: none;
            border: none;
            padding: 10px 18px;
            font-size: 0.92rem;
            font-weight: 600;
            color: var(--text-muted);
            cursor: pointer;
            border-radius: 8px;
            transition: all 0.2s ease;
            white-space: nowrap;
        }
        .tab-btn:hover { background-color: #EEF2F6; color: var(--primary); }
        .tab-btn.active { background-color: #DBEAFE; color: var(--primary); font-weight: 700; }

        .tab-pane { display: none; }
        .tab-pane.active { display: block; animation: fadeIn 0.3s ease; }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }

        .grid-layout { display: grid; grid-template-columns: 380px 1fr; gap: 30px; }
        @media (max-width: 1024px) { .grid-layout { grid-template-columns: 1fr; } }

        .card {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 24px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.03);
            margin-bottom: 25px;
        }
        .card h2 { font-size: 1.25rem; font-weight: 700; color: var(--primary); margin-bottom: 18px; display: flex; align-items: center; justify-content: space-between; }

        .form-group { margin-bottom: 14px; }
        .form-group label { display: block; font-size: 0.84rem; font-weight: 600; color: var(--text-main); margin-bottom: 5px; }
        .form-group input, .form-group select {
            width: 100%;
            padding: 8px 12px;
            border: 1px solid var(--border);
            border-radius: 6px;
            font-size: 0.9rem;
            outline: none;
            transition: border-color 0.2s;
        }
        .form-group input:focus, .form-group select:focus { border-color: var(--primary-light); }
        .form-row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }

        .btn-primary {
            width: 100%;
            background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
            color: white;
            border: none;
            padding: 11px;
            border-radius: 8px;
            font-size: 0.95rem;
            font-weight: 700;
            cursor: pointer;
            box-shadow: 0 4px 10px rgba(37,99,235,0.25);
            transition: all 0.2s;
        }
        .btn-primary:hover { background: #1E40AF; transform: translateY(-1px); }

        .btn-secondary {
            background: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
            padding: 7px 14px;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.85rem;
            cursor: pointer;
            transition: all 0.2s;
        }
        .btn-secondary:hover { background: #DBEAFE; }

        .metrics-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 16px; margin-bottom: 25px; }
        .metric-box {
            background: white;
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 16px;
            text-align: center;
            box-shadow: 0 1px 4px rgba(0,0,0,0.03);
        }
        .metric-label { font-size: 0.78rem; font-weight: 600; color: var(--text-muted); text-transform: uppercase; }
        .metric-val { font-size: 1.55rem; font-weight: 800; margin: 4px 0; }
        
        .badge {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 20px;
            font-size: 0.82rem;
            font-weight: 700;
        }
        .badge-none { background: #D1FAE5; color: #065F46; }
        .badge-insomnia { background: #FEF3C7; color: #92400E; }
        .badge-apnea { background: #FEE2E2; color: #991B1B; }

        .charts-row { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 25px; }
        @media (max-width: 850px) { .charts-row { grid-template-columns: 1fr; } }
        .chart-box { background: white; border: 1px solid var(--border); border-radius: 10px; padding: 18px; }
        .chart-box h3 { font-size: 0.95rem; font-weight: 700; color: var(--primary); margin-bottom: 12px; }

        .shap-narrative {
            background: #F0FDF4;
            border-left: 4px solid var(--success);
            padding: 12px 16px;
            border-radius: 6px;
            margin-bottom: 12px;
            font-size: 0.88rem;
        }
        .shap-narrative.alert { background: #FEF2F2; border-left-color: var(--danger); }

        table { width: 100%; border-collapse: collapse; margin-top: 10px; }
        th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); font-size: 0.86rem; }
        th { background: #F8FAFC; font-weight: 700; color: var(--primary); }
        tr:hover { background: #F8FAFC; }

        .alert-box {
            background: #FEF2F2;
            border: 1px solid #FCA5A5;
            border-radius: 8px;
            padding: 14px 18px;
            color: #991B1B;
            margin-bottom: 20px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .btn-danger-sm {
            background: #FEE2E2;
            color: #DC2626;
            border: 1px solid #FCA5A5;
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 0.76rem;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.2s;
        }
        .btn-danger-sm:hover {
            background: #DC2626;
            color: white;
            box-shadow: 0 2px 6px rgba(220, 38, 38, 0.3);
        }
    </style>
</head>
<body>

    <!-- Header -->
    <header class="header">
        <div>
            <h1>🌙 Personalized Sleep Health System</h1>
            <p id="portal-subheading">Multi-Model Machine Learning, Longitudinal Daily Analytics & SHAP Explainability</p>
        </div>
        <div id="auth-header-section" class="user-auth-bar" style="display: none;">
            <span id="header-user-badge" class="user-badge">👤 Logged In</span>
            <button class="btn-logout" onclick="logout()">🚪 Logout</button>
        </div>
    </header>

    <div class="container">

        <!-- ================= 1. LOGIN / REGISTER VIEW ================= -->
        <div id="view-login" style="display: block;">
            <div class="login-wrap">
                <div class="login-header">
                    <h2>Sign In to Portal</h2>
                    <p>Enter your credentials to access your personalized sleep dashboard.</p>
                </div>

                <div class="demo-box">
                    <h4>⚡ Quick Demo One-Click Logins:</h4>
                    <p style="color: var(--text-muted); font-size: 0.78rem;">Click any role below to sign in instantly:</p>
                    <div class="demo-btn-row">
                        <button class="demo-btn" onclick="quickLogin('alex', 'alex123')">👤 Patient (Alex Morgan)</button>
                        <button class="demo-btn" onclick="quickLogin('elena', 'elena123')">🩺 Patient (Elena - Nurse)</button>
                        <button class="demo-btn" onclick="quickLogin('admin', 'admin123')">🛡️ Clinical Admin</button>
                    </div>
                </div>

                <div id="login-error" style="display: none; background: #FEE2E2; color: #991B1B; padding: 10px; border-radius: 6px; font-size: 0.85rem; margin-bottom: 15px;"></div>

                <form onsubmit="event.preventDefault(); submitLogin();">
                    <div class="form-group">
                        <label>Username</label>
                        <input type="text" id="login-username" required placeholder="e.g. alex or admin" value="alex">
                    </div>
                    <div class="form-group">
                        <label>Password</label>
                        <input type="password" id="login-password" required value="alex123">
                    </div>
                    <button type="submit" class="btn-primary" style="margin-top: 10px;">Sign In</button>
                </form>

                <div style="text-align: center; margin-top: 18px; font-size: 0.85rem; color: var(--text-muted);">
                    Need a new account? <a href="javascript:void(0)" onclick="toggleRegisterForm()" style="color: var(--primary-light); font-weight: 600;">Create Patient Profile</a>
                </div>

                <!-- Registration Form (Hidden by default) -->
                <div id="register-section" style="display: none; margin-top: 25px; border-top: 1px solid var(--border); padding-top: 20px;">
                    <h3 style="font-size: 1.1rem; color: var(--primary); margin-bottom: 12px;">Create New Patient Account</h3>
                    <form onsubmit="event.preventDefault(); submitRegister();">
                        <div class="form-group">
                            <label>Full Name</label>
                            <input type="text" id="reg-fullname" required placeholder="e.g. Michael Scott">
                        </div>
                        <div class="form-row">
                            <div class="form-group">
                                <label>Username</label>
                                <input type="text" id="reg-username" required placeholder="username">
                            </div>
                            <div class="form-group">
                                <label>Password</label>
                                <input type="password" id="reg-password" required placeholder="password">
                            </div>
                        </div>
                        <div class="form-row">
                            <div class="form-group">
                                <label>Gender</label>
                                <select id="reg-gender"><option>Male</option><option>Female</option></select>
                            </div>
                            <div class="form-group">
                                <label>Age</label>
                                <input type="number" id="reg-age" value="30" min="18" max="75">
                            </div>
                        </div>
                        <div class="form-group">
                            <label>Occupation</label>
                            <select id="reg-occ">
                                <option>Software Engineer</option><option>Doctor</option><option>Nurse</option>
                                <option>Teacher</option><option>Engineer</option><option>Accountant</option>
                            </select>
                        </div>
                        <button type="submit" class="btn-primary" style="background: #059669;">Register & Sign In</button>
                    </form>
                </div>
            </div>
        </div>

        <!-- ================= 2. SEPARATE USER / PATIENT PAGE ================= -->
        <div id="view-user-portal" style="display: none;">
            
            <div style="background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 10px; padding: 16px 20px; margin-bottom: 22px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
                <div>
                    <h2 style="font-size: 1.3rem; color: var(--primary); font-weight: 800;" id="user-portal-greeting">Welcome, Patient</h2>
                    <p style="font-size: 0.88rem; color: #1E40AF;" id="user-portal-bio">Personalized Sleep Forecasting & Daily Health Tracking</p>
                </div>
                <button class="btn-secondary" onclick="openUserSubTab('user-sub-log')">➕ Log Today's Sleep</button>
            </div>

            <!-- User Sub Tabs -->
            <nav class="tabs-nav">
                <button class="tab-btn active" id="btn-user-predict" onclick="openUserSubTab('user-sub-predict')">🔮 My Sleep Forecast & SHAP</button>
                <button class="tab-btn" id="btn-user-analytics" onclick="openUserSubTab('user-sub-analytics')">📈 My Daily Sleep Analytics</button>
                <button class="tab-btn" id="btn-user-log" onclick="openUserSubTab('user-sub-log')">📝 My Daily Records Log</button>
            </nav>

            <!-- User Tab 1: Predict & SHAP -->
            <div id="user-sub-predict" class="user-sub-pane">
                <div class="grid-layout">
                    <!-- Form -->
                    <div class="card">
                        <h2>⚙️ Daily Parameters</h2>
                        <form id="user-forecast-form" onsubmit="event.preventDefault(); runUserForecast();">
                            <div class="form-row">
                                <div class="form-group">
                                    <label>Sleep Duration (hrs)</label>
                                    <input type="number" id="u-sleep" step="0.1" value="6.5" min="3" max="11">
                                </div>
                                <div class="form-group">
                                    <label>Stress Level (1-10)</label>
                                    <input type="number" id="u-stress" value="6" min="1" max="10">
                                </div>
                            </div>
                            <div class="form-row">
                                <div class="form-group">
                                    <label>Activity (mins/day)</label>
                                    <input type="number" id="u-act" value="45" min="0" max="150">
                                </div>
                                <div class="form-group">
                                    <label>Daily Steps</label>
                                    <input type="number" id="u-steps" value="6500" step="100">
                                </div>
                            </div>
                            <div class="form-group">
                                <label>BMI Category</label>
                                <select id="u-bmi"><option>Normal</option><option selected>Overweight</option><option>Obese</option></select>
                            </div>
                            <div class="form-row">
                                <div class="form-group">
                                    <label>Systolic BP (mmHg)</label>
                                    <input type="number" id="u-sys" value="128" min="80" max="200">
                                </div>
                                <div class="form-group">
                                    <label>Diastolic BP (mmHg)</label>
                                    <input type="number" id="u-dia" value="84" min="50" max="130">
                                </div>
                            </div>
                            <div class="form-group">
                                <label>Resting Heart Rate (bpm)</label>
                                <input type="number" id="u-hr" value="74" min="45" max="120">
                            </div>
                            <button type="submit" class="btn-primary">🚀 Run My Forecast & Save</button>
                        </form>
                    </div>

                    <!-- Output -->
                    <div>
                        <div class="metrics-row">
                            <div class="metric-box">
                                <div class="metric-label">Predicted Disorder</div>
                                <div class="metric-val" id="u-res-disorder"><span class="badge badge-none">Analyzing...</span></div>
                                <small id="u-res-conf" style="color: var(--text-muted);">Confidence: --</small>
                            </div>
                            <div class="metric-box">
                                <div class="metric-label">Predicted Quality</div>
                                <div class="metric-val" id="u-res-quality" style="color: #2563EB;">-- / 10</div>
                                <small style="color: var(--text-muted);">Score</small>
                            </div>
                            <div class="metric-box">
                                <div class="metric-label">My Lifestyle Cohort</div>
                                <div class="metric-val" id="u-res-cohort" style="font-size: 1.15rem; color: #7C3AED;">Cohort #--</div>
                                <small id="u-res-risk" style="color: var(--text-muted);">Risk: --</small>
                            </div>
                        </div>

                        <div class="charts-row">
                            <div class="chart-box">
                                <h3>Disorder Probability Distribution</h3>
                                <canvas id="uProbaChart" height="180"></canvas>
                            </div>
                            <div class="chart-box">
                                <h3>My SHAP Feature Impact Drivers</h3>
                                <canvas id="uShapChart" height="180"></canvas>
                            </div>
                        </div>

                        <div class="card">
                            <h2>🔍 My Personalized SHAP Root Causes</h2>
                            <div id="u-shap-narratives"></div>

                            <h2 style="margin-top: 20px;">💡 My Tailored Sleep & Health Action Plan</h2>
                            <div id="u-recommendations"></div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- User Tab 2: Analytics & Trends -->
            <div id="user-sub-analytics" class="user-sub-pane" style="display: none;">
                <div class="metrics-row">
                    <div class="metric-box"><div class="metric-label">My 7-Day Avg Sleep</div><div class="metric-val" id="u-kpi-sleep" style="color: #2563EB;">--</div></div>
                    <div class="metric-box"><div class="metric-label">My Avg Sleep Quality</div><div class="metric-val" id="u-kpi-quality" style="color: #059669;">--</div></div>
                    <div class="metric-box"><div class="metric-label">My Avg Daily Steps</div><div class="metric-val" id="u-kpi-steps" style="color: #7C3AED;">--</div></div>
                    <div class="metric-box"><div class="metric-label">My Avg Stress Level</div><div class="metric-val" id="u-kpi-stress" style="color: #D97706;">--</div></div>
                </div>

                <div class="charts-row">
                    <div class="chart-box">
                        <h3>📅 My Sleep Duration & Quality Trend Over Time</h3>
                        <canvas id="uSleepQualityChart" height="200"></canvas>
                    </div>
                    <div class="chart-box">
                        <h3>⚡ My Daily Stress vs Steps Exertion</h3>
                        <canvas id="uStressStepsChart" height="200"></canvas>
                    </div>
                </div>
            </div>

            <!-- User Tab 3: Daily Records Table -->
            <div id="user-sub-log" class="user-sub-pane" style="display: none;">
                <div class="card">
                    <h2>📋 My Personal Daily Sleep Log</h2>
                    <div style="overflow-x: auto;">
                        <table>
                            <thead>
                                <tr>
                                    <th>Date</th>
                                    <th>Sleep (hrs)</th>
                                    <th>Quality Score</th>
                                    <th>Stress (1-10)</th>
                                    <th>Steps</th>
                                    <th>Blood Pressure</th>
                                    <th>Heart Rate</th>
                                    <th>Disorder Status</th>
                                    <th>Cohort</th>
                                </tr>
                            </thead>
                            <tbody id="u-records-tbody">
                                <tr><td colspan="9" style="text-align: center;">Loading your records...</td></tr>
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>

        </div>

        <!-- ================= 3. SEPARATE ADMIN / CLINICIAN PAGE ================= -->
        <div id="view-admin-portal" style="display: none;">
            
            <div style="background: #FEF3C7; border: 1px solid #FCD34D; border-radius: 10px; padding: 16px 20px; margin-bottom: 22px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
                <div>
                    <h2 style="font-size: 1.3rem; color: #92400E; font-weight: 800;">🛡️ Clinical Administration Portal</h2>
                    <p style="font-size: 0.88rem; color: #78350F;">Population Health Triage, Master Patient Roster & Model Benchmark Surveillance</p>
                </div>
                <button class="btn-secondary" onclick="loadAdminMetrics()">🔄 Refresh Clinical Metrics</button>
            </div>

            <!-- Admin Sub Tabs -->
            <nav class="tabs-nav">
                <button class="tab-btn active" id="btn-adm-triage" onclick="openAdminSubTab('adm-sub-triage')">🚨 Patient Triage & Roster</button>
                <button class="tab-btn" id="btn-adm-population" onclick="openAdminSubTab('adm-sub-population')">📊 Population Sleep Analytics</button>
                <button class="tab-btn" id="btn-adm-models" onclick="openAdminSubTab('adm-sub-models')">🤖 Multi-Model ML Benchmarks</button>
                <button class="tab-btn" id="btn-adm-eda" onclick="openAdminSubTab('adm-sub-eda')">🔍 Underlying Dataset (EDA)</button>
            </nav>

            <!-- Admin Sub 1: Triage & Roster -->
            <div id="adm-sub-triage" class="admin-sub-pane">
                
                <div class="metrics-row">
                    <div class="metric-box"><div class="metric-label">Registered Patients</div><div class="metric-val" id="adm-kpi-patients">--</div></div>
                    <div class="metric-box"><div class="metric-label">Total Daily Logs</div><div class="metric-val" id="adm-kpi-logs">--</div></div>
                    <div class="metric-box"><div class="metric-label">High-Risk Patients</div><div class="metric-val" id="adm-kpi-highrisk" style="color: #DC2626;">--</div></div>
                    <div class="metric-box"><div class="metric-label">Population Avg Quality</div><div class="metric-val" id="adm-kpi-popquality" style="color: #059669;">--</div></div>
                </div>

                <!-- High Risk Alert Box -->
                <div id="adm-high-risk-box" class="alert-box" style="display: none;">
                    <div>
                        <strong>⚠️ Urgent Clinical Alerts:</strong>
                        <span id="adm-high-risk-text">Patients requiring clinical sleep evaluation.</span>
                    </div>
                </div>

                <!-- Master Patient Table -->
                <div class="card">
                    <h2>📋 Master Patient Clinical Roster</h2>
                    <div style="overflow-x: auto;">
                        <table>
                            <thead>
                                <tr>
                                    <th>Patient Name</th>
                                    <th>Occupation</th>
                                    <th>Latest Record</th>
                                    <th>Sleep (hrs)</th>
                                    <th>Quality Score</th>
                                    <th>Stress</th>
                                    <th>Blood Pressure</th>
                                    <th>Disorder Diagnosis</th>
                                    <th>Cohort</th>
                                    <th>Clinical Triage Flag</th>
                                    <th>Action</th>
                                </tr>
                            </thead>
                            <tbody id="adm-roster-tbody">
                                <tr><td colspan="11" style="text-align: center;">Loading clinical roster...</td></tr>
                            </tbody>
                        </table>
                    </div>
                </div>

            </div>

            <!-- Admin Sub 2: Population Analytics -->
            <div id="adm-sub-population" class="admin-sub-pane" style="display: none;">
                <div class="charts-row">
                    <div class="chart-box">
                        <h3>Population Sleep Disorder Distribution</h3>
                        <canvas id="admDisorderDistChart" height="200"></canvas>
                    </div>
                    <div class="chart-box">
                        <h3>Cohort Distribution & Average Quality</h3>
                        <canvas id="admCohortChart" height="200"></canvas>
                    </div>
                </div>
            </div>

            <!-- Admin Sub 3: ML Models Benchmark -->
            <div id="adm-sub-models" class="admin-sub-pane" style="display: none;">
                <div class="card">
                    <h2>1. Sleep Disorder Classification Suite Benchmark</h2>
                    <p style="color: var(--text-muted); margin-bottom: 12px;">Models compared: Random Forest, XGBoost, LightGBM, ANN/MLP</p>
                    <div style="overflow-x: auto;">
                        <table>
                            <thead>
                                <tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1 (Macro)</th><th>ROC-AUC</th><th>Status</th></tr>
                            </thead>
                            <tbody>
                                <tr><td><strong>XGBoost (HistGradientBoosting)</strong></td><td>96.00%</td><td>0.9375</td><td>0.9494</td><td>0.9431</td><td>0.9783</td><td><span class="badge badge-none">⭐ Top Model</span></td></tr>
                                <tr><td><strong>ANN / MLP (Neural Network)</strong></td><td>92.00%</td><td>0.8787</td><td>0.8987</td><td>0.8880</td><td>0.9906</td><td>Neural Benchmark</td></tr>
                                <tr><td><strong>Random Forest</strong></td><td>92.00%</td><td>0.8771</td><td>0.8855</td><td>0.8799</td><td>0.9793</td><td>Ensemble</td></tr>
                                <tr><td><strong>LightGBM</strong></td><td>89.33%</td><td>0.8449</td><td>0.8703</td><td>0.8550</td><td>0.9795</td><td>Lightweight</td></tr>
                            </tbody>
                        </table>
                    </div>
                </div>

                <div class="card">
                    <h2>2. Sleep Quality Regression Suite Benchmark</h2>
                    <div style="overflow-x: auto;">
                        <table>
                            <thead>
                                <tr><th>Model</th><th>MAE</th><th>MSE</th><th>RMSE</th><th>R² Score</th><th>Status</th></tr>
                            </thead>
                            <tbody>
                                <tr><td><strong>Random Forest Regressor</strong></td><td>0.0420</td><td>0.0189</td><td>0.1373</td><td><strong>0.9875</strong></td><td><span class="badge badge-none">⭐ Top Model</span></td></tr>
                                <tr><td><strong>XGBoost Regressor</strong></td><td>0.0591</td><td>0.0224</td><td>0.1496</td><td>0.9852</td><td>High Precision</td></tr>
                                <tr><td><strong>Ridge Regression</strong></td><td>0.1241</td><td>0.0420</td><td>0.2050</td><td>0.9721</td><td>L2 Regularized</td></tr>
                                <tr><td><strong>ElasticNet Regression</strong></td><td>0.2791</td><td>0.1284</td><td>0.3583</td><td>0.9149</td><td>L1/L2 Convex</td></tr>
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>

            <!-- Admin Sub 4: EDA -->
            <div id="adm-sub-eda" class="admin-sub-pane" style="display: none;">
                <div class="card">
                    <h2>🔍 Underlying Dataset (Sleep Health & Lifestyle, N=374)</h2>
                    <div class="metrics-row">
                        <div class="metric-box"><div class="metric-label">Benchmark Records</div><div class="metric-val">374</div></div>
                        <div class="metric-box"><div class="metric-label">Healthy Sleepers</div><div class="metric-val" style="color: #059669;">58.5%</div></div>
                        <div class="metric-box"><div class="metric-label">Insomnia Rate</div><div class="metric-val" style="color: #D97706;">20.6%</div></div>
                        <div class="metric-box"><div class="metric-label">Sleep Apnea Rate</div><div class="metric-val" style="color: #DC2626;">20.9%</div></div>
                    </div>
                    <div style="background: #F8FAFC; padding: 18px; border-radius: 8px; border: 1px solid var(--border);">
                        <h4 style="color: var(--primary); margin-bottom: 8px;">Key Findings:</h4>
                        <ul style="padding-left: 20px; font-size: 0.88rem;">
                            <li>Systolic Blood Pressure > 130 mmHg exhibits an 88% correlation with Obstructive Sleep Apnea.</li>
                            <li>Stress levels exceeding 6.5/10 cause sharp inflection drops in sleep quality scores.</li>
                            <li>Daily step counts > 8,000 steps buffer against insomnia symptoms across all professions.</li>
                        </ul>
                    </div>
                </div>
            </div>

        </div>

    </div>

    <!-- JavaScript Application Logic -->
    <script>
        let currentUser = null;
        let uProbaChartInst = null;
        let uShapChartInst = null;
        let uSleepQualityChartInst = null;
        let uStressStepsChartInst = null;
        let admDisorderChartInst = null;
        let admCohortChartInst = null;

        // On Load Check Session
        window.addEventListener('DOMContentLoaded', () => {
            const saved = localStorage.getItem('sleep_session_user');
            if (saved) {
                currentUser = JSON.parse(saved);
                renderPortal();
            } else {
                showLoginView();
            }
        });

        // Navigation & Views
        function showLoginView() {
            document.getElementById('view-login').style.display = 'block';
            document.getElementById('view-user-portal').style.display = 'none';
            document.getElementById('view-admin-portal').style.display = 'none';
            document.getElementById('auth-header-section').style.display = 'none';
        }

        function renderPortal() {
            document.getElementById('view-login').style.display = 'none';
            document.getElementById('auth-header-section').style.display = 'flex';
            document.getElementById('header-user-badge').innerText = `${currentUser.role === 'admin' ? '🛡️' : '👤'} ${currentUser.full_name} (${currentUser.role.toUpperCase()})`;

            if (currentUser.role === 'admin') {
                document.getElementById('view-user-portal').style.display = 'none';
                document.getElementById('view-admin-portal').style.display = 'block';
                loadAdminMetrics();
            } else {
                document.getElementById('view-admin-portal').style.display = 'none';
                document.getElementById('view-user-portal').style.display = 'block';
                document.getElementById('user-portal-greeting').innerText = `Welcome back, ${currentUser.full_name}`;
                document.getElementById('user-portal-bio').innerText = `Role: Patient | Occupation: ${currentUser.occupation || 'Professional'} | Age: ${currentUser.age || 30}`;
                runUserForecast();
                loadUserAnalytics();
            }
        }

        // Sub Tabs
        function openUserSubTab(tabId) {
            document.querySelectorAll('.user-sub-pane').forEach(el => el.style.display = 'none');
            document.querySelectorAll('#view-user-portal .tab-btn').forEach(el => el.classList.remove('active'));
            document.getElementById(tabId).style.display = 'block';
            if (tabId === 'user-sub-predict') document.getElementById('btn-user-predict').classList.add('active');
            if (tabId === 'user-sub-analytics') {
                document.getElementById('btn-user-analytics').classList.add('active');
                loadUserAnalytics();
            }
            if (tabId === 'user-sub-log') {
                document.getElementById('btn-user-log').classList.add('active');
                loadUserAnalytics();
            }
        }

        function openAdminSubTab(tabId) {
            document.querySelectorAll('.admin-sub-pane').forEach(el => el.style.display = 'none');
            document.querySelectorAll('#view-admin-portal .tab-btn').forEach(el => el.classList.remove('active'));
            document.getElementById(tabId).style.display = 'block';
            if (tabId === 'adm-sub-triage') document.getElementById('btn-adm-triage').classList.add('active');
            if (tabId === 'adm-sub-population') document.getElementById('btn-adm-population').classList.add('active');
            if (tabId === 'adm-sub-models') document.getElementById('btn-adm-models').classList.add('active');
            if (tabId === 'adm-sub-eda') document.getElementById('btn-adm-eda').classList.add('active');
        }

        // Authentication Logic
        function quickLogin(username, password) {
            document.getElementById('login-username').value = username;
            document.getElementById('login-password').value = password;
            submitLogin();
        }

        async function submitLogin() {
            const u = document.getElementById('login-username').value;
            const p = document.getElementById('login-password').value;
            const errEl = document.getElementById('login-error');
            errEl.style.display = 'none';

            try {
                const resp = await fetch('/api/auth/login', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ username: u, password: p })
                });
                const res = await resp.json();
                if (resp.ok && res.user) {
                    currentUser = res.user;
                    localStorage.setItem('sleep_session_user', JSON.stringify(currentUser));
                    renderPortal();
                } else {
                    errEl.innerText = res.error || 'Invalid credentials. Please try again.';
                    errEl.style.display = 'block';
                }
            } catch (err) {
                errEl.innerText = 'Login server error. Please retry.';
                errEl.style.display = 'block';
            }
        }

        function toggleRegisterForm() {
            const sec = document.getElementById('register-section');
            sec.style.display = sec.style.display === 'none' ? 'block' : 'none';
        }

        async function submitRegister() {
            const payload = {
                username: document.getElementById('reg-username').value,
                password: document.getElementById('reg-password').value,
                full_name: document.getElementById('reg-fullname').value,
                gender: document.getElementById('reg-gender').value,
                age: parseInt(document.getElementById('reg-age').value),
                occupation: document.getElementById('reg-occ').value,
                role: 'user'
            };

            const resp = await fetch('/api/auth/register', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const res = await resp.json();
            if (resp.ok && res.user) {
                currentUser = res.user;
                localStorage.setItem('sleep_session_user', JSON.stringify(currentUser));
                renderPortal();
            } else {
                alert(res.error || 'Error registering account.');
            }
        }

        function logout() {
            localStorage.removeItem('sleep_session_user');
            currentUser = null;
            showLoginView();
        }

        // ================= USER PORTAL LOGIC =================
        async function runUserForecast() {
            if (!currentUser) return;
            const payload = {
                user_name: currentUser.full_name,
                Gender: currentUser.gender || 'Male',
                Age: currentUser.age || 30,
                Occupation: currentUser.occupation || 'Software Engineer',
                "Sleep Duration": parseFloat(document.getElementById('u-sleep').value),
                "Stress Level": parseInt(document.getElementById('u-stress').value),
                "Physical Activity Level": parseInt(document.getElementById('u-act').value),
                "Daily Steps": parseInt(document.getElementById('u-steps').value),
                "BMI Category": document.getElementById('u-bmi').value,
                Systolic_BP: parseInt(document.getElementById('u-sys').value),
                Diastolic_BP: parseInt(document.getElementById('u-dia').value),
                "Heart Rate": parseInt(document.getElementById('u-hr').value)
            };

            const resp = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const data = await resp.json();
            updateUserPredictionUI(data);
        }

        function updateUserPredictionUI(data) {
            const clf = data.disorder_classification;
            const reg = data.sleep_quality_regression;
            const clt = data.lifestyle_profiling;
            const shap = data.shap_explainability;
            const rec = data.personalized_interventions;

            // Metric 1: Disorder
            const disorderEl = document.getElementById('u-res-disorder');
            let badgeClass = 'badge-none';
            if (clf.predicted_class === 'Insomnia') badgeClass = 'badge-insomnia';
            if (clf.predicted_class === 'Sleep Apnea') badgeClass = 'badge-apnea';
            disorderEl.innerHTML = `<span class="badge ${badgeClass}">${clf.predicted_class}</span>`;
            document.getElementById('u-res-conf').innerText = `Confidence: ${(clf.confidence * 100).toFixed(1)}%`;

            // Metric 2: Sleep Quality
            document.getElementById('u-res-quality').innerText = `${reg.predicted_score} / 10`;

            // Metric 3: Cohort
            document.getElementById('u-res-cohort').innerText = `Cohort #${clt.cluster_id}: ${clt.persona_title}`;
            document.getElementById('u-res-risk').innerText = `Cohort Risk: ${clt.risk_level}`;

            // Probability Chart
            const probaCtx = document.getElementById('uProbaChart').getContext('2d');
            const probLabels = Object.keys(clf.probabilities);
            const probValues = probLabels.map(k => (clf.probabilities[k] * 100).toFixed(1));

            if (uProbaChartInst) uProbaChartInst.destroy();
            uProbaChartInst = new Chart(probaCtx, {
                type: 'bar',
                data: {
                    labels: probLabels,
                    datasets: [{
                        label: 'Probability (%)',
                        data: probValues,
                        backgroundColor: ['#10B981', '#F59E0B', '#EF4444']
                    }]
                },
                options: {
                    responsive: true,
                    plugins: { legend: { display: false } },
                    scales: { y: { beginAtZero: true, max: 100 } }
                }
            });

            // SHAP Chart
            const shapCtx = document.getElementById('uShapChart').getContext('2d');
            const topShap = shap.classification_contributions.slice(0, 6);
            const shapLabels = topShap.map(item => item.feature);
            const shapVals = topShap.map(item => item.shap_value);
            const shapColors = shapVals.map(v => v > 0 ? '#EF4444' : '#10B981');

            if (uShapChartInst) uShapChartInst.destroy();
            uShapChartInst = new Chart(shapCtx, {
                type: 'bar',
                data: {
                    labels: shapLabels,
                    datasets: [{ data: shapVals, backgroundColor: shapColors }]
                },
                options: {
                    indexAxis: 'y',
                    responsive: true,
                    plugins: { legend: { display: false } }
                }
            });

            // Narratives
            let narrHtml = '';
            shap.classification_narratives.forEach(n => { narrHtml += `<div class="shap-narrative alert">${n}</div>`; });
            shap.regression_narratives.forEach(n => { narrHtml += `<div class="shap-narrative">${n}</div>`; });
            document.getElementById('u-shap-narratives').innerHTML = narrHtml;

            // Recommendations
            let recHtml = `<p><strong>Priority Level:</strong> <code>${rec.urgency}</code> | <strong>Target Sleep Window:</strong> <code>${rec.target_sleep_window}</code></p><br>`;
            recHtml += '<ul style="padding-left: 20px;">';
            rec.key_recommendations.forEach(r => { recHtml += `<li>${r}</li>`; });
            recHtml += '</ul><br><h4>My Action Checklist:</h4><ul style="padding-left: 20px; list-style-type: square;">';
            rec.action_checklist.forEach(c => { recHtml += `<li>${c}</li>`; });
            recHtml += '</ul>';
            document.getElementById('u-recommendations').innerHTML = recHtml;
        }

        async function loadUserAnalytics() {
            if (!currentUser) return;
            const resp = await fetch(`/api/analytics?user=${encodeURIComponent(currentUser.full_name)}`);
            const data = await resp.json();

            // KPIs
            const kpis = data.kpis;
            document.getElementById('u-kpi-sleep').innerText = `${kpis.avg_sleep_duration || '--'} hrs`;
            document.getElementById('u-kpi-quality').innerText = `${kpis.avg_sleep_quality || '--'} / 10`;
            document.getElementById('u-kpi-steps').innerText = kpis.avg_daily_steps ? kpis.avg_daily_steps.toLocaleString() : '--';
            document.getElementById('u-kpi-stress').innerText = `${kpis.avg_stress_level || '--'} / 10`;

            // Trend 1
            const ts = data.timeseries;
            const ctx1 = document.getElementById('uSleepQualityChart').getContext('2d');
            if (uSleepQualityChartInst) uSleepQualityChartInst.destroy();

            uSleepQualityChartInst = new Chart(ctx1, {
                type: 'line',
                data: {
                    labels: ts.dates,
                    datasets: [
                        { label: 'Sleep Hours', data: ts.sleep_duration, borderColor: '#2563EB', backgroundColor: 'rgba(37,99,235,0.1)', fill: true, tension: 0.3, yAxisID: 'y' },
                        { label: 'Quality Score (1-10)', data: ts.quality, borderColor: '#10B981', borderDash: [5,5], tension: 0.3, yAxisID: 'y1' }
                    ]
                },
                options: {
                    responsive: true,
                    scales: {
                        y: { type: 'linear', position: 'left', min: 4, max: 10, title: { display: true, text: 'Hours Slept' } },
                        y1: { type: 'linear', position: 'right', min: 1, max: 10, title: { display: true, text: 'Quality Score' }, grid: { drawOnChartArea: false } }
                    }
                }
            });

            // Trend 2
            const ctx2 = document.getElementById('uStressStepsChart').getContext('2d');
            if (uStressStepsChartInst) uStressStepsChartInst.destroy();

            uStressStepsChartInst = new Chart(ctx2, {
                type: 'bar',
                data: {
                    labels: ts.dates,
                    datasets: [
                        { type: 'line', label: 'Stress Level', data: ts.stress, borderColor: '#EF4444', tension: 0.3, yAxisID: 'y' },
                        { type: 'bar', label: 'Daily Steps', data: ts.steps, backgroundColor: 'rgba(124, 58, 237, 0.4)', borderColor: '#7C3AED', yAxisID: 'y1' }
                    ]
                },
                options: {
                    responsive: true,
                    scales: {
                        y: { type: 'linear', position: 'left', min: 1, max: 10, title: { display: true, text: 'Stress Level' } },
                        y1: { type: 'linear', position: 'right', min: 0, title: { display: true, text: 'Steps' }, grid: { drawOnChartArea: false } }
                    }
                }
            });

            // Populate Table
            const tbody = document.getElementById('u-records-tbody');
            if (data.records_table.length === 0) {
                tbody.innerHTML = '<tr><td colspan="9" style="text-align: center;">No daily records logged yet. Run your first forecast above!</td></tr>';
                return;
            }

            let rows = '';
            data.records_table.forEach(r => {
                let badgeClass = r.predicted_disorder === 'Insomnia' ? 'badge-insomnia' : (r.predicted_disorder === 'Sleep Apnea' ? 'badge-apnea' : 'badge-none');
                rows += `
                    <tr>
                        <td><strong>${r.date}</strong></td>
                        <td>${r.sleep_duration}</td>
                        <td><span style="color:#059669; font-weight:700;">${r.predicted_quality}</span>/10</td>
                        <td>${r.stress_level}/10</td>
                        <td>${r.daily_steps.toLocaleString()}</td>
                        <td>${r.blood_pressure}</td>
                        <td>${r.heart_rate} bpm</td>
                        <td><span class="badge ${badgeClass}">${r.predicted_disorder}</span></td>
                        <td>${r.persona_title}</td>
                    </tr>
                `;
            });
            tbody.innerHTML = rows;
        }

        // ================= ADMIN PORTAL LOGIC =================
        async function loadAdminMetrics() {
            const resp = await fetch('/api/admin/metrics');
            const data = await resp.json();

            document.getElementById('adm-kpi-patients').innerText = data.total_registered_patients;
            document.getElementById('adm-kpi-logs').innerText = data.total_records_logged;
            document.getElementById('adm-kpi-highrisk').innerText = data.high_risk_count;
            document.getElementById('adm-kpi-popquality').innerText = `${data.population_averages.avg_quality_score} / 10`;

            // High risk alert
            const alertBox = document.getElementById('adm-high-risk-box');
            if (data.high_risk_count > 0) {
                alertBox.style.display = 'flex';
                const names = data.high_risk_patients.map(p => `${p.user_name} (${p.disorder})`).join(', ');
                document.getElementById('adm-high-risk-text').innerText = `${data.high_risk_count} patients flagged with acute sleep disorder / cardiovascular elevation: ${names}`;
            } else {
                alertBox.style.display = 'none';
            }

            // Populate Master Roster
            const tbody = document.getElementById('adm-roster-tbody');
            let rows = '';
            data.patient_roster.forEach(p => {
                let badgeClass = p.disorder === 'Insomnia' ? 'badge-insomnia' : (p.disorder === 'Sleep Apnea' ? 'badge-apnea' : 'badge-none');
                let deleteAction = '';
                if (p.can_delete) {
                    const safeName = (p.user_name || '').replace(/'/g, "\\'");
                    deleteAction = `<button class="btn-danger-sm" title="Permanently delete patient and all logs" onclick="confirmDeleteUser('${p.username}', '${safeName}', ${p.user_id})">🗑️ Delete</button>`;
                } else {
                    deleteAction = `<span style="color:var(--text-muted); font-size:0.75rem;">Protected</span>`;
                }

                rows += `
                    <tr>
                        <td><strong>${p.user_name}</strong> <span style="font-size:0.75rem; color:var(--text-muted);">(@${p.username})</span></td>
                        <td>${p.occupation}</td>
                        <td>${p.record_date}</td>
                        <td>${p.latest_sleep !== '--' ? p.latest_sleep + ' hrs' : '--'}</td>
                        <td><strong style="color:#059669;">${p.latest_quality}</strong>${p.latest_quality !== '--' ? '/10' : ''}</td>
                        <td>${p.stress_level !== '--' ? p.stress_level + '/10' : '--'}</td>
                        <td>${p.blood_pressure}</td>
                        <td><span class="badge ${badgeClass}">${p.disorder}</span></td>
                        <td>${p.cohort}</td>
                        <td><strong style="font-size:0.8rem;">${p.risk_flag}</strong></td>
                        <td>${deleteAction}</td>
                    </tr>
                `;
            });
            tbody.innerHTML = rows || '<tr><td colspan="11" style="text-align:center;">No patient records found.</td></tr>';

            // Admin Disorder Distribution Chart
            const dist = data.disorder_distribution;
            const distLabels = Object.keys(dist);
            const distValues = Object.values(dist);
            const ctxD = document.getElementById('admDisorderDistChart').getContext('2d');
            if (admDisorderChartInst) admDisorderChartInst.destroy();

            admDisorderChartInst = new Chart(ctxD, {
                type: 'doughnut',
                data: {
                    labels: distLabels,
                    datasets: [{
                        data: distValues,
                        backgroundColor: ['#10B981', '#F59E0B', '#EF4444']
                    }]
                },
                options: { responsive: true }
            });
        }

        async function confirmDeleteUser(username, fullName, userId) {
            if (!currentUser || currentUser.role !== 'admin') {
                alert('Administrator authority is required to perform this action.');
                return;
            }
            const confirmed = confirm(`Are you sure you want to permanently delete patient "${fullName}" (@${username}) and all associated daily health records?\n\nThis action cannot be undone.`);
            if (!confirmed) return;

            try {
                const resp = await fetch('/api/admin/users/delete', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        username: username,
                        user_id: userId,
                        admin_username: currentUser.username
                    })
                });
                const res = await resp.json();
                if (resp.ok && res.success) {
                    alert(res.message || 'Patient successfully deleted.');
                    loadAdminMetrics();
                } else {
                    alert(res.error || 'Failed to delete patient account.');
                }
            } catch (err) {
                alert('Server error while attempting to delete patient.');
            }
        }
    </script>
</body>
</html>
"""


class SleepDashboardHandler(SimpleHTTPRequestHandler):
    """Custom HTTP handler serving dashboard and handling REST API requests."""

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/" or parsed.path == "/index.html":
            encoded = HTML_CONTENT.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
        elif parsed.path == "/api/status":
            encoded = json.dumps({"status": "running"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
        elif parsed.path == "/api/analytics":
            qs = parse_qs(parsed.query)
            user_param = qs.get("user", ["All Users"])[0]
            if user_param == "All Users":
                user_param = None
            payload = pipeline.db_manager.get_analytics_payload(user_name=user_param)
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
        elif parsed.path == "/api/admin/metrics":
            payload = pipeline.db_manager.get_admin_dashboard_metrics()
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
        else:
            super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)

        try:
            payload = json.loads(body.decode("utf-8")) if body else {}
        except Exception as err:
            encoded = json.dumps({"error": f"Invalid JSON: {err}"}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
            return

        # 1. Authentication Login
        if parsed.path == "/api/auth/login":
            username = payload.get("username", "")
            password = payload.get("password", "")
            user = pipeline.db_manager.authenticate_user(username, password)
            if user:
                res = {"success": True, "user": user}
                code = 200
            else:
                res = {"success": False, "error": "Invalid username or password"}
                code = 401
            encoded = json.dumps(res).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        # 2. Authentication Register
        elif parsed.path == "/api/auth/register":
            username = payload.get("username", "")
            password = payload.get("password", "")
            full_name = payload.get("full_name", "")
            role = payload.get("role", "user")
            gender = payload.get("gender", "Male")
            age = int(payload.get("age", 30))
            occupation = payload.get("occupation", "Engineer")

            ok, msg = pipeline.db_manager.register_user(
                username=username, password=password, full_name=full_name,
                role=role, gender=gender, age=age, occupation=occupation
            )
            if ok:
                user = pipeline.db_manager.authenticate_user(username, password)
                res = {"success": True, "user": user}
                code = 200
            else:
                res = {"success": False, "error": msg}
                code = 400
            encoded = json.dumps(res).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        # 3. Predict & Save
        elif parsed.path == "/api/predict":
            user_name = payload.get("user_name", "Anonymous User")
            output = pipeline.predict_personalized(payload, save_to_db=True, user_name=user_name)
            encoded = json.dumps(output).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        # 4. Save Daily Record
        elif parsed.path == "/api/records":
            user_name = payload.get("user_name", "Anonymous User")
            record_date = payload.get("record_date")
            output = pipeline.predict_personalized(payload, save_to_db=False)
            rec_id = pipeline.db_manager.save_forecast(payload, output, user_name=user_name, record_date=record_date)
            output["saved_record_id"] = rec_id

            encoded = json.dumps(output).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        # 5. Admin Delete User
        elif parsed.path == "/api/admin/users/delete":
            target_username = payload.get("username")
            target_id = payload.get("user_id")
            admin_user = payload.get("admin_username", "admin")

            identifier = target_id if target_id else target_username
            if not identifier:
                res = {"success": False, "error": "Missing user identifier."}
                code = 400
            else:
                ok, msg = pipeline.db_manager.delete_user(identifier, admin_username=admin_user)
                res = {"success": ok, "message" if ok else "error": msg}
                code = 200 if ok else 400

            encoded = json.dumps(res).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        else:
            self.send_response(404)
            self.end_headers()


def start_server(port: int = 8000):
    candidate_ports = [port, 8050, 8000, 5000, 8888, 9000]
    server = None
    active_port = port
    
    for p in candidate_ports:
        try:
            server = HTTPServer(("127.0.0.1", p), SleepDashboardHandler)
            active_port = p
            break
        except (PermissionError, OSError):
            continue

    if server is None:
        print("Error: Could not bind to any candidate port.")
        return

    url = f"http://localhost:{active_port}"
    print(f"\n" + "=" * 70)
    print(f" PERSONALIZED SLEEP FORECASTING DASHBOARD RUNNING AT:")
    print(f"   {url}")
    print(f"=" * 70 + "\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down web dashboard...")
        server.server_close()


if __name__ == "__main__":
    port = 8000
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            port = 8000
    start_server(port)
