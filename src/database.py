"""
Database Management Module for Personalized Sleep Forecasting.
Provides persistent storage to persist each person's profile,
user credentials, role-based access control (Admin vs User),
daily health logs, model predictions, and population-level clinical analytics.

Supports both:
1. PostgreSQL (Enterprise Relational Database - Production)
2. SQLite (Embedded File Database - Local/Fallback)
"""
import sqlite3
import json
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd

from src.config import (
    DATA_DIR,
    SQLITE_DB_PATH,
    DB_TYPE,
    PG_HOST,
    PG_PORT,
    PG_DATABASE,
    PG_USER,
    PG_PASSWORD,
    DATABASE_URL,
)

# Optional PostgreSQL driver import with fallback flag
try:
    import psycopg2
    from psycopg2.extras import DictCursor
    PSYCOPG2_AVAILABLE = True
except ImportError:
    PSYCOPG2_AVAILABLE = False


def hash_password(password: str) -> str:
    """Hashes password with SHA-256 and salt."""
    return hashlib.sha256(f"sleep_salt_2026_{password}".encode("utf-8")).hexdigest()


class SleepDatabaseManager:
    """
    Manages persistent storage for user authentication, role-based profiles,
    daily tracking logs, and admin population health monitoring.
    Supports PostgreSQL and embedded SQLite with automatic graceful fallback.
    """

    def __init__(
        self,
        db_path: Path = SQLITE_DB_PATH,
        db_type: Optional[str] = None,
        pg_host: Optional[str] = None,
        pg_port: Optional[int] = None,
        pg_database: Optional[str] = None,
        pg_user: Optional[str] = None,
        pg_password: Optional[str] = None,
        database_url: Optional[str] = None,
    ):
        self.requested_db_type = (db_type or DB_TYPE).lower()
        self.sqlite_path = Path(db_path)
        self.pg_host = pg_host or PG_HOST
        self.pg_port = pg_port or PG_PORT
        self.pg_database = pg_database or PG_DATABASE
        self.pg_user = pg_user or PG_USER
        self.pg_password = pg_password or PG_PASSWORD
        self.database_url = database_url or DATABASE_URL

        # Determine active DB type with safe fallback
        self.db_type = self._determine_db_type()
        self.init_db()
        self.seed_default_users()
        self.seed_sample_daily_records()

    def _determine_db_type(self) -> str:
        """Determines active database engine, testing PostgreSQL connectivity if requested."""
        if self.requested_db_type == "postgresql":
            if not PSYCOPG2_AVAILABLE:
                print("[DatabaseManager] Notice: 'psycopg2' is not installed.")
                print("[DatabaseManager] To connect to PostgreSQL: pip install psycopg2-binary")
                print(f"[DatabaseManager] Operating with embedded SQLite fallback at: {self.sqlite_path}")
                return "sqlite"
            try:
                conn = self._connect_postgres()
                conn.close()
                target_desc = self.database_url if self.database_url else f"{self.pg_host}:{self.pg_port}/{self.pg_database}"
                print(f"[DatabaseManager] Connected successfully to PostgreSQL at {target_desc}")
                return "postgresql"
            except Exception as e:
                print(f"[DatabaseManager] Warning: Could not connect to PostgreSQL ({e}).")
                print(f"[DatabaseManager] Operating with embedded SQLite fallback at: {self.sqlite_path}")
                return "sqlite"
        return "sqlite"

    def _connect_postgres(self):
        """Creates a PostgreSQL connection with DictCursor."""
        if not PSYCOPG2_AVAILABLE:
            raise RuntimeError("psycopg2 is not installed.")
        if self.database_url:
            return psycopg2.connect(self.database_url, cursor_factory=DictCursor)
        return psycopg2.connect(
            host=self.pg_host,
            port=self.pg_port,
            dbname=self.pg_database,
            user=self.pg_user,
            password=self.pg_password,
            cursor_factory=DictCursor,
        )

    def _connect_sqlite(self) -> sqlite3.Connection:
        """Creates an SQLite connection with sqlite3.Row factory."""
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _get_connection(self):
        """Returns an active connection for current database engine."""
        if self.db_type == "postgresql":
            return self._connect_postgres()
        return self._connect_sqlite()

    def _format_sql(self, sql: str) -> str:
        """Translates SQL parameter placeholders ('?' for SQLite, '%s' for PostgreSQL)."""
        if self.db_type == "postgresql":
            return sql.replace("?", "%s")
        return sql

    def init_db(self):
        """Initializes tables for authentication, forecast logs, and profiles."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()

            if self.db_type == "postgresql":
                # PostgreSQL Schema
                cursor.execute("""
                CREATE TABLE IF NOT EXISTS app_users (
                    id SERIAL PRIMARY KEY,
                    username VARCHAR(255) UNIQUE NOT NULL,
                    password_hash VARCHAR(255) NOT NULL,
                    role VARCHAR(50) NOT NULL DEFAULT 'user',
                    full_name VARCHAR(255) NOT NULL,
                    gender VARCHAR(50) DEFAULT 'Male',
                    age INTEGER DEFAULT 30,
                    occupation VARCHAR(255) DEFAULT 'Software Engineer',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """)

                cursor.execute("""
                CREATE TABLE IF NOT EXISTS sleep_forecast_records (
                    id SERIAL PRIMARY KEY,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    record_date DATE,
                    user_name VARCHAR(255) DEFAULT 'Anonymous User',
                    gender VARCHAR(50),
                    age INTEGER,
                    occupation VARCHAR(255),
                    sleep_duration REAL,
                    physical_activity INTEGER,
                    stress_level INTEGER,
                    daily_steps INTEGER,
                    bmi_category VARCHAR(50),
                    systolic_bp INTEGER,
                    diastolic_bp INTEGER,
                    pulse_pressure INTEGER,
                    heart_rate INTEGER,
                    predicted_disorder VARCHAR(100),
                    disorder_confidence REAL,
                    probabilities_json TEXT,
                    predicted_quality REAL,
                    cluster_id INTEGER,
                    persona_title VARCHAR(255),
                    cohort_risk VARCHAR(50),
                    shap_drivers_json TEXT,
                    recommendations_json TEXT
                );
                """)

                # PostgreSQL Performance Indexes
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_records_user_name ON sleep_forecast_records(user_name);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_records_date ON sleep_forecast_records(record_date);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_users_username ON app_users(username);")

            else:
                # SQLite Schema
                cursor.execute("""
                CREATE TABLE IF NOT EXISTS app_users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    full_name TEXT NOT NULL,
                    gender TEXT DEFAULT 'Male',
                    age INTEGER DEFAULT 30,
                    occupation TEXT DEFAULT 'Software Engineer',
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                );
                """)

                cursor.execute("""
                CREATE TABLE IF NOT EXISTS sleep_forecast_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    record_date DATE,
                    user_name TEXT DEFAULT 'Anonymous User',
                    gender TEXT,
                    age INTEGER,
                    occupation TEXT,
                    sleep_duration REAL,
                    physical_activity INTEGER,
                    stress_level INTEGER,
                    daily_steps INTEGER,
                    bmi_category TEXT,
                    systolic_bp INTEGER,
                    diastolic_bp INTEGER,
                    pulse_pressure INTEGER,
                    heart_rate INTEGER,
                    predicted_disorder TEXT,
                    disorder_confidence REAL,
                    probabilities_json TEXT,
                    predicted_quality REAL,
                    cluster_id INTEGER,
                    persona_title TEXT,
                    cohort_risk TEXT,
                    shap_drivers_json TEXT,
                    recommendations_json TEXT
                );
                """)

                cursor.execute("PRAGMA table_info(sleep_forecast_records)")
                columns = [row["name"] for row in cursor.fetchall()]
                if "record_date" not in columns:
                    cursor.execute("ALTER TABLE sleep_forecast_records ADD COLUMN record_date DATE")

            conn.commit()
        finally:
            conn.close()

    # ================= AUTHENTICATION & USER MANAGEMENT =================

    def seed_default_users(self):
        """Seeds default Admin and Patient accounts if not already created."""
        defaults = [
            ("admin", "admin123", "admin", "Dr. Sarah Admin", "Female", 40, "Sleep Specialist"),
            ("alex", "alex123", "user", "Alex Morgan", "Male", 32, "Software Engineer"),
            ("elena", "elena123", "user", "Elena Rostova", "Female", 44, "Nurse"),
            ("david", "david123", "user", "David Chen", "Male", 30, "Accountant"),
        ]
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            for username, pwd, role, full_name, gender, age, occ in defaults:
                query_check = self._format_sql("SELECT id FROM app_users WHERE LOWER(username) = LOWER(?)")
                cursor.execute(query_check, (username,))
                if not cursor.fetchone():
                    query_insert = self._format_sql("""
                    INSERT INTO app_users (username, password_hash, role, full_name, gender, age, occupation)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """)
                    cursor.execute(query_insert, (username, hash_password(pwd), role, full_name, gender, age, occ))
            conn.commit()
        finally:
            conn.close()

    def authenticate_user(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        """Verifies credentials and returns user profile dict if valid."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            query = self._format_sql("""
            SELECT id, username, password_hash, role, full_name, gender, age, occupation, created_at
            FROM app_users WHERE LOWER(username) = LOWER(?)
            """)
            cursor.execute(query, (username.strip(),))
            row = cursor.fetchone()
            if row and row["password_hash"] == hash_password(password):
                return {
                    "id": row["id"],
                    "username": row["username"],
                    "role": row["role"],
                    "full_name": row["full_name"],
                    "gender": row["gender"],
                    "age": row["age"],
                    "occupation": row["occupation"],
                }
            return None
        finally:
            conn.close()

    def register_user(
        self,
        username: str,
        password: str,
        full_name: str,
        role: str = "user",
        gender: str = "Male",
        age: int = 30,
        occupation: str = "Engineer",
    ) -> Tuple[bool, str]:
        """Registers a new user or admin."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            query_check = self._format_sql("SELECT id FROM app_users WHERE LOWER(username) = LOWER(?)")
            cursor.execute(query_check, (username.strip(),))
            if cursor.fetchone():
                return False, "Username already exists. Please choose another."

            query_insert = self._format_sql("""
            INSERT INTO app_users (username, password_hash, role, full_name, gender, age, occupation)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """)
            cursor.execute(query_insert, (username.strip(), hash_password(password), role, full_name.strip(), gender, age, occupation))
            conn.commit()
            return True, "User registered successfully."
        except Exception as e:
            return False, str(e)
        finally:
            conn.close()

    def get_all_users(self) -> List[Dict[str, Any]]:
        """Returns all registered users for admin portal."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT id, username, role, full_name, gender, age, occupation, created_at FROM app_users ORDER BY id ASC")
            rows = cursor.fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def delete_user(self, identifier: Any, admin_username: Optional[str] = None) -> Tuple[bool, str]:
        """
        Deletes a user and their associated health forecast records.
        Protects the active administrator and prevents deletion of the sole admin account.
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor()

            # Look up by ID or by username
            if isinstance(identifier, int) or (isinstance(identifier, str) and identifier.isdigit()):
                query_lookup = self._format_sql("SELECT * FROM app_users WHERE id = ?")
                cursor.execute(query_lookup, (int(identifier),))
            else:
                query_lookup = self._format_sql("SELECT * FROM app_users WHERE LOWER(username) = LOWER(?)")
                cursor.execute(query_lookup, (str(identifier).strip(),))

            user_row = cursor.fetchone()
            if not user_row:
                # Check if identifier matches a user_name in records even if not in app_users
                query_cnt = self._format_sql("SELECT COUNT(*) as cnt FROM sleep_forecast_records WHERE LOWER(user_name) = LOWER(?)")
                cursor.execute(query_cnt, (str(identifier).strip(),))
                rec_cnt = cursor.fetchone()["cnt"]
                if rec_cnt > 0:
                    query_del_rec = self._format_sql("DELETE FROM sleep_forecast_records WHERE LOWER(user_name) = LOWER(?)")
                    cursor.execute(query_del_rec, (str(identifier).strip(),))
                    conn.commit()
                    return True, f"Purged {rec_cnt} records for user '{identifier}'."
                return False, f"User '{identifier}' not found."

            user = dict(user_row)

            # Safeguards for admin accounts
            if user["role"] == "admin":
                if admin_username and user["username"].lower() == admin_username.lower():
                    return False, "Cannot delete your own active administrator account."

                cursor.execute("SELECT COUNT(*) as cnt FROM app_users WHERE role = 'admin'")
                admin_count = cursor.fetchone()["cnt"]
                if admin_count <= 1:
                    return False, "Cannot delete the sole administrator account of the system."

            # Delete associated forecast records
            query_del_recs = self._format_sql("""
            DELETE FROM sleep_forecast_records 
            WHERE LOWER(user_name) = LOWER(?) OR LOWER(user_name) = LOWER(?)
            """)
            cursor.execute(query_del_recs, (user["full_name"], user["username"]))
            deleted_records = cursor.rowcount

            # Delete from app_users
            query_del_user = self._format_sql("DELETE FROM app_users WHERE id = ?")
            cursor.execute(query_del_user, (user["id"],))
            conn.commit()

            return True, f"Successfully deleted user '{user['full_name']}' (@{user['username']}) and removed {deleted_records} daily record(s)."
        except Exception as e:
            return False, f"Database error while deleting user: {e}"
        finally:
            conn.close()

    # ================= FORECAST LOGGING & RECORD RETRIEVAL =================

    def save_forecast(
        self,
        user_input: Dict[str, Any],
        forecast_output: Dict[str, Any],
        user_name: str = "Anonymous User",
        record_date: Optional[str] = None,
    ) -> int:
        """Saves an individual forecast into the database and returns record ID."""
        clf = forecast_output.get("disorder_classification", {})
        reg = forecast_output.get("sleep_quality_regression", {})
        clt = forecast_output.get("lifestyle_profiling", {})
        rec = forecast_output.get("personalized_interventions", {})
        shap_data = forecast_output.get("shap_explainability", {})

        sys_bp = int(user_input.get("Systolic_BP", 120))
        dia_bp = int(user_input.get("Diastolic_BP", 80))
        pulse_press = sys_bp - dia_bp

        if not record_date:
            record_date = datetime.now().strftime("%Y-%m-%d")

        conn = self._get_connection()
        try:
            cursor = conn.cursor()

            params = (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                record_date,
                user_name,
                user_input.get("Gender", "Unknown"),
                int(user_input.get("Age", 30)),
                user_input.get("Occupation", "Unknown"),
                float(user_input.get("Sleep Duration", 7.0)),
                int(user_input.get("Physical Activity Level", 45)),
                int(user_input.get("Stress Level", 5)),
                int(user_input.get("Daily Steps", 6000)),
                user_input.get("BMI Category", "Normal"),
                sys_bp,
                dia_bp,
                pulse_press,
                int(user_input.get("Heart Rate", 72)),
                clf.get("predicted_class", "No Disorder"),
                float(clf.get("confidence", 0.0)),
                json.dumps(clf.get("probabilities", {})),
                float(reg.get("predicted_score", 0.0)),
                int(clt.get("cluster_id", 0)),
                clt.get("persona_title", ""),
                clt.get("risk_level", ""),
                json.dumps(shap_data.get("classification_contributions", [])[:6]),
                json.dumps(rec.get("key_recommendations", [])),
            )

            if self.db_type == "postgresql":
                sql = self._format_sql("""
                INSERT INTO sleep_forecast_records (
                    timestamp, record_date, user_name, gender, age, occupation,
                    sleep_duration, physical_activity, stress_level, daily_steps,
                    bmi_category, systolic_bp, diastolic_bp, pulse_pressure, heart_rate,
                    predicted_disorder, disorder_confidence, probabilities_json,
                    predicted_quality, cluster_id, persona_title, cohort_risk,
                    shap_drivers_json, recommendations_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                RETURNING id;
                """)
                cursor.execute(sql, params)
                row = cursor.fetchone()
                conn.commit()
                return row["id"] if isinstance(row, dict) else row[0]
            else:
                sql = """
                INSERT INTO sleep_forecast_records (
                    timestamp, record_date, user_name, gender, age, occupation,
                    sleep_duration, physical_activity, stress_level, daily_steps,
                    bmi_category, systolic_bp, diastolic_bp, pulse_pressure, heart_rate,
                    predicted_disorder, disorder_confidence, probabilities_json,
                    predicted_quality, cluster_id, persona_title, cohort_risk,
                    shap_drivers_json, recommendations_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """
                cursor.execute(sql, params)
                conn.commit()
                return cursor.lastrowid
        finally:
            conn.close()

    def get_all_records(self, user_name: Optional[str] = None, limit: int = 150) -> pd.DataFrame:
        """Retrieves historical records as a pandas DataFrame."""
        conn = self._get_connection()
        try:
            if user_name and user_name != "All Users":
                query = self._format_sql(
                    "SELECT * FROM sleep_forecast_records WHERE user_name = ? ORDER BY record_date DESC, id DESC LIMIT ?"
                )
                df = pd.read_sql_query(query, conn, params=(user_name, limit))
            else:
                query = f"SELECT * FROM sleep_forecast_records ORDER BY record_date DESC, id DESC LIMIT {limit}"
                df = pd.read_sql_query(query, conn)
            return df
        finally:
            conn.close()

    def get_distinct_users(self) -> List[str]:
        """Returns list of unique user names who logged records."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT DISTINCT user_name FROM sleep_forecast_records WHERE user_name IS NOT NULL ORDER BY user_name")
            rows = cursor.fetchall()
            users = [r[0] for r in rows if r[0]]
            return users if users else ["Anonymous User"]
        finally:
            conn.close()

    def get_analytics_payload(self, user_name: Optional[str] = None) -> Dict[str, Any]:
        """Generates analytical metrics and time-series arrays for charting."""
        df = self.get_all_records(user_name=user_name, limit=100)

        if df.empty:
            return {
                "total_records": 0,
                "users_list": self.get_distinct_users(),
                "kpis": {},
                "timeseries": {"dates": [], "sleep_duration": [], "quality": [], "stress": [], "steps": [], "heart_rate": []},
                "disorder_distribution": {},
                "records_table": [],
            }

        df_sorted = df.sort_values(by=["record_date", "id"], ascending=True).reset_index(drop=True)

        avg_sleep = round(float(df["sleep_duration"].mean()), 2)
        avg_quality = round(float(df["predicted_quality"].mean()), 2)
        avg_stress = round(float(df["stress_level"].mean()), 1)
        avg_steps = int(round(float(df["daily_steps"].mean())))
        avg_hr = int(round(float(df["heart_rate"].mean())))

        disorder_counts = df["predicted_disorder"].value_counts().to_dict()
        top_disorder = df["predicted_disorder"].mode()[0] if not df["predicted_disorder"].empty else "No Disorder"

        dates = df_sorted["record_date"].fillna(df_sorted["timestamp"].astype(str).str.slice(0, 10)).tolist()
        clean_dates = [str(d)[-5:] if len(str(d)) >= 10 else str(d) for d in dates]

        timeseries = {
            "dates": clean_dates,
            "full_dates": [str(d) for d in dates],
            "sleep_duration": df_sorted["sleep_duration"].round(1).tolist(),
            "quality": df_sorted["predicted_quality"].round(1).tolist(),
            "stress": df_sorted["stress_level"].tolist(),
            "steps": df_sorted["daily_steps"].tolist(),
            "heart_rate": df_sorted["heart_rate"].tolist(),
            "disorders": df_sorted["predicted_disorder"].tolist(),
            "systolic_bp": df_sorted["systolic_bp"].tolist(),
        }

        table_rows = []
        for _, row in df.head(50).iterrows():
            table_rows.append({
                "id": int(row["id"]),
                "date": str(row.get("record_date") or str(row["timestamp"])[:10]),
                "user_name": str(row["user_name"]),
                "occupation": str(row["occupation"]),
                "sleep_duration": float(row["sleep_duration"]),
                "predicted_quality": float(row["predicted_quality"]),
                "stress_level": int(row["stress_level"]),
                "daily_steps": int(row["daily_steps"]),
                "blood_pressure": f"{int(row['systolic_bp'])}/{int(row['diastolic_bp'])}",
                "heart_rate": int(row["heart_rate"]),
                "predicted_disorder": str(row["predicted_disorder"]),
                "confidence": round(float(row.get("disorder_confidence") or 0.8) * 100, 1),
                "persona_title": str(row.get("persona_title") or "General"),
            })

        return {
            "total_records": len(df),
            "users_list": self.get_distinct_users(),
            "selected_user": user_name or "All Users",
            "kpis": {
                "avg_sleep_duration": avg_sleep,
                "avg_sleep_quality": avg_quality,
                "avg_stress_level": avg_stress,
                "avg_daily_steps": avg_steps,
                "avg_heart_rate": avg_hr,
                "dominant_disorder": top_disorder,
            },
            "timeseries": timeseries,
            "disorder_distribution": disorder_counts,
            "records_table": table_rows,
        }

    # ================= CLINICAL ADMIN PORTAL ANALYTICS =================

    def get_admin_dashboard_metrics(self) -> Dict[str, Any]:
        """
        Aggregates clinical population health metrics for Admin Page:
        - Total registered users and logged records
        - High-risk patients triage (Sleep Apnea & severe hypertension)
        - Population disorder distribution
        - Roster of all patients with latest recorded vitals and model predictions
        """
        all_users = self.get_all_users()
        all_records = self.get_all_records(limit=500)

        total_patients = len([u for u in all_users if u["role"] == "user"])
        total_logs = len(all_records)

        high_risk_list = []
        patient_roster = []

        # Find latest record per user
        latest_map = {}
        if not all_records.empty:
            sorted_recs = all_records.sort_values(by=["record_date", "id"], ascending=False)
            for _, r in sorted_recs.iterrows():
                key = str(r["user_name"]).strip().lower()
                if key not in latest_map:
                    latest_map[key] = r

        # Build roster starting from all registered patient accounts
        for u in all_users:
            if u["role"] == "admin":
                continue

            fn_key = str(u["full_name"]).strip().lower()
            un_key = str(u["username"]).strip().lower()
            r = latest_map.get(fn_key)
            if r is None:
                r = latest_map.get(un_key)

            if r is not None:
                disorder = r["predicted_disorder"]
                sys_bp = int(r["systolic_bp"])
                stress = int(r["stress_level"])
                quality = float(r["predicted_quality"])
                is_high_risk = (disorder == "Sleep Apnea") or (sys_bp >= 140) or (stress >= 8 and quality < 5.5)

                item = {
                    "user_id": u["id"],
                    "username": u["username"],
                    "user_name": u["full_name"],
                    "role": u["role"],
                    "gender": u["gender"],
                    "age": u["age"],
                    "occupation": u["occupation"],
                    "record_date": str(r.get("record_date") or str(r["timestamp"])[:10]),
                    "latest_sleep": float(r["sleep_duration"]),
                    "latest_quality": quality,
                    "stress_level": stress,
                    "blood_pressure": f"{sys_bp}/{int(r['diastolic_bp'])}",
                    "disorder": disorder,
                    "cohort": str(r.get("persona_title") or "General"),
                    "risk_flag": "🔴 HIGH RISK" if is_high_risk else ("🟡 MODERATE" if disorder == "Insomnia" else "🟢 NORMAL"),
                    "can_delete": True,
                }
            else:
                item = {
                    "user_id": u["id"],
                    "username": u["username"],
                    "user_name": u["full_name"],
                    "role": u["role"],
                    "gender": u["gender"],
                    "age": u["age"],
                    "occupation": u["occupation"],
                    "record_date": "No logs yet",
                    "latest_sleep": "--",
                    "latest_quality": "--",
                    "stress_level": "--",
                    "blood_pressure": "--",
                    "disorder": "None Logged",
                    "cohort": "--",
                    "risk_flag": "⚪ NEW PATIENT",
                    "can_delete": True,
                }

            patient_roster.append(item)
            if item.get("risk_flag") == "🔴 HIGH RISK":
                high_risk_list.append(item)

        disorder_dist = all_records["predicted_disorder"].value_counts().to_dict() if not all_records.empty else {}

        return {
            "total_registered_patients": total_patients,
            "total_records_logged": total_logs,
            "high_risk_count": len(high_risk_list),
            "high_risk_patients": high_risk_list,
            "patient_roster": patient_roster,
            "disorder_distribution": disorder_dist,
            "population_averages": {
                "avg_sleep_duration": round(float(all_records["sleep_duration"].mean()), 2) if not all_records.empty else 0,
                "avg_quality_score": round(float(all_records["predicted_quality"].mean()), 2) if not all_records.empty else 0,
                "avg_daily_steps": int(round(float(all_records["daily_steps"].mean()))) if not all_records.empty else 0,
            },
        }

    def seed_sample_daily_records(self):
        """Seeds multi-day longitudinal records for sample users if Alex Morgan is not present."""
        if "Alex Morgan" in self.get_distinct_users():
            return

        base_date = datetime.now() - timedelta(days=8)

        alex_days = [
            {"day": 0, "sleep": 5.4, "stress": 8, "steps": 4200, "sys": 136, "dia": 88, "hr": 82, "quality": 5.1, "disorder": "Insomnia", "conf": 0.82, "cohort": "High-Stress Sleep-Deprived"},
            {"day": 1, "sleep": 5.6, "stress": 8, "steps": 4600, "sys": 134, "dia": 86, "hr": 80, "quality": 5.3, "disorder": "Insomnia", "conf": 0.79, "cohort": "High-Stress Sleep-Deprived"},
            {"day": 2, "sleep": 6.1, "stress": 7, "steps": 5800, "sys": 132, "dia": 85, "hr": 78, "quality": 6.0, "disorder": "No Disorder", "conf": 0.65, "cohort": "Sedentary / Moderate-Tension"},
            {"day": 3, "sleep": 6.5, "stress": 6, "steps": 7200, "sys": 128, "dia": 84, "hr": 75, "quality": 6.8, "disorder": "No Disorder", "conf": 0.78, "cohort": "Sedentary / Moderate-Tension"},
            {"day": 4, "sleep": 6.8, "stress": 5, "steps": 8100, "sys": 126, "dia": 82, "hr": 73, "quality": 7.3, "disorder": "No Disorder", "conf": 0.86, "cohort": "Optimal Healthy Sleepers"},
            {"day": 5, "sleep": 7.2, "stress": 4, "steps": 9400, "sys": 122, "dia": 80, "hr": 69, "quality": 8.1, "disorder": "No Disorder", "conf": 0.92, "cohort": "Optimal Healthy Sleepers"},
            {"day": 6, "sleep": 7.5, "stress": 3, "steps": 10200, "sys": 120, "dia": 78, "hr": 67, "quality": 8.6, "disorder": "No Disorder", "conf": 0.95, "cohort": "Optimal Healthy Sleepers"},
        ]

        elena_days = [
            {"day": 0, "sleep": 5.1, "stress": 9, "steps": 3900, "sys": 142, "dia": 92, "hr": 86, "quality": 4.6, "disorder": "Sleep Apnea", "conf": 0.84, "cohort": "High-Stress Sleep-Deprived"},
            {"day": 1, "sleep": 5.2, "stress": 8, "steps": 4100, "sys": 140, "dia": 90, "hr": 84, "quality": 4.9, "disorder": "Sleep Apnea", "conf": 0.81, "cohort": "High-Stress Sleep-Deprived"},
            {"day": 2, "sleep": 6.0, "stress": 7, "steps": 5200, "sys": 138, "dia": 88, "hr": 80, "quality": 5.8, "disorder": "Insomnia", "conf": 0.69, "cohort": "High-Stress Sleep-Deprived"},
            {"day": 3, "sleep": 5.5, "stress": 8, "steps": 4500, "sys": 141, "dia": 91, "hr": 83, "quality": 5.0, "disorder": "Sleep Apnea", "conf": 0.80, "cohort": "High-Stress Sleep-Deprived"},
            {"day": 4, "sleep": 6.4, "stress": 6, "steps": 6000, "sys": 135, "dia": 86, "hr": 78, "quality": 6.4, "disorder": "No Disorder", "conf": 0.71, "cohort": "Sedentary / Moderate-Tension"},
            {"day": 5, "sleep": 6.6, "stress": 5, "steps": 6800, "sys": 132, "dia": 84, "hr": 75, "quality": 6.9, "disorder": "No Disorder", "conf": 0.77, "cohort": "Sedentary / Moderate-Tension"},
        ]

        david_days = [
            {"day": 0, "sleep": 7.4, "stress": 4, "steps": 8500, "sys": 120, "dia": 78, "hr": 68, "quality": 8.0, "disorder": "No Disorder", "conf": 0.91, "cohort": "Optimal Healthy Sleepers"},
            {"day": 1, "sleep": 7.6, "stress": 3, "steps": 9100, "sys": 118, "dia": 76, "hr": 66, "quality": 8.3, "disorder": "No Disorder", "conf": 0.94, "cohort": "Optimal Healthy Sleepers"},
            {"day": 2, "sleep": 7.8, "stress": 3, "steps": 9600, "sys": 119, "dia": 77, "hr": 65, "quality": 8.5, "disorder": "No Disorder", "conf": 0.96, "cohort": "Optimal Healthy Sleepers"},
        ]

        all_seeded = [
            ("Alex Morgan", "Male", 32, "Software Engineer", "Overweight", alex_days),
            ("Elena Rostova", "Female", 44, "Nurse", "Obese", elena_days),
            ("David Chen", "Male", 30, "Accountant", "Normal", david_days),
        ]

        for user_name, gender, age, occ, bmi, days in all_seeded:
            for item in days:
                rec_date = (base_date + timedelta(days=item["day"])).strftime("%Y-%m-%d")
                user_inp = {
                    "Gender": gender,
                    "Age": age,
                    "Occupation": occ,
                    "Sleep Duration": item["sleep"],
                    "Physical Activity Level": int(item["steps"] / 110),
                    "Stress Level": item["stress"],
                    "Daily Steps": item["steps"],
                    "BMI Category": bmi,
                    "Systolic_BP": item["sys"],
                    "Diastolic_BP": item["dia"],
                    "Heart Rate": item["hr"],
                }
                mock_out = {
                    "disorder_classification": {
                        "predicted_class": item["disorder"],
                        "confidence": item["conf"],
                        "probabilities": {item["disorder"]: item["conf"], "No Disorder": 1.0 - item["conf"]},
                    },
                    "sleep_quality_regression": {"predicted_score": item["quality"]},
                    "lifestyle_profiling": {
                        "cluster_id": 0 if "Optimal" in item["cohort"] else (1 if "Moderate" in item["cohort"] else 2),
                        "persona_title": item["cohort"],
                        "risk_level": "High" if "High" in item["cohort"] else "Low",
                    },
                    "personalized_interventions": {"key_recommendations": ["Follow regular sleep window."]},
                    "shap_explainability": {
                        "classification_contributions": [{"feature": "Stress Level", "shap_value": 0.25 if item["stress"] > 6 else -0.15}]
                    },
                }
                self.save_forecast(user_inp, mock_out, user_name=user_name, record_date=rec_date)

    def get_record_count(self) -> int:
        """Returns total number of saved individual records."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM sleep_forecast_records")
            return cursor.fetchone()[0]
        finally:
            conn.close()
