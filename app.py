
import os
import hashlib
from datetime import datetime, timedelta
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import (
    Flask, render_template, request, redirect, url_for, send_file, flash
)
import pandas as pd

APP_DIR = os.path.abspath(os.path.dirname(__file__))
STATIC_DIR = os.path.join(APP_DIR, "static")
DATA_DIR = os.path.join(APP_DIR, "data")
OUT_DIR = os.path.join(APP_DIR, "output")
UPLOAD_DIR = os.path.join(APP_DIR, "uploads")

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

DEFAULT_CSV = os.path.join(DATA_DIR, "sample_data.csv")

ALLOWED_EXT = {"csv"}

app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "dev-secret-change-for-prod")

PROCESSING_RULES = {
    "Syringe": "Incineration",
    "IV Bottle": "Recycling",
    "Gloves": "Sterilization",
    "Mask": "Recycling",
    "Packaging": "Recycling",
    "Catheter": "Incineration",
    "Tube": "Sterilization",
    "IV Set": "Recycling",
    "Needle": "Incineration"
}

IMPACT_FACTOR = {
    "Syringe": 3, "IV Bottle": 2, "Gloves": 1, "Mask": 1,
    "Packaging": 1, "Catheter": 3, "Tube": 2, "IV Set": 2, "Needle": 3
}

COST_MAP = {
    "Syringe": 5.0, "IV Bottle": 10.0, "Gloves": 0.5, "Mask": 2.0,
    "Packaging": 0.2, "Catheter": 15.0, "Tube": 3.0, "IV Set": 8.0, "Needle": 1.0
}

WARNING_LIMIT_PATIENT_DAY = 300
CRITICAL_LIMIT_PATIENT_DAY = 700
WARNING_LIMIT_DEPT_DAY = 2000
CRITICAL_LIMIT_DEPT_DAY = 5000
HOSPITAL_DAILY_LIMIT = 15000

CO2_PER_G = 2.5

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    for c in df.columns:
        lc = c.strip().lower()
        if lc in ("patient_id", "patientid", "patient id"):
            mapping[c] = "patient_id"
        elif lc in ("department", "dept"):
            mapping[c] = "department"
        elif lc in ("procedure", "procedures"):
            mapping[c] = "procedure"
        elif lc in ("plastic_item", "plastic item", "plastic", "item", "plastic_type"):
            mapping[c] = "plastic_type"
        elif lc in ("quantity", "qty"):
            mapping[c] = "quantity"
        elif lc in ("weight_g", "weight", "weight (g)"):
            mapping[c] = "weight_g"
        elif lc in ("date", "visit_date", "day"):
            mapping[c] = "date"
    return df.rename(columns=mapping)

def deterministic_date_for_patient(pid: str, span_days: int = 30) -> datetime.date:
    today = datetime.now().date()
    start = today - timedelta(days=span_days - 1)
    h = hashlib.md5(str(pid).encode()).hexdigest()
    num = int(h[:8], 16)
    offset = num % span_days
    return start + timedelta(days=offset)

def safe_processing(name: str) -> str:
    if name in PROCESSING_RULES:
        return PROCESSING_RULES[name]
    ln = str(name).lower()
    if "syring" in ln or "needle" in ln:
        return "Incineration (Sharps)"
    if "glove" in ln:
        return "Sterilization"
    if "packag" in ln or "bottle" in ln:
        return "Recycling"
    return "Check Manually"

def safe_impact(name: str) -> float:
    return IMPACT_FACTOR.get(name, 2.0)

def safe_cost(name: str) -> float:
    return COST_MAP.get(name, 1.0)

def get_active_csv_path():
    active = os.path.join(DATA_DIR, "active.csv")
    if os.path.exists(active):
        return active
    if os.path.exists(DEFAULT_CSV):
        return DEFAULT_CSV
    uploads = [os.path.join(UPLOAD_DIR, f) for f in os.listdir(UPLOAD_DIR) if f.lower().endswith(".csv")]
    return uploads[0] if uploads else None

def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = normalize_columns(df)
    required = ["patient_id", "department", "plastic_type", "weight_g"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV missing required columns: {missing}")
    df["weight_g"] = pd.to_numeric(df["weight_g"], errors="coerce").fillna(0.0).astype(float)
    if "quantity" in df.columns:
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(1).astype(int)
    else:
        df["quantity"] = 1
    df["patient_id"] = df["patient_id"].astype(str).str.strip()
    df["department"] = df["department"].astype(str).str.strip()
    df["plastic_type"] = df["plastic_type"].astype(str).str.strip()
    if "date" in df.columns:
        df["date"] = df["date"].astype(str).str.strip()
        df["date_parsed"] = pd.to_datetime(df["date"], errors="coerce", format="mixed")
        valid_dates = df["date_parsed"].notna()
        if valid_dates.any():
            df.loc[valid_dates, "date"] = df.loc[valid_dates, "date_parsed"].dt.date
        missing_mask = df["date_parsed"].isna()
        if missing_mask.any():
            df.loc[missing_mask, "date"] = df.loc[missing_mask, "patient_id"].apply(deterministic_date_for_patient)
        df.drop(columns=["date_parsed"], inplace=True)
    else:
        df["date"] = df["patient_id"].apply(deterministic_date_for_patient)
    return df

def enrich(df: pd.DataFrame) -> pd.DataFrame:
    df["impact_factor"] = df["plastic_type"].apply(safe_impact)
    df["item_ecoscore"] = (df["weight_g"] / 100.0) * df["impact_factor"]
    df["processing"] = df["plastic_type"].apply(safe_processing)
    df["unit_cost"] = df["plastic_type"].apply(safe_cost)
    df["row_cost"] = df["unit_cost"] * df["quantity"]
    df["co2_g"] = df["weight_g"] * CO2_PER_G
    return df

def aggregate(df: pd.DataFrame) -> dict:
    per_patient = df.groupby("patient_id").agg(
        total_weight_g=("weight_g", "sum"),
        total_items=("quantity", "sum"),
        total_ecoscore=("item_ecoscore", "sum"),
        departments_seen=("department", lambda x: ", ".join(sorted(x.unique())))
    ).reset_index()

    per_patient_dept_day = df.groupby(["patient_id", "department", "date"]).agg(
        weight_g=("weight_g", "sum"),
        items=("quantity", "sum"),
        ecoscore=("item_ecoscore", "sum")
    ).reset_index()

    dept_day = df.groupby(["department", "date"]).agg(
        total_weight_g=("weight_g", "sum"),
        total_items=("quantity", "sum"),
        total_ecoscore=("item_ecoscore", "sum")
    ).reset_index()

    plastic_totals = df.groupby("plastic_type").agg(
        total_weight_g=("weight_g", "sum"),
        total_items=("quantity", "sum"),
        processing_mode=("processing", lambda x: x.mode().iloc[0] if len(x) > 0 else "")
    ).reset_index().sort_values("total_weight_g", ascending=False)

    hospital_day = df.groupby("date").agg(
        hospital_weight_g=("weight_g", "sum"),
        hospital_items=("quantity", "sum"),
        hospital_ecoscore=("item_ecoscore", "sum")
    ).reset_index().sort_values("date")

    top_patients = per_patient.sort_values("total_weight_g", ascending=False)
    top_depts = dept_day.groupby("department").agg(total_weight_g=("total_weight_g", "sum")).reset_index().sort_values("total_weight_g", ascending=False)

    return {
        "per_patient": per_patient,
        "per_patient_dept_day": per_patient_dept_day,
        "dept_day": dept_day,
        "plastic_totals": plastic_totals,
        "hospital_day": hospital_day,
        "top_patients": top_patients,
        "top_depts": top_depts
    }

def generate_alerts(summaries: dict) -> pd.DataFrame:
    alerts = []
    ppdd = summaries["per_patient_dept_day"]
    patient_day = ppdd.groupby(["patient_id", "date"])["weight_g"].sum().reset_index()
    for _, r in patient_day.iterrows():
        w = r["weight_g"]
        if w > CRITICAL_LIMIT_PATIENT_DAY:
            alerts.append({"category": "patient_day", "patient_id": r["patient_id"], "date": str(r["date"]), "weight_g": w, "level": "CRITICAL", "message": "Patient daily critical"})
        elif w > WARNING_LIMIT_PATIENT_DAY:
            alerts.append({"category": "patient_day", "patient_id": r["patient_id"], "date": str(r["date"]), "weight_g": w, "level": "WARNING", "message": "Patient daily warning"})
    dept_day = summaries["dept_day"]
    dept_totals = dept_day.groupby(["department", "date"])["total_weight_g"].sum().reset_index()
    for _, r in dept_totals.iterrows():
        w = r["total_weight_g"]
        if w > CRITICAL_LIMIT_DEPT_DAY:
            alerts.append({"category": "dept_day", "department": r["department"], "date": str(r["date"]), "weight_g": w, "level": "CRITICAL", "message": "Department critical"})
        elif w > WARNING_LIMIT_DEPT_DAY:
            alerts.append({"category": "dept_day", "department": r["department"], "date": str(r["date"]), "weight_g": w, "level": "WARNING", "message": "Department warning"})
    hosp = summaries["hospital_day"]
    for _, r in hosp.iterrows():
        if r["hospital_weight_g"] > HOSPITAL_DAILY_LIMIT:
            alerts.append({"category": "hospital_day", "date": str(r["date"]), "weight_g": r["hospital_weight_g"], "level": "CRITICAL", "message": "Hospital exceeded daily limit"})
    return pd.DataFrame(alerts)

def anomaly_detection(df: pd.DataFrame, summaries: dict) -> pd.DataFrame:
    anomalies = []
    per_patient_day = summaries["per_patient_dept_day"].groupby(["patient_id", "date"])["weight_g"].sum().reset_index()
    patient_medians = per_patient_day.groupby("patient_id")["weight_g"].median().reset_index().rename(columns={"weight_g": "median_weight"})
    merged = per_patient_day.merge(patient_medians, on="patient_id", how="left")
    for _, r in merged.iterrows():
        if r["median_weight"] > 0 and r["weight_g"] > r["median_weight"] * 3:
            anomalies.append({"type": "patient_spike", "patient_id": r["patient_id"], "date": str(r["date"]), "weight_g": r["weight_g"], "median": r["median_weight"]})
    dept_medians = summaries["dept_day"].groupby("department")["total_weight_g"].median().reset_index().rename(columns={"total_weight_g": "median_weight"})
    merged_dept = summaries["dept_day"].merge(dept_medians, on="department", how="left")
    for _, r in merged_dept.iterrows():
        if r["median_weight"] > 0 and r["total_weight_g"] > r["median_weight"] * 3:
            anomalies.append({"type": "dept_spike", "department": r["department"], "date": str(r["date"]), "weight_g": r["total_weight_g"], "median": r["median_weight"]})
    return pd.DataFrame(anomalies)

def segregation_flags(df: pd.DataFrame) -> pd.DataFrame:
    def expected_bin(name):
        ln = str(name).lower()
        if "syring" in ln or "needle" in ln: return "Sharps"
        if "glove" in ln: return "Autoclave"
        if "catheter" in ln: return "Clinical Infectious"
        if "packag" in ln or "bottle" in ln: return "Recycle"
        return "General"
    df["expected_bin"] = df["plastic_type"].apply(expected_bin)
    df["seg_flag"] = df.apply(lambda r: (str(r["expected_bin"]).lower() not in str(r["processing"]).lower()), axis=1)
    flags = df[df["seg_flag"]].copy()
    return flags[["patient_id", "date", "plastic_type", "processing", "expected_bin", "weight_g"]]

@app.route("/")
def index():
    return render_template("index.html", default_csv=DEFAULT_CSV)

@app.route("/upload", methods=("GET", "POST"))
def upload():
    if request.method == "POST":
        f = request.files.get("file")
        if not f or not allowed_file(f.filename):
            flash("Please upload a CSV file with required columns.")
            return redirect(request.url)
        fname = f.filename
        save_path = os.path.join(UPLOAD_DIR, fname)
        f.save(save_path)
        active_path = os.path.join(DATA_DIR, "active.csv")
        pd.read_csv(save_path, dtype=str, keep_default_na=False).to_csv(active_path, index=False)
        flash("File uploaded and set active.")
        return redirect(url_for("dashboard"))
    return render_template("index.html", default_csv=DEFAULT_CSV)

@app.route("/dashboard")
def dashboard():
    path = get_active_csv_path()
    if path is None:
        flash("No CSV found. Upload one.")
        return redirect(url_for("upload"))
    df = load_csv(path)
    df = enrich(df)
    summaries = aggregate(df)
    alerts_df = generate_alerts(summaries)
    anomalies_df = anomaly_detection(df, summaries)
    seg_flags = segregation_flags(df)

    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUT_DIR, "processed_full_data.csv"), index=False)
    summaries["per_patient"].to_csv(os.path.join(OUT_DIR, "per_patient.csv"), index=False)
    summaries["per_patient_dept_day"].to_csv(os.path.join(OUT_DIR, "per_patient_dept_day.csv"), index=False)
    summaries["dept_day"].to_csv(os.path.join(OUT_DIR, "dept_day.csv"), index=False)
    summaries["plastic_totals"].to_csv(os.path.join(OUT_DIR, "plastic_totals.csv"), index=False)
    summaries["hospital_day"].to_csv(os.path.join(OUT_DIR, "hospital_day.csv"), index=False)
    alerts_df.to_csv(os.path.join(OUT_DIR, "alerts.csv"), index=False)
    anomalies_df.to_csv(os.path.join(OUT_DIR, "anomalies.csv"), index=False)
    seg_flags.to_csv(os.path.join(OUT_DIR, "segregation_flags.csv"), index=False)

    dept_totals = summaries["dept_day"].groupby("department")["total_weight_g"].sum().sort_values(ascending=False)
    plt.figure(figsize=(10,5))
    dept_totals.plot(kind="bar")
    plt.ylabel("Weight (g)")
    plt.tight_layout()
    dept_plot_path = os.path.join(STATIC_DIR, "dept_totals.png")
    plt.savefig(dept_plot_path)
    plt.close()

    plt.figure(figsize=(6,6))
    summaries["plastic_totals"].set_index("plastic_type")["total_weight_g"].plot(kind="pie", autopct="%1.1f%%")
    plt.ylabel("")
    plt.tight_layout()
    pie_path = os.path.join(STATIC_DIR, "plastic_pie.png")
    plt.savefig(pie_path)
    plt.close()

    hosp = summaries["hospital_day"]
    trend_path = os.path.join(STATIC_DIR, "hospital_trend.png")
    plt.figure(figsize=(9,4))
    if not hosp.empty:
        plt.plot(pd.to_datetime(hosp["date"]), hosp["hospital_weight_g"], marker="o")
        plt.ylabel("Weight (g)")
        plt.tight_layout()
        plt.savefig(trend_path)
    plt.close()

    per_patient_records = summaries["per_patient"].head(30).to_dict(orient="records")
    plastic_totals_records = summaries["plastic_totals"].head(30).to_dict(orient="records")
    num_alerts = len(alerts_df)

    return render_template(
        "dashboard.html",
        rows=len(df),
        per_patient=per_patient_records,
        plastic_totals=plastic_totals_records,
        num_alerts=num_alerts,
        dept_plot=os.path.basename(dept_plot_path),
        pie_plot=os.path.basename(pie_path),
        trend_plot=os.path.basename(trend_path)
    )

@app.route("/graphs")
def graphs_view():
    files = []
    for fname in ("dept_totals.png", "plastic_pie.png", "hospital_trend.png"):
        path = os.path.join(STATIC_DIR, fname)
        if os.path.exists(path):
            files.append(fname)
    return render_template("graphs.html", files=files)

@app.route("/alerts")
def alerts_view():
    path = get_active_csv_path()
    if path is None:
        flash("No CSV found. Upload one.")
        return redirect(url_for("upload"))
    df = load_csv(path); df = enrich(df)
    summaries = aggregate(df)
    alerts_df = generate_alerts(summaries)
    anomalies_df = anomaly_detection(df, summaries)
    seg_flags = segregation_flags(df)
    return render_template("alerts.html",
                           alerts=alerts_df.to_dict(orient="records"),
                           anomalies=anomalies_df.to_dict(orient="records"),
                           seg_flags=seg_flags.to_dict(orient="records"))

@app.route("/ecoscore")
def ecoscore_view():
    path = get_active_csv_path()
    if path is None:
        flash("No CSV found. Upload one.")
        return redirect(url_for("upload"))
    df = load_csv(path)
    df = enrich(df)
    
    total_ecoscore = df["item_ecoscore"].sum()
    total_co2 = df["co2_g"].sum()
    total_cost = df["row_cost"].sum()
    avg_ecoscore = total_ecoscore / df["patient_id"].nunique() if df["patient_id"].nunique() > 0 else 0
    
    plastic_ecoscore = df.groupby("plastic_type").agg(
        total_weight_g=("weight_g", "sum"),
        total_ecoscore=("item_ecoscore", "sum"),
        total_co2=("co2_g", "sum"),
        total_cost=("row_cost", "sum"),
        impact_factor=("impact_factor", "first")
    ).reset_index().sort_values("total_ecoscore", ascending=False)
    
    dept_ecoscore = df.groupby("department").agg(
        total_weight_g=("weight_g", "sum"),
        total_ecoscore=("item_ecoscore", "sum"),
        total_co2=("co2_g", "sum"),
        count=("patient_id", "count")
    ).reset_index()
    dept_ecoscore["avg_ecoscore"] = dept_ecoscore["total_ecoscore"] / dept_ecoscore["count"]
    dept_ecoscore = dept_ecoscore.sort_values("total_ecoscore", ascending=False)
    
    processing_summary = df.groupby("processing").agg(
        total_weight_g=("weight_g", "sum"),
        total_items=("quantity", "sum"),
        total_ecoscore=("item_ecoscore", "sum"),
        total_co2=("co2_g", "sum")
    ).reset_index().sort_values("total_weight_g", ascending=False)
    
    return render_template("ecoscore.html",
                           total_ecoscore=total_ecoscore,
                           total_co2=total_co2,
                           total_cost=total_cost,
                           avg_ecoscore=avg_ecoscore,
                           plastic_ecoscore=plastic_ecoscore.to_dict(orient="records"),
                           dept_ecoscore=dept_ecoscore.to_dict(orient="records"),
                           processing_summary=processing_summary.to_dict(orient="records"))

@app.route("/patients")
def patients_view():
    path = get_active_csv_path()
    if path is None:
        flash("No CSV found. Upload one.")
        return redirect(url_for("upload"))
    df = load_csv(path)
    df = enrich(df)
    summaries = aggregate(df)
    
    patients = df.groupby("patient_id").agg(
        total_weight_g=("weight_g", "sum"),
        total_items=("quantity", "sum"),
        total_ecoscore=("item_ecoscore", "sum"),
        total_co2=("co2_g", "sum"),
        departments_seen=("department", lambda x: ", ".join(sorted(x.unique())))
    ).reset_index().sort_values("total_weight_g", ascending=False)
    
    total_patients = len(patients)
    avg_weight_per_patient = patients["total_weight_g"].mean() if total_patients > 0 else 0
    avg_items_per_patient = patients["total_items"].mean() if total_patients > 0 else 0
    high_waste_patients = len(patients[patients["total_weight_g"] >= 300])
    
    patient_daily = summaries["per_patient_dept_day"].sort_values(["date", "patient_id"], ascending=[False, True]).rename(columns={
        "weight_g": "total_weight_g",
        "items": "total_items",
        "ecoscore": "total_ecoscore"
    })
    
    return render_template("patients.html",
                           patients=patients.to_dict(orient="records"),
                           patient_daily=patient_daily.to_dict(orient="records"),
                           total_patients=total_patients,
                           avg_weight_per_patient=avg_weight_per_patient,
                           avg_items_per_patient=avg_items_per_patient,
                           high_waste_patients=high_waste_patients)

@app.route("/departments")
def departments_view():
    path = get_active_csv_path()
    if path is None:
        flash("No CSV found. Upload one.")
        return redirect(url_for("upload"))
    df = load_csv(path)
    df = enrich(df)
    summaries = aggregate(df)
    
    departments = df.groupby("department").agg(
        total_weight_g=("weight_g", "sum"),
        total_items=("quantity", "sum"),
        total_ecoscore=("item_ecoscore", "sum"),
        total_co2=("co2_g", "sum")
    ).reset_index().sort_values("total_weight_g", ascending=False)
    
    total_hospital_waste = departments["total_weight_g"].sum()
    departments["pct_of_total"] = (departments["total_weight_g"] / total_hospital_waste * 100) if total_hospital_waste > 0 else 0
    
    total_departments = len(departments)
    avg_weight_per_dept = departments["total_weight_g"].mean() if total_departments > 0 else 0
    top_department = departments.iloc[0]["department"] if total_departments > 0 else "N/A"
    
    dept_daily = summaries["dept_day"].sort_values(["date", "department"]).head(100)
    
    dept_plastic = df.groupby(["department", "plastic_type"]).agg(
        total_weight_g=("weight_g", "sum"),
        total_items=("quantity", "sum"),
        processing=("processing", "first")
    ).reset_index().sort_values(["department", "total_weight_g"], ascending=[True, False])
    
    return render_template("departments.html",
                           departments=departments.to_dict(orient="records"),
                           dept_daily=dept_daily.to_dict(orient="records"),
                           dept_plastic=dept_plastic.to_dict(orient="records"),
                           total_departments=total_departments,
                           avg_weight_per_dept=avg_weight_per_dept,
                           top_department=top_department,
                           total_hospital_waste=total_hospital_waste)

@app.route("/downloads")
def downloads():
    files = sorted([f for f in os.listdir(OUT_DIR) if f.lower().endswith((".csv", ".png", ".txt"))])
    return render_template("downloads.html", files=files)

@app.route("/download/<path:filename>")
def download_file(filename):
    safe_filename = os.path.basename(filename)
    available_files = [f for f in os.listdir(OUT_DIR) if f.lower().endswith((".csv", ".png", ".txt"))]
    if safe_filename not in available_files:
        flash("File not found")
        return redirect(url_for("dashboard"))
    filepath = os.path.join(OUT_DIR, safe_filename)
    if os.path.exists(filepath):
        return send_file(filepath, as_attachment=True)
    flash("File not found")
    return redirect(url_for("dashboard"))

@app.route("/static_img/<path:filename>")
def static_img(filename):
    safe_filename = os.path.basename(filename)
    allowed_images = ["dept_totals.png", "plastic_pie.png", "hospital_trend.png"]
    if safe_filename not in allowed_images:
        return "Not found", 404
    path = os.path.join(STATIC_DIR, safe_filename)
    if os.path.exists(path):
        return send_file(path, mimetype="image/png")
    return "Not found", 404

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
