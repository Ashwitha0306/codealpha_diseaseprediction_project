"""
app.py
======
Disease Prediction System — Streamlit UI
Run: streamlit run app.py
"""

import os
import pickle
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

# ── page config ─────────────────────────────
st.set_page_config(
    page_title="MediPredict — Disease Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── global CSS ───────────────────────────────
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

/* Background */
.stApp { background: #0f172a; color: #e2e8f0; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%);
    border-right: 1px solid #334155;
}

/* Headers */
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; color: #f8fafc; }

/* Metric cards */
div[data-testid="stMetric"] {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1rem 1.2rem;
}
div[data-testid="stMetric"] label { color: #94a3b8 !important; font-size: 0.78rem !important; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #38bdf8 !important; font-size: 1.6rem !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #0ea5e9, #6366f1);
    color: #fff;
    border: none;
    border-radius: 10px;
    padding: 0.55rem 1.8rem;
    font-weight: 600;
    font-size: 0.95rem;
    letter-spacing: 0.3px;
    transition: all 0.25s;
}
.stButton > button:hover { opacity: 0.88; transform: translateY(-1px); }

/* Sliders */
.stSlider > div > div > div > div { background: #0ea5e9 !important; }

/* Input fields */
.stNumberInput input, .stTextInput input, .stSelectbox select {
    background: #1e293b !important;
    color: #e2e8f0 !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
}

/* Section separators */
hr { border-color: #334155; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { background: #1e293b; border-radius: 10px; }
.stTabs [data-baseweb="tab"] { color: #94a3b8; }
.stTabs [aria-selected="true"] { background: #0ea5e9 !important; color: #fff !important; border-radius: 8px; }

/* Card */
.card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}
.result-low    { border-left: 5px solid #22c55e; }
.result-mod    { border-left: 5px solid #f59e0b; }
.result-high   { border-left: 5px solid #ef4444; }
.pill {
    display:inline-block; padding:3px 12px; border-radius:20px;
    font-size:0.78rem; font-weight:600; margin:2px;
}
.pill-blue  { background:#0ea5e922; color:#38bdf8; border:1px solid #0ea5e9; }
.pill-green { background:#22c55e22; color:#4ade80; border:1px solid #22c55e; }
.pill-red   { background:#ef444422; color:#f87171; border:1px solid #ef4444; }
.pill-amber { background:#f59e0b22; color:#fbbf24; border:1px solid #f59e0b; }
</style>
""", unsafe_allow_html=True)


# ── helpers ─────────────────────────────────
MODEL_DIR = "models"
PLOT_DIR  = "plots"

@st.cache_resource
def load_bundle(key):
    path = os.path.join(MODEL_DIR, f"{key}_bundle.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)

def predict(bundle, input_dict):
    model, scaler, features = bundle["model"], bundle["scaler"], bundle["features"]
    row = np.array([input_dict.get(f, 0) for f in features], dtype=float).reshape(1, -1)
    row_s = scaler.transform(row)
    pred  = int(model.predict(row_s)[0])
    prob  = float(model.predict_proba(row_s)[0][1]) * 100
    risk  = "Low" if prob < 35 else ("Moderate" if prob < 65 else "High")
    return pred, round(prob, 1), risk

def risk_color(risk):
    return {"Low": "#22c55e", "Moderate": "#f59e0b", "High": "#ef4444"}[risk]

def show_plot(path, caption=""):
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)

def show_result_card(pred, prob, risk, disease_name, pos_label, neg_label):
    color = risk_color(risk)
    pill_cls = {"Low": "pill-green", "Moderate": "pill-amber", "High": "pill-red"}[risk]
    label = pos_label if pred == 1 else neg_label
    icon  = "⚠️" if pred == 1 else "✅"

    st.markdown(f"""
    <div class="card result-{'high' if risk=='High' else ('mod' if risk=='Moderate' else 'low')}">
        <h2 style="margin:0 0 0.4rem 0; color:#f8fafc;">{icon} {label}</h2>
        <p style="color:#94a3b8; margin:0 0 1rem 0; font-size:0.9rem;">
            Prediction by <strong style="color:#38bdf8;">{disease_name}</strong> model
        </p>
        <div style="display:flex; gap:1.5rem; flex-wrap:wrap; align-items:center;">
            <div>
                <div style="font-size:2.6rem; font-weight:700; color:{color}; font-family:'Space Grotesk',sans-serif;">
                    {prob}%
                </div>
                <div style="color:#94a3b8; font-size:0.8rem;">Disease Probability</div>
            </div>
            <div>
                <span class="pill {pill_cls}" style="font-size:1rem; padding:6px 18px;">
                    {risk} Risk
                </span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 1.5rem 0;">
        <div style="font-size:2.8rem;">🩺</div>
        <div style="font-family:'Space Grotesk',sans-serif; font-size:1.3rem;
                    font-weight:700; color:#f8fafc; line-height:1.2;">
            MediPredict
        </div>
        <div style="color:#64748b; font-size:0.8rem; margin-top:4px;">
            Disease Prediction System
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["🏠 Home", "❤️ Heart Disease", "🩸 Diabetes", "🔬 Breast Cancer",
         "📊 EDA & Plots", "🏆 Model Comparison"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("""
    <div style="color:#475569; font-size:0.78rem; line-height:1.6;">
    <b style="color:#64748b;">Models used:</b><br>
    • Logistic Regression<br>
    • Random Forest<br>
    • SVM<br>
    • Gradient Boosting<br><br>
    <b style="color:#64748b;">Tech Stack:</b><br>
    Python · Scikit-learn<br>
    Pandas · NumPy<br>
    Matplotlib · Seaborn<br>
    Streamlit
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════
#  HOME PAGE
# ════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown("""
    <div style="padding: 2rem 0 1rem 0;">
        <div style="font-size:0.85rem; color:#0ea5e9; letter-spacing:2px; font-weight:600; text-transform:uppercase; margin-bottom:0.5rem;">
            AI-Powered Healthcare
        </div>
        <h1 style="font-size:2.8rem; margin:0; background:linear-gradient(135deg,#f8fafc,#38bdf8);
                   -webkit-background-clip:text; -webkit-text-fill-color:transparent; line-height:1.2;">
            Disease Prediction<br>using Machine Learning
        </h1>
        <p style="color:#94a3b8; font-size:1.05rem; margin-top:1rem; max-width:600px; line-height:1.7;">
            Enter patient medical data to predict the likelihood of Heart Disease, Diabetes,
            or Breast Cancer. Powered by 4 ML classification algorithms trained on medical datasets.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Stats row
    c1, c2, c3, c4 = st.columns(4)
    try:
        hb = load_bundle("heart");  h_acc = hb["accuracy"]
    except: h_acc = 0
    try:
        db = load_bundle("diabetes"); d_acc = db["accuracy"]
    except: d_acc = 0
    try:
        cb = load_bundle("cancer");  c_acc = cb["accuracy"]
    except: c_acc = 0

    c1.metric("❤️ Heart Model",    f"{h_acc}%", "Accuracy")
    c2.metric("🩸 Diabetes Model",  f"{d_acc}%", "Accuracy")
    c3.metric("🔬 Cancer Model",    f"{c_acc}%", "Accuracy")
    c4.metric("🤖 ML Algorithms",   "4",         "Models compared")

    st.markdown("---")

    # Disease cards
    cols = st.columns(3)
    diseases = [
        ("❤️", "Heart Disease", "Predicts coronary artery disease using 18 clinical features including age, cholesterol, blood pressure, ECG results, and exercise-induced symptoms.",
         ["Age & Sex","Chest Pain Type","Blood Pressure","Cholesterol","ECG Results"], "#ef4444"),
        ("🩸", "Diabetes", "Predicts Type-2 Diabetes using 8 clinical measurements. Feature engineering adds BMI category, glucose risk band, and age group indicators.",
         ["Glucose Level","BMI","Pregnancies","Insulin","Age"], "#f59e0b"),
        ("🔬", "Breast Cancer", "Classifies tumors as Malignant or Benign using 30 cell nuclei measurements. Achieves 97%+ accuracy with Logistic Regression.",
         ["Mean Radius","Texture","Perimeter","Area","Smoothness"], "#8b5cf6"),
    ]
    for col, (icon, title, desc, feats, color) in zip(cols, diseases):
        with col:
            st.markdown(f"""
            <div class="card" style="border-top: 3px solid {color}; height:100%;">
                <div style="font-size:2rem; margin-bottom:0.5rem;">{icon}</div>
                <h3 style="color:{color}; margin:0 0 0.5rem 0;">{title}</h3>
                <p style="color:#94a3b8; font-size:0.85rem; line-height:1.6; margin-bottom:1rem;">{desc}</p>
                <div>{''.join(f'<span class="pill pill-blue">{f}</span>' for f in feats)}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div class="card">
        <h3>🚀 How to Use</h3>
        <div style="display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:1rem; margin-top:1rem;">
            <div style="text-align:center; padding:1rem;">
                <div style="font-size:2rem;">1️⃣</div>
                <div style="font-weight:600; color:#f8fafc; margin:0.4rem 0;">Select Disease</div>
                <div style="color:#94a3b8; font-size:0.85rem;">Choose from Heart, Diabetes, or Cancer in the sidebar</div>
            </div>
            <div style="text-align:center; padding:1rem;">
                <div style="font-size:2rem;">2️⃣</div>
                <div style="font-weight:600; color:#f8fafc; margin:0.4rem 0;">Enter Data</div>
                <div style="color:#94a3b8; font-size:0.85rem;">Fill in the patient's medical information</div>
            </div>
            <div style="text-align:center; padding:1rem;">
                <div style="font-size:2rem;">3️⃣</div>
                <div style="font-weight:600; color:#f8fafc; margin:0.4rem 0;">Get Prediction</div>
                <div style="color:#94a3b8; font-size:0.85rem;">View risk level, probability, and recommendations</div>
            </div>
            <div style="text-align:center; padding:1rem;">
                <div style="font-size:2rem;">4️⃣</div>
                <div style="font-weight:600; color:#f8fafc; margin:0.4rem 0;">Explore EDA</div>
                <div style="color:#94a3b8; font-size:0.85rem;">View correlation heatmaps and feature distributions</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════
#  HEART DISEASE PAGE
# ════════════════════════════════════════════
elif page == "❤️ Heart Disease":
    st.markdown("## ❤️ Heart Disease Prediction")
    st.markdown("<p style='color:#94a3b8;'>Enter the patient's cardiac health metrics below.</p>", unsafe_allow_html=True)

    try:
        bundle = load_bundle("heart")
    except FileNotFoundError:
        st.error("❌ Model not found. Please run: `python train_model.py`"); st.stop()

    with st.form("heart_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age      = st.slider("Age (years)", 25, 80, 52)
            sex      = st.selectbox("Sex", ["Male (1)", "Female (0)"])
            cp       = st.selectbox("Chest Pain Type", ["0 – Typical Angina","1 – Atypical Angina","2 – Non-Anginal","3 – Asymptomatic"])
            trestbps = st.slider("Resting Blood Pressure (mmHg)", 90, 200, 130)
            chol     = st.slider("Serum Cholesterol (mg/dL)", 100, 600, 240)
            fbs      = st.selectbox("Fasting Blood Sugar > 120 mg/dL", ["No (0)","Yes (1)"])
        with c2:
            restecg  = st.selectbox("Resting ECG", ["0 – Normal","1 – ST Abnormality","2 – LV Hypertrophy"])
            thalach  = st.slider("Max Heart Rate Achieved", 70, 210, 150)
            exang    = st.selectbox("Exercise-Induced Angina", ["No (0)","Yes (1)"])
            oldpeak  = st.slider("ST Depression (oldpeak)", 0.0, 6.5, 1.0, 0.1)
            slope    = st.selectbox("Slope of Peak Exercise ST", ["0 – Upsloping","1 – Flat","2 – Downsloping"])
        with c3:
            ca       = st.selectbox("Major Vessels Colored by Fluoroscopy", [0, 1, 2, 3])
            thal     = st.selectbox("Thalassemia", ["3.0 – Normal","6.0 – Fixed Defect","7.0 – Reversible Defect"])
            st.markdown("<br>", unsafe_allow_html=True)
            st.info("💡 Tip: Exercise-Induced Angina and ST Depression are strong predictors.")

        submitted = st.form_submit_button("🔍 Predict Heart Disease", use_container_width=True)

    if submitted:
        import re
        def parse_paren(s):
            """Extract digit inside parentheses: 'No (0)' -> 0, '1 – Flat' -> 1"""
            m = re.search(r'\((\d+)\)', str(s))
            if m: return int(m.group(1))
            m = re.search(r'^(\d+)', str(s))
            if m: return int(m.group(1))
            return 0
        sex_v     = 1 if "Male" in sex else 0
        cp_v      = parse_paren(cp)
        fbs_v     = parse_paren(fbs)
        restecg_v = parse_paren(restecg)
        exang_v   = parse_paren(exang)
        slope_v   = parse_paren(slope)
        thal_v   = float(thal.split("–")[0].strip())

        inp = {
            "age": age, "sex": sex_v, "cp": cp_v, "trestbps": trestbps,
            "chol": chol, "fbs": fbs_v, "restecg": restecg_v, "thalach": thalach,
            "exang": exang_v, "oldpeak": oldpeak, "slope": slope_v,
            "ca": ca, "thal": thal_v, "chol_risk": int(chol > 200),
        }
        pred, prob, risk = predict(bundle, inp)
        show_result_card(pred, prob, risk, f"Heart Disease ({bundle['name']})",
                         "Heart Disease Detected", "No Heart Disease Detected")

        # Quick stats
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Prediction", "Positive" if pred else "Negative")
        c2.metric("Probability", f"{prob}%")
        c3.metric("Risk Level", risk)
        c4.metric("Best Model Accuracy", f"{bundle['accuracy']}%")

        # Recommendations
        recs = []
        if chol > 240: recs.append("🔴 High cholesterol — reduce saturated fats, increase fibre")
        if trestbps > 140: recs.append("🔴 Elevated BP — limit sodium, exercise regularly")
        if exang_v: recs.append("🔴 Exercise-induced angina — avoid strenuous activity until reviewed")
        if oldpeak > 2: recs.append("⚠️ Significant ST depression — requires ECG follow-up")
        if not recs: recs.append("✅ Vitals look relatively normal — maintain a healthy lifestyle")

        st.markdown("### 💊 Clinical Observations")
        for r in recs:
            st.markdown(f"- {r}")


# ════════════════════════════════════════════
#  DIABETES PAGE
# ════════════════════════════════════════════
elif page == "🩸 Diabetes":
    st.markdown("## 🩸 Diabetes Prediction")
    st.markdown("<p style='color:#94a3b8;'>Enter the patient's metabolic health metrics below.</p>", unsafe_allow_html=True)

    try:
        bundle = load_bundle("diabetes")
    except FileNotFoundError:
        st.error("❌ Model not found. Please run: `python train_model.py`"); st.stop()

    with st.form("diabetes_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            pregnancies = st.slider("Pregnancies", 0, 17, 2)
            glucose     = st.slider("Glucose Level (mg/dL)", 44, 200, 110)
            bp          = st.slider("Blood Pressure (mmHg)", 24, 122, 72)
        with c2:
            skin        = st.slider("Skin Thickness (mm)", 7, 99, 28)
            insulin     = st.slider("Insulin (μU/mL)", 14, 846, 80)
            bmi         = st.slider("BMI", 18.0, 67.0, 28.0, 0.1)
        with c3:
            dpf         = st.slider("Diabetes Pedigree Function", 0.07, 2.42, 0.47, 0.01)
            age         = st.slider("Age (years)", 21, 81, 33)
            st.markdown("<br>", unsafe_allow_html=True)
            st.info("💡 Glucose and BMI are the strongest diabetes predictors.")

        submitted = st.form_submit_button("🔍 Predict Diabetes", use_container_width=True)

    if submitted:
        inp = {
            "Pregnancies": pregnancies, "Glucose": glucose,
            "BloodPressure": bp, "SkinThickness": skin,
            "Insulin": insulin, "BMI": bmi,
            "DiabetesPedigreeFunction": dpf, "Age": age,
        }
        pred, prob, risk = predict(bundle, inp)
        show_result_card(pred, prob, risk, f"Diabetes ({bundle['name']})",
                         "Diabetes Detected", "No Diabetes Detected")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Prediction", "Positive" if pred else "Negative")
        c2.metric("Probability", f"{prob}%")
        c3.metric("Risk Level", risk)
        c4.metric("Model Accuracy", f"{bundle['accuracy']}%")

        # BMI & Glucose interpretation
        bmi_cat = "Underweight" if bmi<18.5 else ("Normal" if bmi<25 else ("Overweight" if bmi<30 else "Obese"))
        gluc_cat = "Normal" if glucose<100 else ("Pre-diabetic" if glucose<126 else "Diabetic range")

        st.markdown("### 📋 Health Interpretation")
        col1, col2 = st.columns(2)
        col1.markdown(f"""
        <div class="card">
            <b>BMI Status:</b> {bmi} → <span style="color:#38bdf8;">{bmi_cat}</span><br>
            <b>Glucose Status:</b> {glucose} mg/dL → <span style="color:#38bdf8;">{gluc_cat}</span>
        </div>""", unsafe_allow_html=True)
        recs = []
        if glucose > 125: recs.append("🔴 Fasting glucose in diabetic range — seek endocrinology consult")
        elif glucose > 99: recs.append("⚠️ Pre-diabetic glucose — lifestyle changes recommended")
        if bmi > 30: recs.append("🔴 Obese BMI — weight loss improves insulin sensitivity significantly")
        if not recs: recs.append("✅ Metabolic markers look healthy — maintain current lifestyle")
        col2.markdown("**Recommendations:**\n" + "\n".join(f"- {r}" for r in recs))


# ════════════════════════════════════════════
#  BREAST CANCER PAGE
# ════════════════════════════════════════════
elif page == "🔬 Breast Cancer":
    st.markdown("## 🔬 Breast Cancer Prediction")
    st.markdown("<p style='color:#94a3b8;'>Enter cell nuclei measurements from Fine Needle Aspirate (FNA) biopsy.</p>", unsafe_allow_html=True)
    st.info("ℹ️ **Target:** 0 = Malignant (cancerous) | 1 = Benign (non-cancerous). Model accuracy: **97.37%**")

    try:
        bundle = load_bundle("cancer")
    except FileNotFoundError:
        st.error("❌ Model not found. Please run: `python train_model.py`"); st.stop()

    with st.form("cancer_form"):
        st.markdown("#### Mean Measurements")
        c1, c2, c3 = st.columns(3)
        with c1:
            radius_mean    = st.slider("Mean Radius",     6.0, 29.0, 14.0, 0.1)
            texture_mean   = st.slider("Mean Texture",    9.0, 40.0, 19.0, 0.1)
            perimeter_mean = st.slider("Mean Perimeter",  40.0, 190.0, 90.0, 0.5)
        with c2:
            area_mean      = st.slider("Mean Area",        143.0, 2502.0, 655.0, 1.0)
            smoothness_mean= st.slider("Mean Smoothness",  0.05, 0.17, 0.10, 0.001)
            compactness_mean=st.slider("Mean Compactness", 0.02, 0.35, 0.10, 0.001)
        with c3:
            concavity_mean = st.slider("Mean Concavity",   0.0, 0.43, 0.09, 0.001)
            points_mean    = st.slider("Mean Concave Points",0.0, 0.20, 0.05, 0.001)
            symmetry_mean  = st.slider("Mean Symmetry",    0.1, 0.3, 0.18, 0.001)

        st.markdown("#### Worst (Largest) Measurements")
        w1, w2, w3 = st.columns(3)
        with w1:
            radius_worst   = st.slider("Worst Radius",    7.0, 37.0, 16.0, 0.1)
            texture_worst  = st.slider("Worst Texture",   12.0, 50.0, 25.0, 0.1)
        with w2:
            perimeter_worst= st.slider("Worst Perimeter", 50.0, 252.0, 107.0, 0.5)
            area_worst     = st.slider("Worst Area",       185.0, 4255.0, 880.0, 1.0)
        with w3:
            smoothness_worst=st.slider("Worst Smoothness",0.07, 0.22, 0.13, 0.001)
            concavity_worst= st.slider("Worst Concavity", 0.0, 1.25, 0.27, 0.001)

        submitted = st.form_submit_button("🔍 Predict Cancer Type", use_container_width=True)

    if submitted:
        inp = {
            "mean radius": radius_mean, "mean texture": texture_mean,
            "mean perimeter": perimeter_mean, "mean area": area_mean,
            "mean smoothness": smoothness_mean, "mean compactness": compactness_mean,
            "mean concavity": concavity_mean, "mean concave points": points_mean,
            "mean symmetry": symmetry_mean, "mean fractal dimension": 0.062,
            "radius error": 0.4, "texture error": 1.2, "perimeter error": 2.9,
            "area error": 40.0, "smoothness error": 0.007, "compactness error": 0.025,
            "concavity error": 0.032, "concave points error": 0.012,
            "symmetry error": 0.02, "fractal dimension error": 0.004,
            "worst radius": radius_worst, "worst texture": texture_worst,
            "worst perimeter": perimeter_worst, "worst area": area_worst,
            "worst smoothness": smoothness_worst, "worst compactness": 0.25,
            "worst concavity": concavity_worst, "worst concave points": 0.11,
            "worst symmetry": 0.29, "worst fractal dimension": 0.08,
        }
        pred, prob, risk = predict(bundle, inp)
        label_pos = "Malignant Tumor (Cancerous)"
        label_neg = "Benign Tumor (Non-Cancerous)"
        show_result_card(pred, prob, risk, f"Breast Cancer ({bundle['name']})",
                         label_pos, label_neg)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Prediction", "Malignant" if pred==0 else "Benign")
        c2.metric("Probability", f"{prob}%")
        c3.metric("Risk Level", risk)
        c4.metric("Model Accuracy", f"{bundle['accuracy']}%")

        # Key indicator
        if radius_mean > 15:
            st.warning("⚠️ Large mean radius (> 15 mm) is a strong malignancy indicator — biopsy recommended.")
        if radius_worst > 20:
            st.error("🔴 Worst radius > 20 mm is strongly associated with malignancy.")


# ════════════════════════════════════════════
#  EDA & PLOTS
# ════════════════════════════════════════════
elif page == "📊 EDA & Plots":
    st.markdown("## 📊 Exploratory Data Analysis")
    st.markdown("<p style='color:#94a3b8;'>Visual insights from training data across all three disease datasets.</p>", unsafe_allow_html=True)

    disease = st.selectbox("Select Dataset", ["Heart Disease", "Diabetes", "Breast Cancer"])
    key_map = {"Heart Disease": "heart", "Diabetes": "diabetes", "Breast Cancer": "cancer"}
    key = key_map[disease]

    tab1, tab2, tab3 = st.tabs(["📈 Correlation Heatmap", "🎯 Disease Distribution", "📉 Age Analysis"])

    with tab1:
        show_plot(f"{PLOT_DIR}/{key}_corr.png", "Feature Correlation Heatmap")
    with tab2:
        show_plot(f"{PLOT_DIR}/{key}_dist.png", "Target (Disease) Distribution")
    with tab3:
        path = f"{PLOT_DIR}/{key}_age.png"
        if os.path.exists(path):
            show_plot(path, "Age Distribution by Disease Outcome")
        else:
            st.info("Age plot not available for this dataset (Breast Cancer uses cell measurements, not patient age).")


# ════════════════════════════════════════════
#  MODEL COMPARISON
# ════════════════════════════════════════════
elif page == "🏆 Model Comparison":
    st.markdown("## 🏆 Model Performance Comparison")
    st.markdown("<p style='color:#94a3b8;'>Accuracy, AUC, confusion matrices and ROC curves across all algorithms.</p>", unsafe_allow_html=True)

    disease = st.selectbox("Select Dataset", ["Heart Disease", "Diabetes", "Breast Cancer"])
    key_map = {"Heart Disease": "heart", "Diabetes": "diabetes", "Breast Cancer": "cancer"}
    key = key_map[disease]

    try:
        bundle = load_bundle(key)
        results = bundle.get("results", {})
    except:
        st.error("Run `python train_model.py` first."); st.stop()

    # Metrics table
    rows = []
    for model_name, metrics in results.items():
        rows.append({
            "Model": model_name,
            "Accuracy (%)": metrics.get("accuracy", "-"),
            "Precision (%)":metrics.get("precision","-"),
            "Recall (%)":   metrics.get("recall",   "-"),
            "F1-Score (%)": metrics.get("f1",       "-"),
            "ROC-AUC (%)":  metrics.get("roc_auc",  "-"),
        })
    df_res = pd.DataFrame(rows)
    st.markdown(f"### 📋 {disease} — All Models")
    st.dataframe(df_res, use_container_width=True, hide_index=True)

    best_model = df_res.loc[df_res["Accuracy (%)"].idxmax(), "Model"]
    st.success(f"✅ **Best Model:** {best_model} with {df_res['Accuracy (%)'].max()}% accuracy")

    col1, col2 = st.columns(2)
    with col1:
        show_plot(f"{PLOT_DIR}/{key}_accuracy.png", "Model Accuracy Comparison")
    with col2:
        show_plot(f"{PLOT_DIR}/{key}_roc.png",      "ROC Curves — All Models")

    # Confusion matrices
    st.markdown("### 🔲 Confusion Matrices")
    model_names = list(results.keys())
    cols = st.columns(min(len(model_names), 2))
    for i, name in enumerate(model_names):
        with cols[i % 2]:
            path = f"{PLOT_DIR}/{key}_{name.replace(' ','_')}_cm.png"
            show_plot(path, f"{name}")
