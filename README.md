# 🩺 Disease Prediction System using Machine Learning

A beginner-friendly, internship-ready Machine Learning project that predicts the likelihood of **Heart Disease**, **Diabetes**, and **Breast Cancer** from patient medical data — with a clean, modern Streamlit UI.

---

## 🎯 Project Overview

This project uses **classification algorithms** trained on medical datasets to predict diseases based on patient health parameters. It demonstrates the full ML pipeline: data preprocessing → feature engineering → model training → evaluation → deployment via a web UI.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🤖 ML Models | Logistic Regression, Random Forest, SVM, Gradient Boosting |
| 🏥 Diseases | Heart Disease, Diabetes, Breast Cancer |
| 📊 Evaluation | Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix |
| 🔧 Preprocessing | Missing values, scaling, feature engineering |
| 📈 EDA | Correlation heatmaps, distributions, age analysis |
| 🖥️ UI | Dark-themed Streamlit app with prediction cards |

---

## 📁 Project Structure

```
Disease-Prediction-System/
│
├── dataset/
│   ├── heart_synthetic.csv       # Heart disease data (1000 samples)
│   └── diabetes_synthetic.csv    # Diabetes data (900 samples)
│
├── models/
│   ├── heart_bundle.pkl          # Trained heart model + scaler
│   ├── diabetes_bundle.pkl       # Trained diabetes model + scaler
│   └── cancer_bundle.pkl         # Trained cancer model + scaler
│
├── plots/                        # EDA and evaluation plots
│
├── app.py                        # Streamlit web app (main UI)
├── train_model.py                # Train and save all models
├── preprocess_data.py            # Data loading and preprocessing
├── predict.py                    # Prediction logic
├── requirements.txt
└── README.md
```

---

## 🗃️ Datasets

### ❤️ Heart Disease
- **Source:** UCI Cleveland Heart Disease (synthetic fallback)
- **Samples:** 1,000 | **Features:** 18
- **Key features:** Age, Sex, Chest Pain Type, Blood Pressure, Cholesterol, ECG, Max Heart Rate, ST Depression
- **Target:** 0 = No Disease, 1 = Heart Disease

### 🩸 Diabetes (Pima Indians)
- **Source:** Kaggle / UCI (synthetic fallback)
- **Samples:** 900 | **Features:** 19 (after engineering)
- **Key features:** Glucose, BMI, Pregnancies, Insulin, Age
- **Target:** 0 = No Diabetes, 1 = Diabetes

### 🔬 Breast Cancer Wisconsin
- **Source:** sklearn built-in (`load_breast_cancer`)
- **Samples:** 569 | **Features:** 33
- **Key features:** Mean Radius, Texture, Perimeter, Area, Concavity
- **Target:** 0 = Malignant, 1 = Benign

---

## 🤖 Algorithms

| Algorithm | Type | Why Used |
|---|---|---|
| **Logistic Regression** | Linear | Fast baseline; great for binary classification |
| **Random Forest** | Ensemble | Handles non-linearity; feature importance |
| **SVM** | Kernel-based | Effective in high-dimensional spaces |
| **Gradient Boosting** | Boosting | High accuracy; robust to outliers |

---

## 📊 Model Results

| Disease | Best Model | Accuracy |
|---|---|---|
| Heart Disease | Gradient Boosting | ~77% |
| Diabetes | Random Forest | ~79% |
| Breast Cancer | Logistic Regression | **97.37%** |

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/disease-prediction-system.git
cd disease-prediction-system
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the models *(run once)*
```bash
python train_model.py
```

This generates:
- Trained model `.pkl` files in `models/`
- Evaluation plots in `plots/`

### 4. Launch the app
```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`

---

## 🖥️ App Pages

| Page | Description |
|---|---|
| 🏠 Home | Project overview, model accuracy stats, how-to guide |
| ❤️ Heart Disease | Input form for cardiac features + prediction |
| 🩸 Diabetes | Input form for metabolic features + prediction |
| 🔬 Breast Cancer | Input form for cell nuclei measurements + prediction |
| 📊 EDA & Plots | Correlation heatmaps, disease distributions, age charts |
| 🏆 Model Comparison | Accuracy table, ROC curves, confusion matrices |

---

## 🔮 Feature Engineering

| New Feature | Based On | Purpose |
|---|---|---|
| `bp_category` | Resting BP | Classifies BP into Normal/Elevated/High stages |
| `chol_risk` | Cholesterol | Binary flag: cholesterol > 200 mg/dL |
| `BMI_Category` | BMI | Underweight / Normal / Overweight / Obese |
| `Glucose_Risk` | Glucose | Normal / Pre-diabetic / Diabetic |
| `Age_Group` | Age | Young / Middle / Senior / Elderly |
| `radius_risk` | Mean Radius | Low / Medium / High tumor size |

---

## 💡 Interview Explanation Points

1. **Why classification?** Disease prediction is a binary/multiclass output problem → classification is the right paradigm.
2. **Why feature engineering?** Raw values like BMI or glucose have more predictive power when binned into clinically meaningful categories.
3. **Why StandardScaler?** SVM and Logistic Regression are distance-sensitive — scaling prevents features with large ranges (like cholesterol) from dominating.
4. **Why compare 4 models?** Different algorithms have different strengths; comparing lets us pick the best for each dataset.
5. **Why ROC-AUC?** Accuracy alone is misleading for imbalanced datasets — AUC measures how well the model separates classes across all thresholds.

---

## 🙋 Author

Built as an internship-ready ML portfolio project.  
Technologies: Python, Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, Streamlit.

> ⚠️ **Disclaimer:** This system is for educational purposes only and is not a substitute for professional medical diagnosis.
