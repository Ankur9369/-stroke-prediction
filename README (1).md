# 🫀 Stroke / Heart Disease Prediction — ML Pipeline

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-orange?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

> A complete end-to-end machine learning pipeline to predict stroke risk in patients using clinical and demographic data. Built entirely with standard Python libraries — no XGBoost, LightGBM, or SMOTE required.

## 🌐 Live Demo
👉 **[Click here to try the app](https://your-username-stroke-prediction.streamlit.app)**

---

## 📌 Problem Statement

Stroke is one of the leading causes of death and disability worldwide. Early detection can save lives. This project builds a **binary classification model** to predict whether a patient is at risk of a stroke based on features like age, glucose level, BMI, hypertension, and lifestyle habits.

**Target variable:** `stroke` → `0` = No Stroke, `1` = Stroke

**The core challenge:** Only **4.87%** of patients in the dataset had a stroke — a severe class imbalance that must be handled carefully. In medical prediction, a **missed stroke (False Negative) is far more dangerous** than a false alarm, so Recall and AUC-ROC are prioritised over raw accuracy.

---

## 📁 Project Structure

```
stroke-prediction/
│
├── healthcare-dataset-stroke-data.csv   ← Raw dataset
├── stroke_prediction_sklearn_only.ipynb ← Main notebook (full pipeline)
├── app.py                               ← Streamlit web app
├── best_model_logistic_regression.pkl   ← Saved best model (generated on run)
├── stroke_scaler.pkl                    ← Saved StandardScaler (generated on run)
├── requirements.txt                     ← Python dependencies for deployment
└── README.md                            ← You are here
```

---

## 📊 Dataset Overview

| Property | Detail |
|----------|--------|
| Source | [Kaggle — Healthcare Dataset Stroke Data](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) |
| Rows | 5,110 patients |
| Columns | 12 (11 features + 1 target) |
| Missing Values | `bmi` — 201 nulls (~3.9%) |
| Class Imbalance | 95.1% No Stroke vs 4.9% Stroke |

### Feature Descriptions

| Feature | Type | Description |
|---------|------|-------------|
| `id` | int | Patient identifier (dropped) |
| `gender` | categorical | Male / Female / Other |
| `age` | float | Patient age |
| `hypertension` | binary | 0 = No, 1 = Yes |
| `heart_disease` | binary | 0 = No, 1 = Yes |
| `ever_married` | categorical | Yes / No |
| `work_type` | categorical | Private / Self-employed / Govt_job / children / Never_worked |
| `Residence_type` | categorical | Urban / Rural |
| `avg_glucose_level` | float | Average blood glucose level |
| `bmi` | float | Body Mass Index |
| `smoking_status` | categorical | formerly smoked / never smoked / smokes / Unknown |
| `stroke` | binary | **Target** — 0 = No Stroke, 1 = Stroke |

---

## 🔧 Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/stroke-prediction.git
cd stroke-prediction
```

### 2. Install dependencies
```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 3. Launch the notebook
```bash
jupyter notebook stroke_prediction_sklearn_only.ipynb
```

---

## 🚀 Pipeline Steps

### Step 1 — Import Libraries
All standard libraries only: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`.

### Step 2 — Load Dataset
Load the CSV and inspect shape, dtypes, and first rows.

### Step 3 — Exploratory Data Analysis (EDA)
- Class distribution (count + pie chart)
- Numerical feature distributions (age, glucose, BMI)
- Stroke rate by categorical features
- Correlation heatmap

### Step 4 — Data Preprocessing
| Sub-step | Action | Why |
|----------|--------|-----|
| 4.1 | Drop `id` column | Not a predictive feature |
| 4.2 | Replace gender `'Other'` with mode | Only 1 record — too noisy |
| 4.3 | Fill missing `bmi` with median | Median is robust to outliers |
| 4.4 | Label Encode binary columns | gender, married, residence → 0/1 |
| 4.5 | One-Hot Encode multi-category columns | work_type, smoking_status |
| 4.6 | Feature Engineering | age_group, glucose_risk, bmi_category, combined_risk |
| 4.7 | Stratified Train/Test Split (80/20) | Preserves class ratio |
| 4.8 | StandardScaler (fit on train only) | Prevents data leakage |
| 4.9 | `class_weight='balanced'` in models | Handles 95:5 imbalance |

### Step 5 — Feature Engineering (New Features)
| Feature | Logic | Medical Meaning |
|---------|-------|-----------------|
| `age_group` | 0–18 / 18–40 / 40–60 / 60+ | Stroke risk by life stage |
| `glucose_risk` | Normal / Pre-diabetic / Diabetic | WHO glucose thresholds |
| `bmi_category` | Underweight / Normal / Overweight / Obese | WHO BMI thresholds |
| `combined_risk` | hypertension + heart_disease | Composite medical risk |

### Step 6 — Train All Models
8 models trained with `class_weight='balanced'` wherever supported:

| Model | Class Weight Support |
|-------|---------------------|
| Logistic Regression | ✅ |
| Decision Tree | ✅ |
| Random Forest | ✅ |
| Gradient Boosting | via sample weights |
| AdaBoost | via sample weights |
| SVM | ✅ |
| KNN | ❌ (distance-based) |
| Naive Bayes | ❌ (probabilistic) |

### Step 7 — Model Comparison
Colour-coded table (green = best, red = worst) + grouped bar chart across:
`Accuracy`, `Precision`, `Recall`, `F1 Score`, `AUC-ROC`

### Step 8 — Confusion Matrix
2×4 grid of confusion matrices for all 8 models showing TP, TN, FP, FN counts.

### Step 9 — ROC Curve
All 8 models plotted on a single ROC chart with AUC values. Random guess baseline included.

### Step 10 — Hyperparameter Tuning
`GridSearchCV` with 5-fold `StratifiedKFold` cross-validation on the best model. Optimises for `roc_auc`. Before vs After tuning comparison chart included.

### Step 11 — Feature Importance
Auto-detects model type and plots:
- `feature_importances_` for tree-based models (RF, GBM, DT, AdaBoost)
- `|coef_|` for linear models (Logistic Regression)

### Step 12 — Save & Deploy
```python
import joblib

# Save
joblib.dump(best_tuned_model, 'best_model.pkl')
joblib.dump(scaler, 'stroke_scaler.pkl')

# Load & predict on new patient
model  = joblib.load('best_model.pkl')
scaler = joblib.load('stroke_scaler.pkl')

prediction  = model.predict(scaler.transform(new_patient_df))
probability = model.predict_proba(scaler.transform(new_patient_df))[0][1]
```

---

## 📈 Results (Sample — will vary on your run)

| Model | Accuracy | Precision | Recall | F1 Score | AUC-ROC |
|-------|----------|-----------|--------|----------|---------|
| Random Forest | ~94% | ~35% | ~78% | ~48% | ~85% |
| Gradient Boosting | ~92% | ~30% | ~80% | ~44% | ~84% |
| Logistic Regression | ~78% | ~15% | ~85% | ~25% | ~83% |
| SVM | ~80% | ~17% | ~83% | ~28% | ~82% |
| AdaBoost | ~90% | ~28% | ~75% | ~41% | ~80% |
| Decision Tree | ~88% | ~20% | ~72% | ~31% | ~74% |
| KNN | ~93% | ~25% | ~55% | ~34% | ~72% |
| Naive Bayes | ~75% | ~13% | ~88% | ~22% | ~82% |

> **Note:** In a medical stroke prediction context, **Recall is the most important metric**. A high recall means fewer real stroke cases are missed.

---

## 🧠 Key Insights

- **Age** is the strongest predictor — stroke risk rises sharply after 60
- **Hypertension + Heart Disease** combined significantly elevates risk
- **High glucose levels** (diabetic range) correlate strongly with stroke
- **BMI** has moderate predictive power
- Models with `class_weight='balanced'` dramatically improve Recall on the minority class

---

## 📦 Dependencies

```txt
numpy>=1.21
pandas>=1.3
matplotlib>=3.4
seaborn>=0.11
scikit-learn>=1.0
joblib>=1.1
jupyter>=1.0
streamlit>=1.32
```

---

## 📂 How to Run

1. Place `healthcare-dataset-stroke-data.csv` in the same folder as the notebook
2. Open `stroke_prediction_sklearn_only.ipynb` in Jupyter
3. Run all cells top to bottom (`Kernel → Restart & Run All`)
4. The best model and scaler will be saved automatically as `.pkl` files

---

## 🌐 Streamlit Web App

This project includes a live interactive web app built with Streamlit.

### Run locally
```bash
streamlit run app.py
```
App opens at `http://localhost:8501`

### Features
- 🎚️ Interactive input sliders and dropdowns
- 🔍 Real-time stroke risk prediction
- ✅ Green box → Low Risk / ⚠️ Red box → High Risk
- 📊 Shows probability percentage

### Deploy on Streamlit Cloud
1. Push all files to GitHub
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud)
3. Connect your GitHub repo
4. Set main file → `app.py`
5. Click **Deploy!**

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- Dataset: [fedesoriano on Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)
- Built with [scikit-learn](https://scikit-learn.org/), [pandas](https://pandas.pydata.org/), [matplotlib](https://matplotlib.org/), [seaborn](https://seaborn.pydata.org/)

---

<p align="center">Made with ❤️ for learning and medical AI</p>
