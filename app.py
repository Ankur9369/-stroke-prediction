import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and scaler
model  = joblib.load('best_model_logistic_regression.pkl')
scaler = joblib.load('stroke_scaler.pkl')

st.title('🫀 Stroke Prediction App')
st.write('Fill in the patient details below to predict stroke risk.')

# Input fields
age               = st.slider('Age', 1, 100, 50)
hypertension      = st.selectbox('Hypertension', [0, 1], format_func=lambda x: 'Yes' if x==1 else 'No')
heart_disease     = st.selectbox('Heart Disease', [0, 1], format_func=lambda x: 'Yes' if x==1 else 'No')
avg_glucose_level = st.number_input('Average Glucose Level', 50.0, 300.0, 100.0)
bmi               = st.number_input('BMI', 10.0, 60.0, 25.0)
gender            = st.selectbox('Gender', ['Male', 'Female'])
ever_married      = st.selectbox('Ever Married', ['Yes', 'No'])
residence_type    = st.selectbox('Residence Type', ['Urban', 'Rural'])
work_type         = st.selectbox('Work Type', ['Private', 'Self-employed', 'Govt_job', 'children', 'Never_worked'])
smoking_status    = st.selectbox('Smoking Status', ['never smoked', 'formerly smoked', 'smokes', 'Unknown'])

if st.button('🔍 Predict'):
    # Encode inputs same way as training
    gender_enc        = 1 if gender == 'Male' else 0
    married_enc       = 1 if ever_married == 'Yes' else 0
    residence_enc     = 1 if residence_type == 'Urban' else 0
    work_private      = 1 if work_type == 'Private' else 0
    work_self         = 1 if work_type == 'Self-employed' else 0
    work_govt         = 1 if work_type == 'Govt_job' else 0
    work_never        = 1 if work_type == 'Never_worked' else 0
    smoke_formerly    = 1 if smoking_status == 'formerly smoked' else 0
    smoke_never       = 1 if smoking_status == 'never smoked' else 0
    smoke_smokes      = 1 if smoking_status == 'smokes' else 0

    age_group    = pd.cut([age], bins=[0,18,40,60,100], labels=[0,1,2,3]).astype(int)[0]
    glucose_risk = pd.cut([avg_glucose_level], bins=[0,100,125,999], labels=[0,1,2]).astype(int)[0]
    bmi_category = pd.cut([bmi], bins=[0,18.5,24.9,29.9,999], labels=[0,1,2,3]).astype(int)[0]
    combined_risk= hypertension + heart_disease

    input_data = np.array([[gender_enc, age, hypertension, heart_disease,
                            married_enc, residence_enc, avg_glucose_level, bmi,
                            work_govt, work_never, work_private, work_self,
                            smoke_formerly, smoke_never, smoke_smokes,
                            age_group, glucose_risk, bmi_category, combined_risk]])

    input_scaled = scaler.transform(input_data)
    prediction   = model.predict(input_scaled)[0]
    probability  = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.error(f'⚠️ High Stroke Risk! — {probability*100:.2f}% probability')
    else:
        st.success(f'✅ Low Stroke Risk — {probability*100:.2f}% probability')