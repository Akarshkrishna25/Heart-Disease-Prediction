import joblib
import pandas as pd
import numpy as np
import streamlit as st

st.set_page_config(page_icon='❤️', page_title='Heart Disease Prediction', layout='wide')

# Sidebar
with st.sidebar:
    st.title('Heart Disease Prediction')

# Load model
with open('log_model.joblib', 'rb') as file:
    model = joblib.load(file)

# UI
with st.container(border=True):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input('AGE', min_value=1, max_value=100, step=1)

        gender = st.radio('GENDER', options=['Male', 'Female'], horizontal=True)
        gender = 1 if gender == 'Male' else 0

       
        cp_map = {
            'Typical angina': 0,
            'Atypical angina': 1,
            'Non-anginal pain': 2,
            'Asymptomatic': 3
        }
        chest_pain = st.selectbox('CHEST PAIN TYPE', options=list(cp_map.keys()))
        chest_pain = cp_map[chest_pain]

        resting_bp = st.number_input('RESTING BP', min_value=50, max_value=250, step=1)

        cholesterol = st.number_input('CHOLESTEROL', min_value=50, max_value=600, step=1)

        fbs = st.radio('Fasting Blood Sugar', options=['Yes', 'No'], horizontal=True)
        fbs = 1 if fbs == 'Yes' else 0

    with col2:
        restecg_map = {
            'normal': 0,
            'ST-T abnormality': 1,
            'Left ventricular hypertrophy': 2
        }
        restecg = st.selectbox('Resting ECG', options=list(restecg_map.keys()))
        restecg = restecg_map[restecg]

        max_heart = st.number_input('Maximum Heart Rate', min_value=50, max_value=250, step=1)

        exang = st.radio('Exercise Induced Angina', options=['Yes', 'No'], horizontal=True)
        exang = 1 if exang == 'Yes' else 0

        oldpeak = st.number_input('OLDPEAK', min_value=0.0, max_value=10.0, step=0.1)

        slope_map = {
            'Upsloping': 0,
            'Flat': 1,
            'Downsloping': 2
        }
        slope = st.selectbox('SLOPE', options=list(slope_map.keys()))
        slope = slope_map[slope]

        num_vessels = st.selectbox('NUMBER OF MAJOR VESSELS', options=[0, 1, 2, 3])

        thal_map = {
            'Normal': 1,
            'Fixed defect': 2,
            'Reversible defect': 3
        }
        thal = st.selectbox('THAL', options=list(thal_map.keys()))
        thal = thal_map[thal]

# Prediction
if st.button('PREDICT'):
    
    data = np.array([[age, gender, chest_pain, resting_bp, cholesterol,
                      fbs, restecg, max_heart, exang, oldpeak,
                      slope, num_vessels, thal]], dtype=float)

    # Prediction
    pred = model.predict(data)[0]
    proba = model.predict_proba(data)[0]

  

    # Final Output
    if pred == 0:
        st.subheader(" LOW RISK OF HEART DISEASE")
        st.image('heart2.jpeg', width=200)
    else:
        st.subheader(" HIGH RISK OF HEART DISEASE")
        st.image('heart1.jpeg', width=200)