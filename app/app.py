import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# 1. Get the exact, absolute path of the folder containing this app.py file
# This ensures it works locally AND on Streamlit Cloud servers
current_dir = os.path.dirname(os.path.abspath(__file__))

# Construct the exact paths to the .pkl files
model_path = os.path.join(current_dir, 'student_performance_model.pkl')
scaler_path = os.path.join(current_dir, 'scaler.pkl')
columns_path = os.path.join(current_dir, 'model_columns.pkl')

# 2. Load the model, scaler, and column mapping
try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    model_columns = joblib.load(columns_path)
except FileNotFoundError:
    st.error(f"Error: Files not found. The app is looking in this directory: {current_dir}")
    st.stop()

# 3. Set up the web page
st.set_page_config(page_title="Student Success Predictor", page_icon="🎓")
st.title("🎓 Student Performance Predictor")
st.markdown("Adjust the student's habits below to predict if they will **Pass** or **Fail**.")

# 4. Create interactive user inputs using columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("Study Habits")
    hours_studied = st.slider("Hours Studied (per week)", min_value=0, max_value=40, value=15)
    attendance = st.slider("Attendance (%)", min_value=0, max_value=100, value=85)
    previous_scores = st.slider("Previous Scores", min_value=0, max_value=100, value=70)

with col2:
    st.subheader("Lifestyle")
    sleep_hours = st.slider("Sleep Hours (per night)", min_value=4, max_value=10, value=7)
    tutoring_sessions = st.slider("Tutoring Sessions (per month)", min_value=0, max_value=8, value=0)
    physical_activity = st.slider("Physical Activity (days/week)", min_value=0, max_value=7, value=3)

# 5. Predict Button Logic
if st.button("🔮 Predict Performance", type="primary"):
    
    # Create a DataFrame with the exact 27 columns the model expects, filled with 0s initially
    input_df = pd.DataFrame(columns=model_columns)
    input_df.loc[0] = 0 
    
    # Safely assign your web app inputs by their exact column names!
    input_df['Hours_Studied'] = hours_studied
    input_df['Attendance'] = attendance
    input_df['Sleep_Hours'] = sleep_hours
    input_df['Previous_Scores'] = previous_scores
    input_df['Tutoring_Sessions'] = tutoring_sessions
    input_df['Physical_Activity'] = physical_activity
    
    # Scale the named DataFrame
    input_scaled = scaler.transform(input_df)
    
    # Make the prediction
    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)[0][1] # Get probability of passing
    
    # 6. Display the Result
    st.divider()
    if prediction[0] == 1:
        st.success(f"### 🎉 Prediction: PASS")
        st.write(f"The model is {probability * 100:.1f}% confident this student will pass.")
        st.balloons()
    else:
        st.error(f"### ⚠️ Prediction: FAIL")
        st.write(f"The model is {(1 - probability) * 100:.1f}% confident this student is at risk of failing.")
        st.info("Tip: Try increasing Attendance or Hours Studied to see how it changes the result!")