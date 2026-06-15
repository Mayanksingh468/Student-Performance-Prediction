# 🎓 End-to-End Student Performance Prediction Pipeline

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Gradient_Boosting-orange.svg)](https://xgboost.ai/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live_Deployed-red.svg)](https://streamlit.io/)
[![SHAP](https://img.shields.io/badge/Explainable_AI-SHAP-green.svg)](https://shap.readthedocs.io/en/latest/)

**Live Application:** [Student Performance Predictor](https://student-performance-prediction-8pny6uwwjv3zrjbdk7fwlz.streamlit.app/)

## 📌 Project Overview
This repository contains a complete, end-to-end machine learning pipeline designed to predict student academic success based on study habits, lifestyle choices, and historical data. 

Beyond basic predictive modeling, this project serves as a practical study in **handling severe class imbalance**, **avoiding misleading evaluation metrics (the "Accuracy Trap")**, and **deploying Explainable AI (XAI)** into a live production environment.

## 🧠 Architectural Decisions & Methodology

### 1. Feature Engineering & The Imbalance Problem
To simulate real-world anomaly detection scenarios, a strict passing threshold (>= 75) was engineered for the target variable. This deliberately created a massive class imbalance within the dataset (6,483 failing instances vs. 124 passing instances).

### 2. Data Augmentation (SMOTE)
Training a standard model on this distribution results in a biased algorithm that simply predicts "Fail" 100% of the time. To counter this, **SMOTE (Synthetic Minority Over-sampling Technique)** was applied. 
* *Crucial constraint:* SMOTE was applied **strictly to the training data** to mathematically synthesize realistic passing profiles. The test data was explicitly isolated to prevent data leakage and ensure real-world evaluation integrity.

### 3. The "Accuracy Trap" & Algorithm Selection
During model evaluation, baseline algorithms like Random Forest achieved 98% accuracy. However, analysis revealed a recall near zero for the minority class. 
* **XGBoost** was selected as the final production algorithm because it achieved the highest F1-score for the minority class, proving it was genuinely identifying the hidden mathematical patterns of top-performing students rather than relying on majority-class bias.

### 4. Explainable AI (XAI)
Black-box models are unacceptable in production environments impacting human outcomes. **SHAP (SHapley Additive exPlanations)** was integrated to crack open the XGBoost model, providing clear visual proof of which features (e.g., Previous Scores, Attendance) mathematically drive the predictions.

![SHAP Summary Plot](images/shap_summary_plot.png)
*(Note: Feature importance demonstrating the weight of historical baselines vs. recent study habits).*

## 🏗️ Repository Structure

```text
Student-Performance-Prediction/
│
├── data/
│   └── raw/                                 # Raw dataset (Ignored via .gitignore)
│
├── notebooks/
│   └── student_performance_analysis.ipynb   # Raw research, EDA, and training pipeline
│
├── app/                                     
│   ├── app.py                               # Streamlit web application script
│   ├── model_columns.pkl                    # Serialized DataFrame mapping to prevent feature misalignment
│   ├── scaler.pkl                           # Serialized StandardScaler
│   └── student_performance_model.pkl        # Serialized XGBoost model
│
├── images/
│   └── shap_summary_plot.png                # SHAP visualization
│
├── requirements.txt                         # System dependencies
└── README.md                                # Project documentation
