# 🛡️ AI-Powered Insider Threat Detection System

## 📌 Project Overview

This project is an AI-powered insider threat detection system designed to identify potentially malicious employee behaviour using behavioural analytics and machine learning.

The system analyses behavioural indicators such as:
- File access activity
- Printing behaviour
- Privilege usage
- Weekend access
- Travel behaviour
- Off-hours activity

A machine learning model predicts whether employee behaviour may represent a potential insider threat.

---

## 🚀 Features

- Behavioural risk analysis
- XGBoost machine learning model
- Real-time predictions
- SHAP explainability
- Employee profile comparison
- Streamlit dashboard
- Feature importance visualisation
- Precision-Recall evaluation metrics

---

## 🧠 Machine Learning Techniques

The project uses:
- Feature engineering
- Preprocessing pipelines
- Hyperparameter tuning
- XGBoost classification
- Random Forest comparison
- Explainable AI (SHAP)

---

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib

---

## 📂 Project Structure

```text
project/
│
├── app.py
├── pages/
│   └── Employee_Profiles.py
├── best_model.pkl
├── insider_threat_clean_dataset.csv
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run the Project

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Start Streamlit

```bash
streamlit run app.py
```

---

## 📊 Model Evaluation

The model was evaluated using:
- Accuracy
- Precision-Recall Curve
- Average Precision Score
- Confusion Matrix

The project focuses strongly on recall and precision due to class imbalance in insider threat datasets.

---

## 🔍 Explainable AI

SHAP (SHapley Additive Explanations) is used to explain:
- why employees were flagged
- which behavioural indicators contributed most to predictions

---

## 📸 Prototype Screenshots

(Add screenshots here)

---

## 👨‍💻 Author

Your Name