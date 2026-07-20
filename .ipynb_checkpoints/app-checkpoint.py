import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Insider Threat Detection", page_icon="🛡️", layout="centered")
st.title("🛡️ Insider Threat Detection System")
st.markdown("This system analyses employee behavioural data and predicts potential insider threat activity.")

# ----------------------------
# LOAD MODEL
# ----------------------------
if "best_model" not in st.session_state:
    st.session_state.best_model = joblib.load("best_model.pkl")

best_model = st.session_state.best_model

# ----------------------------
# FEATURE ENGINEERING
# Both CSV upload and sample profiles go through this
# ----------------------------
def preprocess(df):
    df = df.copy()
    features_to_bin = ['total_printed_pages', 'num_printed_pages_off_hours', 'total_files_burned']

    for feature in features_to_bin:
        group_col = 'employee_position' if feature == 'total_files_burned' else 'employee_department'
        stats = df.groupby(group_col)[feature].agg(['mean', 'std']).reset_index()
        stats.columns = [group_col, f'{feature}_mean', f'{feature}_std']
        df = df.merge(stats, on=group_col, how='left')

        z_col = f'{feature}_zscore'
        df[z_col] = (df[feature] - df[f'{feature}_mean']) / (df[f'{feature}_std'] + 1e-6)

        def classify_risk(z):
            if z <= 1:   return 'Normal'
            elif z <= 3: return 'Elevated'
            else:        return 'Critical'

        df[f'{feature}_risk_level'] = df[z_col].apply(classify_risk)
        df.drop([f'{feature}_mean', f'{feature}_std', z_col], axis=1, inplace=True)

    # Engineered risk scores
    df["Risk_Score"] = (
        df["has_foreign_citizenship"] +
        df["has_criminal_record"] +
        df["has_medical_history"]
    )
    df["espionage_Risk_Level"] = (
        df["is_abroad"] +
        df["hostility_country_level"] +
        df["burned_from_other"]
    )
    df.drop(['total_printed_pages', 'num_printed_pages_off_hours', 'total_files_burned'], axis=1, inplace=True)
    return df

# ----------------------------
# PER-ROW EXPLANATION
# Personalised to each employee's actual flags — not static text
# ----------------------------
def generate_explanation(row):
    reasons = []
    if row.get('total_printed_pages_risk_level') in ['Elevated', 'Critical']:
        reasons.append(f"printing volume is {row['total_printed_pages_risk_level'].lower()} vs department baseline")
    if row.get('num_printed_pages_off_hours_risk_level') in ['Elevated', 'Critical']:
        reasons.append("significant printing outside business hours")
    if row.get('total_files_burned_risk_level') in ['Elevated', 'Critical']:
        reasons.append(f"file burning activity is {row['total_files_burned_risk_level'].lower()} for their position")
    if row.get('late_exit_flag') == 1:
        reasons.append("recorded a late exit")
    if row.get('entry_during_weekend') == 1:
        reasons.append("accessed campus over the weekend")
    if row.get('burned_from_other') == 1:
        reasons.append("burned files belonging to other employees")
    if row.get('hostility_country_level', 0) > 1:
        reasons.append(f"travelling to a high-hostility country (level {int(row['hostility_country_level'])})")
    if row.get('Risk_Score', 0) >= 2:
        reasons.append("multiple personal risk flags (citizenship / criminal / medical)")
    if not reasons:
        return "No single dominant indicator — flagged by combined behavioural pattern."
    return "Flagged due to: " + "; ".join(reasons) + "."

# ----------------------------
# INPUT MODE
# ----------------------------
mode = st.radio("Choose input method", ["Upload CSV", "Select sample profile"], horizontal=True)

raw_df = None

Idf= pd.read_csv("insider_threat_clean_dataset.csv")
if "Insider_df" not in st.session_state:
        st.session_state.Insider_df =  preprocess(Idf)
Insider_df=st.session_state.Insider_df

if mode == "Upload CSV":
    uploaded_file = st.file_uploader("Upload Employee Behaviour CSV", type=["csv"])
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        st.subheader("Uploaded data")
        st.dataframe(raw_df.head())
    
else:
    # Pre-built representative profiles from the dataset
    # Covers the spec requirement: "selection of a sample employee behaviour profile"
    full_df = pd.read_csv("insider_threat_clean_dataset.csv")

    samples = {
        "Alice — Engineering, normal behaviour":    full_df[full_df['is_malicious'] == 0].iloc[0],
        "Bob — HR, Contractor (flagged)":           full_df[full_df['is_malicious'] == 1].iloc[0],
        "Carol — Finance, weekend campus access":   full_df[full_df['entry_during_weekend'] == 1].iloc[0],
        "David — IT, abroad + high hostility":      full_df[full_df['hostility_country_level'] > 1].iloc[0],
        "Eve — Legal, multiple personal risk flags": full_df[full_df['has_criminal_record'] == 1].iloc[0],
    }

    selected = st.selectbox("Select an employee profile", list(samples.keys()))
    raw_df = pd.DataFrame([samples[selected]])

    st.subheader("Selected profile")
    st.dataframe(raw_df)

# ----------------------------
# PROCESS + PREDICT
# ----------------------------
if raw_df is not None:
    # Keep a copy of the raw data for profile page display
    st.session_state.profile_df = raw_df.copy()

    processed_df = preprocess(raw_df)

    # Copy engineered columns back so profile page can display them
    for feature in ['total_printed_pages', 'num_printed_pages_off_hours', 'total_files_burned']:
        st.session_state.profile_df[f'{feature}_risk_level'] = processed_df[f'{feature}_risk_level'].values
    st.session_state.profile_df["Risk_Score"] = processed_df["Risk_Score"].values
    st.session_state.profile_df["espionage_Risk_Level"] = processed_df["espionage_Risk_Level"].values
    if "processed_df" not in st.session_state:
        st.session_state.processed_df =  processed_df
    

    # Run prediction
    prediction = best_model.predict(processed_df)
    prediction_proba = best_model.predict_proba(processed_df)

    # Store predictions in session for profile page
    st.session_state.predictions = prediction
    st.session_state.prediction_proba = prediction_proba

    # ----------------------------
    # SUMMARY METRICS
    # ----------------------------
    st.subheader("Prediction results")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total analysed", len(prediction))
    col2.metric("Potential threats detected", int(np.sum(prediction)))
    col3.metric("Normal behaviour", int(len(prediction) - np.sum(prediction)))

    # ----------------------------
    # THREATS TABLE WITH PERSONALISED EXPLANATION
    # ----------------------------
    results_df = raw_df.copy()
    results_df["Prediction"] = ["Potential Threat" if p == 1 else "Normal" for p in prediction]
    confidences = []

    for i, pred in enumerate(prediction):
    
        if pred == 1:
            confidence = prediction_proba[i][1] * 100
        else:
            confidence = prediction_proba[i][0] * 100
    
        confidences.append(round(confidence, 1))
    
    results_df["Confidence (%)"] = confidences

    # Attach engineered columns so explanation function can read them
    for feature in ['total_printed_pages', 'num_printed_pages_off_hours', 'total_files_burned']:
        results_df[f'{feature}_risk_level'] = processed_df[f'{feature}_risk_level'].values
    results_df['Risk_Score'] = processed_df['Risk_Score'].values
    results_df['espionage_Risk_Level'] = processed_df['espionage_Risk_Level'].values

    results_df["Explanation"] = results_df.apply(generate_explanation, axis=1)

    threats = results_df[results_df["Prediction"] == "Potential Threat"][
        ["Prediction", "Confidence (%)", "Explanation"]
    ]

    st.subheader("Detected insider threats")
    if len(threats) == 0:
        st.success("No threats detected in this dataset.")
    else:
        st.dataframe(threats, use_container_width=True)