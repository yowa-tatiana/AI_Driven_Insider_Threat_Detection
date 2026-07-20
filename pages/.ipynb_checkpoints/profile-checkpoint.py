import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib

st.set_page_config(page_title="Employee Profiles", page_icon="👤", layout="wide")

# ----------------------------
# COMPREHENSIVE GUARD
# ----------------------------
if any(key not in st.session_state for key in ["best_model", "profile_df", "Insider_df"]):
    st.warning("⚠️ Please start from the home page first and upload a dataset.")
    st.stop()

# ----------------------------
# LOAD DATA & ARTIFACTS
# ----------------------------
best_model = joblib.load("best_model.pkl")
Insider_df = st.session_state.Insider_df
profile_data = st.session_state.profile_df
processed_df=st.session_state.processed_df
predictions = st.session_state.get("predictions", None)
prediction_proba = st.session_state.get("prediction_proba", None)

# Load metadata variables
feature_names = joblib.load("feature_names.pkl")
shap_expected_value = joblib.load("shap_expected_value.pkl") 


# ----------------------------
# UI APP LAYOUT
# ----------------------------
st.title("Employee Profiles 👤")

select_tab, compare_tab = st.tabs(["Select members", "Compare selected"])

with select_tab:
    st.header("All members")
    search_id = st.text_input("Search by Row Index", placeholder="e.g. 746")

    if search_id and search_id.isdigit():
        idx = int(search_id)
        display_df = profile_data.iloc[[idx]] if idx < len(profile_data) else profile_data
    else:
        display_df = profile_data

    event = st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=False, # Set to False so index matches the dataframe indices exactly
        on_select="rerun",
        selection_mode="multi-row",
    )

    st.header("Selected members")
    people = event.selection.rows
    filtered_df = display_df.iloc[people]
    st.dataframe(filtered_df, use_container_width=True)
#Doing the compare tab that will compare based on login time patterns , file access activity, privilege usage and abnormal access frequency as well as data transfer
with compare_tab:
    if len(people) == 0:
        st.info("💡 Select employees from the 'Select members' tab first using the left checkboxes.")
    else:
        st.header("Behavioral Comparison Matrix")
     #Being able to retrieve the desired row 
        for idx in people:
            row = profile_data.iloc[idx]
            emp_label = f"Employee ID {idx} — {row.get('employee_position', '')} | {row.get('employee_department', '')}"

            if predictions is not None:
                pred = predictions[idx]
                conf = prediction_proba[idx][1] * 100 if pred == 1 else prediction_proba[idx][0] * 100
                badge = "🔴 Potential Threat" if pred == 1 else "🟢 Normal"
                emp_label += f"  |  {badge} ({conf:.1f}% confidence)"

            with st.expander(emp_label, expanded=True):

                # ── Classification Metrics ──
                if predictions is not None:
                    st.markdown("#### 🎯 Classification Result")
                    col1, col2 = st.columns(2)
                    col1.metric("Prediction Verdict", "Potential Threat" if predictions[idx] == 1 else "Normal")
                    
                    help_text = "Model confidence that this employee is malicious" if predictions[idx] == 1 else "Model confidence that this employee is normal"
                    col2.metric("Confidence", f"{conf:.1f}%", help=help_text)
                    st.divider()

                # ── File Access Activity ──
                st.markdown("#### 📁 File Access Activity")
                col1, col2, col3 = st.columns(3)

                burned_risk = row.get('total_files_burned_risk_level', 'N/A')
                col1.metric("Files Burned", int(row.get('total_files_burned', 0)))
                col1.caption(f"Risk Level: **{burned_risk}**")

                burned_other = row.get('burned_from_other', 0)
                col2.metric("Burned from Other Directories", int(burned_other))
                col2.caption("Flag: **Yes** ⚠️" if burned_other else "Flag: **No** ✅")

                st.divider()

                # ── Privilege Usage ──
                st.markdown("#### 🔐 Privilege Access Matrix")
                col1, col2, col3 = st.columns(3)
                col1.metric("Employee Clearance Class", int(row.get('employee_classification', 0)))
                col1.caption("Higher scale denotes sensitive tier clearance")
                col2.metric("Is External Contractor", "Yes" if row.get('is_contractor', False) else "No")
                col3.metric("Seniority Tenacity (Years)", int(row.get('employee_seniority_years', 0)))

                st.divider()

                # ── Abnormal Access Frequency ──
                st.markdown("#### 🚨 Access Frequency & Anomalies")
                col1, col2, col3 = st.columns(3)

                entry_flag = (
                    "⚠️ Abnormal"
                    if row.get('num_entries', 0) > profile_data['num_entries'].mean() + profile_data['num_entries'].std()
                    else "✅ Normal"
                )
                col1.metric("Campus Entries", int(row.get('num_entries', 0)))
                col1.caption(entry_flag)
                col2.metric("Unique Campuses Visited", int(row.get('num_unique_campus', 0)))

                late = row.get('late_exit_flag', False)
                col3.metric("Late Hours Exit Record", "Yes" if late else "No")
                col3.caption("⚠️ Flagged Out-of-Hours" if late else "✅ Standard Hours")

                col1b, col2b, _ = st.columns(3)
                weekend = row.get('entry_during_weekend', False)
                col1b.metric("Weekend Access Events", "Yes" if weekend else "No")
                col1b.caption("⚠️ Weekend Anomaly Flag" if weekend else "✅ Work-Week Baseline")

                st.divider()

                # ── Print & Transfer Behaviour ──
                st.markdown("#### 🖨️ Document Printing Metrics")
                col1, col2, _ = st.columns(3)

                printed_risk = row.get('total_printed_pages_risk_level', 'N/A')
                col1.metric("Aggregate Printed Volume", int(row.get('total_printed_pages', 0)))
                col1.caption(f"Volume Risk: **{printed_risk}**")

                off_risk = row.get('num_printed_pages_off_hours_risk_level', 'N/A')
                col2.metric("Printed Off-Hours", int(row.get('num_printed_pages_off_hours', 0)))
                col2.caption(f"Off-Hours Risk: **{off_risk}**")

                st.divider()

                # ── Travel & Espionage Risk ──
                st.markdown("#### ✈️ Foreign Proximity Indicators")
                col1, col2, col3 = st.columns(3)
                col1.metric("Is Stationed Abroad", "Yes" if row.get('is_abroad', False) else "No")
                col2.metric("Trip Chronological Day", int(row.get('trip_day_number', 0)))
                col3.metric("Hostility Tier Index", int(row.get('hostility_country_level', 0)))

                st.divider()

                # ── Computed Risk Scores ──
                st.markdown("#### 🧮 Synthetic Baseline Risk Indices")
                col1, col2 = st.columns(2)
                col1.metric("Aggregated Personal Risk Score", int(row.get('Risk_Score', 0)), help="Foreign background + criminal history metrics+ medical history")
                col2.metric("Derived Espionage Exposure level", int(row.get('espionage_Risk_Level', 0)), help="Geopolitical proxy score + abnormal network burnings")

                st.divider()

                # ── SHAP Local Explanation Plot ──
# ── SHAP Local Explanation Plot ──
                st.markdown("#### 🔍 Objective Feature Attribution Breakdown (SHAP)")
                
                # Extract only ONE row instead of the entire dataset to save processing time
                single_row = processed_df.iloc[[idx]] 
                
                # Transform just this single row through your preprocessing pipeline
                X_transformed_single = best_model.named_steps['preprocessor'].transform(single_row)
                
                # Initialize the tree explainer (This is extremely fast)
                explainer = shap.TreeExplainer(best_model.named_steps['classifier'])
                
                # Calculate SHAP values ONLY for this specific row (Takes milliseconds!)
                shap_values_single = explainer.shap_values(X_transformed_single)

                # Generate the plot safely
                fig, ax = plt.subplots(figsize=(6, 4))
                shap.waterfall_plot(
                    shap.Explanation(
                        values=shap_values_single[0], # Take index 0 since we only passed 1 row
                        base_values=shap_expected_value,
                        feature_names=feature_names
                    ),
                    show=False
                )
                st.pyplot(fig)
                plt.close(fig)

                st.info(
                    "**Interpretative Guide:** "
                    "The graph maps local feature impacts transforming base log-odds $E[f(x)]$ into specific employee outputs $f(x)$. "
                    "🔴 **Red variables** actively expand the calculated security hazard, while 🔵 **blue markers** counterbalance it towards nominal status."
                )