import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
from xgboost import plot_tree
from sklearn.metrics import (accuracy_score, log_loss, precision_recall_curve, 
                             average_precision_score, auc, classification_report, 
                             confusion_matrix, ConfusionMatrixDisplay)

# ----------------------------
# SESSION STATE & SECURITY CHECK
# ----------------------------
if "best_model" not in st.session_state or "Insider_df" not in st.session_state:
    st.warning("⚠️ Please start from the home page and upload a CSV file first.")
    st.stop()

best_model = st.session_state.best_model
Insider_df = st.session_state.Insider_df

# ----------------------------
# PAGE SETUP & JUSTIFICATION
# ----------------------------
st.title("📊 Model Performance & Comparison")

with st.expander("ℹ️ About These Models — Architectural Justification"):
    st.markdown("""
    **XGBoost Classifier (Sequential Boosting):**
    * Builds decision trees sequentially to correct prior errors. Natively handles extreme class imbalance via `scale_pos_weight`.
    * Excels at identifying complex, non-linear combinations of risk indicators (e.g., off-hours activity combined with country-level hostility).
    
    **Random Forest Classifier (Parallel Bagging):**
    * Builds multiple independent decision trees in parallel using randomly sampled subsets of features and rows.
    * Uses a `balanced` class weight approach to penalize misclassification of minority threat instances equally.
    * Highly resilient to overfitting and acts as a robust baseline comparison to ensure boosting gains are genuine.
    """)

# ----------------------------
# LOAD MODEL ARTIFACTS
# ----------------------------
@st.cache_resource
def load_all_artifacts():
    # Common variables
    y_test = joblib.load("y_test.pkl")
    feature_names = joblib.load("feature_names.pkl")
    
    # XGBoost artifacts
    y_test_pred_xgb = joblib.load("y_test_pred.pkl")
    y_test_pred_proba_xgb = joblib.load("y_test_pred_proba.pkl")
    xgb_raw_model = joblib.load("xgb_model.pkl")
    
    # Random Forest artifacts (Saved from Step 1)
    rf_pipeline = joblib.load("rf_model.pkl")
    y_test_pred_rf = joblib.load("y_test_pred_rf.pkl")
    y_test_pred_proba_rf = joblib.load("y_test_pred_proba_rf.pkl")
    
    # SHAP artifacts
    shap_values = joblib.load("shap_values.pkl")
    shap_expected_value = joblib.load("shap_expected_value.pkl")
    
    return (y_test, feature_names, xgb_raw_model, y_test_pred_xgb, y_test_pred_proba_xgb,
            rf_pipeline, y_test_pred_rf, y_test_pred_proba_rf, shap_values, shap_expected_value)

(y_test, feature_names, xgb_raw_model, y_test_pred_xgb, y_test_pred_proba_xgb,
 rf_pipeline, y_test_pred_rf, y_test_pred_proba_rf, shap_values, shap_expected_value) = load_all_artifacts()


# ----------------------------
# STREAMLIT TABS CREATION
# ----------------------------
tab_summary, tab_xgb, tab_rf = st.tabs([
    "🏆 Model Leaderboard", 
    "🟩 XGBoost Diagnostics", 
    "🌲 Random Forest Diagnostics"
])

# =========================================================================
# TAB 1: MODEL LEADERBOARD & COMPARISON
# =========================================================================
with tab_summary:
    st.subheader("Head-to-Head Performance Matrix")
    st.markdown("Metrics evaluated strictly on the untouched validation set:")
    
    # Calculate XGBoost Stats
    precision_x, recall_x, _ = precision_recall_curve(y_test, y_test_pred_proba_xgb)
    metrics_xgb = {
        "Accuracy": f"{accuracy_score(y_test, y_test_pred_xgb)*100:.2f}%",
        "PR-AUC (Precision-Recall)": f"{auc(recall_x, precision_x):.4f}",
        "Average Precision Score": f"{average_precision_score(y_test, y_test_pred_proba_xgb):.4f}",
        "Log Loss": f"{log_loss(y_test, y_test_pred_proba_xgb):.4f}"
    }
    
    # Calculate Random Forest Stats
    precision_r, recall_r, _ = precision_recall_curve(y_test, y_test_pred_proba_rf)
    metrics_rf = {
        "Accuracy": f"{accuracy_score(y_test, y_test_pred_rf)*100:.2f}%",
        "PR-AUC (Precision-Recall)": f"{auc(recall_r, precision_r):.4f}",
        "Average Precision Score": f"{average_precision_score(y_test, y_test_pred_proba_rf):.4f}",
        "Log Loss": f"{log_loss(y_test, y_test_pred_proba_rf):.4f}"
    }
    
    # Build comparison dataframe
    comparison_df = pd.DataFrame([metrics_xgb, metrics_rf], index=["XGBoost Classifier", "Random Forest Classifier"])
    st.dataframe(comparison_df)
    
    # Dual Precision-Recall Curve Visualization
    st.subheader("Combined Precision-Recall Overlay")
    fig_pr, ax_pr = plt.subplots(figsize=(8, 5))
    ax_pr.plot(recall_x, precision_x, label=f"XGBoost (AP: {metrics_xgb['Average Precision Score']})", color="mediumseagreen", lw=2)
    ax_pr.plot(recall_r, precision_r, label=f"Random Forest (AP: {metrics_rf['Average Precision Score']})", color="royalblue", lw=2)
    ax_pr.set_xlabel("Recall (Detection Rate)")
    ax_pr.set_ylabel("Precision (Accuracy of Flags)")
    ax_pr.set_title("Precision-Recall Curve Comparison")
    ax_pr.grid(True, linestyle="--", alpha=0.6)
    ax_pr.legend()
    st.pyplot(fig_pr)
    st.caption("💡 Higher curves moving toward the top-right corner indicate superior overall class segregation capabilities.")


# =========================================================================
# TAB 2: XGBOOST DIAGNOSTICS
# =========================================================================
with tab_xgb:
    st.header("🟩 XGBoost Technical Breakdown")
    
    # Classification Report
    st.subheader("Classification Report Table")
    rep_xgb = classification_report(y_test, y_test_pred_xgb, target_names=['Not Malicious (0)', 'Malicious (1)'], output_dict=True)
    st.dataframe(pd.DataFrame(rep_xgb).transpose().style.format(precision=2))
    
    # Confusion Matrix
    st.subheader("Confusion Matrix")
    cm_x = confusion_matrix(y_test, y_test_pred_xgb)
    fig_cm_x, ax_cm_x = plt.subplots(figsize=(5, 5))
    disp_x = ConfusionMatrixDisplay(confusion_matrix=cm_x, display_labels=['Not Malicious (0)', 'Malicious (1)'])
    disp_x.plot(ax=ax_cm_x, cmap="viridis", values_format="d")
    st.pyplot(fig_cm_x)
    st.info("We can see that the number of TP( the model predicting that the it is not malicious and it is actually is not is high, and that TN (The mode predicts that it is malicious and it actually is is also high. We know there is a trade off betwenn recall and precision , we priotized FP(The model predicting that it is malicious while it is not) since it is more detrimental to have FN(That its not malicious when it is actually malicious) we went with high recall over high precision")
    # Sample Decision Tree
    st.subheader("Structural Visualization: Underlying Tree Node")
    fig_tree, ax_tree = plt.subplots(figsize=(20, 8))
    plot_tree(xgb_raw_model, num_trees=0, ax=ax_tree, rankdir='LR')
    st.pyplot(fig_tree)
    
    # Feature Importances
    st.subheader("Top Behavioral Risk Indicators (XGBoost Native)")
    xgb_classifier = best_model.named_steps['classifier']
    sorted_idx_x = xgb_classifier.feature_importances_.argsort()
    
    fig_imp_x, ax_imp_x = plt.subplots(figsize=(10, 6))
    ax_imp_x.barh(np.array(feature_names)[sorted_idx_x][-15:], xgb_classifier.feature_importances_[sorted_idx_x][-15:], color="mediumseagreen")
    ax_imp_x.set_xlabel("Relative Importance weight")
    st.pyplot(fig_imp_x)
    
    # SHAP Explainability Suite
    st.subheader("Individualized Local Behavior Justification (SHAP)")
    employee_idx = st.number_input("Select Employee Index Row for Case Review", 0, len(shap_values)-1, 0, key="xgb_shap_input")
    
    fig_shap, ax_shap = plt.subplots()
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[employee_idx],
            base_values=shap_expected_value,
            feature_names=feature_names
        )
    )
    st.pyplot(fig_shap)
    st.info("🔴 Red bars increase malicious probability risk, while 🔵 blue bars signify normal behavior weights offsetting it.")


# =========================================================================
# TAB 3: RANDOM FOREST DIAGNOSTICS
# =========================================================================
with tab_rf:
    st.header("🌲 Random Forest Technical Breakdown")
    
    # Classification Report
    st.subheader("Classification Report Table")
    rep_rf = classification_report(y_test, y_test_pred_rf, target_names=['Not Malicious (0)', 'Malicious (1)'], output_dict=True)
    st.dataframe(pd.DataFrame(rep_rf).transpose().style.format(precision=2))
    
    # Confusion Matrix
    st.subheader("Confusion Matrix")
    cm_r = confusion_matrix(y_test, y_test_pred_rf)
    fig_cm_r, ax_cm_r = plt.subplots(figsize=(5, 5))
    disp_r = ConfusionMatrixDisplay(confusion_matrix=cm_r, display_labels=['Not Malicious (0)', 'Malicious (1)'])
    disp_r.plot(ax=ax_cm_r, cmap="plasma", values_format="d")
    st.pyplot(fig_cm_r)
    st.info("This confusion matrix predicted more FN than FP, which is detrimental ")
    
    # Feature Importances
    st.subheader("Top Behavioral Risk Indicators (Random Forest Importance Features)")
    rf_classifier = rf_pipeline.named_steps['classifier']
    sorted_idx_r = rf_classifier.feature_importances_.argsort()
    
    fig_imp_r, ax_imp_r = plt.subplots(figsize=(10, 6))
    ax_imp_r.barh(np.array(feature_names)[sorted_idx_r][-15:], rf_classifier.feature_importances_[sorted_idx_r][-15:], color="royalblue")
    ax_imp_r.set_xlabel("Mean Decrease in Impurity Score")
    st.pyplot(fig_imp_r)
    
    # Detailed Importance Dataframe
    st.subheader("Complete Feature Ranking Table")
    importance_df_rf = pd.DataFrame({"Feature": feature_names, "Importance": rf_classifier.feature_importances_})
    st.dataframe(importance_df_rf.sort_values(by="Importance", ascending=False).head(15))