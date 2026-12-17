"""Styled Streamlit dashboard for the trained 7-feature HBsAg research model."""
from pathlib import Path
import json
import html

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "hbsag_model_7_features.joblib"
META_PATH = ROOT / "artifacts" / "model_metadata.json"
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"

st.set_page_config(
    page_title="HBsAg AI | Explainable Research Dashboard",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_css():
    css_path = ROOT / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def label_for(feature: str) -> str:
    labels = {
        "sex": "Sex", "age": "Age", "jaundice": "Jaundice",
        "abdomenal swelling": "Abdominal swelling",
        "abdomenal pain": "Abdominal pain", "vomiting": "Vomiting",
        "weight loss": "Weight loss", "pruritus": "Pruritus (itching)",
        "oedema": "Oedema", "muscle/joint ache": "Muscle / joint ache",
    }
    return labels.get(feature, feature.replace("_", " ").title())


def section_title(title: str, subtitle: str = ""):
    st.markdown(f'<div class="section-heading">{html.escape(title)}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-subtitle">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


load_css()

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Explainable machine learning · Research prototype</div>
      <h1>HBsAg AI Analyzer</h1>
      <p>A research dashboard for exploring model predictions, feature contributions,
      explainability, and tuned model performance.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Research and educational use only. This model has not been clinically validated. "
    "It must not be used to diagnose hepatitis B, rule out infection, estimate clinical risk, "
    "or make treatment decisions. HBsAg status must be determined through appropriate "
    "laboratory testing and qualified clinical interpretation."
)

if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error("The trained model files are missing. Run prepare_data.py and train_model.py first; see README.md.")
    st.stop()

@st.cache_resource
def load_model_and_metadata():
    loaded_model = joblib.load(MODEL_PATH)
    with META_PATH.open(encoding="utf-8") as file:
        loaded_metadata = json.load(file)
    return loaded_model, loaded_metadata

model, metadata = load_model_and_metadata()
features = metadata.get("selected_features_7", [])
if not features:
    st.error("The metadata file does not contain the selected seven features. Retrain the model.")
    st.stop()

with st.sidebar:
    st.markdown("## 🧬 HBsAg AI")
    st.caption("Explainable ML research dashboard")
    st.markdown("---")
    st.markdown("**Current model**")
    st.write("Random Forest · 7 selected features")
    st.markdown("**Feature selection**")
    st.write(metadata.get("selection_method", "Permutation importance"))
    st.markdown("**Optimization**")
    st.write(metadata.get("optimization", "RandomizedSearchCV"))
    st.markdown("---")
    st.caption("Model outputs are experimental and are not medical advice.")

prediction_tab, analysis_tab, comparison_tab, about_tab = st.tabs(
    ["🧪 Patient Prediction", "📊 Explainability & Factors", "🏆 Model Performance", "ℹ️ About"]
)

with prediction_tab:
    section_title("Explore a model prediction", "Enter the feature values used by the selected seven-feature model.")
    st.markdown(
        '<div class="info-card"><strong>Input guidance:</strong> Binary fields are encoded as 0 = No / 0 and '
        '1 = Yes / 1. Confirm the meaning and encoding against your source dataset before using this interface.</div>',
        unsafe_allow_html=True,
    )
    with st.form("prediction_form", clear_on_submit=False):
        values = {}
        input_cols = st.columns(2)
        for index, feature in enumerate(features):
            with input_cols[index % 2]:
                if feature == "age":
                    values[feature] = st.number_input(
                        label_for(feature), min_value=0.0, max_value=120.0,
                        value=30.0, step=1.0,
                    )
                else:
                    values[feature] = st.selectbox(
                        label_for(feature), options=[0, 1],
                        format_func=lambda value: "No / 0" if value == 0 else "Yes / 1",
                        key=f"input_{feature}",
                    )
        submitted = st.form_submit_button("Analyze entered values", use_container_width=True)

    if submitted:
        row = pd.DataFrame([{feature: values[feature] for feature in features}], columns=features)
        prediction = int(model.predict(row)[0])
        probabilities = model.predict_proba(row)[0]
        positive_index = list(model.classes_).index(1)
        probability = float(probabilities[positive_index])
        negative_probability = 1.0 - probability

        section_title("Prediction output", "The values below describe the model's classification, not a patient's clinical status.")
        metric_a, metric_b = st.columns(2)
        metric_a.metric("Model output", "Class 1 · Positive" if prediction == 1 else "Class 0 · Negative")
        metric_b.metric("Model probability for class 1", f"{probability:.1%}")
        if prediction == 1:
            st.markdown('<div class="result-positive">The model classified this input as HBsAg positive (class 1).</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-negative">The model classified this input as HBsAg negative (class 0).</div>', unsafe_allow_html=True)
        st.progress(max(0.0, min(1.0, probability)))
        st.caption(f"Model probability: class 1 = {probability:.1%}; class 0 = {negative_probability:.1%}.")
        st.info("This result is not a diagnosis or a validated clinical risk score. Consult a qualified healthcare professional and use appropriate laboratory testing.")

        background_path = ARTIFACTS / "lime_background.csv"
        if background_path.exists():
            try:
                from lime.lime_tabular import LimeTabularExplainer
                background = pd.read_csv(background_path)[features]
                explainer = LimeTabularExplainer(
                    training_data=background.to_numpy(),
                    feature_names=[label_for(name) for name in features],
                    class_names=["HBsAg negative", "HBsAg positive"],
                    mode="classification", discretize_continuous=True,
                )
                def predict_fn(rows):
                    return model.predict_proba(pd.DataFrame(rows, columns=features))
                explanation = explainer.explain_instance(
                    row.iloc[0].to_numpy(), predict_fn, num_features=len(features)
                )
                section_title("LIME · Local explanation", "LIME approximates the model's behavior around this single input.")
                lime_df = pd.DataFrame(
                    explanation.as_list(label=positive_index),
                    columns=["Feature condition", "Contribution"],
                )
                st.dataframe(lime_df, use_container_width=True, hide_index=True)
            except Exception as error:
                st.info(f"A local LIME explanation could not be generated: {error}")
        else:
            st.info("LIME background data is missing. Rerun train_model.py to generate it.")

with analysis_tab:
    section_title("Explainability and predictive factors", "These analyses describe how the trained model uses features; they do not establish medical causation.")
    importance_path = REPORTS / "feature_importance.csv"
    graph_path = REPORTS / "risk_factor_importance.png"
    shap_path = REPORTS / "shap_summary.png"

    if importance_path.exists():
        importance = pd.read_csv(importance_path).sort_values("Permutation_Importance_Mean", ascending=False)
        st.markdown("#### Permutation importance")
        st.bar_chart(importance.set_index("Feature")["Permutation_Importance_Mean"], use_container_width=True)
        st.dataframe(importance, use_container_width=True, hide_index=True)
        st.caption("A larger decrease in validation F1 after shuffling a feature indicates greater predictive usefulness to this model. It is not proof that the feature causes hepatitis B or is a clinical risk factor.")
    else:
        st.info("Feature importance is not available yet. Run train_model.py first.")

    if graph_path.exists():
        with st.expander("View the exported feature-importance graph"):
            st.image(str(graph_path), use_container_width=True)
    if shap_path.exists():
        st.markdown("#### SHAP global explanation")
        st.image(str(shap_path), use_container_width=True)
        st.caption("SHAP values describe each feature's contribution to the model output for the analyzed dataset.")
    else:
        st.info("The SHAP summary image is not available. Check the training output for SHAP errors.")

    lime_path = REPORTS / "lime_example.html"
    if lime_path.exists():
        with st.expander("View example LIME explanation from held-out data"):
            components.html(lime_path.read_text(encoding="utf-8"), height=560, scrolling=True)

with comparison_tab:
    section_title("Tuned model performance", "Compare the model trained with all ten predictors against the model trained with seven selected predictors.")
    comparison_path = REPORTS / "model_comparison.csv"
    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        numeric_metrics = [column for column in ["Accuracy", "Precision_positive", "Recall_positive", "F1_positive", "ROC_AUC"] if column in comparison.columns]
        if numeric_metrics and "Model" in comparison.columns:
            chart_data = comparison.set_index("Model")[numeric_metrics]
            st.markdown("#### Metric comparison")
            st.bar_chart(chart_data, use_container_width=True)
        else:
            st.caption("The comparison file is present, but its column names differ from the expected chart fields. The raw table above remains available.")
        st.markdown("#### Hyperparameters")
        left, right = st.columns(2)
        left.markdown("**10-feature model**")
        left.json(metadata.get("best_parameters_10_features", {}))
        right.markdown("**7-feature model**")
        right.json(metadata.get("best_parameters_7_features", {}))
    else:
        st.info("Model comparison is not available yet. Run train_model.py to tune and evaluate both models.")

with about_tab:
    section_title("About this research prototype")
    st.markdown(
        """
        This application presents an experimental machine-learning workflow for classifying
        the HBsAg target from the dataset's recorded input features.

        **Workflow included**
        - Data preparation and class balancing.
        - Hyperparameter optimization using cross-validation.
        - Evaluation on a held-out test set.
        - Permutation-importance feature selection from ten predictors to seven.
        - Post-hoc explainability with LIME and SHAP.

        **Important limitations**
        - Predictive associations are not causal explanations or clinical risk factors.
        - Performance depends on dataset quality, sampling, feature encoding, and representativeness.
        - The model has not been externally or clinically validated.
        - Do not enter identifiable patient information into this research demonstration.
        """
    )
    st.markdown("#### Selected seven features")
    st.write([label_for(feature) for feature in features])
    st.markdown("#### Model details")
    st.json({
        "model_type": metadata.get("model_type"),
        "selection_method": metadata.get("selection_method"),
        "optimization": metadata.get("optimization"),
    })

st.markdown(
    '<div class="footer-note">HBsAg AI Analyzer · Explainable ML research prototype · '
    'Not intended for clinical diagnosis or treatment decisions.</div>',
    unsafe_allow_html=True,
)
