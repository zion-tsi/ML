"""Streamlit interface for the trained 7-feature HBsAg model."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

MODEL_PATH = Path("artifacts/hbsag_model_7_features.joblib")
META_PATH = Path("artifacts/model_metadata.json")
st.set_page_config(page_title="HBsAg Explainable ML Demo", page_icon="🧪", layout="wide")
st.title("HBsAg Classification — Explainable ML Demo")
st.warning(
    "Educational research prototype only. This model is not clinically validated "
    "and must not be used to diagnose, rule out, or make treatment decisions."
)

if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error("Trained model files are missing. Run the training commands in README.md first.")
    st.stop()

model = joblib.load(MODEL_PATH)
with open(META_PATH, encoding="utf-8") as f:
    metadata = json.load(f)
features = metadata["selected_features_7"]

st.caption("The deployed model uses the seven features selected from the original ten predictors.")
with st.form("prediction_form"):
    values = {}
    columns = st.columns(2)
    for i, feature in enumerate(features):
        with columns[i % 2]:
            if feature == "age":
                values[feature] = st.number_input(
                    "Age", min_value=0.0, max_value=120.0, value=30.0
                )
            else:
                values[feature] = st.selectbox(
                    feature, options=[0, 1],
                    format_func=lambda x: "No / 0" if x == 0 else "Yes / 1"
                )
    submitted = st.form_submit_button("Predict HBsAg class")

if submitted:
    row = pd.DataFrame([{k: values[k] for k in features}], columns=features)
    prediction = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0, 1])
    st.subheader("Model output")
    st.metric("Model probability for class 1", f"{probability:.1%}")
    if prediction == 1:
        st.error("Model classified this record as HBsAg positive (class 1).")
    else:
        st.success("Model classified this record as HBsAg negative (class 0).")
    st.caption(
        "This is a model output, not a clinical risk estimate or diagnosis. "
        "Seek qualified medical testing and interpretation."
    )

    # Local LIME explanation for the submitted record.
    bg_path = Path("artifacts/lime_background.csv")
    if bg_path.exists():
        try:
            from lime.lime_tabular import LimeTabularExplainer
            background = pd.read_csv(bg_path)[features]
            lime_explainer = LimeTabularExplainer(
                training_data=background.to_numpy(),
                feature_names=features,
                class_names=["HBsAg negative", "HBsAg positive"],
                mode="classification",
                discretize_continuous=True
            )
            def predict_fn(rows):
                return model.predict_proba(pd.DataFrame(rows, columns=features))
            explanation = lime_explainer.explain_instance(
                row.iloc[0].to_numpy(), predict_fn, num_features=len(features)
            )
            st.subheader("LIME: explanation for this input")
            st.write(pd.DataFrame(
                explanation.as_list(label=1),
                columns=["Feature condition", "Contribution to class 1"]
            ))
        except Exception as exc:
            st.info(f"Could not calculate the local LIME explanation: {exc}")

st.divider()
st.header("Global model explanations and risk-factor analysis")
importance_path = Path("reports/feature_importance.csv")
if importance_path.exists():
    st.subheader("Permutation feature importance")
    imp = pd.read_csv(importance_path).sort_values(
        "Permutation_Importance_Mean", ascending=False
    )
    st.bar_chart(imp.set_index("Feature")["Permutation_Importance_Mean"])
    st.caption(
        "Higher values mean the model's F1 score fell more when that feature was shuffled. "
        "This indicates predictive usefulness, not causation or a proven biological risk factor."
    )

shap_path = Path("reports/shap_summary.png")
if shap_path.exists():
    st.subheader("SHAP global explanation")
    st.image(str(shap_path), caption="SHAP summary for the selected seven-feature model.")
else:
    st.info("SHAP summary will appear here after successful training.")

lime_report = Path("reports/lime_example.html")
if lime_report.exists():
    with st.expander("Open example LIME explanation from held-out test data"):
        components.html(lime_report.read_text(encoding="utf-8"), height=550, scrolling=True)

st.subheader("Selected seven features")
st.write(features)
