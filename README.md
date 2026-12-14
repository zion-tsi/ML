# HBsAg Explainable Machine Learning Web App

This project extends the uploaded HBsAg notebook. It tunes a Random Forest classifier,
selects seven of the original ten features, saves both 10-feature and 7-feature models,
creates SHAP and LIME explanations, exports a feature-importance graph, and serves the
selected 7-feature model through Streamlit.

## Dataset columns expected

The CSV must contain these exact columns:

- sex
- age
- jaundice
- abdomenal swelling
- abdomenal pain
- vomiting
- weight loss
- pruritus
- oedema
- muscle/joint ache
- HBsAg (target: 0 or 1)

The misspelling `abdomenal` is retained because it is the exact column name in the source notebook.

## Setup (Windows PowerShell)

```powershell
# 1. Open this project folder in VS Code.
# 2. Create and activate an environment:
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install packages:
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Copy the original source CSV (mame_csv.csv) into this project folder.
#    OR copy balanced_data.csv if you already generated it in the notebook.

# 5. If starting from mame_csv.csv, generate the balanced data:
python prepare_data.py --data mame_csv.csv

# 6. Train, tune, select features, explain, and save:
python train_model.py --data balanced_data.csv

# 7. Start the web app:
streamlit run app.py
```

## Generated files

- `artifacts/hbsag_model_10_features.joblib`: tuned model with all ten predictors.
- `artifacts/hbsag_model_7_features.joblib`: tuned model using the selected seven predictors; this is used by the web app.
- `artifacts/model_metadata.json`: selected feature names, model parameters, and evaluation metrics.
- `artifacts/lime_background.csv`: training-only sample used for local LIME explanations in the app.
- `reports/model_comparison.csv`: held-out test comparison of 10-feature and 7-feature models.
- `reports/feature_importance.csv`: training-set permutation importance for all ten features.
- `reports/risk_factor_importance.png`: horizontal predictive-importance graph.
- `reports/shap_summary.png`: global SHAP summary plot.
- `reports/lime_example.html`: LIME explanation for one held-out test example.

## Methodology

1. Split the balanced dataset into stratified 80% training and 20% test subsets.
2. Tune Random Forest with RandomizedSearchCV and five-fold StratifiedKFold; optimize positive-class F1.
3. Evaluate the 10-feature model on the untouched test set.
4. Rank features using permutation importance on the training set only.
5. Select the top seven features and tune a separate seven-feature model.
6. Evaluate the seven-feature model on the same untouched test set.
7. Save both models and explain the selected model with SHAP and LIME.

The feature importance plot is a predictive association, not proof that a feature causes HBsAg positivity.
The Streamlit output is an educational model prediction, not a clinical diagnosis or validated medical risk score.
