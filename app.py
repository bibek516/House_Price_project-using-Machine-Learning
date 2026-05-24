import streamlit as st
import os
import joblib

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide")

st.title("🏠 House Price Prediction Dashboard")

st.write("""
This dashboard presents the final results of the House Price Prediction project.
The best performing model is XGBoost.
""")

st.header("📊 Model Performance")

c1, c2, c3 = st.columns(3)

c1.metric("Random Forest R²", "0.8257")
c2.metric("ANN R²", "0.6858")
c3.metric("XGBoost R²", "0.8291")

st.metric("Real-world MAE", "21.01 Lakhs")

st.header("📈 Project Visualizations")

images = {
    "Model Comparison": "outputs/images/model_comparison.png",
    "XGBoost Prediction Plot": "outputs/images/xgboost_predictions.png",
    "Residual Plot": "outputs/images/residual_plot.png",
    "Feature Importance": "outputs/images/xgboost_feature_importance.png",
    "SHAP Summary Plot": "outputs/images/shap_summary.png"
}

for title, path in images.items():
    st.subheader(title)
    if os.path.exists(path):
        st.image(path, use_container_width=True)
    else:
        st.warning(f"{path} not found. Run main.py first.")

st.header("💾 Saved Model")

model_path = "outputs/models/xgboost_model.pkl"

if os.path.exists(model_path):
    model = joblib.load(model_path)
    st.success(" XGBoost model loaded successfully.")
else:
    st.error(" Model not found. Run main.py first.")