import streamlit as st
import pandas as pd
from soil_model import SoilFertilityPredictor

# ---------------------------------------------------------
# PAGE SETTINGS
# ---------------------------------------------------------
st.set_page_config(page_title="Soil Fertility Predictor", layout="centered")
st.title("🌱 Soil Fertility Prediction System")
st.markdown("---")

predictor = SoilFertilityPredictor()

# ---------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------
try:
    predictor.load_model()
    st.success("Model Loaded Successfully.")
except:
    st.warning("Model not trained yet. Upload dataset below to train.")

# =========================================================
# 1. DATASET UPLOAD + TRAINING
# =========================================================
st.header("📂 Upload Dataset & Train Model")
uploaded_file = st.file_uploader("Upload CSV with columns (N,P,K,temperature,humidity,ph,rainfall,label)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("Preview of Dataset:")
    st.dataframe(df.head())

    if st.button("Train Model"):
        predictor.train(df)
        predictor.save_model()
        st.success("Model Trained & Saved Successfully!")

        # Feature Importance Plot
        path = predictor.plot_feature_importance()
        st.image(path, caption="Feature Importance")

st.markdown("---")

# =========================================================
# 2. FERTILITY PREDICTION UI
# =========================================================
st.header("🔍 Predict Soil Fertility")

col1, col2 = st.columns(2)

with col1:
    N = st.number_input("Nitrogen (N)", 0.0, 500.0, step=0.1)
    P = st.number_input("Phosphorus (P)", 0.0, 500.0, step=0.1)
    K = st.number_input("Potassium (K)", 0.0, 500.0, step=0.1)
    pH = st.number_input("Soil pH", 0.0, 14.0, step=0.1)

with col2:
    temperature = st.number_input("Temperature (°C)", -10.0, 60.0, step=0.1)
    humidity = st.number_input("Humidity (%)", 0.0, 100.0, step=0.1)
    rainfall = st.number_input("Rainfall (mm)", 0.0, 500.0, step=0.1)

if st.button("Predict"):
    input_data = {
        "N": N, "P": P, "K": K, "temperature": temperature,
        "humidity": humidity, "ph": pH, "rainfall": rainfall
    }

    label, proba = predictor.predict(input_data)

    st.subheader(f"Prediction: **{label} Fertility**")

    # Probability Table
    st.write("### Probability Distribution:")
    st.dataframe(pd.DataFrame([proba]))

    # Probability Chart
    prob_path = predictor.plot_probability(proba)
    st.image(prob_path, caption="Probability Chart")

    # Recommendations
    st.write("### Recommendations:")
    st.success(predictor.get_recommendation(label))


st.markdown("---")
st.caption("Built with Machine Learning + Streamlit | Your Soil Project")
