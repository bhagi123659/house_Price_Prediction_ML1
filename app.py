from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from src import engineer_features

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "outputs" / "best_model.joblib"

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")
st.title("🏠 House Price Prediction")
st.write("Enter property details to estimate the median house value using the trained machine-learning model.")

if not MODEL_PATH.exists():
    st.warning("The model has not been trained yet. Run `python src.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)

with st.form("prediction_form"):
    st.subheader("Property details")
    c1, c2 = st.columns(2)
    with c1:
        medinc = st.number_input("Median income (in $10,000)", min_value=0.1, value=3.5, step=0.1)
        house_age = st.number_input("Median house age (years)", min_value=1.0, value=20.0)
        ave_rooms = st.number_input("Average rooms", min_value=1.0, value=5.0)
        ave_bedrms = st.number_input("Average bedrooms", min_value=0.1, value=1.0)
    with c2:
        population = st.number_input("Population", min_value=1.0, value=1000.0)
        ave_occup = st.number_input("Average household occupancy", min_value=0.1, value=3.0)
        latitude = st.number_input("Latitude", value=34.0, format="%.4f")
        longitude = st.number_input("Longitude", value=-118.0, format="%.4f")
    submitted = st.form_submit_button("Predict house value")

if submitted:
    raw = pd.DataFrame([{
        "MedInc": medinc, "HouseAge": house_age, "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms, "Population": population,
        "AveOccup": ave_occup, "Latitude": latitude, "Longitude": longitude
    }])
    features = engineer_features(raw)
    prediction_units = float(model.predict(features)[0])
    prediction_usd = prediction_units * 100000
    st.success(f"Estimated median house value: ${prediction_usd:,.0f}")
    st.caption("This is an educational estimate based on the California Housing dataset, not a professional property valuation.")
