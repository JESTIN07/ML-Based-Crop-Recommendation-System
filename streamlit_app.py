import streamlit as st
import pickle
import pandas as pd
import os

# Page configuration
st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌱",
    layout="centered"
)

# Get project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load trained model and feature names
with open(os.path.join(BASE_DIR, 'crop_recommendation_model.pkl'), 'rb') as file:
    random_forest = pickle.load(file)

with open(os.path.join(BASE_DIR, 'crop_features.pkl'), 'rb') as file:
    features = pickle.load(file)


# Application title
st.title("🌱 Crop Recommendation System")

st.write(
    "Enter the soil and environmental conditions "
    "to find the most suitable crop."
)

st.divider()

# Input form
with st.form("crop_prediction_form"):

    st.subheader("Soil Nutrients")

    col1, col2, col3 = st.columns(3)

    with col1:
        N = st.number_input("Nitrogen (N)", min_value=0.0, value=90.0)

    with col2:
        P = st.number_input("Phosphorus (P)", min_value=0.0, value=42.0)

    with col3:
        K = st.number_input("Potassium (K)", min_value=0.0, value=43.0)

    st.subheader("Environmental Conditions")

    col4, col5 = st.columns(2)

    with col4:
        temperature = st.number_input(
            "Temperature (°C)", value=25.0
        )

        humidity = st.number_input(
            "Humidity (%)", min_value=0.0, max_value=100.0, value=80.0
        )

    with col5:
        ph = st.number_input(
            "Soil pH", min_value=0.0, max_value=14.0, value=6.5
        )

        rainfall = st.number_input(
            "Rainfall (mm)", min_value=0.0, value=200.0
        )

    submit = st.form_submit_button("Recommend Crop")

# Prediction
if submit:

    input_data = {
        'N': N,
        'P': P,
        'K': K,
        'temperature': temperature,
        'humidity': humidity,
        'ph': ph,
        'rainfall': rainfall
    }

    # Arrange input according to training feature order
    final_input = pd.DataFrame(
        [[input_data[feature] for feature in features]],
        columns=features
    )

    prediction = random_forest.predict(final_input)[0]

    st.success(f"Recommended Crop: {prediction.capitalize()}")

    st.balloons()