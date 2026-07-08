import joblib
import pandas as pd
import streamlit as st

# 1. Page Configuration
st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")

st.title("🚗 Used Car Price Valuation Engine")
st.markdown("Enter the vehicle specifications below to estimate its market value.")

# 2. Load the trained assets
@st.cache_resource  # Keeps the app lightning fast by loading the model only once
def load_assets():
    model = joblib.load("notebooks/optimized_car_price_model.pkl")
    features = joblib.load("notebooks/model_features.pkl")
    mean_encoded = joblib.load("notebooks/mean_model_encoded.pkl")
    return model, features, mean_encoded


model, model_features, mean_encoded = load_assets()

# 3. User Input Interface (Sidebar/Main panel widgets)
st.subheader("📋 Vehicle Specifications")

col1, col2 = st.columns(2)

with col1:
    car_age = st.slider("Vehicle Age (Years)", min_value=0, max_value=25, value=4)
    mileage = st.number_input(
        "Total Mileage", min_value=0, max_value=300000, value=35000, step=1000
    )

with col2:
    condition = st.selectbox("Condition", ["USED", "NEW"])
    make = st.selectbox(
        "Manufacturer Brand", ["BMW", "Mercedes-Benz", "Audi", "Ford", "Other"]
    )
    fuel = st.selectbox("Fuel Type", ["Petrol", "Diesel", "Electric", "Hybrid"])

# 4. Predict Button Logic
if st.button("💰 Calculate Valuation", type="primary"):
    # Construct input dictionary based on choices
    input_data = {
        "standard_model_encoded": mean_encoded,
        "car_age": car_age,
        "mileage": mileage,
        f"vehicle_condition_{condition}": 1,
        f"standard_make_{make}": 1,
        f"fuel_type_{fuel}": 1,
    }

    # Convert to matching DataFrame shape
    df_new = pd.DataFrame([input_data])
    df_new = pd.get_dummies(df_new)
    df_new = df_new.reindex(columns=model_features, fill_value=0)

    # Calculate prediction
    predicted_price = model.predict(df_new)[0]

    # Display the result beautifully
    st.success(f"### Estimated Market Value: **${predicted_price:,.2f}**")
