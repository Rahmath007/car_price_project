import os
import joblib
import pandas as pd
import streamlit as st
from datetime import datetime

# Always resolve paths relative to this file's location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")

st.title("🚗 Used Car Price Valuation Engine")
st.markdown("Enter the vehicle specifications below to estimate its market value.")

# ── Load Trained Assets ───────────────────────────────────────────────────────
@st.cache_resource
def load_assets():
    model    = joblib.load(os.path.join("..", "notebooks", "optimized_car_price_model.pkl"))
    features = joblib.load(os.path.join("..", "notebooks", "model_features.pkl"))
    return model, features

@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(BASE_DIR, "adverts.csv"))
    df.columns = df.columns.str.strip()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].str.strip()

    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    df['year_of_registration'] = pd.to_numeric(df['year_of_registration'], errors='coerce')
    df = df[df['year_of_registration'] > 1990]

    # Makes sorted by frequency
    makes = df['standard_make'].value_counts().index.tolist()

    # Make → models mapping (top 20 models per make by listing count)
    make_models = (
        df.groupby('standard_make')['standard_model']
        .apply(lambda x: x.value_counts().head(20).index.tolist())
        .to_dict()
    )

    # Mean encoded price per model (used as training feature)
    model_mean_price = df.groupby('standard_model')['price'].mean().to_dict()
    global_mean = df['price'].mean()

    # Valid registration years
    years = sorted(df['year_of_registration'].dropna().unique().astype(int).tolist(), reverse=True)

    # Fuel types by frequency
    fuel_types = df['fuel_type'].value_counts().index.tolist()
    fuel_types = [f for f in fuel_types if isinstance(f, str) and f.strip()]

    return makes, make_models, model_mean_price, global_mean, years, fuel_types

model, model_features          = load_assets()
makes, make_models, model_mean_price, global_mean, reg_years, fuel_types = load_data()

CURRENT_YEAR = datetime.now().year

# ── Input UI ──────────────────────────────────────────────────────────────────
st.subheader("📋 Vehicle Specifications")

col1, col2 = st.columns(2)

with col1:
    reg_year = st.selectbox(
        "Registration Year",
        options=reg_years,
        index=0,
        help="The year the vehicle was first registered."
    )
    car_age = max(0, CURRENT_YEAR - reg_year)
    st.caption(f"Vehicle age: **{car_age} year{'s' if car_age != 1 else ''}**")

    condition = st.selectbox("Condition", ["USED", "NEW"])

with col2:
    make       = st.selectbox("Manufacturer Brand", makes)
    model_name = st.selectbox("Model", make_models.get(make, []))
    fuel       = st.selectbox("Fuel Type", fuel_types)

mileage = st.number_input(
    "Total Mileage",
    min_value=1 if condition == "USED" else 0,
    max_value=300_000,
    value=35_000,
    step=1_000,
    help="Odometer reading in miles."
)

# ── Validation ────────────────────────────────────────────────────────────────
warnings = []
errors   = []

if condition == "USED" and mileage < 1:
    errors.append("🚫 A used car must have at least 1 mile on the clock.")

if condition == "NEW" and mileage > 500:
    warnings.append("⚠️ NEW vehicles typically have under 500 miles — double-check your mileage.")

# if condition == "NEW" and car_age > 1:
    # warnings.append("⚠️ NEW vehicles are usually 0–1 years old — double-check the registration year.")

if mileage > 200_000:
    warnings.append("⚠️ Very high mileage — prediction may be less accurate at this range.")

for e in errors:
    st.error(e)
for w in warnings:
    st.warning(w)

# ── Predict ───────────────────────────────────────────────────────────────────
predict_disabled = len(errors) > 0

if st.button("💰 Calculate Valuation", type="primary", disabled=predict_disabled):

    model_mean_val = model_mean_price.get(model_name, global_mean)

    input_data = {
        "standard_model_encoded":         model_mean_val,
        "car_age":                         car_age,
        "mileage":                         mileage,
        f"vehicle_condition_{condition}":  1,
        f"standard_make_{make}":           1,
        f"fuel_type_{fuel}":               1,
    }

    df_new = pd.DataFrame([input_data])
    df_new = pd.get_dummies(df_new)
    df_new = df_new.reindex(columns=model_features, fill_value=0)

    predicted_price = max(0, model.predict(df_new)[0])

    # ── Result ────────────────────────────────────────────────────────────────
    st.divider()
    st.success(f"### 💷 Estimated Market Value: **£{predicted_price:,.0f}**")

    low  = predicted_price * 0.85
    high = predicted_price * 1.15
    st.caption(f"Indicative range: £{low:,.0f} – £{high:,.0f}  *(±15% based on listing variation)*")

    st.divider()
    st.markdown("**Valuation Summary**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Make / Model", f"{make} {model_name}")
    c2.metric("Reg Year / Mileage", f"{reg_year} / {mileage:,}mi")
    c3.metric("Condition", condition)

    st.caption(
        "Estimate based on ~402,000 UK car listings. "
        "Actual value depends on service history, trim level, bodywork condition, and local demand."
    )