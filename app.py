import joblib
import pandas as pd
import streamlit as st

bundle = joblib.load("car_model.pkl")
company_of = dict(bundle["cars"])

st.title("Used Car Price Predictor")

name = st.selectbox("Car name", sorted(company_of))
year = st.slider("Year", 1995, 2019, 2015)
kms = st.number_input("Kilometres driven", min_value=0, value=40000, step=1000)
fuel = st.selectbox("Fuel type", bundle["fuels"])

if st.button("Predict price"):
    car = pd.DataFrame([{
        "name": name,
        "company": company_of[name],
        "kms_driven": kms,
        "fuel_type": fuel,
        "car_age": 2019 - year
    }])
    car = pd.get_dummies(car, columns=["name", "company", "fuel_type"], dtype=int)
    car = car.reindex(columns=bundle["columns"], fill_value=0)
    price = bundle["model"].predict(car)[0]

    if price > 0:
        st.success(f"Estimated price: ₹{price:,.0f}")
    else:
        st.warning("No sensible estimate for these details.")

st.caption("Estimate based on old listing data (cars up to 2019).")