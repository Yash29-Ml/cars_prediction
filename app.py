import streamlit as st
import pandas as pd
import pickle

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

fuel_map = {'Petrol': 0, 'Diesel': 1, 'CNG': 2, 'LPG': 3, 'Electric': 4}
seller_map = {'Dealer': 0, 'Individual': 1, 'Trustmark Dealer': 2}
trans_map = {'Manual': 0, 'Automatic': 1}
owner_map = {
    'First Owner': 0,
    'Second Owner': 1,
    'Third Owner': 2,
    'Fourth & Above Owner': 3,
    'Test Drive Car': 4
}

st.title(" Car Price Predictor")

st.markdown("Enter the details of the used car:")

year = st.number_input("Manufacture Year", min_value=1990, max_value=2025, step=1)
km_driven = st.number_input("Kilometers Driven", min_value=0)

fuel = st.selectbox("Fuel Type", list(fuel_map.keys()))
seller_type = st.selectbox("Seller Type", list(seller_map.keys()))
transmission = st.selectbox("Transmission", list(trans_map.keys()))
owner = st.selectbox("Owner Type", list(owner_map.keys()))

if st.button("Predict Selling Price 💰"):
    try:
        input_data = pd.DataFrame([{
            'year': year,
            'km_driven': km_driven,
            'fuel': fuel_map[fuel],
            'seller_type': seller_map[seller_type],
            'transmission': trans_map[transmission],
            'owner': owner_map[owner]
        }])

        input_scaled = scaler.transform(input_data)

        
        predicted_price = model.predict(input_scaled)[0]
        st.success(f"Estimated Selling Price: ₹ {round(predicted_price, 2):,}")

    except Exception as e:
        st.error(f"Something went wrong: {e}")
