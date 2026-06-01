import streamlit as st
import pandas as pd
import pickle

@st.cache_resource
def load_artifacts():
    with open("xgboost_deamand_model.pkl", "rb") as f:
        model = pickle.load(f)

    return model

model = load_artifacts()

st.title("Demand Forecasting App")

st.divider()

st.header("Input Features")

price = st.number_input("Price", min_value=0.0, value=50.0)
discount = st.number_input("Discount (%)", min_value=0, max_value=100, value=10)
inventory_level = st.number_input("Inventory Level", min_value=0, value=100)
promotion = st.selectbox("Promotion", [0, 1])
competitor_pricing = st.number_input("Competitor Price", min_value=0.0, value=50.0)

# Category Names
category_mapping = {
    "Clothing": 0,
    "Electronics": 1,
    "Furniture": 2,
    "Groceries": 3,
    "Toys": 4
}

category = st.selectbox(
    "Category",
    list(category_mapping.keys())
)

input_data = pd.DataFrame({
    "Price": [price],
    "Discount": [discount],
    "Inventory Level": [inventory_level],
    "Promotion": [promotion],
    "Competitor Pricing": [competitor_pricing],
    "Category": [category_mapping[category]]
})

st.divider()

if st.button("Predict Demand"):
    prediction = model.predict(input_data)[0]
    st.success(f"Predicted Demand: {int(prediction)} Units")