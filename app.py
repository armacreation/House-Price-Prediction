
import streamlit as st
import pandas as pd
import joblib

# 1. Page Configuration
st.set_page_config(
    page_title="House Price Predictor AI",
    page_icon="🏡",
    layout="wide"
)

st.title("🏡 House Price Predictor AI")
st.write("Enter your house details to estimate its price using Machine Learning.")

# 2. Load Saved Model
@st.cache_resource
def load_model():
    model = joblib.load("house_price_model.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, feature_columns

try:
    model, feature_columns = load_model()
except FileNotFoundError:
    st.error("Trained model files are missing. Please run py model.py first.")
    st.stop()

# 3. User Inputs
st.sidebar.header("🏠 Enter House Details")

area = st.sidebar.number_input(
    "Area (sq ft)", min_value=100, value=5000
)

bedrooms = st.sidebar.slider("Bedrooms", 1, 6, 3)
bathrooms = st.sidebar.slider("Bathrooms", 1, 4, 2)
stories = st.sidebar.slider("Stories", 1, 4, 1)

def yes_no_input(label):
    choice = st.sidebar.selectbox(label, ["No", "Yes"])
    return 1 if choice == "Yes" else 0

mainroad = yes_no_input("Main Road Access?")
guestroom = yes_no_input("Guestroom?")
basement = yes_no_input("Basement?")
hotwater = yes_no_input("Hot Water Heating?")
ac = yes_no_input("Air Conditioning?")

parking = st.sidebar.slider("Parking Spaces", 0, 3, 1)
prefarea = yes_no_input("Preferred Area?")

furnishing = st.sidebar.selectbox(
    "Furnishing Status",
    ["Furnished", "Semi-furnished", "Unfurnished"]
)

# 4. Prepare Input Data
if st.button("Calculate Estimated Price", type="primary"):

    input_data = {
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "mainroad": mainroad,
        "guestroom": guestroom,
        "basement": basement,
        "hotwaterheating": hotwater,
        "airconditioning": ac,
        "parking": parking,
        "prefarea": prefarea,
        "furnishingstatus_semi-furnished": 0,
        "furnishingstatus_unfurnished": 0
    }

    if furnishing == "Semi-furnished":
        input_data["furnishingstatus_semi-furnished"] = 1

    elif furnishing == "Unfurnished":
        input_data["furnishingstatus_unfurnished"] = 1

    input_df = pd.DataFrame([input_data])

    # Ensure same feature order as training
    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # 5. Make Prediction
    prediction = model.predict(input_df)[0]

    st.success("Prediction Completed!")
    st.subheader("Estimated House Price")
    st.title(f"{prediction:,.2f}")

    st.caption(
        "This is a machine-learning estimate, not a guaranteed market price."
    )
