import streamlit as st
import pandas as pd
import joblib

model = joblib.load("decision_trees_credit_model.pkl")

encoders = {
    col: joblib.load(f"{col}_encoder.pkl")
    for col in ["Sex", "Housing", "Saving accounts", "Checking account", "Purpose"]
}

st.title("Credit Risk Prediction App")
st.write("Enter applicant information to predict risk")

age = st.number_input("Age", min_value=18, max_value=80, value=30)

sex = st.selectbox("Sex", ["male", "female"])

job = st.number_input("Job (0-3)", min_value=0, max_value=3, value=1)

housing = st.selectbox("Housing", ["own", "rent", "free"])

saving_accounts = st.selectbox(
    "Saving accounts",
    ["little", "moderate", "rich", "quite rich"]
)

checking_account = st.selectbox(
    "Checking account",
    ["little", "moderate", "rich", "quite rich"]
)

purpose = st.selectbox(
    "Purpose",
    ["radio/TV", "education", "furniture/equipment", "car", "business", "domestic appliances", "repairs", "vacation/others"]
)

credit_amount = st.number_input("Credit amount", min_value=0, value=100)

# ✅ FIXED dataframe (correct column names + order)
input_df = pd.DataFrame({
    "Age": [age],
    "Sex": [encoders["Sex"].transform([sex])[0]],
    "Job": [job],
    "Housing": [encoders["Housing"].transform([housing])[0]],
    "Saving accounts": [encoders["Saving accounts"].transform([saving_accounts])[0]],
    "Checking account": [encoders["Checking account"].transform([checking_account])[0]],
    "Credit amount": [credit_amount],
    "Purpose": [encoders["Purpose"].transform([purpose])[0]]
})

if st.button("Predict Risk"):
    pred = model.predict(input_df)[0]

    if pred == 1:
        st.success("The predicted credit risk is: **Good**")
    else:
        st.error("The predicted credit risk is: **Bad**")