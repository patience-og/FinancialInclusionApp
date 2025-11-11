import streamlit as st
import pandas as pd
import numpy as np
import joblib

model = joblib.load("financial_model.pkl")

st.title("Financial Inclusion Prediction in Africa")
st.write("Predict whether an individual has a bank account based on demographic info.")

country = st.selectbox("Country", ["Kenya", "Rwanda", "Tanzania", "Uganda"])
year = st.number_input("Year", min_value=2000, max_value=2030, value=2023)
household_size = st.number_input("Household size", min_value=1, max_value=20, value=4)
age_of_respondent = st.number_input("Age", min_value=18, max_value=100, value=30)

location_type = st.selectbox("Location Type", ["Urban", "Rural"])
cellphone_access = st.selectbox("Cellphone Access", ["Yes", "No"])
gender_of_respondent = st.selectbox("Gender", ["Male", "Female"])
relationship_with_head = st.selectbox("Relationship with Head", ["Head of Household", "Spouse", "Child", "Other"])
marital_status = st.selectbox("Marital Status", ["Married", "Single", "Divorced", "Widowed"])
education_level = st.selectbox("Education Level", ["No education", "Primary", "Secondary", "Tertiary"])
job_type = st.selectbox("Job Type", ["Self employed", "Government Dependent", "Formally employed Private", "Informally employed"])

if st.button("Predict"):
    input_dict = {
        "year": [year],
        "household_size": [household_size],
        "age_of_respondent": [age_of_respondent],
        "country_" + country: [1],
        "location_type_" + location_type: [1],
        "cellphone_access_" + cellphone_access: [1],
        "gender_of_respondent_" + gender_of_respondent: [1],
        "relationship_with_head_" + relationship_with_head: [1],
        "marital_status_" + marital_status: [1],
        "education_level_" + education_level: [1],
        "job_type_" + job_type: [1]
    }

    df_input = pd.DataFrame(input_dict)
    for col in model.feature_names_in_:
        if col not in df_input.columns:
            df_input[col] = 0

    df_input = df_input[model.feature_names_in_]

    prediction = model.predict(df_input)[0]
    result = "Has Bank Account ✅" if prediction == 1 else "Does NOT Have Bank Account ❌"
    st.success(result)
