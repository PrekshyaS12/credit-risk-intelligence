import streamlit as st
import pandas as pd
import numpy as np
import pickle

# load model, scaler and features
with open('../models/credit_risk_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('../models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('../models/features.pkl', 'rb') as f:
    features = pickle.load(f)

# page config
st.set_page_config(
    page_title='Credit Risk Intelligence System',
    layout='centered'
)

# title
st.title('Credit Risk Intelligence System')
st.write('Enter applicant details below to predict their loan default risk.')
st.divider()

# input form
st.subheader('Applicant Details')

col1, col2 = st.columns(2)

with col1:
    age                   = st.number_input('Age',                    min_value=18,  max_value=100,   value=35)
    monthly_income        = st.number_input('Monthly Income ($)',     min_value=0,   max_value=100000, value=5000)
    debt_ratio            = st.number_input('Debt Ratio',             min_value=0.0, max_value=1.0,   value=0.3)
    revolving_utilization = st.number_input('Revolving Utilization', min_value=0.0, max_value=1.0,   value=0.1)
    open_credit_lines     = st.number_input('Open Credit Lines',     min_value=0,   max_value=50,    value=5)

with col2:
    late_30_59_days    = st.number_input('Times 30-59 Days Late', min_value=0, max_value=20, value=0)
    late_60_89_days    = st.number_input('Times 60-89 Days Late', min_value=0, max_value=20, value=0)
    late_90_days       = st.number_input('Times 90+ Days Late',   min_value=0, max_value=20, value=0)
    real_estate_loans  = st.number_input('Real Estate Loans',     min_value=0, max_value=20, value=0)
    num_dependents     = st.number_input('Number of Dependents',  min_value=0, max_value=20, value=0)

st.divider()

# predict button
if st.button('Predict Risk', use_container_width=True):

    # calculate engineered features
    debt_to_income       = debt_ratio * monthly_income
    payment_stress       = late_30_59_days + late_60_89_days + late_90_days
    income_per_dependent = monthly_income / (num_dependents + 1)
    high_utilization     = 1 if revolving_utilization > 0.5 else 0

    # create input dataframe
    input_data = pd.DataFrame([[
        revolving_utilization,
        age,
        late_30_59_days,
        debt_ratio,
        monthly_income,
        open_credit_lines,
        late_90_days,
        real_estate_loans,
        late_60_89_days,
        num_dependents,
        debt_to_income,
        payment_stress,
        income_per_dependent,
        high_utilization
    ]], columns=features)

    # scale input
    input_scaled = scaler.transform(input_data)

    # predict
    probability = model.predict_proba(input_scaled)[0][1]
    prediction  = model.predict(input_scaled)[0]

    # result
    st.subheader('Prediction Result')

    if probability < 0.20:
        risk_tier = 'LOW RISK'
        decision  = 'Approve Loan'
        color     = 'green'
    elif probability < 0.40:
        risk_tier = 'MEDIUM RISK'
        decision  = 'Review Application'
        color     = 'orange'
    elif probability < 0.70:
        risk_tier = 'HIGH RISK'
        decision  = 'Reduce Loan Amount'
        color     = 'orange'
    else:
        risk_tier = 'VERY HIGH RISK'
        decision  = 'Reject Loan'
        color     = 'red'

    # show metrics
    col3, col4, col5 = st.columns(3)
    col3.metric('Default Probability', f'{probability * 100:.1f}%')
    col4.metric('Risk Tier', risk_tier)
    col5.metric('Decision', decision)

    st.divider()

    # risk breakdown
    st.subheader('Risk Breakdown')
    st.write('Payment Stress Score :', payment_stress)
    st.write('Debt to Income       :', round(debt_to_income, 2))
    st.write('High Utilization     :', 'Yes' if high_utilization else 'No')
    st.write('Income per Dependent :', round(income_per_dependent, 2))

    st.divider()

    # interpretation
    st.subheader('Interpretation')
    if prediction == 1:
        st.error('This applicant is likely to default on their loan.')
    else:
        st.success('This applicant is unlikely to default on their loan.')