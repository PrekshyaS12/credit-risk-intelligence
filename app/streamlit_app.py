import streamlit as st
import pandas as pd
import numpy as np
import pickle
import shap
import matplotlib.pyplot as plt
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, '..', 'models')

with open(os.path.join(MODELS_DIR, 'credit_risk_model.pkl'), 'rb') as f:
    model = pickle.load(f)

with open(os.path.join(MODELS_DIR, 'scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)

with open(os.path.join(MODELS_DIR, 'features.pkl'), 'rb') as f:
    features = pickle.load(f)


@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model)


explainer = load_explainer(model)

st.set_page_config(
    page_title='Credit Risk Intelligence System',
    page_icon='💳',
    layout='centered'
)

# small CSS polish — colored risk banner + consistent card spacing
st.markdown("""
    <style>
    .risk-banner {
        padding: 1.25rem 1.5rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .risk-banner h2 { margin: 0 0 0.25rem 0; }
    .risk-banner p { margin: 0; opacity: 0.9; }
    </style>
""", unsafe_allow_html=True)

st.title('💳 Credit Risk Intelligence System')
st.write('Enter applicant details below to predict their loan default risk.')

# ── Input form — grouped into one submit instead of live-updating on every field ──
with st.form('applicant_form'):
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

    submitted = st.form_submit_button('Predict Risk', use_container_width=True, type='primary')

if submitted:

    debt_to_income       = debt_ratio * monthly_income
    payment_stress       = late_30_59_days + late_60_89_days + late_90_days
    income_per_dependent = monthly_income / (num_dependents + 1)
    high_utilization     = 1 if revolving_utilization > 0.5 else 0

    # build by name, then reindex to match the exact column order the model was trained on —
    # this removes any risk of a hand-maintained list silently drifting out of sync
    input_dict = {
        'revolving_utilization': revolving_utilization,
        'age': age,
        'late_30_59_days': late_30_59_days,
        'debt_ratio': debt_ratio,
        'monthly_income': monthly_income,
        'open_credit_lines': open_credit_lines,
        'late_90_days': late_90_days,
        'real_estate_loans': real_estate_loans,
        'late_60_89_days': late_60_89_days,
        'num_dependents': num_dependents,
        'payment_stress': payment_stress,
        'debt_to_income': debt_to_income,
        'income_per_dependent': income_per_dependent,
        'high_utilization': high_utilization,
    }
    input_data = pd.DataFrame([input_dict])[features]

    input_scaled = scaler.transform(input_data)

    probability = model.predict_proba(input_scaled)[0][1]
    prediction  = model.predict(input_scaled)[0]

    if probability < 0.20:
        risk_tier, decision = 'LOW RISK', 'Approve Loan'
        bg, fg = '#e6f4ea', '#1e7e34'
    elif probability < 0.40:
        risk_tier, decision = 'MEDIUM RISK', 'Review Application'
        bg, fg = '#fff8e1', '#8a6d00'
    elif probability < 0.70:
        risk_tier, decision = 'HIGH RISK', 'Reduce Loan Amount'
        bg, fg = '#ffe9dc', '#b64a00'
    else:
        risk_tier, decision = 'VERY HIGH RISK', 'Reject Loan'
        bg, fg = '#fde8e8', '#b02a2a'

    # ── Prominent color-coded result banner ──
    st.markdown(
        f"""
        <div class="risk-banner" style="background-color:{bg}; color:{fg};">
            <h2>{risk_tier} — {probability * 100:.1f}% default probability</h2>
            <p>Recommended action: <strong>{decision}</strong></p>
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.container(border=True):
        st.subheader('Risk Breakdown')
        b1, b2 = st.columns(2)
        b1.metric('Payment Stress Score', payment_stress)
        b1.metric('Debt to Income', round(debt_to_income, 2))
        b2.metric('High Utilization', 'Yes' if high_utilization else 'No')
        b2.metric('Income per Dependent', round(income_per_dependent, 2))

    with st.container(border=True):
        st.subheader('Interpretation')
        if prediction == 1:
            st.error('This applicant is likely to default on their loan.')
        else:
            st.success('This applicant is unlikely to default on their loan.')

    with st.container(border=True):
        st.subheader('Why this prediction?')
        st.write(
            'The chart below shows which factors pushed this applicant\'s risk score '
            'up (red) or down (blue), and by how much.'
        )

        sample_shap_values = explainer.shap_values(input_scaled)

        if isinstance(sample_shap_values, list):
            values_for_plot = sample_shap_values[1][0]
            base_value = explainer.expected_value[1]
        else:
            values_for_plot = sample_shap_values[0]
            base_value = explainer.expected_value

        explanation = shap.Explanation(
            values=values_for_plot,
            base_values=base_value,
            data=input_scaled[0],
            feature_names=features
        )

        fig, ax = plt.subplots(figsize=(8, 6))
        shap.plots.waterfall(explanation, show=False)
        st.pyplot(plt.gcf())
        plt.clf()

        with st.expander('What am I looking at?'):
            st.write(
                'This is a SHAP (SHapley Additive exPlanations) waterfall plot. It starts from the '
                'model\'s average prediction across all applicants, then shows how each of this '
                'applicant\'s specific values pushed the final risk score higher or lower. Red bars '
                'increase default risk, blue bars decrease it — the size of each bar shows how much '
                'that factor mattered for this particular decision.'
            )