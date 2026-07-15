from flask import Flask, request, jsonify
import pandas as pd
import pickle
import os

# getting base directory 
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# loading model
with open(os.path.join(BASE_DIR, '../models/credit_risk_model.pkl'), 'rb') as f:
    model = pickle.load(f)

# loading scaler
with open(os.path.join(BASE_DIR, '../models/scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)

# loading features
with open(os.path.join(BASE_DIR, '../models/features.pkl'), 'rb') as f:
    features = pickle.load(f)

# create flask app
app = Flask(__name__)

# home route
@app.route('/')
def home():
    return jsonify({
        'message' : 'Credit Risk Intelligence System API',
        'status'  : 'running',
        'endpoint': '/predict'
    })

# predict route
@app.route('/predict', methods=['POST'])
def predict():

# get data from request
    data = request.get_json()

    # extract values
    revolving_utilization = data['revolving_utilization']
    age                   = data['age']
    late_30_59_days       = data['late_30_59_days']
    debt_ratio            = data['debt_ratio']
    monthly_income        = data['monthly_income']
    open_credit_lines     = data['open_credit_lines']
    late_90_days          = data['late_90_days']
    real_estate_loans     = data['real_estate_loans']
    late_60_89_days       = data['late_60_89_days']
    num_dependents        = data['num_dependents']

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

    # risk division
    if probability < 0.20:
        risk_tier = 'LOW RISK'
        decision  = 'Approve Loan'
    elif probability < 0.40:
        risk_tier = 'MEDIUM RISK'
        decision  = 'Review Application'
    elif probability < 0.70:
        risk_tier = 'HIGH RISK'
        decision  = 'Reduce Loan Amount'
    else:
        risk_tier = 'VERY HIGH RISK'
        decision  = 'Reject Loan'

    # return response
    return jsonify({
        'default_probability' : round(float(probability) * 100, 2),
        'prediction'          : int(prediction),
        'result'              : 'Will Default' if prediction == 1 else 'Will Not Default',
        'risk_tier'           : risk_tier,
        'decision'            : decision
    })

# run app
if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)