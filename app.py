"""
Flask API for Customer Churn Prediction
"""

from flask import Flask, request, jsonify, render_template
import pandas as pd
import os
from predict import ChurnPredictor
from config import MODEL_DIR

app = Flask(__name__)

# Initialize predictor
try:
    predictor = ChurnPredictor()
    print("✓ Model loaded successfully")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    predictor = None

@app.route('/')
def home():
    """Home page"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict churn for a single customer
    
    Expected JSON format:
    {
        "gender": "Male",
        "has_partner": "Yes",
        "has_dependents": "No",
        "tenure": 12,
        "contract_type": "Month-to-month",
        "payment_method": "Electronic check",
        "internet_service": "Fiber optic",
        "num_products": 3,
        "num_support_calls": 5,
        "avg_session_duration": 45.5,
        "total_transactions": 18,
        "monthly_charges": 85.50,
        "total_charges": 1026.00
    }
    """
    if predictor is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        # Get data from request
        data = request.get_json()
        
        # Make prediction
        result = predictor.predict_single(data)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/predict_batch', methods=['POST'])
def predict_batch():
    """
    Predict churn for multiple customers
    
    Expected JSON format:
    {
        "customers": [
            {...customer1_data...},
            {...customer2_data...},
            ...
        ]
    }
    """
    if predictor is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        # Get data from request
        data = request.get_json()
        customers = data.get('customers', [])
        
        if not customers:
            return jsonify({'error': 'No customer data provided'}), 400
        
        # Convert to DataFrame
        df = pd.DataFrame(customers)
        
        # Make predictions
        results = predictor.predict_batch(df)
        
        # Convert to JSON
        predictions = results.to_dict('records')
        
        return jsonify({'predictions': predictions})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/high_risk', methods=['POST'])
def high_risk():
    """
    Identify high-risk customers
    
    Expected JSON format:
    {
        "customers": [...],
        "threshold": 0.6  (optional, default: 0.6)
    }
    """
    if predictor is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        # Get data from request
        data = request.get_json()
        customers = data.get('customers', [])
        threshold = data.get('threshold', 0.6)
        
        if not customers:
            return jsonify({'error': 'No customer data provided'}), 400
        
        # Convert to DataFrame
        df = pd.DataFrame(customers)
        
        # Get high-risk customers
        high_risk_customers = predictor.get_high_risk_customers(df, threshold)
        
        # Convert to JSON
        results = high_risk_customers.to_dict('records')
        
        return jsonify({
            'high_risk_count': len(results),
            'threshold': threshold,
            'customers': results
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': predictor is not None
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
