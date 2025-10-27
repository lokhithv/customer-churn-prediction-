"""
Prediction module for making churn predictions on new data
"""

import pandas as pd
import numpy as np
import joblib
import os
from config import MODEL_DIR
from preprocessing import DataPreprocessor

class ChurnPredictor:
    """Make predictions on new customer data"""
    
    def __init__(self, model_path=None, preprocessor_path=None):
        """
        Initialize the predictor
        
        Args:
            model_path: Path to the trained model
            preprocessor_path: Path to the preprocessor
        """
        if model_path is None:
            model_path = os.path.join(MODEL_DIR, 'best_model.pkl')
        if preprocessor_path is None:
            preprocessor_path = os.path.join(MODEL_DIR, 'preprocessor.pkl')
        
        # Load model and preprocessor
        self.model = joblib.load(model_path)
        self.preprocessor = DataPreprocessor()
        self.preprocessor.load_preprocessor(preprocessor_path)
        
        print(f"Model loaded from: {model_path}")
        print(f"Preprocessor loaded from: {preprocessor_path}")
    
    def predict_single(self, customer_data):
        """
        Predict churn for a single customer
        
        Args:
            customer_data: Dictionary with customer features
            
        Returns:
            Dictionary with prediction and probability
        """
        try:
            # Convert to DataFrame
            df = pd.DataFrame([customer_data])
            
            # Add default values for missing columns
            required_cols = ['gender', 'has_partner', 'has_dependents', 'tenure', 
                           'contract_type', 'payment_method', 'internet_service',
                           'num_products', 'num_support_calls', 'avg_session_duration',
                           'total_transactions', 'monthly_charges', 'total_charges']
            
            for col in required_cols:
                if col not in df.columns:
                    # Set default values
                    if col in ['gender', 'has_partner', 'has_dependents']:
                        df[col] = 'Unknown'
                    elif col == 'contract_type':
                        df[col] = 'Month-to-month'
                    elif col == 'payment_method':
                        df[col] = 'Electronic check'
                    elif col == 'internet_service':
                        df[col] = 'No'
                    else:
                        df[col] = 0
            
            # Preprocess
            X, _ = self.preprocessor.prepare_data(df, fit=False)
            
            # Make prediction
            prediction = self.model.predict(X)[0]
            probability = self.model.predict_proba(X)[0]
            
            result = {
                'churn_prediction': int(prediction),
                'churn_label': 'Churn' if prediction == 1 else 'No Churn',
                'churn_probability': float(probability[1]),
                'no_churn_probability': float(probability[0]),
                'risk_level': self._get_risk_level(probability[1]),
                'recommendations': self._get_recommendations(probability[1])
            }
            
            return result
            
        except Exception as e:
            raise ValueError(f"Prediction error: {str(e)}")
    
    def predict_batch(self, data):
        """
        Predict churn for multiple customers
        
        Args:
            data: DataFrame with customer features
            
        Returns:
            DataFrame with predictions
        """
        # Preprocess
        X, _ = self.preprocessor.prepare_data(data, fit=False)
        
        # Make predictions
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        
        # Create results DataFrame
        results = data.copy()
        results['churn_prediction'] = predictions
        results['churn_probability'] = probabilities[:, 1]
        results['no_churn_probability'] = probabilities[:, 0]
        results['risk_level'] = results['churn_probability'].apply(self._get_risk_level)
        
        return results
    
    def _get_risk_level(self, probability):
        """Categorize churn risk based on probability"""
        if probability < 0.3:
            return 'Low'
        elif probability < 0.6:
            return 'Medium'
        else:
            return 'High'
    
    def _get_recommendations(self, probability):
        """Get retention recommendations based on churn probability"""
        if probability >= 0.6:
            return [
                "⚠️ HIGH RISK - Immediate action required",
                "Offer retention incentives or discounts",
                "Schedule customer success call",
                "Consider contract upgrade offers",
                "Assign dedicated account manager"
            ]
        elif probability >= 0.3:
            return [
                "⚡ MEDIUM RISK - Monitor closely",
                "Send engagement surveys",
                "Provide product usage tips",
                "Monitor support interactions",
                "Offer loyalty rewards"
            ]
        else:
            return [
                "✓ LOW RISK - Continue standard service",
                "Maintain current service level",
                "Consider upsell opportunities",
                "Send satisfaction surveys"
            ]
    
    def get_high_risk_customers(self, data, threshold=0.6):
        """
        Identify high-risk customers
        
        Args:
            data: DataFrame with customer features
            threshold: Probability threshold for high risk
            
        Returns:
            DataFrame with high-risk customers
        """
        results = self.predict_batch(data)
        high_risk = results[results['churn_probability'] >= threshold]
        high_risk = high_risk.sort_values('churn_probability', ascending=False)
        
        return high_risk

def example_prediction():
    """Example of how to use the predictor"""
    print("="*60)
    print("CUSTOMER CHURN PREDICTION - EXAMPLE")
    print("="*60)
    
    # Initialize predictor
    predictor = ChurnPredictor()
    
    # Example customer data
    customer_example = {
        'gender': 'Male',
        'has_partner': 'Yes',
        'has_dependents': 'No',
        'tenure': 12,
        'contract_type': 'Month-to-month',
        'payment_method': 'Electronic check',
        'internet_service': 'Fiber optic',
        'num_products': 3,
        'num_support_calls': 5,
        'avg_session_duration': 45.5,
        'total_transactions': 18,
        'monthly_charges': 85.50,
        'total_charges': 1026.00
    }
    
    print("\nCustomer Information:")
    for key, value in customer_example.items():
        print(f"  {key.replace('_', ' ').title()}: {value}")
    
    # Make prediction
    result = predictor.predict_single(customer_example)
    
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    print(f"Churn Prediction: {result['churn_label']}")
    print(f"Churn Probability: {result['churn_probability']:.2%}")
    print(f"No Churn Probability: {result['no_churn_probability']:.2%}")
    print(f"Risk Level: {result['risk_level']}")
    print("="*60)
    
    # Recommendations based on risk level
    if result['risk_level'] == 'High':
        print("\n⚠️  HIGH RISK CUSTOMER - Immediate Action Required!")
        print("Recommendations:")
        print("  • Offer retention incentives")
        print("  • Schedule customer success call")
        print("  • Consider contract upgrade offers")
    elif result['risk_level'] == 'Medium':
        print("\n⚡ MEDIUM RISK CUSTOMER - Monitor Closely")
        print("Recommendations:")
        print("  • Send engagement surveys")
        print("  • Provide product usage tips")
        print("  • Monitor support interactions")
    else:
        print("\n✓ LOW RISK CUSTOMER - Continue Standard Service")
        print("Recommendations:")
        print("  • Maintain current service level")
        print("  • Consider upsell opportunities")

if __name__ == "__main__":
    example_prediction()
