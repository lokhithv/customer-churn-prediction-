"""
Data preprocessing and feature engineering module
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import os
from config import (
    DATA_DIR, MODEL_DIR, RANDOM_SEED, TEST_SIZE, VALIDATION_SIZE,
    NUMERICAL_FEATURES, CATEGORICAL_FEATURES
)

class DataPreprocessor:
    """Handle all data preprocessing and feature engineering"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        
    def load_data(self, filepath=None):
        """Load customer churn data"""
        if filepath is None:
            filepath = os.path.join(DATA_DIR, 'customer_churn_data.csv')
        
        print(f"Loading data from: {filepath}")
        data = pd.read_csv(filepath)
        print(f"Loaded {len(data)} records")
        
        # Check if this is a Telco dataset and map it
        if 'CustomerID' in data.columns or 'Churn Label' in data.columns:
            print("Detected Telco dataset format - mapping columns...")
            from telco_data_mapper import map_telco_data
            data = map_telco_data(data)
        
        return data
    
    def create_features(self, data):
        """Create additional features from existing data"""
        df = data.copy()
        
        # Average charge per month
        df['avg_monthly_charge'] = df['total_charges'] / (df['tenure'] + 1)
        
        # Support calls per month
        df['support_calls_per_month'] = df['num_support_calls'] / (df['tenure'] + 1)
        
        # Transaction frequency
        df['transaction_frequency'] = df['total_transactions'] / (df['tenure'] + 1)
        
        # High value customer flag
        df['is_high_value'] = (df['monthly_charges'] > df['monthly_charges'].median()).astype(int)
        
        # Long tenure flag
        df['is_long_tenure'] = (df['tenure'] > 24).astype(int)
        
        # Engagement score (composite metric)
        df['engagement_score'] = (
            df['avg_session_duration'] * df['transaction_frequency']
        )
        
        print("Created additional features")
        return df
    
    def encode_categorical(self, data, fit=True):
        """Encode categorical variables"""
        df = data.copy()
        
        for col in CATEGORICAL_FEATURES:
            if col in df.columns:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col])
                else:
                    if col in self.label_encoders:
                        df[col] = self.label_encoders[col].transform(df[col])
        
        return df
    
    def scale_features(self, data, fit=True):
        """Scale numerical features"""
        df = data.copy()
        
        # Get all numerical columns (excluding target and ID)
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'churn' in numerical_cols:
            numerical_cols.remove('churn')
        
        if fit:
            df[numerical_cols] = self.scaler.fit_transform(df[numerical_cols])
        else:
            df[numerical_cols] = self.scaler.transform(df[numerical_cols])
        
        return df
    
    def prepare_data(self, data, fit=True):
        """Complete preprocessing pipeline"""
        df = data.copy()
        
        # Remove customer ID if present
        if 'customer_id' in df.columns:
            df = df.drop('customer_id', axis=1)
        
        # Create features
        df = self.create_features(df)
        
        # Encode categorical variables
        df = self.encode_categorical(df, fit=fit)
        
        # Separate features and target
        if 'churn' in df.columns:
            y = df['churn']
            X = df.drop('churn', axis=1)
        else:
            y = None
            X = df
        
        # Scale features
        X = self.scale_features(X, fit=fit)
        
        if fit:
            # Store feature names during training
            self.feature_names = X.columns.tolist()
        else:
            # During prediction, align features with training order
            if self.feature_names is not None:
                # Add missing columns with 0
                for col in self.feature_names:
                    if col not in X.columns:
                        X[col] = 0
                
                # Reorder columns to match training
                X = X[self.feature_names]
        
        return X, y
    
    def split_data(self, X, y):
        """Split data into train, validation, and test sets"""
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
        )
        
        # Second split: train vs validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=VALIDATION_SIZE, 
            random_state=RANDOM_SEED, stratify=y_temp
        )
        
        print(f"\nData split:")
        print(f"Training set: {len(X_train)} samples")
        print(f"Validation set: {len(X_val)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def save_preprocessor(self, filepath=None):
        """Save the preprocessor objects"""
        if filepath is None:
            filepath = os.path.join(MODEL_DIR, 'preprocessor.pkl')
        
        preprocessor_data = {
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names
        }
        
        joblib.dump(preprocessor_data, filepath)
        print(f"Preprocessor saved to: {filepath}")
    
    def load_preprocessor(self, filepath=None):
        """Load the preprocessor objects"""
        if filepath is None:
            filepath = os.path.join(MODEL_DIR, 'preprocessor.pkl')
        
        preprocessor_data = joblib.load(filepath)
        self.scaler = preprocessor_data['scaler']
        self.label_encoders = preprocessor_data['label_encoders']
        self.feature_names = preprocessor_data['feature_names']
        
        print(f"Preprocessor loaded from: {filepath}")

if __name__ == "__main__":
    # Test the preprocessor
    preprocessor = DataPreprocessor()
    data = preprocessor.load_data()
    X, y = preprocessor.prepare_data(data)
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
    preprocessor.save_preprocessor()
    
    print("\nPreprocessing complete!")
    print(f"Feature names: {preprocessor.feature_names}")
