"""
Configuration file for Customer Churn Prediction Model
"""

import os

# Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# Create directories if they don't exist
for directory in [DATA_DIR, MODEL_DIR, RESULTS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Data settings
RANDOM_SEED = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2

# Data source configuration
# Options: 'synthetic', 'local'
DATA_SOURCE = 'local'

# Specify path to your local CSV file
# Example: 'data/my_churn_data.csv' or 'E:/MyData/churn_data.csv'
LOCAL_DATA_PATH = r'C:\Users\lokhi\Downloads\Telco_customer_churn.csv'  # Using raw string with r prefix

# Model settings
MODELS_TO_TRAIN = [
    'xgboost'
]

# Feature engineering
NUMERICAL_FEATURES = [
    'tenure',
    'monthly_charges',
    'total_charges',
    'num_products',
    'num_support_calls',
    'avg_session_duration',
    'total_transactions'
]

CATEGORICAL_FEATURES = [
    'contract_type',
    'payment_method',
    'internet_service',
    'gender',
    'has_partner',
    'has_dependents'
]

# XGBoost hyperparameters (optimized for churn prediction)
HYPERPARAMETERS = {
    'xgboost': {
        'n_estimators': 200,
        'max_depth': 6,
        'learning_rate': 0.05,
        'min_child_weight': 3,
        'gamma': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'scale_pos_weight': 3,
        'random_state': RANDOM_SEED,
        'use_label_encoder': False,
        'eval_metric': 'logloss',
        'tree_method': 'hist',
        'n_jobs': -1
    }
}
