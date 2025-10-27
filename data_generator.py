"""
Generate synthetic customer churn dataset
"""

import numpy as np
import pandas as pd
from config import DATA_DIR, RANDOM_SEED
import os

np.random.seed(RANDOM_SEED)

def generate_customer_data(n_samples=10000):
    """
    Generate synthetic customer churn data
    
    Args:
        n_samples: Number of customer records to generate
        
    Returns:
        DataFrame with customer data
    """
    
    print(f"Generating {n_samples} customer records...")
    
    # Customer ID
    customer_ids = [f"CUST_{str(i).zfill(6)}" for i in range(1, n_samples + 1)]
    
    # Demographics
    gender = np.random.choice(['Male', 'Female'], n_samples)
    has_partner = np.random.choice(['Yes', 'No'], n_samples, p=[0.5, 0.5])
    has_dependents = np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7])
    
    # Account information
    tenure = np.random.exponential(scale=20, size=n_samples).astype(int)
    tenure = np.clip(tenure, 0, 72)  # Cap at 72 months (6 years)
    
    contract_type = np.random.choice(
        ['Month-to-month', 'One year', 'Two year'],
        n_samples,
        p=[0.55, 0.25, 0.20]
    )
    
    payment_method = np.random.choice(
        ['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'],
        n_samples,
        p=[0.35, 0.20, 0.25, 0.20]
    )
    
    # Services
    internet_service = np.random.choice(
        ['DSL', 'Fiber optic', 'No'],
        n_samples,
        p=[0.35, 0.45, 0.20]
    )
    
    num_products = np.random.randint(1, 6, n_samples)
    
    # Usage patterns
    num_support_calls = np.random.poisson(lam=2, size=n_samples)
    avg_session_duration = np.random.gamma(shape=2, scale=30, size=n_samples)
    total_transactions = np.random.poisson(lam=tenure * 1.5, size=n_samples)
    
    # Charges
    base_charge = 20 + (num_products * 10)
    monthly_charges = base_charge + np.random.normal(0, 5, n_samples)
    monthly_charges = np.clip(monthly_charges, 20, 120)
    
    total_charges = monthly_charges * tenure
    total_charges = np.where(tenure == 0, 0, total_charges)
    
    # Generate churn based on various factors
    churn_probability = np.zeros(n_samples)
    
    # Factors that increase churn probability
    churn_probability += (contract_type == 'Month-to-month') * 0.3
    churn_probability += (payment_method == 'Electronic check') * 0.15
    churn_probability += (tenure < 6) * 0.25
    churn_probability += (num_support_calls > 3) * 0.2
    churn_probability += (monthly_charges > 80) * 0.15
    churn_probability += (internet_service == 'Fiber optic') * 0.1
    
    # Factors that decrease churn probability
    churn_probability -= (contract_type == 'Two year') * 0.25
    churn_probability -= (has_partner == 'Yes') * 0.1
    churn_probability -= (has_dependents == 'Yes') * 0.1
    churn_probability -= (tenure > 24) * 0.2
    
    # Normalize to [0, 1]
    churn_probability = np.clip(churn_probability, 0, 1)
    
    # Generate actual churn
    churn = (np.random.random(n_samples) < churn_probability).astype(int)
    
    # Create DataFrame
    data = pd.DataFrame({
        'customer_id': customer_ids,
        'gender': gender,
        'has_partner': has_partner,
        'has_dependents': has_dependents,
        'tenure': tenure,
        'contract_type': contract_type,
        'payment_method': payment_method,
        'internet_service': internet_service,
        'num_products': num_products,
        'num_support_calls': num_support_calls,
        'avg_session_duration': avg_session_duration,
        'total_transactions': total_transactions,
        'monthly_charges': np.round(monthly_charges, 2),
        'total_charges': np.round(total_charges, 2),
        'churn': churn
    })
    
    return data

def save_dataset():
    """Generate and save the dataset"""
    data = generate_customer_data(n_samples=10000)
    
    output_path = os.path.join(DATA_DIR, 'customer_churn_data.csv')
    data.to_csv(output_path, index=False)
    
    print(f"\nDataset saved to: {output_path}")
    print(f"Total records: {len(data)}")
    print(f"Churn rate: {data['churn'].mean():.2%}")
    print(f"\nChurn distribution:")
    print(data['churn'].value_counts())
    print(f"\nFirst few records:")
    print(data.head())
    
    return data

if __name__ == "__main__":
    save_dataset()
