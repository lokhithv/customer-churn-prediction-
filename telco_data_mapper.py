"""
Map Telco Customer Churn dataset to expected format
"""

import pandas as pd
import numpy as np

def map_telco_data(df):
    """
    Map Telco dataset columns to the format expected by the model
    
    Input: Telco Customer Churn dataset
    Output: Standardized format with required columns
    """
    print("Mapping Telco dataset columns...")
    
    # Create new dataframe with mapped columns
    mapped_df = pd.DataFrame()
    
    # Map customer ID
    if 'CustomerID' in df.columns:
        mapped_df['customer_id'] = df['CustomerID']
    
    # Map demographics
    if 'Gender' in df.columns:
        mapped_df['gender'] = df['Gender']
    
    if 'Partner' in df.columns:
        mapped_df['has_partner'] = df['Partner']
    
    if 'Dependents' in df.columns:
        mapped_df['has_dependents'] = df['Dependents']
    
    # Map account information
    if 'Tenure Months' in df.columns:
        mapped_df['tenure'] = df['Tenure Months']
    elif 'tenure' in df.columns:
        mapped_df['tenure'] = df['tenure']
    else:
        mapped_df['tenure'] = 12  # Default value
    
    if 'Contract' in df.columns:
        mapped_df['contract_type'] = df['Contract']
    
    if 'Payment Method' in df.columns:
        mapped_df['payment_method'] = df['Payment Method']
    
    # Map service information
    if 'Internet Service' in df.columns:
        mapped_df['internet_service'] = df['Internet Service']
    
    # Map financial data
    if 'Monthly Charges' in df.columns:
        mapped_df['monthly_charges'] = pd.to_numeric(df['Monthly Charges'], errors='coerce')
    elif 'Monthly Charge' in df.columns:
        mapped_df['monthly_charges'] = pd.to_numeric(df['Monthly Charge'], errors='coerce')
    else:
        mapped_df['monthly_charges'] = 50.0  # Default
    
    if 'Total Charges' in df.columns:
        # Convert to numeric, handling spaces and empty strings
        mapped_df['total_charges'] = pd.to_numeric(df['Total Charges'].replace(' ', np.nan), errors='coerce')
        # Fill NaN with monthly_charges * tenure
        mapped_df['total_charges'].fillna(mapped_df['monthly_charges'] * mapped_df['tenure'], inplace=True)
    else:
        # Calculate from monthly charges and tenure
        mapped_df['total_charges'] = mapped_df['monthly_charges'] * mapped_df['tenure']
    
    # Create synthetic features (not in Telco dataset)
    # Count number of services
    service_cols = ['Phone Service', 'Internet Service', 'Online Security', 
                   'Online Backup', 'Device Protection', 'Tech Support',
                   'Streaming TV', 'Streaming Movies']
    
    num_products = 0
    for col in service_cols:
        if col in df.columns:
            num_products += (df[col] == 'Yes').astype(int)
    
    mapped_df['num_products'] = num_products if isinstance(num_products, pd.Series) else 1
    
    # Synthetic support calls (based on tenure and contract type)
    # Customers with month-to-month contracts tend to call more
    if 'Contract' in df.columns:
        base_calls = np.random.poisson(2, len(df))
        month_to_month_multiplier = (df['Contract'] == 'Month-to-month').astype(int) * 2
        mapped_df['num_support_calls'] = base_calls + month_to_month_multiplier
    else:
        mapped_df['num_support_calls'] = np.random.poisson(2, len(df))
    
    # Synthetic session duration (based on internet service)
    if 'Internet Service' in df.columns:
        has_internet = (df['Internet Service'] != 'No').astype(int)
        mapped_df['avg_session_duration'] = np.random.uniform(20, 120, len(df)) * has_internet
        mapped_df['avg_session_duration'] = mapped_df['avg_session_duration'].round(2)
    else:
        mapped_df['avg_session_duration'] = np.random.uniform(20, 120, len(df)).round(2)
    
    # Synthetic transactions (based on tenure)
    mapped_df['total_transactions'] = (mapped_df['tenure'] * np.random.uniform(0.5, 2.0, len(df))).round(0).astype(int)
    
    # Map target variable
    if 'Churn Label' in df.columns:
        mapped_df['churn'] = (df['Churn Label'] == 'Yes').astype(int)
    elif 'Churn Value' in df.columns:
        mapped_df['churn'] = df['Churn Value'].astype(int)
    elif 'Churn' in df.columns:
        if df['Churn'].dtype == 'object':
            mapped_df['churn'] = (df['Churn'] == 'Yes').astype(int)
        else:
            mapped_df['churn'] = df['Churn'].astype(int)
    else:
        raise ValueError("No churn column found in dataset!")
    
    # Fill any remaining NaN values
    for col in mapped_df.columns:
        if mapped_df[col].dtype in ['float64', 'int64']:
            mapped_df[col].fillna(mapped_df[col].median(), inplace=True)
        else:
            mapped_df[col].fillna('Unknown', inplace=True)
    
    print(f"✓ Mapped {len(mapped_df)} records")
    print(f"✓ Created {len(mapped_df.columns)} columns")
    print(f"✓ Churn rate: {mapped_df['churn'].mean():.2%}")
    
    return mapped_df


if __name__ == "__main__":
    # Test the mapper
    import sys
    
    df = pd.read_csv('data/customer_churn_data.csv')
    print(f"Original columns: {df.columns.tolist()}\n")
    
    mapped = map_telco_data(df)
    print(f"\nMapped columns: {mapped.columns.tolist()}")
    print(f"\nFirst few rows:")
    print(mapped.head())
    print(f"\nData types:")
    print(mapped.dtypes)
