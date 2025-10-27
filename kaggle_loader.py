"""
Load customer churn datasets from Kaggle
"""

import os
import pandas as pd
from config import DATA_DIR

class KaggleDataLoader:
    """Download and load datasets from Kaggle"""
    
    # Popular churn datasets on Kaggle
    DATASETS = {
        'telco': {
            'name': 'blastchar/telco-customer-churn',
            'file': 'WA_Fn-UseC_-Telco-Customer-Churn.csv',
            'target_column': 'Churn',
            'description': 'Telco Customer Churn Dataset'
        },
        'telecom': {
            'name': 'mnassrib/telecom-churn-datasets',
            'file': 'churn-bigml-80.csv',
            'target_column': 'Churn',
            'description': 'Telecom Churn Dataset'
        },
        'bank': {
            'name': 'shubh0799/churn-modelling',
            'file': 'Churn_Modelling.csv',
            'target_column': 'Exited',
            'description': 'Bank Customer Churn Dataset'
        },
        'ecommerce': {
            'name': 'ankitverma2010/ecommerce-customer-churn-analysis-and-prediction',
            'file': 'E Commerce Dataset.xlsx',
            'target_column': 'Churn',
            'description': 'E-Commerce Customer Churn Dataset'
        }
    }
    
    def __init__(self):
        self.data_dir = DATA_DIR
        self._check_kaggle_credentials()
    
    def _check_kaggle_credentials(self):
        """Check if Kaggle API credentials are configured"""
        kaggle_json = os.path.expanduser('~/.kaggle/kaggle.json')
        
        if not os.path.exists(kaggle_json):
            print("\n" + "="*70)
            print("⚠️  KAGGLE API CREDENTIALS NOT FOUND")
            print("="*70)
            print("\nTo download datasets from Kaggle, you need to:")
            print("\n1. Go to https://www.kaggle.com/account")
            print("2. Scroll to 'API' section")
            print("3. Click 'Create New API Token'")
            print("4. This downloads kaggle.json")
            print("5. Place it in: ~/.kaggle/kaggle.json")
            print("\nOn Windows: C:\\Users\\<YourUsername>\\.kaggle\\kaggle.json")
            print("On Linux/Mac: ~/.kaggle/kaggle.json")
            print("\n" + "="*70 + "\n")
            return False
        return True
    
    def list_available_datasets(self):
        """List all available churn datasets"""
        print("\n" + "="*70)
        print("AVAILABLE KAGGLE CHURN DATASETS")
        print("="*70 + "\n")
        
        for key, info in self.DATASETS.items():
            print(f"📊 {key.upper()}")
            print(f"   Description: {info['description']}")
            print(f"   Kaggle: {info['name']}")
            print(f"   Target Column: {info['target_column']}")
            print()
    
    def download_dataset(self, dataset_key):
        """
        Download a dataset from Kaggle
        
        Args:
            dataset_key: Key from DATASETS dictionary (e.g., 'telco', 'bank')
        """
        if dataset_key not in self.DATASETS:
            raise ValueError(f"Unknown dataset: {dataset_key}. Use list_available_datasets() to see options.")
        
        dataset_info = self.DATASETS[dataset_key]
        
        print(f"\n{'='*70}")
        print(f"DOWNLOADING: {dataset_info['description']}")
        print(f"{'='*70}\n")
        
        try:
            import kaggle
            
            # Download dataset
            print(f"Downloading from Kaggle: {dataset_info['name']}...")
            kaggle.api.dataset_download_files(
                dataset_info['name'],
                path=self.data_dir,
                unzip=True
            )
            
            print(f"✓ Dataset downloaded to: {self.data_dir}")
            return True
            
        except Exception as e:
            print(f"✗ Error downloading dataset: {e}")
            print("\nMake sure:")
            print("1. Kaggle API credentials are configured")
            print("2. You have internet connection")
            print("3. Dataset name is correct")
            return False
    
    def load_dataset(self, dataset_key, local_path=None):
        """
        Load a Kaggle dataset
        
        Args:
            dataset_key: Key from DATASETS dictionary
            local_path: Optional local file path if already downloaded
            
        Returns:
            pandas DataFrame
        """
        if local_path:
            # Load from local path
            print(f"Loading dataset from: {local_path}")
            if local_path.endswith('.csv'):
                data = pd.read_csv(local_path)
            elif local_path.endswith(('.xlsx', '.xls')):
                data = pd.read_excel(local_path)
            else:
                raise ValueError("Unsupported file format. Use .csv or .xlsx")
        else:
            # Load from Kaggle
            if dataset_key not in self.DATASETS:
                raise ValueError(f"Unknown dataset: {dataset_key}")
            
            dataset_info = self.DATASETS[dataset_key]
            file_path = os.path.join(self.data_dir, dataset_info['file'])
            
            # Check if already downloaded
            if not os.path.exists(file_path):
                print(f"Dataset not found locally. Downloading...")
                self.download_dataset(dataset_key)
            
            # Load the file
            print(f"Loading: {file_path}")
            if file_path.endswith('.csv'):
                data = pd.read_csv(file_path)
            elif file_path.endswith(('.xlsx', '.xls')):
                data = pd.read_excel(file_path)
            else:
                raise ValueError("Unsupported file format")
        
        print(f"✓ Loaded {len(data)} records with {len(data.columns)} columns")
        return data
    
    def map_to_standard_format(self, data, dataset_key):
        """
        Map Kaggle dataset columns to our standard format
        
        Args:
            data: pandas DataFrame
            dataset_key: Dataset identifier
            
        Returns:
            DataFrame with standardized column names
        """
        print("\nMapping columns to standard format...")
        
        # Column mappings for different datasets
        mappings = {
            'telco': {
                'customerID': 'customer_id',
                'gender': 'gender',
                'SeniorCitizen': 'is_senior',
                'Partner': 'has_partner',
                'Dependents': 'has_dependents',
                'tenure': 'tenure',
                'PhoneService': 'has_phone',
                'MultipleLines': 'multiple_lines',
                'InternetService': 'internet_service',
                'OnlineSecurity': 'online_security',
                'OnlineBackup': 'online_backup',
                'DeviceProtection': 'device_protection',
                'TechSupport': 'tech_support',
                'StreamingTV': 'streaming_tv',
                'StreamingMovies': 'streaming_movies',
                'Contract': 'contract_type',
                'PaperlessBilling': 'paperless_billing',
                'PaymentMethod': 'payment_method',
                'MonthlyCharges': 'monthly_charges',
                'TotalCharges': 'total_charges',
                'Churn': 'churn'
            },
            'bank': {
                'CustomerId': 'customer_id',
                'Surname': 'surname',
                'CreditScore': 'credit_score',
                'Geography': 'country',
                'Gender': 'gender',
                'Age': 'age',
                'Tenure': 'tenure',
                'Balance': 'balance',
                'NumOfProducts': 'num_products',
                'HasCrCard': 'has_credit_card',
                'IsActiveMember': 'is_active',
                'EstimatedSalary': 'salary',
                'Exited': 'churn'
            }
        }
        
        if dataset_key in mappings:
            # Rename columns
            df = data.rename(columns=mappings[dataset_key])
            print(f"✓ Columns mapped for {dataset_key} dataset")
        else:
            df = data.copy()
            print(f"⚠️  No mapping defined for {dataset_key}. Using original columns.")
        
        # Ensure churn column is binary (0/1)
        if 'churn' in df.columns:
            if df['churn'].dtype == 'object':
                # Convert Yes/No to 1/0
                df['churn'] = df['churn'].map({'Yes': 1, 'No': 0, 'True': 1, 'False': 0})
        
        return df
    
    def prepare_kaggle_data(self, dataset_key, local_path=None):
        """
        Complete workflow: download, load, and prepare Kaggle dataset
        
        Args:
            dataset_key: Dataset identifier
            local_path: Optional local file path
            
        Returns:
            Prepared DataFrame
        """
        print("\n" + "#"*70)
        print("PREPARING KAGGLE DATASET")
        print("#"*70)
        
        # Load data
        data = self.load_dataset(dataset_key, local_path)
        
        # Show basic info
        print("\nDataset Info:")
        print(f"  Shape: {data.shape}")
        print(f"  Columns: {list(data.columns)}")
        
        if 'churn' in data.columns or any('churn' in col.lower() for col in data.columns):
            churn_col = 'churn' if 'churn' in data.columns else [c for c in data.columns if 'churn' in c.lower()][0]
            print(f"\nChurn Distribution:")
            print(data[churn_col].value_counts())
            print(f"Churn Rate: {data[churn_col].mean():.2%}")
        
        # Map to standard format
        data = self.map_to_standard_format(data, dataset_key)
        
        # Save processed data
        output_path = os.path.join(self.data_dir, f'{dataset_key}_churn_data.csv')
        data.to_csv(output_path, index=False)
        print(f"\n✓ Processed data saved to: {output_path}")
        
        return data


def example_usage():
    """Example of how to use the Kaggle loader"""
    loader = KaggleDataLoader()
    
    # List available datasets
    loader.list_available_datasets()
    
    # Option 1: Download and load from Kaggle
    # data = loader.prepare_kaggle_data('telco')
    
    # Option 2: Load from local file
    # data = loader.load_dataset('telco', local_path='path/to/your/file.csv')
    
    print("\n" + "="*70)
    print("To use a Kaggle dataset:")
    print("="*70)
    print("\n1. Choose a dataset from the list above")
    print("2. Run: loader.prepare_kaggle_data('telco')  # or 'bank', 'telecom', etc.")
    print("3. Or provide your own CSV: loader.load_dataset(None, local_path='your_file.csv')")
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    example_usage()
