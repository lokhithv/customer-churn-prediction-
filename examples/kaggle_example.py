"""
Example: Using Kaggle Datasets for Churn Prediction

This script demonstrates how to:
1. Load datasets from Kaggle
2. Explore the data
3. Train models on real data
4. Make predictions
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kaggle_loader import KaggleDataLoader
from preprocessing import DataPreprocessor
from train_model import ChurnModelTrainer

def example_1_list_datasets():
    """Example 1: List all available Kaggle datasets"""
    print("\n" + "="*70)
    print("EXAMPLE 1: List Available Datasets")
    print("="*70)
    
    loader = KaggleDataLoader()
    loader.list_available_datasets()

def example_2_load_telco():
    """Example 2: Load and explore Telco dataset"""
    print("\n" + "="*70)
    print("EXAMPLE 2: Load Telco Dataset")
    print("="*70)
    
    loader = KaggleDataLoader()
    
    # Load the dataset (downloads if not present)
    data = loader.prepare_kaggle_data('telco')
    
    # Explore the data
    print("\n" + "-"*70)
    print("Data Exploration")
    print("-"*70)
    print(f"\nFirst 5 rows:")
    print(data.head())
    
    print(f"\nData types:")
    print(data.dtypes)
    
    print(f"\nMissing values:")
    print(data.isnull().sum())
    
    print(f"\nBasic statistics:")
    print(data.describe())
    
    return data

def example_3_train_on_kaggle_data():
    """Example 3: Train model on Kaggle dataset"""
    print("\n" + "="*70)
    print("EXAMPLE 3: Train Model on Kaggle Data")
    print("="*70)
    
    # Load data
    loader = KaggleDataLoader()
    data = loader.prepare_kaggle_data('telco')
    
    # Preprocess
    print("\nPreprocessing data...")
    preprocessor = DataPreprocessor()
    X, y = preprocessor.prepare_data(data, fit=True)
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
    
    # Train models
    print("\nTraining models...")
    trainer = ChurnModelTrainer()
    trainer.train_all_models(X_train, y_train, X_val, y_val)
    
    # Evaluate
    print("\nEvaluating on test set...")
    trainer.evaluate_on_test(X_test, y_test)
    
    # Feature importance
    trainer.get_feature_importance(preprocessor.feature_names)
    
    print("\n✓ Training complete!")

def example_4_use_local_file():
    """Example 4: Use your own CSV file"""
    print("\n" + "="*70)
    print("EXAMPLE 4: Use Local CSV File")
    print("="*70)
    
    # Example: Load from local path
    local_path = 'data/my_custom_data.csv'
    
    print(f"\nTo use your own CSV file:")
    print(f"1. Place it in: {local_path}")
    print(f"2. Make sure it has a 'churn' column (0/1 or Yes/No)")
    print(f"3. Run:")
    print(f"\n   from kaggle_loader import KaggleDataLoader")
    print(f"   loader = KaggleDataLoader()")
    print(f"   data = loader.load_dataset(None, local_path='{local_path}')")
    
    print(f"\nOr update config.py:")
    print(f"   DATA_SOURCE = 'local'")
    print(f"   LOCAL_DATA_PATH = '{local_path}'")
    print(f"\nThen run: python run_pipeline.py")

def example_5_compare_datasets():
    """Example 5: Compare different datasets"""
    print("\n" + "="*70)
    print("EXAMPLE 5: Compare Different Datasets")
    print("="*70)
    
    loader = KaggleDataLoader()
    
    datasets_to_compare = ['telco', 'bank']
    
    for dataset_key in datasets_to_compare:
        try:
            print(f"\n--- {dataset_key.upper()} Dataset ---")
            data = loader.prepare_kaggle_data(dataset_key)
            
            print(f"Records: {len(data)}")
            print(f"Features: {len(data.columns)}")
            if 'churn' in data.columns:
                print(f"Churn rate: {data['churn'].mean():.2%}")
        except Exception as e:
            print(f"Could not load {dataset_key}: {e}")

def main():
    """Run all examples"""
    print("\n" + "#"*70)
    print("#" + " "*68 + "#")
    print("#" + "  KAGGLE DATASET EXAMPLES".center(68) + "#")
    print("#" + " "*68 + "#")
    print("#"*70)
    
    # Example 1: List datasets
    example_1_list_datasets()
    
    # Example 2: Load and explore
    # Uncomment to run:
    # example_2_load_telco()
    
    # Example 3: Train on Kaggle data
    # Uncomment to run (requires Kaggle API setup):
    # example_3_train_on_kaggle_data()
    
    # Example 4: Use local file
    example_4_use_local_file()
    
    # Example 5: Compare datasets
    # Uncomment to run:
    # example_5_compare_datasets()
    
    print("\n" + "="*70)
    print("EXAMPLES COMPLETE")
    print("="*70)
    print("\nTo run specific examples, uncomment them in the main() function")
    print("or run them individually from Python:")
    print("\n  from examples.kaggle_example import example_2_load_telco")
    print("  example_2_load_telco()")
    print("\n" + "="*70 + "\n")

if __name__ == "__main__":
    main()
