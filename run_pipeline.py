"""
Complete pipeline to generate data, train models, and create visualizations
"""

import os
import sys
from datetime import datetime
from config import DATA_SOURCE, KAGGLE_DATASET, LOCAL_DATA_PATH

def print_section(title):
    """Print a formatted section header"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")

def main():
    """Run the complete churn prediction pipeline"""
    start_time = datetime.now()
    
    print("\n" + "#"*70)
    print("#" + " "*68 + "#")
    print("#" + "  CUSTOMER CHURN PREDICTION - COMPLETE PIPELINE".center(68) + "#")
    print("#" + " "*68 + "#")
    print("#"*70)
    print(f"\nStarted at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    try:
        # Step 1: Load/Generate Data
        print_section(f"STEP 1: Loading Data (Source: {DATA_SOURCE.upper()})")
        
        if DATA_SOURCE == 'synthetic':
            from data_generator import save_dataset
            data = save_dataset()
        elif DATA_SOURCE == 'kaggle':
            from kaggle_loader import KaggleDataLoader
            loader = KaggleDataLoader()
            data = loader.prepare_kaggle_data(KAGGLE_DATASET)
        elif DATA_SOURCE == 'local':
            if LOCAL_DATA_PATH is None:
                raise ValueError("LOCAL_DATA_PATH must be set in config.py when using 'local' data source")
            import pandas as pd
            print(f"Loading data from: {LOCAL_DATA_PATH}")
            data = pd.read_csv(LOCAL_DATA_PATH)
            print(f"✓ Loaded {len(data)} records")
        else:
            raise ValueError(f"Invalid DATA_SOURCE: {DATA_SOURCE}. Must be 'synthetic', 'kaggle', or 'local'")
        
        print("✓ Data loading complete")
        
        # Step 2: Train Models
        print_section("STEP 2: Training Machine Learning Models")
        from train_model import main as train_main
        train_main()
        print("✓ Model training complete")
        
        # Step 3: Create Visualizations
        print_section("STEP 3: Creating Visualizations")
        from visualize import create_all_visualizations
        create_all_visualizations()
        print("✓ Visualization creation complete")
        
        # Step 4: Test Prediction
        print_section("STEP 4: Testing Prediction Module")
        from predict import example_prediction
        example_prediction()
        print("✓ Prediction test complete")
        
        # Summary
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        print("\n" + "="*70)
        print("  PIPELINE EXECUTION SUMMARY")
        print("="*70)
        print(f"\n✓ All steps completed successfully!")
        print(f"\nTotal execution time: {duration:.2f} seconds ({duration/60:.2f} minutes)")
        print(f"Completed at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        print("\n" + "-"*70)
        print("  NEXT STEPS")
        print("-"*70)
        print("\n1. Review the results in the 'results/' directory")
        print("2. Check trained models in the 'models/' directory")
        print("3. Run the web application:")
        print("   python app.py")
        print("4. Access the web interface at:")
        print("   http://localhost:5000")
        print("\n" + "="*70 + "\n")
        
    except Exception as e:
        print(f"\n✗ Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
