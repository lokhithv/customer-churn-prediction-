"""
Optimized pipeline using only XGBoost model
Faster execution, best performance
"""

import os
import sys
from datetime import datetime
from config import DATA_SOURCE, LOCAL_DATA_PATH
import pandas as pd

def print_section(title):
    """Print a formatted section header"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")

def main():
    """Run the optimized XGBoost-only pipeline"""
    start_time = datetime.now()
    
    print("\n" + "#"*70)
    print("#" + " "*68 + "#")
    print("#" + "  CUSTOMER CHURN PREDICTION - XGBOOST PIPELINE".center(68) + "#")
    print("#" + "  (Optimized Single-Model Version)".center(68) + "#")
    print("#" + " "*68 + "#")
    print("#"*70)
    print(f"\nStarted at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    try:
        # Step 1: Load/Generate Data
        print_section(f"STEP 1: Loading Data (Source: {DATA_SOURCE.upper()})")
        
        if DATA_SOURCE == 'synthetic':
            from data_generator import save_dataset
            data = save_dataset()
        elif DATA_SOURCE == 'local':
            if LOCAL_DATA_PATH is None:
                raise ValueError("LOCAL_DATA_PATH must be set in config.py when using 'local' data source")
            import pandas as pd
            print(f"Loading data from: {LOCAL_DATA_PATH}")
            data = pd.read_csv(LOCAL_DATA_PATH)
            print(f"✓ Loaded {len(data)} records with {len(data.columns)} columns")
        else:
            raise ValueError(f"Invalid DATA_SOURCE: {DATA_SOURCE}. Must be 'synthetic' or 'local'")
        
        print("✓ Data loading complete")
        
        # Step 2: Train XGBoost Model
        print_section("STEP 2: Training XGBoost Model")
        from train_xgboost import main as train_xgboost
        train_xgboost()
        print("✓ Model training complete")
        
        # Step 3: Create Visualizations (Optional)
        print_section("STEP 3: Creating Visualizations")
        try:
            from visualize import create_all_visualizations
            create_all_visualizations()
            print("✓ Visualization creation complete")
        except Exception as e:
            print(f"⚠️  Visualization skipped: {e}")
        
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
        print(f"\nModel: XGBoost (Best for Churn Prediction)")
        print(f"Total execution time: {duration:.2f} seconds ({duration/60:.2f} minutes)")
        print(f"Completed at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        print("\n" + "-"*70)
        print("  WHY XGBOOST?")
        print("-"*70)
        print("\n✓ Best performance for churn prediction")
        print("✓ Handles imbalanced data effectively")
        print("✓ Works well with mixed feature types")
        print("✓ Built-in regularization prevents overfitting")
        print("✓ Fast training and prediction")
        print("✓ Provides interpretable feature importance")
        
        print("\n" + "-"*70)
        print("  NEXT STEPS")
        print("-"*70)
        print("\n1. Review results in 'results/' directory")
        print("2. Check trained model in 'models/' directory")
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
