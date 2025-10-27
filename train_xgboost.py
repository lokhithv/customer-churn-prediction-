"""
Optimized XGBoost Model Training for Customer Churn Prediction

XGBoost is chosen as the best model for churn prediction because:
1. Handles imbalanced data well
2. Excellent with mixed feature types (numerical + categorical)
3. Built-in regularization prevents overfitting
4. Fast training and prediction
5. Provides feature importance
6. Industry-proven for churn prediction
"""

import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)
import joblib
import os
import json
from datetime import datetime
from preprocessing import DataPreprocessor
from config import MODEL_DIR, RESULTS_DIR, RANDOM_SEED

class XGBoostChurnPredictor:
    """Optimized XGBoost model for customer churn prediction"""
    
    def __init__(self, hyperparameters=None):
        """
        Initialize XGBoost model with optimized hyperparameters
        
        Args:
            hyperparameters: Optional dict of hyperparameters to override defaults
        """
        # Optimized hyperparameters for churn prediction
        self.default_params = {
            'n_estimators': 200,           # More trees for better performance
            'max_depth': 6,                # Prevent overfitting
            'learning_rate': 0.05,         # Lower learning rate with more trees
            'min_child_weight': 3,         # Minimum sum of weights in child
            'gamma': 0.1,                  # Minimum loss reduction for split
            'subsample': 0.8,              # Subsample ratio of training data
            'colsample_bytree': 0.8,       # Subsample ratio of columns
            'reg_alpha': 0.1,              # L1 regularization
            'reg_lambda': 1.0,             # L2 regularization
            'scale_pos_weight': 3,         # Handle imbalanced data (adjust based on churn rate)
            'random_state': RANDOM_SEED,
            'use_label_encoder': False,
            'eval_metric': 'logloss',
            'tree_method': 'hist',         # Faster training
            'n_jobs': -1                   # Use all CPU cores
        }
        
        # Override with custom parameters if provided
        if hyperparameters:
            self.default_params.update(hyperparameters)
        
        self.model = XGBClassifier(**self.default_params)
        self.results = {}
        self.feature_importance = None
    
    def train(self, X_train, y_train, X_val, y_val, early_stopping_rounds=20):
        """
        Train the XGBoost model with early stopping
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            early_stopping_rounds: Stop if no improvement for N rounds
        """
        print("\n" + "="*70)
        print("TRAINING XGBOOST MODEL")
        print("="*70)
        
        start_time = datetime.now()
        
        # Train with early stopping
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            early_stopping_rounds=early_stopping_rounds,
            verbose=False
        )
        
        training_time = (datetime.now() - start_time).total_seconds()
        
        print(f"\n✓ Training completed in {training_time:.2f} seconds")
        print(f"Best iteration: {self.model.best_iteration}")
        
        # Evaluate on both sets
        print("\n" + "-"*70)
        print("TRAINING SET PERFORMANCE")
        print("-"*70)
        train_metrics = self._evaluate(X_train, y_train)
        
        print("\n" + "-"*70)
        print("VALIDATION SET PERFORMANCE")
        print("-"*70)
        val_metrics = self._evaluate(X_val, y_val)
        
        # Store results
        self.results = {
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'training_time': training_time,
            'best_iteration': int(self.model.best_iteration),
            'hyperparameters': self.default_params
        }
        
        return self.model
    
    def _evaluate(self, X, y):
        """Evaluate model and print metrics"""
        y_pred = self.model.predict(X)
        y_proba = self.model.predict_proba(X)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred),
            'recall': recall_score(y, y_pred),
            'f1_score': f1_score(y, y_pred),
            'roc_auc': roc_auc_score(y, y_proba)
        }
        
        # Print metrics
        for metric, value in metrics.items():
            print(f"  {metric.replace('_', ' ').title()}: {value:.4f}")
        
        return metrics
    
    def evaluate_test(self, X_test, y_test):
        """Comprehensive evaluation on test set"""
        print("\n" + "="*70)
        print("TEST SET EVALUATION")
        print("="*70)
        
        y_pred = self.model.predict(X_test)
        y_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        test_metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba)
        }
        
        print("\nTest Metrics:")
        for metric, value in test_metrics.items():
            print(f"  {metric.replace('_', ' ').title()}: {value:.4f}")
        
        # Classification report
        print("\n" + "-"*70)
        print("CLASSIFICATION REPORT")
        print("-"*70)
        print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))
        
        # Confusion matrix
        print("-"*70)
        print("CONFUSION MATRIX")
        print("-"*70)
        cm = confusion_matrix(y_test, y_pred)
        print(f"\n                Predicted")
        print(f"              No Churn  Churn")
        print(f"Actual No Churn  {cm[0][0]:>6}  {cm[0][1]:>6}")
        print(f"       Churn     {cm[1][0]:>6}  {cm[1][1]:>6}\n")
        
        # Store results
        self.results['test_metrics'] = test_metrics
        self.results['confusion_matrix'] = cm.tolist()
        
        return test_metrics
    
    def get_feature_importance(self, feature_names, top_n=15):
        """Get and display feature importance"""
        print("\n" + "="*70)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("="*70)
        
        # Get importance scores
        importances = self.model.feature_importances_
        
        # Create DataFrame
        self.feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        # Display top features
        print(f"\nTop {top_n} Most Important Features:")
        print("-"*70)
        for idx, row in self.feature_importance.head(top_n).iterrows():
            bar_length = int(row['importance'] * 50)
            bar = '█' * bar_length
            print(f"{row['feature']:30s} {bar} {row['importance']:.4f}")
        
        return self.feature_importance
    
    def save_model(self, filename=None):
        """Save the trained model"""
        if filename is None:
            filename = os.path.join(MODEL_DIR, 'xgboost_churn_model.pkl')
        
        joblib.dump(self.model, filename)
        print(f"\n✓ Model saved to: {filename}")
        
        # Save as best model too
        best_model_path = os.path.join(MODEL_DIR, 'best_model.pkl')
        joblib.dump(self.model, best_model_path)
        
        # Save metadata
        metadata = {
            'model_type': 'XGBoost',
            'timestamp': datetime.now().isoformat(),
            'hyperparameters': self.default_params,
            'metrics': self.results.get('test_metrics', self.results.get('val_metrics'))
        }
        metadata_path = os.path.join(MODEL_DIR, 'best_model_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✓ Metadata saved to: {metadata_path}")
    
    def save_results(self):
        """Save training results"""
        results_path = os.path.join(RESULTS_DIR, 'xgboost_results.json')
        
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"✓ Results saved to: {results_path}")
        
        # Save feature importance
        if self.feature_importance is not None:
            importance_path = os.path.join(RESULTS_DIR, 'feature_importance.csv')
            self.feature_importance.to_csv(importance_path, index=False)
            print(f"✓ Feature importance saved to: {importance_path}")
    
    def predict(self, X):
        """Make predictions on new data"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities"""
        return self.model.predict_proba(X)


def main():
    """Main training pipeline with XGBoost"""
    print("\n" + "#"*70)
    print("#" + " "*68 + "#")
    print("#" + "  CUSTOMER CHURN PREDICTION - XGBOOST MODEL".center(68) + "#")
    print("#" + " "*68 + "#")
    print("#"*70)
    
    start_time = datetime.now()
    print(f"\nStarted at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Load and preprocess data
    print("="*70)
    print("STEP 1: DATA LOADING AND PREPROCESSING")
    print("="*70)
    
    preprocessor = DataPreprocessor()
    data = preprocessor.load_data()
    X, y = preprocessor.prepare_data(data, fit=True)
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
    preprocessor.save_preprocessor()
    
    # Calculate scale_pos_weight based on actual churn rate
    churn_rate = y_train.mean()
    scale_pos_weight = (1 - churn_rate) / churn_rate
    print(f"\nChurn rate: {churn_rate:.2%}")
    print(f"Adjusted scale_pos_weight: {scale_pos_weight:.2f}")
    
    # Train XGBoost model
    print("\n" + "="*70)
    print("STEP 2: MODEL TRAINING")
    print("="*70)
    
    # Initialize with adjusted scale_pos_weight
    xgb_model = XGBoostChurnPredictor(
        hyperparameters={'scale_pos_weight': scale_pos_weight}
    )
    
    # Train
    xgb_model.train(X_train, y_train, X_val, y_val)
    
    # Evaluate on test set
    print("\n" + "="*70)
    print("STEP 3: TEST SET EVALUATION")
    print("="*70)
    
    xgb_model.evaluate_test(X_test, y_test)
    
    # Feature importance
    print("\n" + "="*70)
    print("STEP 4: FEATURE IMPORTANCE")
    print("="*70)
    
    xgb_model.get_feature_importance(preprocessor.feature_names)
    
    # Save everything
    print("\n" + "="*70)
    print("STEP 5: SAVING MODEL AND RESULTS")
    print("="*70)
    
    xgb_model.save_model()
    xgb_model.save_results()
    
    # Summary
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print(f"\nTotal time: {duration:.2f} seconds ({duration/60:.2f} minutes)")
    print(f"Completed at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Final metrics summary
    test_metrics = xgb_model.results['test_metrics']
    print("\n" + "-"*70)
    print("FINAL MODEL PERFORMANCE")
    print("-"*70)
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1 Score:  {test_metrics['f1_score']:.4f}")
    print(f"  ROC-AUC:   {test_metrics['roc_auc']:.4f}")
    print("-"*70)
    
    print("\n✓ Model ready for predictions!")
    print("  Run: python app.py")
    print("  Visit: http://localhost:5000")
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    main()
