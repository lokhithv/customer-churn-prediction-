"""
XGBoost model training script (optimized for churn prediction)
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
from config import MODEL_DIR, RESULTS_DIR, MODELS_TO_TRAIN, HYPERPARAMETERS

class ChurnModelTrainer:
    """Train and evaluate XGBoost churn prediction model"""
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = 'xgboost'
        
    def get_model(self, model_name):
        """Initialize XGBoost model"""
        if model_name == 'xgboost':
            return XGBClassifier(**HYPERPARAMETERS['xgboost'])
        else:
            raise ValueError(f"Only XGBoost is supported. Got: {model_name}")
    
    def train_model(self, model_name, X_train, y_train, X_val, y_val):
        """Train a single model"""
        print(f"\n{'='*60}")
        print(f"Training {model_name.upper()}")
        print(f"{'='*60}")
        
        model = self.get_model(model_name)
        
        # Train the model
        start_time = datetime.now()
        model.fit(X_train, y_train)
        training_time = (datetime.now() - start_time).total_seconds()
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)
        
        # Get prediction probabilities
        y_train_proba = model.predict_proba(X_train)[:, 1]
        y_val_proba = model.predict_proba(X_val)[:, 1]
        
        # Calculate metrics
        train_metrics = self.calculate_metrics(y_train, y_train_pred, y_train_proba)
        val_metrics = self.calculate_metrics(y_val, y_val_pred, y_val_proba)
        
        # Store results
        self.models[model_name] = model
        self.results[model_name] = {
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'training_time': training_time
        }
        
        # Print results
        print(f"\nTraining Time: {training_time:.2f} seconds")
        print(f"\nTraining Metrics:")
        self.print_metrics(train_metrics)
        print(f"\nValidation Metrics:")
        self.print_metrics(val_metrics)
        
        return model
    
    def calculate_metrics(self, y_true, y_pred, y_proba):
        """Calculate evaluation metrics"""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred),
            'roc_auc': roc_auc_score(y_true, y_proba)
        }
        return metrics
    
    def print_metrics(self, metrics):
        """Print metrics in a formatted way"""
        for metric, value in metrics.items():
            print(f"  {metric.replace('_', ' ').title()}: {value:.4f}")
    
    def train_all_models(self, X_train, y_train, X_val, y_val):
        """Train XGBoost model"""
        print(f"\n{'#'*60}")
        print("TRAINING XGBOOST MODEL")
        print(f"{'#'*60}")
        
        # Train XGBoost
        self.train_model('xgboost', X_train, y_train, X_val, y_val)
        
        # Set as best model
        self.best_model_name = 'xgboost'
        self.best_model = self.models['xgboost']
        
        val_f1 = self.results['xgboost']['val_metrics']['f1_score']
        
        print(f"\n{'='*60}")
        print(f"MODEL: XGBOOST")
        print(f"Validation F1 Score: {val_f1:.4f}")
        print(f"{'='*60}")
    
    def evaluate_on_test(self, X_test, y_test):
        """Evaluate the best model on test set"""
        if self.best_model is None:
            raise ValueError("No model has been trained yet")
        
        print(f"\n{'='*60}")
        print(f"EVALUATING XGBOOST MODEL ON TEST SET")
        print(f"{'='*60}")
        
        y_pred = self.best_model.predict(X_test)
        y_proba = self.best_model.predict_proba(X_test)[:, 1]
        
        test_metrics = self.calculate_metrics(y_test, y_pred, y_proba)
        
        print(f"\nTest Metrics:")
        self.print_metrics(test_metrics)
        
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))
        
        print(f"\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        
        self.results[self.best_model_name]['test_metrics'] = test_metrics
        self.results[self.best_model_name]['confusion_matrix'] = cm.tolist()
        
        return test_metrics
    
    def get_feature_importance(self, feature_names, top_n=10):
        """Get feature importance from the best model"""
        if self.best_model is None:
            raise ValueError("No model has been trained yet")
        
        model = self.best_model
        
        # Get feature importance based on model type
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0])
        else:
            return None
        
        # Create DataFrame
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        print(f"\nTop {top_n} Most Important Features:")
        print(feature_importance_df.head(top_n).to_string(index=False))
        
        return feature_importance_df
    
    def save_models(self):
        """Save XGBoost model"""
        # Save XGBoost model
        xgboost_path = os.path.join(MODEL_DIR, 'xgboost_model.pkl')
        joblib.dump(self.best_model, xgboost_path)
        print(f"Saved XGBoost model to {xgboost_path}")
        
        # Save as best model
        best_model_path = os.path.join(MODEL_DIR, 'best_model.pkl')
        joblib.dump(self.best_model, best_model_path)
        
        # Save metadata
        metadata = {
            'model_name': 'xgboost',
            'timestamp': datetime.now().isoformat()
        }
        metadata_path = os.path.join(MODEL_DIR, 'best_model_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"XGBoost model saved to {best_model_path}")
    
    def save_results(self):
        """Save training results"""
        results_path = os.path.join(RESULTS_DIR, 'training_results.json')
        
        # Convert results to JSON-serializable format
        results_to_save = {}
        for model_name, results in self.results.items():
            results_to_save[model_name] = {
                'train_metrics': results['train_metrics'],
                'val_metrics': results['val_metrics'],
                'training_time': results['training_time']
            }
            if 'test_metrics' in results:
                results_to_save[model_name]['test_metrics'] = results['test_metrics']
            if 'confusion_matrix' in results:
                results_to_save[model_name]['confusion_matrix'] = results['confusion_matrix']
        
        with open(results_path, 'w') as f:
            json.dump(results_to_save, f, indent=2)
        
        print(f"\nResults saved to {results_path}")

def main():
    """Main training pipeline with XGBoost"""
    print("="*60)
    print("CUSTOMER CHURN PREDICTION - XGBOOST TRAINING")
    print("="*60)
    
    # Load and preprocess data
    preprocessor = DataPreprocessor()
    data = preprocessor.load_data()
    X, y = preprocessor.prepare_data(data, fit=True)
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
    preprocessor.save_preprocessor()
    
    # Train XGBoost model
    trainer = ChurnModelTrainer()
    trainer.train_all_models(X_train, y_train, X_val, y_val)
    
    # Evaluate on test set
    trainer.evaluate_on_test(X_test, y_test)
    
    # Get feature importance
    trainer.get_feature_importance(preprocessor.feature_names)
    
    # Save everything
    trainer.save_models()
    trainer.save_results()
    
    print("\n" + "="*60)
    print("XGBOOST TRAINING COMPLETE!")
    print("="*60)

if __name__ == "__main__":
    main()
