"""
Visualization module for model evaluation and data exploration
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, precision_recall_curve,
    classification_report
)
import json
import os
from config import DATA_DIR, RESULTS_DIR, MODEL_DIR
from preprocessing import DataPreprocessor
import joblib

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

class ChurnVisualizer:
    """Create visualizations for churn analysis"""
    
    def __init__(self):
        self.results_dir = RESULTS_DIR
        
    def plot_churn_distribution(self, data, save=True):
        """Plot churn distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Count plot
        churn_counts = data['churn'].value_counts()
        axes[0].bar(['No Churn', 'Churn'], churn_counts.values, color=['#2ecc71', '#e74c3c'])
        axes[0].set_ylabel('Count')
        axes[0].set_title('Churn Distribution (Count)')
        axes[0].grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(churn_counts.values):
            axes[0].text(i, v + 50, str(v), ha='center', va='bottom', fontweight='bold')
        
        # Percentage plot
        churn_pct = data['churn'].value_counts(normalize=True) * 100
        axes[1].bar(['No Churn', 'Churn'], churn_pct.values, color=['#2ecc71', '#e74c3c'])
        axes[1].set_ylabel('Percentage (%)')
        axes[1].set_title('Churn Distribution (Percentage)')
        axes[1].grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(churn_pct.values):
            axes[1].text(i, v + 1, f'{v:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.results_dir, 'churn_distribution.png'), dpi=300, bbox_inches='tight')
            print(f"Saved: churn_distribution.png")
        
        plt.show()
    
    def plot_feature_distributions(self, data, save=True):
        """Plot distributions of key features by churn status"""
        numerical_cols = ['tenure', 'monthly_charges', 'total_charges', 'num_support_calls']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        for idx, col in enumerate(numerical_cols):
            for churn_val in [0, 1]:
                subset = data[data['churn'] == churn_val][col]
                axes[idx].hist(subset, alpha=0.6, bins=30, 
                             label=f'Churn={churn_val}',
                             color='#e74c3c' if churn_val == 1 else '#2ecc71')
            
            axes[idx].set_xlabel(col.replace('_', ' ').title())
            axes[idx].set_ylabel('Frequency')
            axes[idx].set_title(f'{col.replace("_", " ").title()} Distribution by Churn')
            axes[idx].legend()
            axes[idx].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.results_dir, 'feature_distributions.png'), dpi=300, bbox_inches='tight')
            print(f"Saved: feature_distributions.png")
        
        plt.show()
    
    def plot_categorical_analysis(self, data, save=True):
        """Analyze churn by categorical features"""
        categorical_cols = ['contract_type', 'payment_method', 'internet_service']
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for idx, col in enumerate(categorical_cols):
            churn_by_cat = data.groupby(col)['churn'].mean() * 100
            churn_by_cat.plot(kind='bar', ax=axes[idx], color='#3498db')
            axes[idx].set_ylabel('Churn Rate (%)')
            axes[idx].set_xlabel('')
            axes[idx].set_title(f'Churn Rate by {col.replace("_", " ").title()}')
            axes[idx].tick_params(axis='x', rotation=45)
            axes[idx].grid(axis='y', alpha=0.3)
            
            # Add value labels
            for i, v in enumerate(churn_by_cat.values):
                axes[idx].text(i, v + 1, f'{v:.1f}%', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.results_dir, 'categorical_analysis.png'), dpi=300, bbox_inches='tight')
            print(f"Saved: categorical_analysis.png")
        
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name='Model', save=True):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['No Churn', 'Churn'],
                   yticklabels=['No Churn', 'Churn'],
                   cbar_kws={'label': 'Count'})
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.title(f'Confusion Matrix - {model_name}')
        
        if save:
            filename = f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png'
            plt.savefig(os.path.join(self.results_dir, filename), dpi=300, bbox_inches='tight')
            print(f"Saved: {filename}")
        
        plt.show()
    
    def plot_roc_curve(self, y_true, y_proba, model_name='Model', save=True):
        """Plot ROC curve"""
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='#e74c3c', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        
        if save:
            filename = f'roc_curve_{model_name.lower().replace(" ", "_")}.png'
            plt.savefig(os.path.join(self.results_dir, filename), dpi=300, bbox_inches='tight')
            print(f"Saved: {filename}")
        
        plt.show()
    
    def plot_precision_recall_curve(self, y_true, y_proba, model_name='Model', save=True):
        """Plot precision-recall curve"""
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='#3498db', lw=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {model_name}')
        plt.grid(alpha=0.3)
        
        if save:
            filename = f'precision_recall_{model_name.lower().replace(" ", "_")}.png'
            plt.savefig(os.path.join(self.results_dir, filename), dpi=300, bbox_inches='tight')
            print(f"Saved: {filename}")
        
        plt.show()
    
    def plot_model_comparison(self, results_file=None, save=True):
        """Compare performance of different models"""
        if results_file is None:
            results_file = os.path.join(RESULTS_DIR, 'training_results.json')
        
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        # Extract metrics
        models = list(results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        
        # Create comparison DataFrame
        comparison_data = []
        for model in models:
            val_metrics = results[model]['val_metrics']
            comparison_data.append([val_metrics[m] for m in metrics])
        
        comparison_df = pd.DataFrame(comparison_data, columns=metrics, index=models)
        
        # Plot
        fig, ax = plt.subplots(figsize=(12, 6))
        comparison_df.plot(kind='bar', ax=ax, width=0.8)
        ax.set_ylabel('Score')
        ax.set_xlabel('Model')
        ax.set_title('Model Performance Comparison (Validation Set)')
        ax.legend(title='Metrics', bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.set_ylim([0, 1])
        ax.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.results_dir, 'model_comparison.png'), dpi=300, bbox_inches='tight')
            print(f"Saved: model_comparison.png")
        
        plt.show()
        
        return comparison_df
    
    def plot_feature_importance(self, feature_importance_df, top_n=15, save=True):
        """Plot feature importance"""
        top_features = feature_importance_df.head(top_n)
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(top_features)), top_features['importance'], color='#9b59b6')
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance')
        plt.title(f'Top {top_n} Most Important Features')
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(self.results_dir, 'feature_importance.png'), dpi=300, bbox_inches='tight')
            print(f"Saved: feature_importance.png")
        
        plt.show()

def create_all_visualizations():
    """Generate all visualizations"""
    print("="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    visualizer = ChurnVisualizer()
    
    # Load data
    data_path = os.path.join(DATA_DIR, 'customer_churn_data.csv')
    data = pd.read_csv(data_path)
    
    print("\n1. Creating churn distribution plots...")
    visualizer.plot_churn_distribution(data)
    
    print("\n2. Creating feature distribution plots...")
    visualizer.plot_feature_distributions(data)
    
    print("\n3. Creating categorical analysis plots...")
    visualizer.plot_categorical_analysis(data)
    
    print("\n4. Creating model comparison plot...")
    visualizer.plot_model_comparison()
    
    print("\n" + "="*60)
    print("VISUALIZATIONS COMPLETE!")
    print(f"All plots saved to: {RESULTS_DIR}")
    print("="*60)

if __name__ == "__main__":
    create_all_visualizations()
