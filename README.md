# 🎯 Customer Churn Prediction Model

A comprehensive machine learning solution for predicting customer churn using **XGBoost** (best performance) or multiple algorithms for comparison.

## ⭐ Two Versions Available

### 🏆 **XGBoost-Only (Recommended for Production)**
- Fastest training (2-3 minutes)
- Best performance (F1: 0.75-0.85)
- Simpler codebase
- Production-ready

```bash
python run_xgboost_pipeline.py
```

### 🔬 **Multi-Model (For Research/Comparison)**
- Compares 4 algorithms
- Longer training (5-10 minutes)
- Educational purposes

```bash
python run_pipeline.py
```

📖 **See [MODEL_COMPARISON.md](MODEL_COMPARISON.md) for detailed comparison**

## 📋 Features

- **XGBoost Optimization**: Best-in-class model for churn prediction
- **Synthetic Data Generation**: Creates realistic customer churn dataset
- **Kaggle Integration**: Use real datasets from Kaggle
- **Advanced Preprocessing**: Feature engineering, encoding, and scaling
- **Multiple ML Models**: Compare Logistic Regression, Random Forest, XGBoost, LightGBM
- **Comprehensive Evaluation**: ROC curves, confusion matrices, feature importance
- **REST API**: Flask-based API for real-time predictions
- **Web Interface**: Beautiful UI for interactive predictions
- **Batch Predictions**: Support for predicting multiple customers at once

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Choose Your Data Source

**Option A: Use Synthetic Data (Default)**
```bash
python run_pipeline.py
```

**Option B: Use Kaggle Dataset**
```python
# Edit config.py
DATA_SOURCE = 'kaggle'
KAGGLE_DATASET = 'telco'  # or 'bank', 'telecom', 'ecommerce'

# Run pipeline
python run_pipeline.py
```

**Option C: Use Your Own CSV**
```python
# Edit config.py
DATA_SOURCE = 'local'
LOCAL_DATA_PATH = 'path/to/your/data.csv'

# Run pipeline
python run_pipeline.py
```

📖 **See [KAGGLE_GUIDE.md](KAGGLE_GUIDE.md) for detailed instructions on using Kaggle datasets**

### 3. Generate Data and Train Models (Synthetic Data)

```bash
python run_pipeline.py
```

This will:
- Generate synthetic customer data (10,000 records)
- Preprocess and engineer features
- Train 4 different models
- Evaluate and compare performance
- Save the best model
- Generate visualizations

### 4. Run the Web Application

```bash
python app.py
```

Visit `http://localhost:5000` to use the interactive prediction interface.

## 📁 Project Structure

```
cuschurnpred/
├── config.py              # Configuration settings
├── data_generator.py      # Synthetic data generation
├── kaggle_loader.py       # Kaggle dataset loader
├── preprocessing.py       # Data preprocessing and feature engineering
├── train_model.py        # Model training and evaluation
├── visualize.py          # Visualization utilities
├── predict.py            # Prediction module
├── app.py                # Flask API
├── run_pipeline.py       # Complete pipeline execution
├── requirements.txt      # Python dependencies
├── README.md            # This file
├── KAGGLE_GUIDE.md      # Guide for using Kaggle datasets
├── data/                # Generated datasets
├── models/              # Trained models
├── results/             # Visualizations and metrics
└── templates/           # HTML templates
    └── index.html       # Web interface
```

## 🔧 Usage

### Generate Data

```python
from data_generator import save_dataset

# Generate 10,000 customer records
data = save_dataset()
```

### Train Models

```python
from train_model import main

# Train all models and save the best one
main()
```

### Make Predictions

```python
from predict import ChurnPredictor

# Initialize predictor
predictor = ChurnPredictor()

# Single prediction
customer_data = {
    'gender': 'Male',
    'has_partner': 'Yes',
    'has_dependents': 'No',
    'tenure': 12,
    'contract_type': 'Month-to-month',
    'payment_method': 'Electronic check',
    'internet_service': 'Fiber optic',
    'num_products': 3,
    'num_support_calls': 5,
    'avg_session_duration': 45.5,
    'total_transactions': 18,
    'monthly_charges': 85.50,
    'total_charges': 1026.00
}

result = predictor.predict_single(customer_data)
print(f"Churn Probability: {result['churn_probability']:.2%}")
print(f"Risk Level: {result['risk_level']}")
```

### API Endpoints

#### Predict Single Customer
```bash
POST /api/predict
Content-Type: application/json

{
    "gender": "Male",
    "has_partner": "Yes",
    "tenure": 12,
    ...
}
```

#### Predict Batch
```bash
POST /api/predict_batch
Content-Type: application/json

{
    "customers": [
        {...customer1...},
        {...customer2...}
    ]
}
```

#### Get High-Risk Customers
```bash
POST /api/high_risk
Content-Type: application/json

{
    "customers": [...],
    "threshold": 0.6
}
```

## 📊 Features Used

### Numerical Features
- `tenure`: Months as customer
- `monthly_charges`: Monthly bill amount
- `total_charges`: Total amount charged
- `num_products`: Number of products subscribed
- `num_support_calls`: Number of support calls
- `avg_session_duration`: Average session duration
- `total_transactions`: Total number of transactions

### Categorical Features
- `contract_type`: Month-to-month, One year, Two year
- `payment_method`: Electronic check, Mailed check, Bank transfer, Credit card
- `internet_service`: DSL, Fiber optic, No
- `gender`: Male, Female
- `has_partner`: Yes, No
- `has_dependents`: Yes, No

### Engineered Features
- `avg_monthly_charge`: Average charge per month
- `support_calls_per_month`: Support calls normalized by tenure
- `transaction_frequency`: Transaction rate
- `is_high_value`: High-value customer flag
- `is_long_tenure`: Long-term customer flag
- `engagement_score`: Composite engagement metric

## 📈 Model Performance

The system trains and compares 4 models:
1. **Logistic Regression**: Fast, interpretable baseline
2. **Random Forest**: Ensemble method with feature importance
3. **XGBoost**: Gradient boosting for high performance
4. **LightGBM**: Fast gradient boosting

Models are evaluated on:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

The best model is automatically selected based on validation F1 score.

## 🎨 Visualizations

The system generates:
- Churn distribution plots
- Feature distribution by churn status
- Categorical feature analysis
- Model performance comparison
- ROC curves
- Precision-Recall curves
- Confusion matrices
- Feature importance plots

All visualizations are saved in the `results/` directory.

## 🔍 Risk Levels

Customers are categorized into risk levels based on churn probability:
- **Low Risk** (< 30%): Continue standard service
- **Medium Risk** (30-60%): Monitor closely, send engagement surveys
- **High Risk** (> 60%): Immediate action required, offer retention incentives

## 🛠️ Configuration

Edit `config.py` to customize:
- Data split ratios
- Random seed
- Models to train
- Hyperparameters
- Feature lists
- Directory paths

## 📝 Example Output

```
CUSTOMER CHURN PREDICTION - EXAMPLE
============================================================
Customer Information:
  Gender: Male
  Has Partner: Yes
  Tenure: 12
  Contract Type: Month-to-month
  Monthly Charges: 85.50
  ...

============================================================
PREDICTION RESULTS
============================================================
Churn Prediction: Churn
Churn Probability: 73.45%
No Churn Probability: 26.55%
Risk Level: High
============================================================

⚠️  HIGH RISK CUSTOMER - Immediate Action Required!
Recommendations:
  • Offer retention incentives
  • Schedule customer success call
  • Consider contract upgrade offers
```

## 🤝 Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

Built with:
- scikit-learn
- XGBoost
- LightGBM
- Flask
- pandas
- matplotlib
- seaborn

---

**Note**: This model uses synthetic data for demonstration purposes. For production use, train on real customer data and regularly retrain to maintain accuracy.
