# 📊 Using Kaggle Datasets - Complete Guide

This guide explains how to use real datasets from Kaggle instead of synthetic data for your customer churn prediction model.

## 🎯 Quick Start

### Option 1: Use Pre-configured Kaggle Datasets

```python
# 1. Edit config.py
DATA_SOURCE = 'kaggle'
KAGGLE_DATASET = 'telco'  # or 'bank', 'telecom', 'ecommerce'

# 2. Run the pipeline
python run_pipeline.py
```

### Option 2: Use Your Own CSV File

```python
# 1. Edit config.py
DATA_SOURCE = 'local'
LOCAL_DATA_PATH = 'path/to/your/data.csv'

# 2. Run the pipeline
python run_pipeline.py
```

## 🔧 Setup Kaggle API (One-time Setup)

To download datasets directly from Kaggle, you need API credentials:

### Step 1: Get Your Kaggle API Token

1. Go to [https://www.kaggle.com/account](https://www.kaggle.com/account)
2. Scroll down to the **API** section
3. Click **"Create New API Token"**
4. This downloads a file called `kaggle.json`

### Step 2: Place the Token File

**Windows:**
```
C:\Users\<YourUsername>\.kaggle\kaggle.json
```

**Linux/Mac:**
```
~/.kaggle/kaggle.json
```

### Step 3: Set Permissions (Linux/Mac only)

```bash
chmod 600 ~/.kaggle/kaggle.json
```

### Step 4: Install Kaggle Package

```bash
pip install kaggle
```

## 📦 Available Pre-configured Datasets

### 1. Telco Customer Churn (Recommended)
- **Dataset Key:** `telco`
- **Kaggle:** `blastchar/telco-customer-churn`
- **Records:** ~7,000 customers
- **Features:** Demographics, services, contract details
- **Best for:** Telecommunications industry

### 2. Bank Customer Churn
- **Dataset Key:** `bank`
- **Kaggle:** `shubh0799/churn-modelling`
- **Records:** ~10,000 customers
- **Features:** Credit score, geography, balance, products
- **Best for:** Banking/Financial services

### 3. Telecom Churn
- **Dataset Key:** `telecom`
- **Kaggle:** `mnassrib/telecom-churn-datasets`
- **Records:** ~3,000+ customers
- **Features:** Account info, usage patterns
- **Best for:** Telecom companies

### 4. E-Commerce Churn
- **Dataset Key:** `ecommerce`
- **Kaggle:** `ankitverma2010/ecommerce-customer-churn-analysis-and-prediction`
- **Records:** Varies
- **Features:** Shopping behavior, satisfaction scores
- **Best for:** E-commerce platforms

## 💻 Usage Examples

### Example 1: Download and Use Telco Dataset

```python
from kaggle_loader import KaggleDataLoader

# Initialize loader
loader = KaggleDataLoader()

# List available datasets
loader.list_available_datasets()

# Download and prepare Telco dataset
data = loader.prepare_kaggle_data('telco')

# The data is now ready to use!
print(data.head())
```

### Example 2: Use Already Downloaded Dataset

```python
from kaggle_loader import KaggleDataLoader

loader = KaggleDataLoader()

# If you already have the file
data = loader.load_dataset('telco', local_path='data/my_telco_data.csv')
```

### Example 3: Integrate with Full Pipeline

```python
# Edit config.py
DATA_SOURCE = 'kaggle'
KAGGLE_DATASET = 'bank'  # Use bank churn dataset

# Run complete pipeline
python run_pipeline.py
```

### Example 4: Use Your Own CSV

```python
# Edit config.py
DATA_SOURCE = 'local'
LOCAL_DATA_PATH = 'C:/Users/YourName/Downloads/my_churn_data.csv'

# Run pipeline
python run_pipeline.py
```

## 🔄 Column Mapping

The system automatically maps Kaggle dataset columns to a standard format:

### Telco Dataset Mapping
```python
'customerID' → 'customer_id'
'gender' → 'gender'
'Partner' → 'has_partner'
'tenure' → 'tenure'
'Contract' → 'contract_type'
'MonthlyCharges' → 'monthly_charges'
'Churn' → 'churn'
# ... and more
```

### Bank Dataset Mapping
```python
'CustomerId' → 'customer_id'
'Gender' → 'gender'
'Age' → 'age'
'Tenure' → 'tenure'
'NumOfProducts' → 'num_products'
'Exited' → 'churn'
# ... and more
```

## 🛠️ Using Custom Datasets

If you have your own dataset, here's what you need:

### Required Columns
Your CSV must have:
- A **target column** indicating churn (binary: 0/1 or Yes/No)
- At least a few **feature columns** (demographics, usage, etc.)

### Example Custom Dataset Structure
```csv
customer_id,age,tenure,monthly_spend,support_calls,churn
CUST001,35,12,85.50,2,0
CUST002,42,6,120.00,5,1
CUST003,28,24,65.00,0,0
```

### Steps to Use Custom Dataset

1. **Place your CSV in the data folder:**
   ```
   cuschurnpred/data/my_custom_data.csv
   ```

2. **Update config.py:**
   ```python
   DATA_SOURCE = 'local'
   LOCAL_DATA_PATH = 'data/my_custom_data.csv'
   ```

3. **Run the pipeline:**
   ```bash
   python run_pipeline.py
   ```

## 📝 Adding New Kaggle Datasets

Want to add a different Kaggle dataset? Edit `kaggle_loader.py`:

```python
DATASETS = {
    'your_dataset': {
        'name': 'kaggle-username/dataset-name',
        'file': 'filename.csv',
        'target_column': 'Churn',
        'description': 'Your Dataset Description'
    }
}
```

Then add column mapping in `map_to_standard_format()` method.

## 🔍 Exploring Datasets

### List Available Datasets
```python
from kaggle_loader import KaggleDataLoader

loader = KaggleDataLoader()
loader.list_available_datasets()
```

### Check Dataset Info
```python
# Load and inspect
data = loader.load_dataset('telco')

print(f"Shape: {data.shape}")
print(f"Columns: {data.columns.tolist()}")
print(f"Churn rate: {data['Churn'].value_counts()}")
print(data.head())
```

## 🎯 Best Practices

### 1. Data Quality
- Check for missing values: `data.isnull().sum()`
- Verify churn column format (0/1 or Yes/No)
- Ensure sufficient samples (at least 1000+ records)

### 2. Feature Selection
- Review available features in your dataset
- Update `NUMERICAL_FEATURES` and `CATEGORICAL_FEATURES` in `config.py`
- Remove irrelevant columns (IDs, names, etc.)

### 3. Data Preprocessing
The preprocessing module handles:
- Missing value imputation
- Categorical encoding
- Feature scaling
- Train/test splitting

### 4. Model Training
After loading Kaggle data:
- Models automatically adapt to available features
- Feature engineering creates additional predictors
- Best model is selected based on validation performance

## 🚨 Troubleshooting

### Error: "Kaggle API credentials not found"
**Solution:** Follow the "Setup Kaggle API" section above

### Error: "Dataset not found"
**Solution:** 
- Check dataset name spelling
- Verify dataset exists on Kaggle
- Try downloading manually first

### Error: "Column not found"
**Solution:**
- Check your dataset structure
- Update column mappings in `kaggle_loader.py`
- Or use `DATA_SOURCE = 'local'` without mapping

### Error: "Insufficient data"
**Solution:**
- Ensure dataset has at least 1000 records
- Check for missing values
- Verify target column exists

## 📊 Comparison: Synthetic vs Real Data

| Aspect | Synthetic Data | Kaggle Data |
|--------|---------------|-------------|
| **Setup** | Instant | Requires API setup |
| **Size** | Configurable | Fixed |
| **Quality** | Controlled | Real-world noise |
| **Features** | Predefined | Dataset-specific |
| **Best for** | Testing, demos | Production, research |

## 🎓 Example Workflow

Here's a complete workflow using Kaggle data:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Setup Kaggle API (one-time)
# Download kaggle.json from Kaggle account
# Place in ~/.kaggle/kaggle.json

# 3. Configure data source
# Edit config.py:
#   DATA_SOURCE = 'kaggle'
#   KAGGLE_DATASET = 'telco'

# 4. Run pipeline
python run_pipeline.py

# 5. Launch web app
python app.py

# 6. Visit http://localhost:5000
```

## 🔗 Useful Links

- [Kaggle API Documentation](https://github.com/Kaggle/kaggle-api)
- [Kaggle Datasets](https://www.kaggle.com/datasets)
- [Search Churn Datasets](https://www.kaggle.com/search?q=customer+churn)

## 💡 Tips

1. **Start with Telco dataset** - It's well-structured and popular
2. **Explore the data first** - Run `kaggle_loader.py` standalone
3. **Check data quality** - Look for missing values and outliers
4. **Adjust features** - Update config.py based on available columns
5. **Compare models** - Different datasets may favor different algorithms

---

**Need help?** Check the main README.md or open an issue!
