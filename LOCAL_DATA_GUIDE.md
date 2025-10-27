# 📁 Using Your Own Local CSV File

## Quick Setup (3 Steps)

### Step 1: Prepare Your CSV File

Your CSV file should have:
- A **churn column** (target variable) with values: 0/1 or Yes/No
- **Feature columns** (customer data)

**Example CSV structure:**
```csv
customer_id,gender,tenure,monthly_charges,contract_type,churn
CUST001,Male,12,85.50,Month-to-month,1
CUST002,Female,24,65.00,One year,0
CUST003,Male,6,120.00,Month-to-month,1
```

### Step 2: Update config.py

Open `config.py` and set your file path:

```python
# Line 24: Set data source to 'local'
DATA_SOURCE = 'local'

# Line 28: Set path to your CSV file
LOCAL_DATA_PATH = 'E:/MyData/my_churn_data.csv'  # UPDATE THIS!
```

**Path Examples:**
- Windows: `'E:/MyData/churn.csv'` or `'E:\\MyData\\churn.csv'`
- Relative: `'data/my_churn_data.csv'` (file in data folder)
- Full path: `'C:/Users/YourName/Documents/churn_data.csv'`

### Step 3: Run the Pipeline

```bash
python run_xgboost_pipeline.py
```

That's it! 🎉

---

## Required CSV Format

### Minimum Requirements

Your CSV **must have**:
1. A **churn column** (can be named: churn, Churn, churned, Exited, etc.)
2. At least **5-10 feature columns**

### Recommended Columns

For best results, include:

**Customer Demographics:**
- `gender` - Male/Female
- `age` - Customer age
- `has_partner` - Yes/No
- `has_dependents` - Yes/No

**Account Information:**
- `tenure` - Months as customer
- `contract_type` - Contract duration
- `payment_method` - How they pay

**Usage/Behavior:**
- `monthly_charges` - Monthly bill
- `total_charges` - Total spent
- `num_support_calls` - Support interactions
- `num_products` - Products subscribed

**Target:**
- `churn` - 0/1 or Yes/No (whether customer left)

### Example CSV Files

**Option 1: Simple Format**
```csv
customer_id,tenure,monthly_charges,support_calls,churn
C001,12,85.50,3,1
C002,24,65.00,0,0
C003,6,120.00,5,1
```

**Option 2: Detailed Format**
```csv
customer_id,gender,age,tenure,contract_type,monthly_charges,total_charges,num_products,churn
C001,Male,35,12,Month-to-month,85.50,1026.00,3,1
C002,Female,42,24,One year,65.00,1560.00,2,0
C003,Male,28,6,Month-to-month,120.00,720.00,5,1
```

---

## Step-by-Step Example

### 1. Place Your CSV File

```
e:\cuschurnpred\
├── data\
│   └── my_churn_data.csv  ← Put your file here
├── config.py
└── run_xgboost_pipeline.py
```

### 2. Edit config.py

```python
DATA_SOURCE = 'local'
LOCAL_DATA_PATH = 'data/my_churn_data.csv'
```

### 3. Run Pipeline

```bash
cd e:\cuschurnpred
python run_xgboost_pipeline.py
```

### 4. Expected Output

```
======================================================================
  STEP 1: Loading Data (Source: LOCAL)
======================================================================

Loading data from: data/my_churn_data.csv
✓ Loaded 5000 records with 15 columns
✓ Data loading complete

======================================================================
  STEP 2: Training XGBoost Model
======================================================================

Loading data from: data/my_churn_data.csv
Loaded 5000 records

Data split:
Training set: 3200 samples
Validation set: 800 samples
Test set: 1000 samples

Churn rate: 26.50%
Adjusted scale_pos_weight: 2.77

======================================================================
TRAINING XGBOOST MODEL
======================================================================

✓ Training completed in 25.34 seconds
Best iteration: 98

...
```

---

## Common Issues & Solutions

### Issue 1: "File not found"

**Error:**
```
FileNotFoundError: [Errno 2] No such file or directory: 'data/my_churn_data.csv'
```

**Solution:**
- Check the file path is correct
- Use full path: `'E:/MyData/churn.csv'`
- Make sure file exists in that location

### Issue 2: "No churn column found"

**Error:**
```
KeyError: 'churn'
```

**Solution:**
- Make sure your CSV has a column named 'churn', 'Churn', or 'churned'
- Or rename your target column to 'churn'

### Issue 3: "Invalid churn values"

**Error:**
```
ValueError: Invalid values in churn column
```

**Solution:**
- Churn column should be: 0/1 or Yes/No
- Convert your values: "Active" → 0, "Churned" → 1

### Issue 4: "Too few records"

**Warning:**
```
Warning: Dataset has only 100 records
```

**Solution:**
- Need at least 500-1000 records for good results
- With fewer records, model may not perform well

---

## Data Validation

Before running, check your data:

```python
import pandas as pd

# Load your data
data = pd.read_csv('data/my_churn_data.csv')

# Check basic info
print(f"Records: {len(data)}")
print(f"Columns: {data.columns.tolist()}")
print(f"\nFirst few rows:")
print(data.head())

# Check churn column
if 'churn' in data.columns:
    print(f"\nChurn distribution:")
    print(data['churn'].value_counts())
    print(f"Churn rate: {data['churn'].mean():.2%}")
else:
    print("\n⚠️  Warning: No 'churn' column found!")

# Check for missing values
print(f"\nMissing values:")
print(data.isnull().sum())
```

---

## Converting Your Data

If your data format is different, here's how to convert:

### Convert Target Column

```python
import pandas as pd

data = pd.read_csv('your_file.csv')

# If your target is named differently
data = data.rename(columns={'Exited': 'churn'})

# If values are Yes/No
data['churn'] = data['churn'].map({'Yes': 1, 'No': 0})

# If values are Active/Churned
data['churn'] = data['Status'].map({'Active': 0, 'Churned': 1})

# Save converted file
data.to_csv('data/my_churn_data.csv', index=False)
```

### Handle Missing Values

```python
# Fill missing values
data['tenure'].fillna(data['tenure'].median(), inplace=True)
data['monthly_charges'].fillna(data['monthly_charges'].mean(), inplace=True)

# Or drop rows with missing values
data = data.dropna()

# Save cleaned file
data.to_csv('data/my_churn_data.csv', index=False)
```

---

## Testing Your Setup

### Quick Test

```python
# test_local_data.py
import pandas as pd
from config import LOCAL_DATA_PATH

print(f"Testing data from: {LOCAL_DATA_PATH}")

try:
    data = pd.read_csv(LOCAL_DATA_PATH)
    print(f"✓ File loaded successfully!")
    print(f"  Records: {len(data)}")
    print(f"  Columns: {len(data.columns)}")
    
    if 'churn' in data.columns:
        print(f"✓ Churn column found!")
        print(f"  Churn rate: {data['churn'].mean():.2%}")
    else:
        print(f"✗ No churn column found!")
        print(f"  Available columns: {data.columns.tolist()}")
        
except Exception as e:
    print(f"✗ Error: {e}")
```

Run: `python test_local_data.py`

---

## What Happens Next?

After loading your data, the pipeline will:

1. ✅ Load your CSV file
2. ✅ Preprocess the data (encoding, scaling)
3. ✅ Engineer additional features
4. ✅ Split into train/validation/test sets
5. ✅ Train XGBoost model
6. ✅ Evaluate performance
7. ✅ Save trained model
8. ✅ Generate visualizations

---

## Need Help?

**Can't find your file?**
```bash
# Windows: Find file location
dir /s my_churn_data.csv

# Then use the full path in config.py
```

**Data format issues?**
- Check the example CSV formats above
- Make sure you have a 'churn' column
- Values should be 0/1 or Yes/No

**Still having issues?**
- Try with synthetic data first: `DATA_SOURCE = 'synthetic'`
- Check the error message carefully
- Verify your CSV can be opened in Excel/Notepad

---

## Summary

✅ **Kaggle removed** - No API needed  
✅ **Use your own data** - Any CSV file  
✅ **Simple setup** - Just update config.py  
✅ **Fast training** - 2-3 minutes  

**Ready to go!** 🚀

```bash
python run_xgboost_pipeline.py
```
