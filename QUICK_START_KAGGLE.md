# 🚀 Quick Start: Using Kaggle Datasets

## 3 Simple Steps to Use Real Data

### Step 1: Setup Kaggle API (One-time)

1. **Get API Token**
   - Visit: https://www.kaggle.com/account
   - Click "Create New API Token"
   - Save `kaggle.json` to:
     - Windows: `C:\Users\YourName\.kaggle\kaggle.json`
     - Mac/Linux: `~/.kaggle/kaggle.json`

2. **Install Package**
   ```bash
   pip install kaggle
   ```

### Step 2: Configure Data Source

Edit `config.py`:

```python
# Change these two lines:
DATA_SOURCE = 'kaggle'
KAGGLE_DATASET = 'telco'  # Options: 'telco', 'bank', 'telecom', 'ecommerce'
```

### Step 3: Run Pipeline

```bash
python run_pipeline.py
```

That's it! 🎉

---

## Alternative: Use Your Own CSV

### Option 1: Quick Load

```python
from kaggle_loader import KaggleDataLoader

loader = KaggleDataLoader()
data = loader.load_dataset(None, local_path='your_file.csv')
```

### Option 2: Via Config

Edit `config.py`:

```python
DATA_SOURCE = 'local'
LOCAL_DATA_PATH = 'data/your_file.csv'
```

Then run:
```bash
python run_pipeline.py
```

---

## Available Datasets

| Dataset | Key | Records | Best For |
|---------|-----|---------|----------|
| Telco Churn | `telco` | ~7,000 | Telecom |
| Bank Churn | `bank` | ~10,000 | Banking |
| Telecom | `telecom` | ~3,000 | Telecom |
| E-Commerce | `ecommerce` | Varies | E-commerce |

---

## Troubleshooting

**Problem:** "Kaggle credentials not found"
- **Solution:** Complete Step 1 above

**Problem:** "Dataset not downloading"
- **Solution:** Check internet connection and Kaggle credentials

**Problem:** "Column not found"
- **Solution:** Your CSV needs a 'churn' column (0/1 or Yes/No)

---

## What Happens Next?

After running the pipeline:

1. ✅ Data is downloaded and processed
2. ✅ 4 models are trained and compared
3. ✅ Best model is saved
4. ✅ Visualizations are created
5. ✅ Ready to make predictions!

Launch the web app:
```bash
python app.py
```

Visit: http://localhost:5000

---

📖 **For detailed documentation, see [KAGGLE_GUIDE.md](KAGGLE_GUIDE.md)**
