# Quick Start Guide - Cryptocurrency Volatility Prediction

## Installation

1. Install dependencies:
```powershell
pip install -r requirements.txt
```

## Running the Project

### Option 1: Run Full Pipeline (Recommended)
```powershell
python main.py
```

This will:
- Collect 2 years of data for BTC, ETH, BNB, XRP, ADA
- Preprocess and engineer features
- Train Random Forest and XGBoost models
- Generate evaluation reports

### Option 2: Custom Configuration
```powershell
# Custom cryptocurrencies
python main.py --tickers BTC-USD ETH-USD

# Different time period (1 year)
python main.py --days 365

# Train specific models
python main.py --models rf xgb lstm

# Skip data collection (use existing)
python main.py --skip-collection
```

### Option 3: Individual Modules
```powershell
# 1. Collect data
python src/data_collection.py

# 2. Preprocess
python src/data_preprocessing.py

# 3. Feature engineering
python src/feature_engineering.py

# 4. Train models
python src/model_training.py

# 5. Evaluate
python src/evaluation.py
```

### Option 4: Jupyter Notebook (Interactive)
Open and run: `notebooks/crypto_volatility_analysis.ipynb`

## Output Files

After running, check these directories:
- `data/` - Raw and processed datasets
- `models/` - Trained model files (.pkl, .h5)
- `results/` - Evaluation metrics and visualizations

## Troubleshooting

**Import Errors**: 
```powershell
pip install -r requirements.txt --upgrade
```

**Data Collection Fails**: Check internet connection and ticker symbols

**Memory Issues**: Use fewer cryptocurrencies or reduce LSTM lookback parameter

## Expected Runtime
- Data Collection: 2-5 minutes
- Preprocessing: 1 minute
- Feature Engineering: 2-3 minutes
- Model Training: 
  - Random Forest: 2-3 minutes
  - XGBoost: 3-5 minutes
  - LSTM: 10-20 minutes

**Total: ~15-30 minutes** (without LSTM)

## Default Cryptocurrencies
- BTC-USD (Bitcoin)
- ETH-USD (Ethereum)
- BNB-USD (Binance Coin)
- XRP-USD (Ripple)
- ADA-USD (Cardano)

## Key Metrics
The models are evaluated on:
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² (R-squared)
- MAPE (Mean Absolute Percentage Error)

## Next Steps
1. Review visualizations in `results/` folder
2. Check `results/model_comparison.csv` for performance metrics
3. Experiment with different cryptocurrencies
4. Tune hyperparameters in `src/model_training.py`
5. Add custom features in `src/feature_engineering.py`

---
For detailed documentation, see README.md
