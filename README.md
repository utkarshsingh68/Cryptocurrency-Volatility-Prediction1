# Cryptocurrency Volatility Prediction

## Project Overview
This project aims to build a machine learning model to predict cryptocurrency volatility levels based on historical market data (OHLC, volume, market cap). Accurate volatility prediction helps in risk management, portfolio allocation, and developing trading strategies.

## Project Structure
```
crypto/
├── data/                   # Data storage
│   ├── user_crypto_data.csv # Raw input data
│   ├── all_crypto_data.csv  # Standardized data
│   ├── preprocessed_*.csv   # Cleaned data
│   └── features_*.csv       # Feature-engineered data
├── models/                 # Trained models (PKL files)
├── notebooks/              # Jupyter notebooks for EDA and reporting
├── results/                # Evaluation plots and metrics
├── src/                    # Source code modules
│   ├── data_collection.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   └── evaluation.py
├── app.py                  # Streamlit dashboard
├── config.py               # Configuration settings
├── main.py                 # Main pipeline orchestrator
└── requirements.txt        # Dependencies
```

## Setup Instructions

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    pip install streamlit plotly
    ```

2.  **Run the Pipeline**:
    Execute the main script to process data, train models, and evaluate results.
    ```bash
    python main.py
    ```

3.  **Run the Dashboard**:
    Launch the Streamlit app to visualize data and predictions.
    ```bash
    streamlit run app.py
    ```

## Pipeline Architecture

1.  **Data Collection**: Loads data from local CSV or fetches from Yahoo Finance API.
2.  **Preprocessing**: Handles missing values, converts data types, and manages outliers.
3.  **Feature Engineering**: Calculates returns, volatility metrics (Historical, Parkinson, etc.), and technical indicators (RSI, MACD, Bollinger Bands).
4.  **Model Training**: Trains Random Forest and XGBoost regression models to predict future volatility.
5.  **Evaluation**: Evaluates models using RMSE, MAE, and R² score; generates performance plots.

## Results Summary
*   **Models Trained**: Random Forest, XGBoost.
*   **Best Performing Model**: [Check results/model_comparison.csv]
*   **Key Features**: Volatility lags, Moving Averages of absolute returns.

## Future Improvements
*   Hyperparameter tuning using GridSearch or Optuna.
*   Deep Learning models (LSTM/GRU) for sequence modeling.
*   Real-time data integration.
  - Feature importance analysis
  - Model comparison

## 📁 Project Structure

```
crypto/
├── data/                          # Data storage
│   ├── all_crypto_data.csv       # Raw collected data
│   ├── preprocessed_crypto_data.csv
│   └── features_crypto_data.csv  # Feature-engineered data
├── models/                        # Trained models
│   ├── random_forest_model.pkl
│   ├── xgboost_model.pkl
│   └── lstm_model.h5
├── results/                       # Evaluation results
│   ├── model_comparison.csv
│   ├── *_predictions.png
│   ├── *_scatter.png
│   ├── *_residuals.png
│   └── *_importance.png
├── src/                          # Source code
│   ├── data_collection.py        # Data fetching module
│   ├── data_preprocessing.py     # Preprocessing pipeline
│   ├── feature_engineering.py    # Feature creation
│   ├── model_training.py         # Model training
│   └── evaluation.py             # Model evaluation
├── notebooks/                     # Jupyter notebooks
│   └── crypto_volatility_analysis.ipynb
├── main.py                       # Main pipeline
├── requirements.txt              # Dependencies
└── README.md                     # Documentation
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone or navigate to the project directory**:
   ```bash
   cd c:\crypto
   ```

2. **Install required packages**:
   ```bash
   pip install -r requirements.txt
   ```

### Quick Start

Run the complete pipeline with default settings:

```bash
python main.py
```

This will:
1. Collect 2 years of data for BTC, ETH, BNB, XRP, and ADA
2. Preprocess the data
3. Engineer features
4. Train Random Forest and XGBoost models
5. Generate evaluation reports and visualizations

## 💻 Usage

### Command Line Options

```bash
# Custom cryptocurrencies
python main.py --tickers BTC-USD ETH-USD SOL-USD

# Different time period (1 year)
python main.py --days 365

# Skip data collection (use existing data)
python main.py --skip-collection

# Train specific models
python main.py --models rf xgb        # Random Forest and XGBoost only
python main.py --models rf xgb lstm   # All three models

# Combine options
python main.py --tickers BTC-USD ETH-USD --days 365 --models rf xgb
```

### Individual Module Usage

**Data Collection**:
```bash
python src/data_collection.py
```

**Preprocessing**:
```bash
python src/data_preprocessing.py
```

**Feature Engineering**:
```bash
python src/feature_engineering.py
```

**Model Training**:
```bash
python src/model_training.py
```

**Evaluation**:
```bash
python src/evaluation.py
```

### Python API

```python
from main import CryptoVolatilityPipeline

# Initialize pipeline
pipeline = CryptoVolatilityPipeline()

# Run full pipeline
pipeline.run_full_pipeline(
    tickers=['BTC-USD', 'ETH-USD'],
    days_back=365,
    train_rf=True,
    train_xgb=True,
    train_lstm=False
)
```

## 📊 Features Engineered

### Volatility Metrics
- Historical volatility (multiple windows: 5, 10, 20, 30 days)
- Realized volatility
- Parkinson volatility (high-low range based)
- Moving average of absolute returns

### Technical Indicators
- **Momentum**: RSI, Stochastic Oscillator
- **Trend**: SMA, EMA, MACD
- **Volatility**: Bollinger Bands, Average True Range (ATR)

### Price Features
- High-Low range
- Open-Close range
- Price position in daily range
- Distance metrics (High-Close, Low-Close)

### Volume Features
- Volume moving averages
- Volume ratios
- Volume standard deviation
- Volume change

### Time Features
- Day of week/month (with cyclical encoding)
- Month, Quarter, Year
- Sine/cosine transformations for cyclical patterns

### Lag Features
- Lagged values of key metrics (1, 2, 3, 5 days)
- Lagged close prices
- Lagged volumes
- Lagged volatility

## 📈 Model Performance

Models are evaluated using:
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **R²** (R-squared score)
- **MAPE** (Mean Absolute Percentage Error)

Results are saved in `results/model_comparison.csv` and visualized through multiple plots.

## 📉 Visualizations

The pipeline generates:
- **Prediction Plots**: Actual vs Predicted volatility
- **Scatter Plots**: Perfect prediction vs actual predictions
- **Residual Analysis**: Residual plots, distributions, Q-Q plots
- **Feature Importance**: Top contributing features
- **Price History**: Historical price trends
- **Volatility Distribution**: Target variable analysis

## 🔧 Configuration

### Modify Data Collection
Edit `src/data_collection.py` to:
- Change default cryptocurrencies
- Adjust time periods
- Modify data intervals (1h, 1d, 1wk)

### Tune Model Parameters
Edit `src/model_training.py` to:
- Adjust Random Forest parameters (n_estimators, max_depth)
- Tune XGBoost hyperparameters (learning_rate, max_depth)
- Modify LSTM architecture (layers, units, dropout)

### Customize Features
Edit `src/feature_engineering.py` to:
- Add new technical indicators
- Adjust window sizes
- Create custom features

## 📝 Example Output

```
CRYPTOCURRENCY VOLATILITY PREDICTION PIPELINE
======================================================================

Configuration:
  Cryptocurrencies: BTC-USD, ETH-USD, BNB-USD, XRP-USD, ADA-USD
  Historical data: 730 days
  Models to train: Random Forest, XGBoost

STEP 1: DATA COLLECTION
======================================================================
Fetching BTC-USD data from 2023-11-29 to 2025-11-29...
Successfully fetched 731 records for BTC-USD
...

Random Forest Results:
  Train RMSE: 0.001234
  Test RMSE:  0.002345
  Train MAE:  0.000987
  Test MAE:   0.001876
  Train R²:   0.9234
  Test R²:    0.8567

PIPELINE COMPLETED SUCCESSFULLY!
```

## 🛠️ Troubleshooting

### Common Issues

1. **Import errors**: Ensure all packages are installed
   ```bash
   pip install -r requirements.txt
   ```

2. **Data collection fails**: Check internet connection and ticker symbols

3. **Memory issues with LSTM**: Reduce `lookback` parameter or use smaller dataset

4. **Missing data warnings**: Normal for initial lag features

## 🔮 Future Enhancements

- [ ] Add more cryptocurrencies
- [ ] Implement sentiment analysis from social media
- [ ] Add real-time prediction API
- [ ] Implement ensemble methods
- [ ] Add more sophisticated deep learning models (GRU, Transformers)
- [ ] Create web dashboard for visualization
- [ ] Add backtesting framework

## 📚 Dependencies

- pandas: Data manipulation
- numpy: Numerical computing
- scikit-learn: Machine learning models
- xgboost: Gradient boosting
- tensorflow: Deep learning
- yfinance: Financial data
- matplotlib/seaborn: Visualization
- ta: Technical analysis indicators

## 👥 Contributing

This is an educational project. Feel free to:
- Add new features
- Improve model performance
- Enhance visualizations
- Fix bugs
- Add documentation

## 📄 License

This project is for educational purposes.

## ⚠️ Disclaimer

This project is for educational and research purposes only. It should not be used as the sole basis for making investment decisions. Cryptocurrency trading carries significant risks. Always conduct thorough research and consult with financial professionals before making investment decisions.

## 📧 Contact

For questions or suggestions, please open an issue in the repository.

---

**Happy Predicting! 📈🚀**
