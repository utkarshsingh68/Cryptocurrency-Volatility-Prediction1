"""
Configuration file for Cryptocurrency Volatility Prediction
Modify these settings to customize the pipeline behavior
"""

# ==================== DATA COLLECTION ====================
DATA_CONFIG = {
    # List of cryptocurrency tickers to analyze
    'tickers': [
        'BTC-USD',   # Bitcoin
        'ETH-USD',   # Ethereum
        'BNB-USD',   # Binance Coin
        'XRP-USD',   # Ripple
        'ADA-USD',   # Cardano
        # Add more tickers here:
        # 'SOL-USD',  # Solana
        # 'DOGE-USD', # Dogecoin
        # 'MATIC-USD',# Polygon
    ],
    
    # Number of days of historical data to collect
    'days_back': 730,  # 2 years
    
    # Data interval ('1d' for daily, '1h' for hourly, '1wk' for weekly)
    'interval': '1d',
    
    # Local data configuration
    'use_local_data': True,
    'local_data_path': 'data/user_crypto_data.csv',
}

# ==================== PREPROCESSING ====================
PREPROCESSING_CONFIG = {
    # Method for handling missing values
    # Options: 'forward_fill', 'backward_fill', 'interpolate', 'drop'
    'missing_value_method': 'forward_fill',
    
    # Outlier detection method
    # Options: 'iqr', 'zscore'
    'outlier_method': 'iqr',
    
    # Outlier threshold (for IQR method, typically 1.5 or 3.0)
    'outlier_threshold': 3.0,
    
    # Outlier handling method
    # Options: 'clip', 'remove', 'transform'
    'outlier_handling': 'clip',
    
    # Scaler type for feature normalization
    # Options: 'standard', 'minmax', 'robust'
    'scaler_type': 'standard',
}

# ==================== FEATURE ENGINEERING ====================
FEATURE_CONFIG = {
    # Windows for return calculation (in days)
    'return_periods': [1, 3, 7, 14, 30],
    
    # Windows for volatility calculation (in days)
    'volatility_windows': [5, 10, 20, 30, 60],
    
    # Window for target volatility (future prediction window)
    'target_window': 20,
    
    # Target volatility calculation method
    # Options: 'std', 'realized', 'range'
    'target_method': 'std',
    
    # Windows for volume features
    'volume_windows': [5, 10, 20],
    
    # Lag periods for time series features
    'lag_periods': [1, 2, 3, 5, 7],
    
    # Columns to create lag features for
    'lag_columns': ['close', 'volume', 'volatility_20d'],
}

# ==================== MODEL TRAINING ====================
MODEL_CONFIG = {
    # Train/test split ratio
    'test_size': 0.2,
    
    # Random seed for reproducibility
    'random_state': 42,
    
    # Random Forest parameters
    'random_forest': {
        'n_estimators': 200,
        'max_depth': 20,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'max_features': 'sqrt',
        'n_jobs': -1,
    },
    
    # XGBoost parameters
    'xgboost': {
        'n_estimators': 200,
        'max_depth': 8,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_weight': 3,
        'gamma': 0.1,
        'n_jobs': -1,
    },
    
    # LSTM parameters
    'lstm': {
        'lookback': 30,           # Number of time steps to look back
        'layers': [64, 32],       # LSTM layer sizes
        'dropout': 0.2,           # Dropout rate
        'epochs': 50,             # Training epochs
        'batch_size': 32,         # Batch size
        'patience': 10,           # Early stopping patience
    },
}

# ==================== EVALUATION ====================
EVALUATION_CONFIG = {
    # Number of samples to plot in prediction visualizations
    'plot_samples': 500,
    
    # Top N features to show in importance plots
    'top_features': 20,
    
    # DPI for saved figures
    'figure_dpi': 300,
}

# ==================== DIRECTORIES ====================
DIRECTORY_CONFIG = {
    'data_dir': 'data',
    'models_dir': 'models',
    'results_dir': 'results',
    'notebooks_dir': 'notebooks',
}

# ==================== EXECUTION ====================
EXECUTION_CONFIG = {
    # Which models to train
    'train_random_forest': True,
    'train_xgboost': True,
    'train_lstm': False,  # Set to True to train LSTM (takes longer)
    
    # Skip data collection if data already exists
    'skip_data_collection': False,
    
    # Verbose output
    'verbose': True,
}
