"""
Model Training Module for Cryptocurrency Volatility Prediction
Implements multiple ML models: Random Forest, XGBoost, and LSTM
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, TimeSeriesSplit, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import xgboost as xgb
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


class VolatilityPredictor:
    """
    Train and evaluate volatility prediction models
    """
    
    def __init__(self, model_dir='models'):
        """
        Initialize the predictor
        
        Args:
            model_dir: Directory to save trained models
        """
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.models = {}
        self.scaler = None
        
    def prepare_data(self, data, target_col='target_volatility', 
                     exclude_cols=['date', 'ticker', 'volatility_class'], 
                     test_size=0.2, random_state=42):
        """
        Prepare data for training
        
        Args:
            data: DataFrame with features
            target_col: Target column name
            exclude_cols: Columns to exclude from features
            test_size: Proportion of test set
            random_state: Random seed
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test, feature_names)
        """
        # Remove rows with NaN in target
        data_clean = data.dropna(subset=[target_col])
        
        # Get feature columns
        feature_cols = [col for col in data_clean.columns 
                       if col not in exclude_cols and col != target_col]
        
        # Remove columns with NaN
        feature_cols = [col for col in feature_cols 
                       if data_clean[col].notna().all()]
        
        X = data_clean[feature_cols]
        y = data_clean[target_col]
        
        # Split data (time-series aware)
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        print(f"\nData preparation complete:")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Test samples: {len(X_test)}")
        print(f"  Number of features: {len(feature_cols)}")
        
        return X_train, X_test, y_train, y_test, feature_cols
    
    def train_random_forest(self, X_train, y_train, X_test, y_test, **kwargs):
        """
        Train Random Forest model
        
        Args:
            X_train, y_train: Training data
            X_test, y_test: Test data
            **kwargs: Additional parameters for RandomForestRegressor
            
        Returns:
            Trained model
        """
        print("\n" + "=" * 60)
        print("TRAINING RANDOM FOREST MODEL")
        print("=" * 60)
        
        # Default parameters
        params = {
            'n_estimators': 200,
            'max_depth': 20,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'max_features': 'sqrt',
            'random_state': 42,
            'n_jobs': -1,
            'verbose': 1
        }
        params.update(kwargs)
        
        # Train model
        print("Training Random Forest...")
        rf_model = RandomForestRegressor(**params)
        rf_model.fit(X_train, y_train)
        
        # Predictions
        y_train_pred = rf_model.predict(X_train)
        y_test_pred = rf_model.predict(X_test)
        
        # Metrics
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        train_mae = mean_absolute_error(y_train, y_train_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        
        print(f"\nRandom Forest Results:")
        print(f"  Train RMSE: {train_rmse:.6f}")
        print(f"  Test RMSE:  {test_rmse:.6f}")
        print(f"  Train MAE:  {train_mae:.6f}")
        print(f"  Test MAE:   {test_mae:.6f}")
        print(f"  Train R²:   {train_r2:.4f}")
        print(f"  Test R²:    {test_r2:.4f}")
        
        # Save model
        model_path = os.path.join(self.model_dir, 'random_forest_model.pkl')
        joblib.dump(rf_model, model_path)
        print(f"\nModel saved to {model_path}")
        
        self.models['random_forest'] = rf_model
        return rf_model
    
    def train_xgboost(self, X_train, y_train, X_test, y_test, **kwargs):
        """
        Train XGBoost model
        
        Args:
            X_train, y_train: Training data
            X_test, y_test: Test data
            **kwargs: Additional parameters for XGBRegressor
            
        Returns:
            Trained model
        """
        print("\n" + "=" * 60)
        print("TRAINING XGBOOST MODEL")
        print("=" * 60)
        
        # Default parameters
        params = {
            'n_estimators': 200,
            'max_depth': 8,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 3,
            'gamma': 0.1,
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': 1
        }
        params.update(kwargs)
        
        # Train model
        print("Training XGBoost...")
        xgb_model = xgb.XGBRegressor(**params)
        xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_test, y_test)],
            verbose=50
        )
        
        # Predictions
        y_train_pred = xgb_model.predict(X_train)
        y_test_pred = xgb_model.predict(X_test)
        
        # Metrics
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        train_mae = mean_absolute_error(y_train, y_train_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        
        print(f"\nXGBoost Results:")
        print(f"  Train RMSE: {train_rmse:.6f}")
        print(f"  Test RMSE:  {test_rmse:.6f}")
        print(f"  Train MAE:  {train_mae:.6f}")
        print(f"  Test MAE:   {test_mae:.6f}")
        print(f"  Train R²:   {train_r2:.4f}")
        print(f"  Test R²:    {test_r2:.4f}")
        
        # Save model
        model_path = os.path.join(self.model_dir, 'xgboost_model.pkl')
        joblib.dump(xgb_model, model_path)
        print(f"\nModel saved to {model_path}")
        
        self.models['xgboost'] = xgb_model
        return xgb_model
    
    def prepare_lstm_data(self, X, y, lookback=30):
        """
        Prepare data for LSTM model (3D format)
        
        Args:
            X: Feature DataFrame
            y: Target series
            lookback: Number of time steps to look back
            
        Returns:
            Tuple of (X_lstm, y_lstm)
        """
        X_lstm = []
        y_lstm = []
        
        X_values = X.values
        y_values = y.values
        
        for i in range(lookback, len(X_values)):
            X_lstm.append(X_values[i-lookback:i])
            y_lstm.append(y_values[i])
        
        return np.array(X_lstm), np.array(y_lstm)
    
    def build_lstm_model(self, input_shape, layers=[64, 32], dropout=0.2):
        """
        Build LSTM model architecture
        
        Args:
            input_shape: Shape of input (timesteps, features)
            layers: List of LSTM layer sizes
            dropout: Dropout rate
            
        Returns:
            Compiled Keras model
        """
        model = Sequential([
            Input(shape=input_shape)
        ])
        
        # Add LSTM layers
        for i, units in enumerate(layers):
            return_sequences = i < len(layers) - 1
            model.add(LSTM(units, return_sequences=return_sequences))
            model.add(Dropout(dropout))
        
        # Output layer
        model.add(Dense(1))
        
        # Compile model
        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def train_lstm(self, X_train, y_train, X_test, y_test, 
                   lookback=30, epochs=50, batch_size=32, **kwargs):
        """
        Train LSTM model
        
        Args:
            X_train, y_train: Training data
            X_test, y_test: Test data
            lookback: Number of time steps
            epochs: Number of training epochs
            batch_size: Batch size
            **kwargs: Additional parameters
            
        Returns:
            Trained model
        """
        print("\n" + "=" * 60)
        print("TRAINING LSTM MODEL")
        print("=" * 60)
        
        # Prepare 3D data
        print(f"Preparing LSTM data with lookback={lookback}...")
        X_train_lstm, y_train_lstm = self.prepare_lstm_data(X_train, y_train, lookback)
        X_test_lstm, y_test_lstm = self.prepare_lstm_data(X_test, y_test, lookback)
        
        print(f"LSTM data shape:")
        print(f"  X_train: {X_train_lstm.shape}")
        print(f"  y_train: {y_train_lstm.shape}")
        print(f"  X_test:  {X_test_lstm.shape}")
        print(f"  y_test:  {y_test_lstm.shape}")
        
        # Build model
        input_shape = (X_train_lstm.shape[1], X_train_lstm.shape[2])
        lstm_model = self.build_lstm_model(input_shape, layers=[64, 32], dropout=0.2)
        
        print("\nLSTM Model Architecture:")
        lstm_model.summary()
        
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.00001),
            ModelCheckpoint(
                os.path.join(self.model_dir, 'lstm_model.h5'),
                monitor='val_loss',
                save_best_only=True
            )
        ]
        
        # Train model
        print("\nTraining LSTM...")
        history = lstm_model.fit(
            X_train_lstm, y_train_lstm,
            validation_data=(X_test_lstm, y_test_lstm),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Predictions
        y_train_pred = lstm_model.predict(X_train_lstm, verbose=0).flatten()
        y_test_pred = lstm_model.predict(X_test_lstm, verbose=0).flatten()
        
        # Metrics
        train_rmse = np.sqrt(mean_squared_error(y_train_lstm, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test_lstm, y_test_pred))
        train_mae = mean_absolute_error(y_train_lstm, y_train_pred)
        test_mae = mean_absolute_error(y_test_lstm, y_test_pred)
        train_r2 = r2_score(y_train_lstm, y_train_pred)
        test_r2 = r2_score(y_test_lstm, y_test_pred)
        
        print(f"\nLSTM Results:")
        print(f"  Train RMSE: {train_rmse:.6f}")
        print(f"  Test RMSE:  {test_rmse:.6f}")
        print(f"  Train MAE:  {train_mae:.6f}")
        print(f"  Test MAE:   {test_mae:.6f}")
        print(f"  Train R²:   {train_r2:.4f}")
        print(f"  Test R²:    {test_r2:.4f}")
        
        print(f"\nModel saved to {os.path.join(self.model_dir, 'lstm_model.h5')}")
        
        self.models['lstm'] = lstm_model
        return lstm_model, history
    
    def get_feature_importance(self, model, feature_names, top_n=20):
        """
        Get feature importance from tree-based models
        
        Args:
            model: Trained model
            feature_names: List of feature names
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importance
        """
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print(f"\nTop {top_n} Important Features:")
            print(importance_df.head(top_n).to_string(index=False))
            
            return importance_df
        else:
            print("Model does not support feature importance")
            return None


def main():
    """
    Main function to demonstrate model training
    """
    # Load feature-engineered data
    data = pd.read_csv('data/features_crypto_data.csv')
    print(f"Loaded {len(data)} records with {data.shape[1]} columns")
    
    # Initialize predictor
    predictor = VolatilityPredictor(model_dir='models')
    
    # Prepare data
    print("\n" + "=" * 60)
    print("PREPARING DATA")
    print("=" * 60)
    
    X_train, X_test, y_train, y_test, feature_names = predictor.prepare_data(
        data, 
        target_col='target_volatility',
        exclude_cols=['date', 'ticker', 'volatility_class'],
        test_size=0.2
    )
    
    # Train Random Forest
    rf_model = predictor.train_random_forest(X_train, y_train, X_test, y_test)
    rf_importance = predictor.get_feature_importance(rf_model, feature_names, top_n=20)
    
    # Train XGBoost
    xgb_model = predictor.train_xgboost(X_train, y_train, X_test, y_test)
    xgb_importance = predictor.get_feature_importance(xgb_model, feature_names, top_n=20)
    
    # Train LSTM
    lstm_model, lstm_history = predictor.train_lstm(
        X_train, y_train, X_test, y_test,
        lookback=30,
        epochs=50,
        batch_size=32
    )
    
    print("\n" + "=" * 60)
    print("MODEL TRAINING COMPLETE")
    print("=" * 60)
    print(f"Models saved in '{predictor.model_dir}' directory")


if __name__ == "__main__":
    main()
