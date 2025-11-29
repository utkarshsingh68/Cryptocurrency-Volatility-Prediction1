"""
Main Pipeline for Cryptocurrency Volatility Prediction
Orchestrates the entire workflow from data collection to model evaluation
"""

import os
import sys
import argparse
import warnings
import numpy as np
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import DATA_CONFIG
from src.data_collection import CryptoDataCollector
from src.data_preprocessing import CryptoDataPreprocessor
from src.feature_engineering import VolatilityFeatureEngineering
from src.model_training import VolatilityPredictor
from src.evaluation import ModelEvaluator


class CryptoVolatilityPipeline:
    """
    End-to-end pipeline for cryptocurrency volatility prediction
    """
    
    def __init__(self):
        """
        Initialize pipeline component
        """
        self.collector = CryptoDataCollector(data_dir='data')
        self.preprocessor = CryptoDataPreprocessor(scaler_type='standard')
        self.feature_engineer = VolatilityFeatureEngineering()
        self.predictor = VolatilityPredictor(model_dir='models')
        self.evaluator = ModelEvaluator(results_dir='results')
        
    def run_data_collection(self, tickers, days_back=730):
        """
        Step 1: Collect cryptocurrency data
        
        Args:
            tickers: List of cryptocurrency tickers
            days_back: Number of days of historical data
        """
        print("\n" + "=" * 70)
        print("STEP 1: DATA COLLECTION")
        print("=" * 70)
        
        # Check if we should use local data
        if DATA_CONFIG.get('use_local_data', False):
            local_path = DATA_CONFIG.get('local_data_path', 'data/user_crypto_data.csv')
            print(f"\nLoading local data from {local_path}")
            
            try:
                combined_data = self.collector.load_local_data(local_path)
                self.collector.save_data(combined_data, 'all_crypto_data.csv')
                print(f"\nData loading complete! Total records: {len(combined_data)}")
                return combined_data
            except Exception as e:
                print(f"Error loading local data: {e}")
                print("Falling back to API data collection...")
        
        start_date, end_date = self.collector.get_date_range(days_back=days_back)
        print(f"\nCollecting data from {start_date} to {end_date}")
        print(f"Cryptocurrencies: {', '.join(tickers)}")
        
        # Fetch data
        all_data = self.collector.fetch_multiple_cryptos(
            tickers, start_date, end_date, interval='1d'
        )
        
        # Save data
        if all_data:
            import pandas as pd
            combined_data = pd.concat(all_data.values(), ignore_index=True)
            self.collector.save_data(combined_data, 'all_crypto_data.csv')
            print(f"\nData collection complete! Total records: {len(combined_data)}")
            return combined_data
        else:
            raise Exception("Data collection failed!")
    
    def run_preprocessing(self):
        """
        Step 2: Preprocess data
        """
        print("\n" + "=" * 70)
        print("STEP 2: DATA PREPROCESSING")
        print("=" * 70)
        
        # Load data
        data = self.preprocessor.load_data('data/all_crypto_data.csv')
        
        # Check missing values
        self.preprocessor.check_missing_values(data)
        
        # Handle missing values
        data = self.preprocessor.handle_missing_values(data, method='forward_fill')
        
        # Prepare datetime features
        data = self.preprocessor.prepare_datetime_features(data, date_column='date')
        
        # Detect and handle outliers
        numeric_cols = ['open', 'high', 'low', 'close', 'volume']
        self.preprocessor.detect_outliers(data, numeric_cols, method='iqr', threshold=3.0)
        data = self.preprocessor.handle_outliers(data, numeric_cols, method='clip', threshold=3.0)
        
        # Save preprocessed data
        output_path = 'data/preprocessed_crypto_data.csv'
        data.to_csv(output_path, index=False)
        print(f"\nPreprocessing complete! Data saved to {output_path}")
        
        return data
    
    def run_feature_engineering(self):
        """
        Step 3: Feature engineering
        """
        print("\n" + "=" * 70)
        print("STEP 3: FEATURE ENGINEERING")
        print("=" * 70)
        
        # Load preprocessed data
        import pandas as pd
        data = pd.read_csv('data/preprocessed_crypto_data.csv')
        
        # Calculate returns
        data = self.feature_engineer.calculate_returns(data, periods=[1, 3, 7, 14, 30])
        
        # Calculate volatility metrics
        data = self.feature_engineer.calculate_volatility_metrics(data, windows=[5, 10, 20, 30])
        
        # Calculate target volatility
        data = self.feature_engineer.calculate_volatility_target(data, window=20, method='std')
        
        # Calculate technical indicators
        data = self.feature_engineer.calculate_technical_indicators(data)
        
        # Calculate price features
        data = self.feature_engineer.calculate_price_features(data)
        
        # Calculate volume features
        data = self.feature_engineer.calculate_volume_features(data, windows=[5, 10, 20])
        
        # Calculate time features
        data = self.feature_engineer.calculate_time_features(data)
        
        # Create lag features
        lag_columns = ['close', 'volume', 'volatility_20d']
        data = self.feature_engineer.create_lag_features(data, lag_columns, lags=[1, 2, 3, 5])
        
        # Handle infinite values
        data = data.replace([np.inf, -np.inf], np.nan)
        
        # Remove NaN values
        initial_rows = len(data)
        data = data.dropna()
        print(f"\nRemoved {initial_rows - len(data)} rows with NaN values")
        
        # Save feature-engineered data
        output_path = 'data/features_crypto_data.csv'
        data.to_csv(output_path, index=False)
        print(f"\nFeature engineering complete! Data saved to {output_path}")
        print(f"Final shape: {data.shape}")
        
        return data
    
    def run_model_training(self, train_rf=True, train_xgb=True, train_lstm=False):
        """
        Step 4: Model training
        
        Args:
            train_rf: Train Random Forest model
            train_xgb: Train XGBoost model
            train_lstm: Train LSTM model (takes longer)
        """
        print("\n" + "=" * 70)
        print("STEP 4: MODEL TRAINING")
        print("=" * 70)
        
        # Load feature data
        import pandas as pd
        data = pd.read_csv('data/features_crypto_data.csv')
        
        # Prepare data
        X_train, X_test, y_train, y_test, feature_names = self.predictor.prepare_data(
            data,
            target_col='target_volatility',
            exclude_cols=['date', 'ticker', 'volatility_class'],
            test_size=0.2
        )
        
        models = {}
        importance_dict = {}
        
        # Train Random Forest
        if train_rf:
            rf_model = self.predictor.train_random_forest(X_train, y_train, X_test, y_test)
            models['random_forest'] = rf_model
            importance_dict['Random Forest'] = self.predictor.get_feature_importance(
                rf_model, feature_names, top_n=20
            )
        
        # Train XGBoost
        if train_xgb:
            xgb_model = self.predictor.train_xgboost(X_train, y_train, X_test, y_test)
            models['xgboost'] = xgb_model
            importance_dict['XGBoost'] = self.predictor.get_feature_importance(
                xgb_model, feature_names, top_n=20
            )
        
        # Train LSTM
        if train_lstm:
            lstm_model, lstm_history = self.predictor.train_lstm(
                X_train, y_train, X_test, y_test,
                lookback=30, epochs=50, batch_size=32
            )
            models['lstm'] = lstm_model
        
        print("\n" + "=" * 70)
        print(f"Model training complete! Models saved to 'models' directory")
        print("=" * 70)
        
        return models, X_train, X_test, y_train, y_test, feature_names, importance_dict
    
    def run_evaluation(self, models, X_test, y_test, feature_names, importance_dict):
        """
        Step 5: Model evaluation
        
        Args:
            models: Dictionary of trained models
            X_test: Test features
            y_test: Test targets
            feature_names: List of feature names
            importance_dict: Dictionary of feature importance DataFrames
        """
        print("\n" + "=" * 70)
        print("STEP 5: MODEL EVALUATION")
        print("=" * 70)
        
        # Load data for visualization
        import pandas as pd
        data = pd.read_csv('data/features_crypto_data.csv')
        
        # Generate predictions
        predictions_dict = {}
        results_dict = {}
        
        for model_name, model in models.items():
            print(f"\nEvaluating {model_name}...")
            
            if model_name == 'lstm':
                # LSTM requires special handling
                from src.model_training import VolatilityPredictor
                predictor = VolatilityPredictor()
                X_test_lstm, y_test_lstm = predictor.prepare_lstm_data(X_test, y_test, lookback=30)
                y_pred = model.predict(X_test_lstm, verbose=0).flatten()
                y_true = y_test_lstm
            else:
                y_pred = model.predict(X_test)
                y_true = y_test.values
            
            predictions_dict[model_name.replace('_', ' ').title()] = (y_true, y_pred)
            
            # Calculate metrics
            metrics = self.evaluator.calculate_metrics(y_true, y_pred)
            results_dict[model_name.replace('_', ' ').title()] = metrics
            self.evaluator.print_metrics(metrics, model_name.replace('_', ' ').title())
        
        # Create comprehensive evaluation report
        self.evaluator.create_evaluation_report(data, predictions_dict, importance_dict)
        
        # Compare models
        self.evaluator.compare_models(results_dict)
        
        print("\n" + "=" * 70)
        print("Evaluation complete! Results saved to 'results' directory")
        print("=" * 70)
    
    def run_full_pipeline(self, tickers=None, days_back=730, 
                         train_rf=True, train_xgb=True, train_lstm=False,
                         skip_data_collection=False):
        """
        Run the complete pipeline
        
        Args:
            tickers: List of cryptocurrency tickers
            days_back: Number of days of historical data
            train_rf: Train Random Forest
            train_xgb: Train XGBoost
            train_lstm: Train LSTM
            skip_data_collection: Skip data collection if data exists
        """
        if tickers is None:
            tickers = ['BTC-USD', 'ETH-USD', 'BNB-USD', 'XRP-USD', 'ADA-USD']
        
        print("\n" + "=" * 70)
        print("CRYPTOCURRENCY VOLATILITY PREDICTION PIPELINE")
        print("=" * 70)
        print(f"\nConfiguration:")
        print(f"  Cryptocurrencies: {', '.join(tickers)}")
        print(f"  Historical data: {days_back} days")
        print(f"  Models to train: ", end="")
        models_to_train = []
        if train_rf: models_to_train.append("Random Forest")
        if train_xgb: models_to_train.append("XGBoost")
        if train_lstm: models_to_train.append("LSTM")
        print(", ".join(models_to_train))
        
        try:
            # Step 1: Data Collection
            if not skip_data_collection:
                self.run_data_collection(tickers, days_back)
            else:
                print("\nSkipping data collection (using existing data)")
            
            # Step 2: Preprocessing
            self.run_preprocessing()
            
            # Step 3: Feature Engineering
            self.run_feature_engineering()
            
            # Step 4: Model Training
            models, X_train, X_test, y_train, y_test, feature_names, importance_dict = \
                self.run_model_training(train_rf, train_xgb, train_lstm)
            
            # Step 5: Evaluation
            self.run_evaluation(models, X_test, y_test, feature_names, importance_dict)
            
            print("\n" + "=" * 70)
            print("PIPELINE COMPLETED SUCCESSFULLY!")
            print("=" * 70)
            print("\nOutput directories:")
            print("  data/     - Raw and processed data")
            print("  models/   - Trained models")
            print("  results/  - Evaluation metrics and visualizations")
            
        except Exception as e:
            print(f"\n\nERROR: Pipeline failed with error: {str(e)}")
            import traceback
            traceback.print_exc()


def main():
    """
    Main entry point with command-line arguments
    """
    parser = argparse.ArgumentParser(description='Cryptocurrency Volatility Prediction Pipeline')
    
    parser.add_argument('--tickers', nargs='+', 
                       default=['BTC-USD', 'ETH-USD', 'BNB-USD', 'XRP-USD', 'ADA-USD'],
                       help='Cryptocurrency tickers (e.g., BTC-USD ETH-USD)')
    
    parser.add_argument('--days', type=int, default=730,
                       help='Number of days of historical data (default: 730)')
    
    parser.add_argument('--skip-collection', action='store_true',
                       help='Skip data collection and use existing data')
    
    parser.add_argument('--models', nargs='+', 
                       default=['rf', 'xgb'],
                       choices=['rf', 'xgb', 'lstm'],
                       help='Models to train: rf (Random Forest), xgb (XGBoost), lstm (LSTM)')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = CryptoVolatilityPipeline()
    
    # Run pipeline
    pipeline.run_full_pipeline(
        tickers=args.tickers,
        days_back=args.days,
        train_rf='rf' in args.models,
        train_xgb='xgb' in args.models,
        train_lstm='lstm' in args.models,
        skip_data_collection=args.skip_collection
    )


if __name__ == "__main__":
    main()
