"""
Feature Engineering Module for Cryptocurrency Volatility Prediction
Creates volatility indicators, technical indicators, and time-based features
"""

import pandas as pd
import numpy as np
from ta import add_all_ta_features
from ta.volatility import BollingerBands, AverageTrueRange, KeltnerChannel
from ta.trend import SMAIndicator, EMAIndicator, MACD
from ta.momentum import RSIIndicator, StochasticOscillator
import warnings
warnings.filterwarnings('ignore')


class VolatilityFeatureEngineering:
    """
    Creates features for volatility prediction
    """
    
    def __init__(self):
        """
        Initialize feature engineer
        """
        self.feature_names = []
    
    def calculate_returns(self, data, price_column='close', periods=[1, 3, 7, 14, 30]):
        """
        Calculate returns over different periods
        
        Args:
            data: DataFrame
            price_column: Column name for price
            periods: List of periods for return calculation
            
        Returns:
            DataFrame with return features
        """
        data_features = data.copy()
        
        for period in periods:
            # Simple returns
            data_features[f'return_{period}d'] = data_features.groupby('ticker')[price_column].pct_change(period)
            
            # Log returns
            data_features[f'log_return_{period}d'] = data_features.groupby('ticker')[price_column].transform(
                lambda x: np.log(x / x.shift(period))
            )
        
        print(f"Calculated returns for periods: {periods}")
        return data_features
    
    def calculate_volatility_metrics(self, data, price_column='close', windows=[5, 10, 20, 30, 60]):
        """
        Calculate various volatility metrics
        
        Args:
            data: DataFrame
            price_column: Column name for price
            windows: List of window sizes for volatility calculation
            
        Returns:
            DataFrame with volatility features
        """
        data_features = data.copy()
        
        # Calculate returns first
        data_features['returns'] = data_features.groupby('ticker')[price_column].pct_change()
        
        for window in windows:
            # Historical volatility (standard deviation of returns)
            data_features[f'volatility_{window}d'] = (
                data_features.groupby('ticker')['returns']
                .rolling(window=window)
                .std()
                .reset_index(0, drop=True)
            )
            
            # Realized volatility (sum of squared returns)
            data_features[f'realized_vol_{window}d'] = (
                data_features.groupby('ticker')['returns']
                .rolling(window=window)
                .apply(lambda x: np.sqrt(np.sum(x**2)))
                .reset_index(0, drop=True)
            )
            
            # Parkinson volatility (high-low range)
            if 'high' in data_features.columns and 'low' in data_features.columns:
                data_features[f'parkinson_vol_{window}d'] = (
                    data_features.groupby('ticker').apply(
                        lambda x: (
                            np.log(x['high'] / x['low'])**2 / (4 * np.log(2))
                        ).rolling(window=window).mean()
                    ).reset_index(0, drop=True)
                )
            
            # Moving average of absolute returns
            data_features[f'ma_abs_return_{window}d'] = (
                data_features.groupby('ticker')['returns']
                .apply(lambda x: x.abs().rolling(window=window).mean())
                .reset_index(0, drop=True)
            )
        
        print(f"Calculated volatility metrics for windows: {windows}")
        return data_features
    
    def calculate_volatility_target(self, data, window=20, method='std'):
        """
        Calculate target volatility for prediction
        
        Args:
            data: DataFrame
            window: Window size for future volatility
            method: Method for volatility calculation ('std', 'realized', 'range')
            
        Returns:
            DataFrame with target volatility
        """
        data_features = data.copy()
        
        # Ensure we have returns
        if 'returns' not in data_features.columns:
            data_features['returns'] = data_features.groupby('ticker')['close'].pct_change()
        
        if method == 'std':
            # Future volatility (standard deviation)
            data_features['target_volatility'] = (
                data_features.groupby('ticker')['returns']
                .rolling(window=window)
                .std()
                .shift(-window)
                .reset_index(0, drop=True)
            )
        elif method == 'realized':
            # Future realized volatility
            data_features['target_volatility'] = (
                data_features.groupby('ticker')['returns']
                .rolling(window=window)
                .apply(lambda x: np.sqrt(np.sum(x**2)))
                .shift(-window)
                .reset_index(0, drop=True)
            )
        elif method == 'range':
            # High-low range based
            data_features['target_volatility'] = (
                data_features.groupby('ticker').apply(
                    lambda x: (
                        (x['high'] - x['low']) / x['close']
                    ).rolling(window=window).mean().shift(-window)
                ).reset_index(0, drop=True)
            )
        
        # Create volatility classes (Low, Medium, High)
        data_features['volatility_class'] = pd.cut(
            data_features['target_volatility'],
            bins=3,
            labels=['Low', 'Medium', 'High']
        )
        
        print(f"Calculated target volatility using {method} method with {window}-day window")
        return data_features
    
    def calculate_technical_indicators(self, data):
        """
        Calculate technical indicators
        
        Args:
            data: DataFrame with OHLCV data
            
        Returns:
            DataFrame with technical indicators
        """
        data_features = data.copy()
        
        # Process each ticker separately
        ticker_dfs = []
        
        for ticker in data_features['ticker'].unique():
            ticker_data = data_features[data_features['ticker'] == ticker].copy()
            
            # RSI
            rsi = RSIIndicator(close=ticker_data['close'], window=14)
            ticker_data['rsi'] = rsi.rsi()
            
            # MACD
            macd = MACD(close=ticker_data['close'])
            ticker_data['macd'] = macd.macd()
            ticker_data['macd_signal'] = macd.macd_signal()
            ticker_data['macd_diff'] = macd.macd_diff()
            
            # Bollinger Bands
            bb = BollingerBands(close=ticker_data['close'], window=20, window_dev=2)
            ticker_data['bb_high'] = bb.bollinger_hband()
            ticker_data['bb_low'] = bb.bollinger_lband()
            ticker_data['bb_mid'] = bb.bollinger_mavg()
            ticker_data['bb_width'] = bb.bollinger_wband()
            ticker_data['bb_pband'] = bb.bollinger_pband()
            
            # Average True Range (ATR)
            atr = AverageTrueRange(
                high=ticker_data['high'],
                low=ticker_data['low'],
                close=ticker_data['close'],
                window=14
            )
            ticker_data['atr'] = atr.average_true_range()
            
            # Moving Averages
            ticker_data['sma_10'] = SMAIndicator(close=ticker_data['close'], window=10).sma_indicator()
            ticker_data['sma_20'] = SMAIndicator(close=ticker_data['close'], window=20).sma_indicator()
            ticker_data['sma_50'] = SMAIndicator(close=ticker_data['close'], window=50).sma_indicator()
            ticker_data['ema_10'] = EMAIndicator(close=ticker_data['close'], window=10).ema_indicator()
            ticker_data['ema_20'] = EMAIndicator(close=ticker_data['close'], window=20).ema_indicator()
            
            # Stochastic Oscillator
            stoch = StochasticOscillator(
                high=ticker_data['high'],
                low=ticker_data['low'],
                close=ticker_data['close'],
                window=14,
                smooth_window=3
            )
            ticker_data['stoch_k'] = stoch.stoch()
            ticker_data['stoch_d'] = stoch.stoch_signal()
            
            ticker_dfs.append(ticker_data)
        
        data_features = pd.concat(ticker_dfs, ignore_index=True)
        print("Calculated technical indicators (RSI, MACD, BB, ATR, MA, Stochastic)")
        return data_features
    
    def calculate_price_features(self, data):
        """
        Calculate price-based features
        
        Args:
            data: DataFrame
            
        Returns:
            DataFrame with price features
        """
        data_features = data.copy()
        
        # High-Low range
        data_features['hl_range'] = (data_features['high'] - data_features['low']) / data_features['close']
        
        # Open-Close range
        data_features['oc_range'] = (data_features['close'] - data_features['open']) / data_features['open']
        
        # High-Close distance
        data_features['hc_distance'] = (data_features['high'] - data_features['close']) / data_features['close']
        
        # Low-Close distance
        data_features['lc_distance'] = (data_features['close'] - data_features['low']) / data_features['close']
        
        # Price position in daily range
        data_features['price_position'] = (
            (data_features['close'] - data_features['low']) / 
            (data_features['high'] - data_features['low'] + 1e-10)
        )
        
        print("Calculated price-based features")
        return data_features
    
    def calculate_volume_features(self, data, windows=[5, 10, 20]):
        """
        Calculate volume-based features
        
        Args:
            data: DataFrame
            windows: List of window sizes
            
        Returns:
            DataFrame with volume features
        """
        data_features = data.copy()
        
        for window in windows:
            # Volume moving average
            data_features[f'volume_ma_{window}d'] = (
                data_features.groupby('ticker')['volume']
                .rolling(window=window)
                .mean()
                .reset_index(0, drop=True)
            )
            
            # Volume ratio (current vs average)
            data_features[f'volume_ratio_{window}d'] = (
                data_features['volume'] / 
                (data_features[f'volume_ma_{window}d'] + 1e-10)
            )
            
            # Volume standard deviation
            data_features[f'volume_std_{window}d'] = (
                data_features.groupby('ticker')['volume']
                .rolling(window=window)
                .std()
                .reset_index(0, drop=True)
            )
        
        # Volume change
        data_features['volume_change'] = data_features.groupby('ticker')['volume'].pct_change()
        
        print(f"Calculated volume features for windows: {windows}")
        return data_features
    
    def calculate_time_features(self, data, date_column='date'):
        """
        Calculate time-based features
        
        Args:
            data: DataFrame
            date_column: Name of date column
            
        Returns:
            DataFrame with time features
        """
        data_features = data.copy()
        
        # Ensure datetime type
        data_features[date_column] = pd.to_datetime(data_features[date_column])
        
        # Extract time components
        data_features['day_of_week'] = data_features[date_column].dt.dayofweek
        data_features['day_of_month'] = data_features[date_column].dt.day
        data_features['month'] = data_features[date_column].dt.month
        data_features['quarter'] = data_features[date_column].dt.quarter
        data_features['year'] = data_features[date_column].dt.year
        
        # Cyclical encoding for day of week and month
        data_features['day_of_week_sin'] = np.sin(2 * np.pi * data_features['day_of_week'] / 7)
        data_features['day_of_week_cos'] = np.cos(2 * np.pi * data_features['day_of_week'] / 7)
        data_features['month_sin'] = np.sin(2 * np.pi * data_features['month'] / 12)
        data_features['month_cos'] = np.cos(2 * np.pi * data_features['month'] / 12)
        
        print("Calculated time-based features")
        return data_features
    
    def create_lag_features(self, data, columns, lags=[1, 2, 3, 5, 7]):
        """
        Create lag features
        
        Args:
            data: DataFrame
            columns: List of columns to create lags for
            lags: List of lag periods
            
        Returns:
            DataFrame with lag features
        """
        data_features = data.copy()
        
        for col in columns:
            if col in data_features.columns:
                for lag in lags:
                    data_features[f'{col}_lag_{lag}'] = (
                        data_features.groupby('ticker')[col].shift(lag)
                    )
        
        print(f"Created lag features for columns: {columns}")
        return data_features
    
    def get_feature_list(self, data, exclude_cols=['date', 'ticker', 'target_volatility', 'volatility_class']):
        """
        Get list of feature columns
        
        Args:
            data: DataFrame
            exclude_cols: Columns to exclude
            
        Returns:
            List of feature columns
        """
        feature_cols = [col for col in data.columns if col not in exclude_cols]
        print(f"\nTotal features: {len(feature_cols)}")
        return feature_cols


def main():
    """
    Main function to demonstrate feature engineering
    """
    # Load preprocessed data
    data = pd.read_csv('data/preprocessed_crypto_data.csv')
    print(f"Loaded {len(data)} records")
    
    # Initialize feature engineer
    feature_eng = VolatilityFeatureEngineering()
    
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)
    
    # Calculate returns
    print("\n1. Calculating returns...")
    data = feature_eng.calculate_returns(data, price_column='close', periods=[1, 3, 7, 14, 30])
    
    # Calculate volatility metrics
    print("\n2. Calculating volatility metrics...")
    data = feature_eng.calculate_volatility_metrics(data, price_column='close', windows=[5, 10, 20, 30])
    
    # Calculate target volatility
    print("\n3. Calculating target volatility...")
    data = feature_eng.calculate_volatility_target(data, window=20, method='std')
    
    # Calculate technical indicators
    print("\n4. Calculating technical indicators...")
    data = feature_eng.calculate_technical_indicators(data)
    
    # Calculate price features
    print("\n5. Calculating price features...")
    data = feature_eng.calculate_price_features(data)
    
    # Calculate volume features
    print("\n6. Calculating volume features...")
    data = feature_eng.calculate_volume_features(data, windows=[5, 10, 20])
    
    # Calculate time features
    print("\n7. Calculating time features...")
    data = feature_eng.calculate_time_features(data, date_column='date')
    
    # Create lag features for key metrics
    print("\n8. Creating lag features...")
    lag_columns = ['close', 'volume', 'volatility_20d']
    data = feature_eng.create_lag_features(data, lag_columns, lags=[1, 2, 3, 5])
    
    # Remove rows with NaN (due to calculations)
    print("\n9. Removing rows with NaN values...")
    initial_rows = len(data)
    data = data.dropna()
    print(f"Removed {initial_rows - len(data)} rows with NaN values")
    
    # Get feature list
    print("\n" + "=" * 60)
    feature_cols = feature_eng.get_feature_list(data)
    
    # Save engineered features
    output_path = 'data/features_crypto_data.csv'
    data.to_csv(output_path, index=False)
    print(f"\nFeature-engineered data saved to {output_path}")
    
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPLETE")
    print("=" * 60)
    print(f"Final shape: {data.shape}")
    print(f"Target volatility distribution:")
    print(data['volatility_class'].value_counts())


if __name__ == "__main__":
    main()
