"""
Data Preprocessing Module for Cryptocurrency Volatility Prediction
Handles data cleaning, missing values, outliers, and normalization
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
import warnings
warnings.filterwarnings('ignore')


class CryptoDataPreprocessor:
    """
    Preprocesses cryptocurrency data for volatility prediction
    """
    
    def __init__(self, scaler_type='standard'):
        """
        Initialize the preprocessor
        
        Args:
            scaler_type: Type of scaler ('standard', 'minmax', 'robust')
        """
        self.scaler_type = scaler_type
        self.scalers = {}
        
    def load_data(self, filepath):
        """
        Load data from CSV file
        
        Args:
            filepath: Path to CSV file
            
        Returns:
            DataFrame
        """
        try:
            data = pd.read_csv(filepath)
            print(f"Loaded {len(data)} records from {filepath}")
            return data
        except Exception as e:
            print(f"Error loading data: {str(e)}")
            return None
    
    def check_missing_values(self, data):
        """
        Check for missing values in the dataset
        
        Args:
            data: DataFrame
            
        Returns:
            DataFrame with missing value statistics
        """
        missing_stats = pd.DataFrame({
            'Column': data.columns,
            'Missing_Count': data.isnull().sum(),
            'Missing_Percentage': (data.isnull().sum() / len(data)) * 100
        })
        
        missing_stats = missing_stats[missing_stats['Missing_Count'] > 0].sort_values(
            'Missing_Percentage', ascending=False
        )
        
        if len(missing_stats) > 0:
            print("\nMissing Values Found:")
            print(missing_stats.to_string(index=False))
        else:
            print("\nNo missing values found!")
        
        return missing_stats
    
    def handle_missing_values(self, data, method='forward_fill'):
        """
        Handle missing values in the dataset
        
        Args:
            data: DataFrame
            method: Method to handle missing values 
                    ('forward_fill', 'backward_fill', 'interpolate', 'drop')
            
        Returns:
            DataFrame with handled missing values
        """
        data_clean = data.copy()
        
        if method == 'forward_fill':
            data_clean = data_clean.fillna(method='ffill')
        elif method == 'backward_fill':
            data_clean = data_clean.fillna(method='bfill')
        elif method == 'interpolate':
            numeric_cols = data_clean.select_dtypes(include=[np.number]).columns
            data_clean[numeric_cols] = data_clean[numeric_cols].interpolate(method='linear')
        elif method == 'drop':
            data_clean = data_clean.dropna()
        
        # Fill any remaining NaN with forward fill and then backward fill
        data_clean = data_clean.fillna(method='ffill').fillna(method='bfill')
        
        print(f"\nMissing values handled using {method} method")
        return data_clean
    
    def detect_outliers(self, data, columns, method='iqr', threshold=1.5):
        """
        Detect outliers in specified columns
        
        Args:
            data: DataFrame
            columns: List of columns to check
            method: Method for outlier detection ('iqr' or 'zscore')
            threshold: Threshold for outlier detection
            
        Returns:
            DataFrame with outlier information
        """
        outlier_info = []
        
        for col in columns:
            if col not in data.columns:
                continue
                
            if method == 'iqr':
                Q1 = data[col].quantile(0.25)
                Q3 = data[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                outliers = data[(data[col] < lower_bound) | (data[col] > upper_bound)]
                
            elif method == 'zscore':
                z_scores = np.abs((data[col] - data[col].mean()) / data[col].std())
                outliers = data[z_scores > threshold]
            
            outlier_count = len(outliers)
            outlier_percentage = (outlier_count / len(data)) * 100
            
            outlier_info.append({
                'Column': col,
                'Outlier_Count': outlier_count,
                'Outlier_Percentage': outlier_percentage
            })
        
        outlier_df = pd.DataFrame(outlier_info)
        print(f"\nOutlier Detection ({method} method):")
        print(outlier_df.to_string(index=False))
        
        return outlier_df
    
    def handle_outliers(self, data, columns, method='clip', threshold=1.5):
        """
        Handle outliers in specified columns
        
        Args:
            data: DataFrame
            columns: List of columns to process
            method: Method for handling outliers ('clip', 'remove', 'transform')
            threshold: Threshold for IQR method
            
        Returns:
            DataFrame with handled outliers
        """
        data_clean = data.copy()
        
        for col in columns:
            if col not in data_clean.columns:
                continue
            
            Q1 = data_clean[col].quantile(0.25)
            Q3 = data_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            if method == 'clip':
                data_clean[col] = data_clean[col].clip(lower_bound, upper_bound)
            elif method == 'remove':
                data_clean = data_clean[
                    (data_clean[col] >= lower_bound) & 
                    (data_clean[col] <= upper_bound)
                ]
            elif method == 'transform':
                # Log transformation for positive values
                if (data_clean[col] > 0).all():
                    data_clean[col] = np.log1p(data_clean[col])
        
        print(f"\nOutliers handled using {method} method")
        return data_clean
    
    def create_scaler(self, scaler_type=None):
        """
        Create a scaler instance
        
        Args:
            scaler_type: Type of scaler
            
        Returns:
            Scaler instance
        """
        if scaler_type is None:
            scaler_type = self.scaler_type
        
        if scaler_type == 'standard':
            return StandardScaler()
        elif scaler_type == 'minmax':
            return MinMaxScaler()
        elif scaler_type == 'robust':
            return RobustScaler()
        else:
            return StandardScaler()
    
    def normalize_features(self, data, columns, fit=True, scaler_name='default'):
        """
        Normalize specified columns
        
        Args:
            data: DataFrame
            columns: List of columns to normalize
            fit: Whether to fit the scaler (True for training, False for test)
            scaler_name: Name to store the scaler
            
        Returns:
            DataFrame with normalized features
        """
        data_normalized = data.copy()
        
        if fit:
            self.scalers[scaler_name] = self.create_scaler()
            data_normalized[columns] = self.scalers[scaler_name].fit_transform(
                data_normalized[columns]
            )
            print(f"\nFeatures normalized using {self.scaler_type} scaler (fitted)")
        else:
            if scaler_name not in self.scalers:
                raise ValueError(f"Scaler '{scaler_name}' not found. Fit the scaler first.")
            data_normalized[columns] = self.scalers[scaler_name].transform(
                data_normalized[columns]
            )
            print(f"\nFeatures normalized using {self.scaler_type} scaler (transformed)")
        
        return data_normalized
    
    def prepare_datetime_features(self, data, date_column='date'):
        """
        Convert date column to datetime and extract features
        
        Args:
            data: DataFrame
            date_column: Name of the date column
            
        Returns:
            DataFrame with datetime features
        """
        data_prepared = data.copy()
        
        # Convert to datetime
        data_prepared[date_column] = pd.to_datetime(data_prepared[date_column])
        
        # Sort by date
        data_prepared = data_prepared.sort_values(date_column).reset_index(drop=True)
        
        print(f"\nDatetime features prepared from '{date_column}' column")
        return data_prepared
    
    def get_data_summary(self, data):
        """
        Get summary statistics of the dataset
        
        Args:
            data: DataFrame
            
        Returns:
            Summary statistics
        """
        print("\n" + "=" * 60)
        print("DATA SUMMARY")
        print("=" * 60)
        print(f"\nShape: {data.shape}")
        print(f"\nColumns: {list(data.columns)}")
        print(f"\nData types:\n{data.dtypes}")
        print(f"\nBasic statistics:\n{data.describe()}")
        
        return data.describe()


def main():
    """
    Main function to demonstrate preprocessing
    """
    # Initialize preprocessor
    preprocessor = CryptoDataPreprocessor(scaler_type='standard')
    
    # Load data
    data = preprocessor.load_data('data/all_crypto_data.csv')
    
    if data is None:
        print("Please run data_collection.py first to collect data")
        return
    
    print("\n" + "=" * 60)
    print("INITIAL DATA SUMMARY")
    print("=" * 60)
    preprocessor.get_data_summary(data)
    
    # Check missing values
    print("\n" + "=" * 60)
    print("MISSING VALUE ANALYSIS")
    print("=" * 60)
    preprocessor.check_missing_values(data)
    
    # Handle missing values
    data_clean = preprocessor.handle_missing_values(data, method='forward_fill')
    
    # Prepare datetime features
    data_clean = preprocessor.prepare_datetime_features(data_clean, date_column='date')
    
    # Detect outliers in price and volume columns
    print("\n" + "=" * 60)
    print("OUTLIER DETECTION")
    print("=" * 60)
    numeric_cols = ['open', 'high', 'low', 'close', 'volume']
    preprocessor.detect_outliers(data_clean, numeric_cols, method='iqr', threshold=3.0)
    
    # Handle outliers (clip extreme values)
    data_clean = preprocessor.handle_outliers(
        data_clean, 
        numeric_cols, 
        method='clip', 
        threshold=3.0
    )
    
    # Save preprocessed data
    output_path = 'data/preprocessed_crypto_data.csv'
    data_clean.to_csv(output_path, index=False)
    print(f"\n\nPreprocessed data saved to {output_path}")
    
    print("\n" + "=" * 60)
    print("FINAL DATA SUMMARY")
    print("=" * 60)
    preprocessor.get_data_summary(data_clean)


if __name__ == "__main__":
    main()
