"""
Data Collection Module for Cryptocurrency Volatility Prediction
Fetches historical OHLC data, volume, and market cap from various sources
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
import json
import os


class CryptoDataCollector:
    """
    Collects cryptocurrency market data from multiple sources
    """
    
    def __init__(self, data_dir='data'):
        """
        Initialize the data collector
        
        Args:
            data_dir: Directory to save collected data
        """
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
    def fetch_yfinance_data(self, ticker, start_date, end_date, interval='1d'):
        """
        Fetch cryptocurrency data from Yahoo Finance
        
        Args:
            ticker: Cryptocurrency ticker (e.g., 'BTC-USD', 'ETH-USD')
            start_date: Start date for data collection (YYYY-MM-DD)
            end_date: End date for data collection (YYYY-MM-DD)
            interval: Data interval ('1d', '1h', '1wk', etc.)
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            print(f"Fetching {ticker} data from {start_date} to {end_date}...")
            
            # Download data
            data = yf.download(ticker, start=start_date, end=end_date, interval=interval)
            
            if data.empty:
                print(f"Warning: No data found for {ticker}")
                return None
            
            # Reset index to make Date a column
            data.reset_index(inplace=True)
            
            # Rename columns for consistency
            data.columns = data.columns.str.lower()
            
            # Add ticker column
            data['ticker'] = ticker
            
            print(f"Successfully fetched {len(data)} records for {ticker}")
            return data
            
        except Exception as e:
            print(f"Error fetching data for {ticker}: {str(e)}")
            return None
    
    def fetch_multiple_cryptos(self, tickers, start_date, end_date, interval='1d'):
        """
        Fetch data for multiple cryptocurrencies
        
        Args:
            tickers: List of cryptocurrency tickers
            start_date: Start date for data collection
            end_date: End date for data collection
            interval: Data interval
            
        Returns:
            Dictionary with ticker as key and DataFrame as value
        """
        data_dict = {}
        
        for ticker in tickers:
            data = self.fetch_yfinance_data(ticker, start_date, end_date, interval)
            if data is not None:
                data_dict[ticker] = data
        
        return data_dict
    
    def load_local_data(self, filepath):
        """
        Load data from a local CSV file
        
        Args:
            filepath: Path to the CSV file
            
        Returns:
            DataFrame with standardized columns
        """
        try:
            # Handle relative paths
            if not os.path.isabs(filepath):
                # Check if it's relative to data_dir
                data_dir_path = os.path.join(self.data_dir, os.path.basename(filepath))
                if os.path.exists(data_dir_path):
                    filepath = data_dir_path
                elif not os.path.exists(filepath):
                    # Check relative to current working directory
                    cwd_path = os.path.abspath(filepath)
                    if os.path.exists(cwd_path):
                        filepath = cwd_path
            
            print(f"Loading local data from {filepath}...")
            
            if not os.path.exists(filepath):
                print(f"Error: File not found at {filepath}")
                return None
                
            data = pd.read_csv(filepath)
            
            # Standardize columns
            # The user file has: Unnamed: 0, open, high, low, close, volume, marketCap, timestamp, crypto_name, date
            
            # Rename columns
            column_mapping = {
                'crypto_name': 'ticker',
                'marketCap': 'market_cap'
            }
            data = data.rename(columns=column_mapping)
            
            # Ensure required columns exist
            required_cols = ['date', 'open', 'high', 'low', 'close', 'volume', 'ticker']
            
            # Check if we need to fix date column
            if 'date' not in data.columns and 'timestamp' in data.columns:
                data['date'] = pd.to_datetime(data['timestamp']).dt.date
            
            # Convert date to datetime
            if 'date' in data.columns:
                data['date'] = pd.to_datetime(data['date'])
            
            # Check for missing columns
            missing_cols = [col for col in required_cols if col not in data.columns]
            
            if missing_cols:
                print(f"Warning: Missing columns in local data: {missing_cols}")
            
            # Filter columns (keep only what we need + any extra useful ones)
            cols_to_keep = [col for col in required_cols if col in data.columns]
            data = data[cols_to_keep]
            
            # Filter out tickers with insufficient data
            min_records = 50
            ticker_counts = data['ticker'].value_counts()
            valid_tickers = ticker_counts[ticker_counts >= min_records].index
            
            dropped_tickers = ticker_counts[ticker_counts < min_records].index
            if len(dropped_tickers) > 0:
                print(f"Dropping tickers with insufficient data (<{min_records} records): {list(dropped_tickers)}")
                data = data[data['ticker'].isin(valid_tickers)]
            
            print(f"Successfully loaded {len(data)} records from local file")
            return data
            
        except Exception as e:
            print(f"Error loading local data: {str(e)}")
            return None

    def save_data(self, data, filename):
        """
        Save data to CSV file
        
        Args:
            data: DataFrame to save
            filename: Name of the file
        """
        filepath = os.path.join(self.data_dir, filename)
        data.to_csv(filepath, index=False)
        print(f"Data saved to {filepath}")
    
    def load_data(self, filename):
        """
        Load data from CSV file
        
        Args:
            filename: Name of the file to load
            
        Returns:
            DataFrame with loaded data
        """
        filepath = os.path.join(self.data_dir, filename)
        if os.path.exists(filepath):
            data = pd.read_csv(filepath)
            print(f"Data loaded from {filepath}")
            return data
        else:
            print(f"File not found: {filepath}")
            return None
    
    def get_date_range(self, days_back=365):
        """
        Get start and end dates for data collection
        
        Args:
            days_back: Number of days to look back from today
            
        Returns:
            Tuple of (start_date, end_date)
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
        
        return start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d')


def main():
    """
    Main function to demonstrate data collection
    """
    # Initialize collector
    collector = CryptoDataCollector(data_dir='data')
    
    # Define cryptocurrencies to collect
    crypto_tickers = [
        'BTC-USD',  # Bitcoin
        'ETH-USD',  # Ethereum
        'BNB-USD',  # Binance Coin
        'XRP-USD',  # Ripple
        'ADA-USD',  # Cardano
    ]
    
    # Get date range (last 2 years)
    start_date, end_date = collector.get_date_range(days_back=730)
    
    print(f"\nCollecting data from {start_date} to {end_date}\n")
    print("=" * 60)
    
    # Fetch data for all cryptocurrencies
    all_data = collector.fetch_multiple_cryptos(
        crypto_tickers, 
        start_date, 
        end_date, 
        interval='1d'
    )
    
    # Save individual crypto data
    for ticker, data in all_data.items():
        filename = f"{ticker.replace('-', '_').lower()}_historical.csv"
        collector.save_data(data, filename)
    
    # Combine all data
    if all_data:
        combined_data = pd.concat(all_data.values(), ignore_index=True)
        collector.save_data(combined_data, 'all_crypto_data.csv')
        
        print("\n" + "=" * 60)
        print(f"\nTotal records collected: {len(combined_data)}")
        print(f"Date range: {combined_data['date'].min()} to {combined_data['date'].max()}")
        print(f"\nData shape: {combined_data.shape}")
        print(f"\nColumns: {list(combined_data.columns)}")
        print(f"\nSample data:")
        print(combined_data.head())


if __name__ == "__main__":
    main()
