"""
Script to import user provided data and prepare it for the pipeline
"""
import pandas as pd
import os

def import_user_data(input_path, output_path):
    print(f"Loading user data from {input_path}...")
    df = pd.read_csv(input_path)
    
    # Rename columns to match pipeline expectations
    # Pipeline expects: date, open, high, low, close, volume, ticker
    
    # Map columns
    column_mapping = {
        'crypto_name': 'ticker',
        'marketCap': 'market_cap'
    }
    
    df = df.rename(columns=column_mapping)
    
    # Ensure required columns exist
    required_cols = ['date', 'open', 'high', 'low', 'close', 'volume', 'ticker']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        print(f"Error: Missing required columns: {missing_cols}")
        return False
        
    # Select and reorder columns (keep others if present)
    cols_to_keep = required_cols + [col for col in df.columns if col not in required_cols and col != 'Unnamed: 0']
    df = df[cols_to_keep]
    
    # Save to destination
    print(f"Saving formatted data to {output_path}...")
    df.to_csv(output_path, index=False)
    print("Success! Data is ready for the pipeline.")
    return True

if __name__ == "__main__":
    input_file = 'c:/crypto/data/user_crypto_data.csv'
    output_file = 'c:/crypto/data/all_crypto_data.csv'
    
    if os.path.exists(input_file):
        import_user_data(input_file, output_file)
    else:
        print(f"File not found: {input_file}")
