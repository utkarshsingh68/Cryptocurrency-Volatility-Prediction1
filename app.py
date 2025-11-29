import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import os
import sys

# Set page config
st.set_page_config(
    page_title="Crypto Volatility Predictor",
    page_icon="📈",
    layout="wide"
)

# Title and description
st.title("🚀 Cryptocurrency Volatility Prediction")
st.markdown("""
This dashboard visualizes cryptocurrency data and predicts volatility using trained Machine Learning models.
""")

# Sidebar
st.sidebar.header("Configuration")

# Load data
@st.cache_data
def load_data():
    try:
        # Try loading feature engineered data first
        if os.path.exists('data/features_crypto_data.csv'):
            return pd.read_csv('data/features_crypto_data.csv')
        # Fallback to preprocessed data
        elif os.path.exists('data/preprocessed_crypto_data.csv'):
            return pd.read_csv('data/preprocessed_crypto_data.csv')
        # Fallback to raw data
        elif os.path.exists('data/all_crypto_data.csv'):
            return pd.read_csv('data/all_crypto_data.csv')
        else:
            return None
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

data = load_data()

if data is not None:
    # Convert date to datetime
    if 'date' in data.columns:
        data['date'] = pd.to_datetime(data['date'])
    
    # Sidebar - Ticker Selection
    tickers = data['ticker'].unique()
    selected_ticker = st.sidebar.selectbox("Select Cryptocurrency", tickers)
    
    # Filter data for selected ticker
    ticker_data = data[data['ticker'] == selected_ticker].sort_values('date')
    
    # Main Content - Tabs
    tab1, tab2, tab3 = st.tabs(["Price History", "Volatility Analysis", "Model Predictions"])
    
    with tab1:
        st.subheader(f"{selected_ticker} Price History")
        
        # Candlestick chart
        fig = go.Figure(data=[go.Candlestick(
            x=ticker_data['date'],
            open=ticker_data['open'],
            high=ticker_data['high'],
            low=ticker_data['low'],
            close=ticker_data['close']
        )])
        fig.update_layout(title=f"{selected_ticker} OHLC Chart", xaxis_title="Date", yaxis_title="Price (USD)")
        st.plotly_chart(fig, use_container_width=True)
        
        # Volume chart
        fig_vol = px.bar(ticker_data, x='date', y='volume', title=f"{selected_ticker} Trading Volume")
        st.plotly_chart(fig_vol, use_container_width=True)
        
    with tab2:
        st.subheader("Volatility Analysis")
        
        # Check if volatility columns exist
        vol_cols = [col for col in ticker_data.columns if 'volatility' in col or 'vol' in col]
        
        if vol_cols:
            selected_vol_metric = st.selectbox("Select Volatility Metric", vol_cols, index=0)
            
            fig_vol_metric = px.line(
                ticker_data, 
                x='date', 
                y=selected_vol_metric, 
                title=f"{selected_ticker} - {selected_vol_metric}"
            )
            st.plotly_chart(fig_vol_metric, use_container_width=True)
        else:
            st.info("No volatility metrics found in the dataset. Run feature engineering first.")
            
    with tab3:
        st.subheader("Model Predictions")
        
        # Load models
        models_dir = 'models'
        model_files = [f for f in os.listdir(models_dir) if f.endswith('.pkl')] if os.path.exists(models_dir) else []
        
        if model_files:
            selected_model_file = st.selectbox("Select Model", model_files)
            
            if st.button("Run Prediction"):
                try:
                    model_path = os.path.join(models_dir, selected_model_file)
                    model = joblib.load(model_path)
                    
                    # Prepare features for prediction
                    # We need to drop non-feature columns
                    exclude_cols = ['date', 'ticker', 'target_volatility']
                    feature_cols = [col for col in ticker_data.columns if col not in exclude_cols]
                    
                    # Align features with model's expected features if possible
                    # This is a simplified approach; ideally we'd save the feature list with the model
                    
                    try:
                        # Try to predict on the latest data
                        X = ticker_data[feature_cols].tail(30) # Last 30 days
                        dates = ticker_data['date'].tail(30)
                        
                        predictions = model.predict(X)
                        
                        pred_df = pd.DataFrame({
                            'Date': dates,
                            'Predicted Volatility': predictions
                        })
                        
                        st.write("Predictions for the last 30 days:")
                        
                        fig_pred = px.line(
                            pred_df,
                            x='Date',
                            y='Predicted Volatility',
                            title=f"Predicted Volatility ({selected_model_file})"
                        )
                        st.plotly_chart(fig_pred, use_container_width=True)
                        
                    except Exception as e:
                        st.error(f"Prediction failed: {e}. Feature mismatch likely.")
                        st.write("Model expects specific features. Ensure feature engineering matches training.")
                        
                except Exception as e:
                    st.error(f"Error loading model: {e}")
        else:
            st.warning("No trained models found in 'models/' directory.")

else:
    st.error("Data not found. Please run the data collection pipeline first.")

# Footer
st.sidebar.markdown("---")
st.sidebar.info("Built with Streamlit & Python")
