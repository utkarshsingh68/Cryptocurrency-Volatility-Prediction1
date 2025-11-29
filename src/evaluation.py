"""
Model Evaluation and Visualization Module
Evaluate models and create visualizations for volatility predictions
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import confusion_matrix, classification_report
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Set plot style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class ModelEvaluator:
    """
    Evaluate and visualize model performance
    """
    
    def __init__(self, results_dir='results'):
        """
        Initialize evaluator
        
        Args:
            results_dir: Directory to save results
        """
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        
    def calculate_metrics(self, y_true, y_pred):
        """
        Calculate regression metrics
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'MAE': mean_absolute_error(y_true, y_pred),
            'R2': r2_score(y_true, y_pred),
            'MAPE': np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
        }
        return metrics
    
    def print_metrics(self, metrics, model_name='Model'):
        """
        Print metrics in a formatted way
        
        Args:
            metrics: Dictionary of metrics
            model_name: Name of the model
        """
        print(f"\n{model_name} Performance Metrics:")
        print("-" * 40)
        for metric, value in metrics.items():
            print(f"  {metric:10s}: {value:.6f}")
    
    def compare_models(self, results_dict):
        """
        Compare multiple models
        
        Args:
            results_dict: Dictionary with model names as keys and metrics as values
            
        Returns:
            Comparison DataFrame
        """
        comparison_df = pd.DataFrame(results_dict).T
        
        print("\n" + "=" * 60)
        print("MODEL COMPARISON")
        print("=" * 60)
        print(comparison_df.to_string())
        
        # Save comparison
        output_path = os.path.join(self.results_dir, 'model_comparison.csv')
        comparison_df.to_csv(output_path)
        print(f"\nComparison saved to {output_path}")
        
        return comparison_df
    
    def plot_predictions(self, y_true, y_pred, model_name='Model', n_samples=500):
        """
        Plot actual vs predicted values
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name: Name of the model
            n_samples: Number of samples to plot
        """
        plt.figure(figsize=(14, 6))
        
        # Limit samples for better visualization
        plot_samples = min(n_samples, len(y_true))
        indices = range(plot_samples)
        
        plt.plot(indices, y_true[:plot_samples], label='Actual', alpha=0.7, linewidth=2)
        plt.plot(indices, y_pred[:plot_samples], label='Predicted', alpha=0.7, linewidth=2)
        
        plt.xlabel('Sample Index', fontsize=12)
        plt.ylabel('Volatility', fontsize=12)
        plt.title(f'{model_name}: Actual vs Predicted Volatility', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        output_path = os.path.join(self.results_dir, f'{model_name.lower().replace(" ", "_")}_predictions.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Prediction plot saved to {output_path}")
        plt.close()
    
    def plot_scatter(self, y_true, y_pred, model_name='Model'):
        """
        Plot scatter plot of actual vs predicted
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name: Name of the model
        """
        plt.figure(figsize=(10, 10))
        
        plt.scatter(y_true, y_pred, alpha=0.5, s=20)
        
        # Plot perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        plt.xlabel('Actual Volatility', fontsize=12)
        plt.ylabel('Predicted Volatility', fontsize=12)
        plt.title(f'{model_name}: Actual vs Predicted Scatter Plot', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        output_path = os.path.join(self.results_dir, f'{model_name.lower().replace(" ", "_")}_scatter.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Scatter plot saved to {output_path}")
        plt.close()
    
    def plot_residuals(self, y_true, y_pred, model_name='Model'):
        """
        Plot residual analysis
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name: Name of the model
        """
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Residual plot
        axes[0, 0].scatter(y_pred, residuals, alpha=0.5, s=20)
        axes[0, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0, 0].set_xlabel('Predicted Values', fontsize=11)
        axes[0, 0].set_ylabel('Residuals', fontsize=11)
        axes[0, 0].set_title('Residual Plot', fontsize=12, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Residual histogram
        axes[0, 1].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
        axes[0, 1].set_xlabel('Residuals', fontsize=11)
        axes[0, 1].set_ylabel('Frequency', fontsize=11)
        axes[0, 1].set_title('Residual Distribution', fontsize=12, fontweight='bold')
        axes[0, 1].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Residuals over time
        axes[1, 1].plot(residuals, alpha=0.7)
        axes[1, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[1, 1].set_xlabel('Sample Index', fontsize=11)
        axes[1, 1].set_ylabel('Residuals', fontsize=11)
        axes[1, 1].set_title('Residuals Over Time', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(f'{model_name}: Residual Analysis', fontsize=14, fontweight='bold', y=1.00)
        plt.tight_layout()
        
        # Save plot
        output_path = os.path.join(self.results_dir, f'{model_name.lower().replace(" ", "_")}_residuals.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Residual plot saved to {output_path}")
        plt.close()
    
    def plot_feature_importance(self, importance_df, model_name='Model', top_n=20):
        """
        Plot feature importance
        
        Args:
            importance_df: DataFrame with 'feature' and 'importance' columns
            model_name: Name of the model
            top_n: Number of top features to plot
        """
        plt.figure(figsize=(12, 8))
        
        top_features = importance_df.head(top_n)
        
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance', fontsize=12)
        plt.ylabel('Features', fontsize=12)
        plt.title(f'{model_name}: Top {top_n} Feature Importance', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        
        # Save plot
        output_path = os.path.join(self.results_dir, f'{model_name.lower().replace(" ", "_")}_importance.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Feature importance plot saved to {output_path}")
        plt.close()
    
    def plot_volatility_distribution(self, data, column='target_volatility'):
        """
        Plot volatility distribution
        
        Args:
            data: DataFrame
            column: Column name for volatility
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        axes[0].hist(data[column].dropna(), bins=50, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel('Volatility', fontsize=12)
        axes[0].set_ylabel('Frequency', fontsize=12)
        axes[0].set_title('Volatility Distribution', fontsize=13, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Box plot by ticker
        if 'ticker' in data.columns:
            data.boxplot(column=column, by='ticker', ax=axes[1])
            axes[1].set_xlabel('Cryptocurrency', fontsize=12)
            axes[1].set_ylabel('Volatility', fontsize=12)
            axes[1].set_title('Volatility by Cryptocurrency', fontsize=13, fontweight='bold')
            plt.sca(axes[1])
            plt.xticks(rotation=45)
        
        plt.suptitle('Target Volatility Analysis', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        # Save plot
        output_path = os.path.join(self.results_dir, 'volatility_distribution.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Volatility distribution plot saved to {output_path}")
        plt.close()
    
    def plot_time_series(self, data, date_col='date', value_col='close', ticker_col='ticker'):
        """
        Plot time series of prices
        
        Args:
            data: DataFrame
            date_col: Date column name
            value_col: Value column name
            ticker_col: Ticker column name
        """
        plt.figure(figsize=(14, 6))
        
        # Convert date to datetime
        data[date_col] = pd.to_datetime(data[date_col])
        
        # Plot each ticker
        for ticker in data[ticker_col].unique():
            ticker_data = data[data[ticker_col] == ticker].sort_values(date_col)
            plt.plot(ticker_data[date_col], ticker_data[value_col], label=ticker, alpha=0.8, linewidth=2)
        
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Price (USD)', fontsize=12)
        plt.title('Cryptocurrency Price History', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # Save plot
        output_path = os.path.join(self.results_dir, 'price_history.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Price history plot saved to {output_path}")
        plt.close()
    
    def create_evaluation_report(self, data, predictions_dict, feature_importance_dict=None):
        """
        Create comprehensive evaluation report
        
        Args:
            data: Original DataFrame
            predictions_dict: Dictionary with model names as keys and predictions as values
            feature_importance_dict: Dictionary with model names as keys and importance DataFrames as values
        """
        print("\n" + "=" * 60)
        print("CREATING EVALUATION REPORT")
        print("=" * 60)
        
        # Volatility distribution
        self.plot_volatility_distribution(data)
        
        # Time series
        if 'date' in data.columns and 'close' in data.columns:
            self.plot_time_series(data)
        
        # Model evaluations
        for model_name, (y_true, y_pred) in predictions_dict.items():
            print(f"\n{model_name}:")
            
            # Calculate metrics
            metrics = self.calculate_metrics(y_true, y_pred)
            self.print_metrics(metrics, model_name)
            
            # Create visualizations
            self.plot_predictions(y_true, y_pred, model_name)
            self.plot_scatter(y_true, y_pred, model_name)
            self.plot_residuals(y_true, y_pred, model_name)
        
        # Feature importance plots
        if feature_importance_dict:
            for model_name, importance_df in feature_importance_dict.items():
                if importance_df is not None:
                    self.plot_feature_importance(importance_df, model_name)
        
        print("\n" + "=" * 60)
        print("EVALUATION REPORT COMPLETE")
        print("=" * 60)
        print(f"All visualizations saved to '{self.results_dir}' directory")


def main():
    """
    Main function to demonstrate evaluation
    """
    # Load data
    data = pd.read_csv('data/features_crypto_data.csv')
    
    # Load models and make predictions
    print("Loading models and generating predictions...")
    
    # Prepare test data (same as in training)
    from src.model_training import VolatilityPredictor
    
    predictor = VolatilityPredictor(model_dir='models')
    X_train, X_test, y_train, y_test, feature_names = predictor.prepare_data(
        data, 
        target_col='target_volatility',
        exclude_cols=['date', 'ticker', 'volatility_class'],
        test_size=0.2
    )
    
    # Initialize evaluator
    evaluator = ModelEvaluator(results_dir='results')
    
    # Load and evaluate models
    predictions_dict = {}
    feature_importance_dict = {}
    
    # Random Forest
    try:
        rf_model = joblib.load('models/random_forest_model.pkl')
        y_pred_rf = rf_model.predict(X_test)
        predictions_dict['Random Forest'] = (y_test.values, y_pred_rf)
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        feature_importance_dict['Random Forest'] = importance_df
    except:
        print("Random Forest model not found")
    
    # XGBoost
    try:
        xgb_model = joblib.load('models/xgboost_model.pkl')
        y_pred_xgb = xgb_model.predict(X_test)
        predictions_dict['XGBoost'] = (y_test.values, y_pred_xgb)
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': xgb_model.feature_importances_
        }).sort_values('importance', ascending=False)
        feature_importance_dict['XGBoost'] = importance_df
    except:
        print("XGBoost model not found")
    
    # Create evaluation report
    evaluator.create_evaluation_report(data, predictions_dict, feature_importance_dict)
    
    # Compare models
    results = {}
    for model_name, (y_true, y_pred) in predictions_dict.items():
        results[model_name] = evaluator.calculate_metrics(y_true, y_pred)
    
    evaluator.compare_models(results)


if __name__ == "__main__":
    main()
