import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

class PredictionVisualizer:
    """Visualizer for prediction performance"""
    
    def __init__(self, save_dir='results'):
        self.save_dir = save_dir
    
    def plot_prediction_vs_actual(self, actual_values, predicted_values, 
                                 timestamps, title="Prediction vs Actual", filename=None):
        """Plot predicted vs actual values for a specific timestamp"""
        plt.figure(figsize=(12, 6))
        
        for i, ts in enumerate(timestamps[:5]):  # Plot first 5 predictions
            plt.subplot(5, 1, i+1)
            plt.plot(actual_values[i], label='Actual')
            plt.plot(predicted_values[i], label='Predicted')
            plt.title(f'From {ts}')
            plt.legend()
            plt.grid(True)
        
        plt.tight_layout()
        if filename:
            plt.savefig(f"{self.save_dir}/{filename}")
        return plt.gcf()
    
    def plot_error_distribution(self, errors, title="Prediction Error Distribution", filename=None):
        """Plot distribution of prediction errors"""
        plt.figure(figsize=(10, 6))
        sns.histplot(errors.flatten(), kde=True)
        plt.title(title)
        plt.xlabel("Error")
        plt.grid(True)
        if filename:
            plt.savefig(f"{self.save_dir}/{filename}")
        return plt.gcf()
    
    def plot_performance_by_market_regime(self, actual, predicted, price_data, 
                                         timestamps, filename=None):
        """Analyze prediction performance by market regime (bull/bear/sideways)"""
        # Define market regimes (simple definition)
        returns = price_data.pct_change(20)  # 20-day returns
        bull_market = returns > 0.05
        bear_market = returns < -0.05
        sideways = ~(bull_market | bear_market)
        
        # Match predictions with regimes
        regimes = []
        for ts in timestamps:
            if ts in bull_market.index:
                if bull_market[ts]:
                    regimes.append('bull')
                elif bear_market[ts]:
                    regimes.append('bear')
                else:
                    regimes.append('sideways')
            else:
                regimes.append('unknown')
        
        # Calculate RMSE by regime
        bull_indices = [i for i, r in enumerate(regimes) if r == 'bull']
        bear_indices = [i for i, r in enumerate(regimes) if r == 'bear']
        sideways_indices = [i for i, r in enumerate(regimes) if r == 'sideways']
        
        bull_rmse = np.sqrt(np.mean((actual[bull_indices] - predicted[bull_indices])**2))
        bear_rmse = np.sqrt(np.mean((actual[bear_indices] - predicted[bear_indices])**2))
        sideways_rmse = np.sqrt(np.mean((actual[sideways_indices] - predicted[sideways_indices])**2))
        
        # Plot results
        plt.figure(figsize=(10, 6))
        bars = plt.bar(['Bull Market', 'Bear Market', 'Sideways'], 
                      [bull_rmse, bear_rmse, sideways_rmse])
        plt.title('Prediction RMSE by Market Regime')
        plt.ylabel('RMSE')
        plt.grid(True, axis='y')
        
        # Add count labels
        for i, bar in enumerate(bars):
            counts = [len(bull_indices), len(bear_indices), len(sideways_indices)]
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'n={counts[i]}', ha='center')
        
        if filename:
            plt.savefig(f"{self.save_dir}/{filename}")
        return plt.gcf()
