import pandas as pd
import numpy as np
import os
import logging
import json
from tests.performance.test_prediction_accuracy import evaluate_prediction_accuracy

# Set up logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_price_data():
    """Load historical price data"""
    # Try to find the most recent BTCUSD data file
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")
    btc_files = [f for f in os.listdir(data_dir) if "BTCUSD" in f or "X_BTCUSD" in f]
    
    if not btc_files:
        logger.error("No BTCUSD data files found in data/raw directory")
        return None
    
    # Use the most recent file
    latest_file = max(btc_files, key=lambda f: os.path.getmtime(os.path.join(data_dir, f)))
    price_data_path = os.path.join(data_dir, latest_file)
    
    # Load price data
    try:
        price_data = pd.read_csv(price_data_path, index_col='timestamp', parse_dates=True)['close']
        logger.info(f"Loaded price data from {price_data_path}")
        return price_data
    except Exception as e:
        logger.error(f"Error loading price data: {e}")
        return None

def main():
    """Main function to evaluate prediction performance"""
    # Create necessary directories
    os.makedirs('results', exist_ok=True)
    
    # Load price data
    price_data = load_price_data()
    if price_data is None:
        logger.error("Failed to load price data. Exiting.")
        return
    
    logger.info(f"Evaluating prediction performance on {len(price_data)} data points")
    
    # Run evaluation with different parameters
    window_sizes = [60, 120, 240]
    prediction_horizons = [10, 30, 60]
    
    results = {}
    
    for window in window_sizes:
        results[f"window_{window}"] = {}
        for horizon in prediction_horizons:
            logger.info(f"Testing with window={window}, horizon={horizon}")
            metrics = evaluate_prediction_accuracy(
                price_data, 
                window_size=window,
                prediction_horizon=horizon,
                step_size=max(5, horizon // 3)  # Step size proportional to horizon
            )
            results[f"window_{window}"][f"horizon_{horizon}"] = metrics
            logger.info(f"RMSE: {metrics['RMSE']:.4f}, Directional Accuracy: {metrics['Directional_Accuracy']:.4f}")
    
    # Save results to JSON
    with open('results/prediction_performance_metrics.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info("Prediction evaluation completed successfully")

if __name__ == "__main__":
    main()