import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from wavelogic.preprocessing.detrending_filter import DetrendingFilter
import yfinance as yf
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

def load_sample_data(symbol='BTC', period='1y', interval='1d', use_local=True):
    """
    Load sample data from either local files or Yahoo Finance
    
    Args:
        symbol (str): Symbol to load (default: 'SPY')
        period (str): Period to download (default: '1y')
        interval (str): Data interval (default: '1d')
        use_local (bool): Whether to try loading from local files first (default: True)
    
    Returns:
        pandas.Series: Price data as a Series
    """
    if use_local:
        # Try to load from local files first
        import os
        import glob
        from pathlib import Path
        
        # Map interval to timespan used in polygon downloader
        interval_to_timespan = {
            '1d': 'day',
            '1h': 'hour',
            '1m': 'minute',
            '1wk': 'week',
            '1mo': 'month'
        }
        
        # Map symbol to polygon ticker format
        if symbol.upper() == 'BTC' or symbol.upper() == 'BTCUSD':
            polygon_ticker = 'X_BTCUSD'
        else:
            # Default mapping for other symbols
            polygon_ticker = symbol.replace(':', '_')
        
        # Get the timespan from interval
        timespan = interval_to_timespan.get(interval, 'day')
        
        # Look for matching files in data/raw directory
        data_dir = Path(__file__).parent / 'data' / 'raw'
        pattern = f"{polygon_ticker}_{timespan}_*.csv"
        matching_files = list(glob.glob(str(data_dir / pattern)))
        
        if matching_files:
            # Use the most recent file if multiple matches
            latest_file = max(matching_files, key=os.path.getctime)
            print(f"Loading data from local file: {latest_file}")
            
            try:
                # Load the CSV file
                df = pd.read_csv(latest_file, index_col='timestamp', parse_dates=True)
                
                # Return the close price as a Series
                if 'close' in df.columns:
                    return df['close']
                elif 'Close' in df.columns:
                    return df['Close']
                else:
                    print(f"Warning: No close price column found in {latest_file}. Available columns: {df.columns.tolist()}")
                    # Fall back to Yahoo Finance
            except Exception as e:
                print(f"Error loading local file: {e}")
                # Fall back to Yahoo Finance
    
    # If local loading failed or was not requested, use Yahoo Finance
    print(f"Loading data for {symbol} from Yahoo Finance...")
    data = yf.download(symbol, period=period, interval=interval)
    # Return the Close price as a Series, not a DataFrame
    return data['Close']  # This returns a Series

def run_detrending_example(period='3y', interval='1h'):

    # Load sample data
    price_data = load_sample_data(period=period, interval=interval)
    print(f"Loaded {len(price_data)} data points")
    
    # Create detrending filter instances for different methods
    methods = ['linear', 'polynomial', 'moving_average', 'hodrick_prescott']
    detrended_results = {}
    
    # Apply each detrending method
    for method in methods:
        print(f"Applying {method} detrending...")
        
        # Create filter with the current method
        if method == 'polynomial':
            detrend_filter = DetrendingFilter(method=method)
            detrended, trend = detrend_filter.detrend(price_data, degree=3)
        elif method == 'moving_average':
            detrend_filter = DetrendingFilter(method=method)
            detrended, trend = detrend_filter.detrend(price_data, window=30)
        elif method == 'hodrick_prescott':
            detrend_filter = DetrendingFilter(method=method)
            detrended, trend = detrend_filter.detrend(price_data, lamb=1600)
        else:
            detrend_filter = DetrendingFilter(method=method)
            detrended, trend = detrend_filter.detrend(price_data)
            
        detrended_results[method] = (detrended, trend)
    
    # Visualize results
    plt.figure(figsize=(15, 10))
    
    # Original data
    plt.subplot(len(methods) + 1, 1, 1)
    plt.plot(price_data)
    plt.title('Original Price Data')
    plt.grid(True)
    
    # Detrended data
    for i, method in enumerate(methods):
        detrended, trend = detrended_results[method]
        
        plt.subplot(len(methods) + 1, 1, i + 2)
        plt.plot(price_data, label='Original', alpha=0.3)
        plt.plot(trend, label='Trend', linewidth=2)
        plt.title(f'{method.capitalize()} Detrending')
        plt.legend()
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('results/detrending_comparison.png')
    plt.show()
    
    # Save detrended data
    for method in methods:
        detrended, _ = detrended_results[method]
        detrended.to_csv(f'data/processed/detrended_{method}.csv')
        print(f"Saved detrended data using {method} method to data/processed/detrended_{method}.csv")

if __name__ == "__main__":
    run_detrending_example()