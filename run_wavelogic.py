"""
WaveLogic Trading System
Main script to run the complete WaveLogic trading system
"""

import os
import logging
import argparse
from datetime import datetime, timedelta
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Import WaveLogic components
from wavelogic.preprocessing.detrending_filter import DetrendingFilter
from wavelogic.transform.adaptive_fourier import AdaptiveFourierTransform
from wavelogic.expert_system.wave_expert import WaveExpert
from wavelogic.visualization.wave_visualizer import WaveVisualizer
from wavelogic.utils.polygon_downloader import PolygonDownloader

# Set up logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                   handlers=[
                       logging.FileHandler("logs/wavelogic.log"),
                       logging.StreamHandler()
                   ])
logger = logging.getLogger(__name__)

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='WaveLogic Trading System')
    
    parser.add_argument('--ticker', type=str, default='X:BTCUSD',
                        help='Ticker symbol (default: X:BTCUSD)')
    parser.add_argument('--timespan', type=str, default='day',
                        help='Timespan for data (default: day)')
    parser.add_argument('--from-date', type=str,
                        help='Start date (YYYY-MM-DD)')
    parser.add_argument('--to-date', type=str,
                        help='End date (YYYY-MM-DD)')
    parser.add_argument('--api-key', type=str,
                        help='Polygon API key (or set POLYGON_API_KEY env var)')
    parser.add_argument('--detrend-method', type=str, default='hodrick_prescott',
                        choices=['linear', 'polynomial', 'moving_average', 'hodrick_prescott'],
                        help='Detrending method (default: hodrick_prescott)')
    parser.add_argument('--confidence-threshold', type=float, default=0.65,
                        help='Confidence threshold for signals (default: 0.65)')
    parser.add_argument('--skip-download', action='store_true',
                        help='Skip data download and use existing data')
    parser.add_argument('--future-points', type=int, default=30,
                        help='Number of future points to predict (default: 30)')
    
    return parser.parse_args()

def download_data(args):
    """Download data using Polygon API"""
    # Get API key from arguments or environment variable
    api_key = args.api_key or os.environ.get('POLYGON_API_KEY')
    
    if not api_key:
        logger.error("Polygon API key is required. Provide it via --api-key argument or POLYGON_API_KEY environment variable.")
        return None
    
    # Set default dates if not provided
    to_date = args.to_date or datetime.now().strftime("%Y-%m-%d")
    from_date = args.from_date or (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
    
    # Initialize downloader
    downloader = PolygonDownloader(api_key)
    
    # Set output directory
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")
    
    # Download data
    logger.info(f"Downloading {args.ticker} data from {from_date} to {to_date}...")
    df = downloader.download_crypto_data(
        ticker=args.ticker,
        timespan=args.timespan,
        from_date=from_date,
        to_date=to_date,
        output_dir=output_dir
    )
    
    if df.empty:
        logger.error("No data was downloaded.")
        return None
    
    logger.info(f"Downloaded {len(df)} data points")
    return df['close']

def load_existing_data(args):
    """Load existing data from raw directory"""
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")
    
    # Try to find the most recent file for the specified ticker
    ticker_files = [f for f in os.listdir(data_dir) if args.ticker.replace(':', '_') in f]
    
    if not ticker_files:
        logger.error(f"No data files found for {args.ticker} in data/raw directory")
        return None
    
    # Use the most recent file
    latest_file = max(ticker_files, key=lambda f: os.path.getmtime(os.path.join(data_dir, f)))
    data_path = os.path.join(data_dir, latest_file)
    
    # Load data
    try:
        df = pd.read_csv(data_path, index_col='timestamp', parse_dates=True)
        logger.info(f"Loaded existing data from {data_path}")
        return df['close']
    except Exception as e:
        logger.error(f"Error loading existing data: {e}")
        return None

def apply_detrending(price_data, method):
    """Apply detrending to price data"""
    logger.info(f"Applying {method} detrending...")
    
    detrend_filter = DetrendingFilter(method=method)
    
    if method == 'polynomial':
        detrended, trend = detrend_filter.detrend(price_data, degree=3)
    elif method == 'moving_average':
        detrended, trend = detrend_filter.detrend(price_data, window=30)
    elif method == 'hodrick_prescott':
        detrended, trend = detrend_filter.detrend(price_data, lamb=1600)
    else:
        detrended, trend = detrend_filter.detrend(price_data)
    
    # Save detrended data
    output_path = f'data/processed/detrended_{method}.csv'
    detrended.to_csv(output_path)
    logger.info(f"Saved detrended data to {output_path}")
    
    return detrended, trend

def apply_fourier_transform(detrended_data, future_points):
    """Apply adaptive Fourier transform to detrended data"""
    logger.info("Applying adaptive Fourier transform...")
    
    # Initialize transform
    fourier = AdaptiveFourierTransform(min_window_size=20, max_window_size=120)
    
    # Apply transform
    transform_result = fourier.transform(detrended_data, adaptive=True)
    
    # Log dominant cycles
    logger.info(f"Found {len(transform_result['dominant_cycles'])} dominant cycles:")
    for i, cycle in enumerate(transform_result['dominant_cycles']):
        logger.info(f"  Cycle {i+1}: Period = {cycle['period']:.2f}, Amplitude = {cycle['amplitude']:.4f}")
    
    # Reconstruct signal with future prediction
    logger.info(f"Reconstructing signal with {future_points} future points...")
    
    # Get only the dominant cycles for reconstruction
    dominant_cycles = transform_result['dominant_cycles']
    
    # Create time array for reconstruction (past + future)
    t = np.arange(len(detrended_data) + future_points)
    
    # Reconstruct signal using dominant cycles
    reconstructed = np.zeros(len(t))
    for cycle in dominant_cycles:
        period = cycle['period']
        amplitude = cycle['amplitude']
        phase = cycle['phase']
        frequency = cycle['frequency']
        
        # Add this cycle component to the reconstruction
        reconstructed += amplitude * np.cos(2 * np.pi * frequency * t + phase)
    
    # Save dominant cycles to CSV for later use
    cycles_df = pd.DataFrame(dominant_cycles)
    cycles_df.to_csv('data/processed/dominant_cycles.csv', index=False)
    logger.info(f"Saved {len(dominant_cycles)} dominant cycles to data/processed/dominant_cycles.csv")
    
    return transform_result, reconstructed

def apply_expert_system(price_data, detrended_data, transform_result, reconstructed, future_points, confidence_threshold):
    """Apply expert system to generate trading signals"""
    logger.info("Applying expert system rules...")
    
    # Initialize expert system
    expert = WaveExpert(confidence_threshold=confidence_threshold)
    
    # Generate signal
    signal_result = expert.generate_signal(
        price_data=price_data,
        detrended_data=detrended_data,
        cycles=transform_result['dominant_cycles']
    )
    
    # Log signal
    signal_desc = "BUY" if signal_result['signal'] > 0 else "SELL" if signal_result['signal'] < 0 else "NEUTRAL"
    logger.info(f"Generated {signal_desc} signal with confidence {signal_result['confidence']:.2f}")
    
    # Save signal to CSV
    signal_df = pd.DataFrame({
        'date': [price_data.index[-1]],
        'price': [price_data.values[-1]],
        'signal': [signal_result['signal']],
        'confidence': [signal_result['confidence']],
        'description': [signal_result['description']]
    })
    
    # Append to signals history file if it exists, otherwise create new
    signals_file = 'data/processed/signals_history.csv'
    if os.path.exists(signals_file):
        signals_history = pd.read_csv(signals_file, parse_dates=['date'])
        signals_history = pd.concat([signals_history, signal_df], ignore_index=True)
    else:
        signals_history = signal_df
    
    signals_history.to_csv(signals_file, index=False)
    logger.info(f"Saved signal to {signals_file}")
    
    # Make sure to include the confidence_threshold in the signal_result
    signal_result['confidence_threshold'] = confidence_threshold
    
    return signal_result, signals_history

def visualize_results(price_data, detrended_data, transform_result, signal_result, reconstructed, future_points):
    """Create visualizations of the results"""
    logger.info("Creating visualizations...")
    
    # Initialize visualizer
    visualizer = WaveVisualizer(save_dir='results')
    
    # 1. Plot frequency spectrum
    visualizer.plot_fourier_spectrum(
        transform_result, 
        title=f"Frequency Spectrum",
        filename="frequency_spectrum.png"
    )
    
    # 2. Plot signal dashboard
    visualizer.plot_signal_dashboard(
        price_data=price_data,
        detrended_data=detrended_data,
        signal_result=signal_result,
        reconstructed=reconstructed,
        future_points=future_points,
        filename="signal_dashboard.png"
    )
    
    # 3. Plot signals history if available
    signals_file = 'data/processed/signals_history.csv'
    if os.path.exists(signals_file):
        signals_history = pd.read_csv(signals_file, parse_dates=['date'])
        visualizer.plot_signals_history(
            signals_df=signals_history,
            price_data=price_data,
            filename="signals_history.png"
        )
    
    logger.info("Visualizations created successfully")

def main():
    """Main function to run the WaveLogic trading system"""
    # Create necessary directories
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Parse arguments
    args = parse_arguments()
    
    # Get price data
    if args.skip_download:
        price_data = load_existing_data(args)
    else:
        price_data = download_data(args)
    
    if price_data is None:
        logger.error("Failed to get price data. Exiting.")
        return
    
    # Apply detrending
    detrended_data, trend = apply_detrending(price_data, args.detrend_method)
    
    # Apply Fourier transform
    transform_result, reconstructed = apply_fourier_transform(detrended_data, args.future_points)
    
    # Apply expert system
    signal_result, signals_history = apply_expert_system(
        price_data, 
        detrended_data, 
        transform_result, 
        reconstructed, 
        args.future_points,
        args.confidence_threshold
    )
    
    # Create visualizations
    visualize_results(
        price_data, 
        detrended_data, 
        transform_result, 
        signal_result, 
        reconstructed, 
        args.future_points
    )
    
    logger.info("WaveLogic trading system run completed successfully")
    
    # Print final signal
    signal_desc = "BUY" if signal_result['signal'] > 0 else "SELL" if signal_result['signal'] < 0 else "NEUTRAL"
    print(f"\nFinal Signal: {signal_desc} with confidence {signal_result['confidence']:.2f}")
    print(f"Description: {signal_result['description']}")
    print(f"\nVisualizations saved to 'results' directory")

if __name__ == "__main__":
    main()
