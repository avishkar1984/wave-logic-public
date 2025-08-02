"""
Run Wave Expert System
This script applies the expert system to generate trading signals based on wave analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import logging
from wavelogic.expert_system.wave_expert import WaveExpert
from wavelogic.transform.adaptive_fourier import AdaptiveFourierTransform

# Set up logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_data():
    """
    Load original price data, detrended data, and dominant cycles
    
    Returns:
        tuple: (price_data, detrended_data, dominant_cycles)
    """
    # Try to find the most recent BTCUSD data file
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")
    btc_files = [f for f in os.listdir(data_dir) if "BTCUSD" in f or "X_BTCUSD" in f]
    
    if not btc_files:
        logger.error("No BTCUSD data files found in data/raw directory")
        return None, None, None
    
    # Use the most recent file
    latest_file = max(btc_files, key=lambda f: os.path.getmtime(os.path.join(data_dir, f)))
    price_data_path = os.path.join(data_dir, latest_file)
    
    # Load price data
    try:
        price_data = pd.read_csv(price_data_path, index_col='timestamp', parse_dates=True)['close']
        logger.info(f"Loaded price data from {price_data_path}")
    except Exception as e:
        logger.error(f"Error loading price data: {e}")
        return None, None, None
    
    # Load detrended data
    detrended_path = 'data/processed/detrended_hodrick_prescott.csv'
    try:
        detrended_data = pd.read_csv(detrended_path, index_col=0, parse_dates=True).squeeze()
        logger.info(f"Loaded detrended data from {detrended_path}")
    except Exception as e:
        logger.error(f"Error loading detrended data: {e}")
        return price_data, None, None
    
    # Load dominant cycles
    cycles_path = 'data/processed/btcusd_dominant_cycles.csv'
    try:
        cycles_df = pd.read_csv(cycles_path)
        dominant_cycles = cycles_df.to_dict('records')
        logger.info(f"Loaded {len(dominant_cycles)} dominant cycles from {cycles_path}")
    except Exception as e:
        logger.error(f"Error loading dominant cycles: {e}")
        return price_data, detrended_data, None
    
    return price_data, detrended_data, dominant_cycles

def run_expert_system():
    """Run the expert system to generate trading signals"""
    # Load data
    price_data, detrended_data, dominant_cycles = load_data()
    
    if price_data is None or detrended_data is None or dominant_cycles is None:
        logger.error("Missing required data. Run detrending and Fourier analysis first.")
        return
    
    # Initialize expert system
    expert = WaveExpert(confidence_threshold=0.65)
    
    # Generate signal
    signal_result = expert.generate_signal(dominant_cycles, price_data, detrended_data)
    
    # Display signal information
    logger.info(f"Signal: {signal_result['description']}")
    logger.info(f"Confidence: {signal_result['confidence']:.4f}")
    logger.info(f"Threshold met: {signal_result['threshold_met']}")
    
    # Display rule contributions
    logger.info("Rule contributions:")
    for rule_name, rule_data in signal_result['rule_signals'].items():
        direction = "BUY" if rule_data['signal'] > 0 else "SELL" if rule_data['signal'] < 0 else "NEUTRAL"
        logger.info(f"  {rule_name}: {direction} (confidence: {rule_data['confidence']:.2f}, weight: {rule_data['weight']:.2f})")
    
    # Visualize the signal on the price chart
    plt.figure(figsize=(12, 8))
    
    # Plot price data
    plt.subplot(2, 1, 1)
    plt.plot(price_data.values, label='Price')
    plt.title('BTCUSD Price with Trading Signal')
    
    # Add signal marker at the end
    signal_color = 'green' if signal_result['signal'] > 0 else 'red' if signal_result['signal'] < 0 else 'gray'
    signal_marker = '^' if signal_result['signal'] > 0 else 'v' if signal_result['signal'] < 0 else 'o'
    
    plt.plot(len(price_data)-1, price_data.values[-1], marker=signal_marker, markersize=15, 
             color=signal_color, label=signal_result['description'])
    
    plt.legend()
    plt.grid(True)
    
    # Plot detrended data
    plt.subplot(2, 1, 2)
    plt.plot(detrended_data.values, label='Detrended')
    plt.title('Detrended Data')
    
    # Add signal marker at the end
    plt.plot(len(detrended_data)-1, detrended_data.values[-1], marker=signal_marker, markersize=15, 
             color=signal_color)
    
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('results/btcusd_trading_signal.png')
    plt.show()
    
    # Save signal result
    signal_df = pd.DataFrame({
        'date': [price_data.index[-1]],
        'price': [price_data.values[-1]],
        'signal': [signal_result['signal']],
        'confidence': [signal_result['confidence']],
        'description': [signal_result['description']],
        'threshold_met': [signal_result['threshold_met']]
    })
    
    # Append to signals history file or create new one
    signals_path = 'data/processed/trading_signals.csv'
    if os.path.exists(signals_path):
        signals_history = pd.read_csv(signals_path, parse_dates=['date'])
        signals_history = pd.concat([signals_history, signal_df], ignore_index=True)
    else:
        signals_history = signal_df
    
    signals_history.to_csv(signals_path, index=False)
    logger.info(f"Saved signal to {signals_path}")

if __name__ == "__main__":
    run_expert_system()