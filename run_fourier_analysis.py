"""
Run Fourier Analysis
This script applies adaptive Fourier transform to detrended data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import logging
from wavelogic.transform.adaptive_fourier import AdaptiveFourierTransform
from wavelogic.visualization.wave_visualizer import WaveVisualizer

# Set up logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_detrended_data():
    """
    Load detrended data from processed directory
    
    Returns:
        pandas.Series: Detrended data
    """
    detrended_path = 'data/processed/detrended_hodrick_prescott.csv'
    try:
        detrended_data = pd.read_csv(detrended_path, index_col=0, parse_dates=True).squeeze()
        logger.info(f"Loaded detrended data from {detrended_path}")
        return detrended_data
    except Exception as e:
        logger.error(f"Error loading detrended data: {e}")
        return None

def run_fourier_analysis():
    """Run adaptive Fourier transform analysis on detrended data"""
    # Load detrended data
    detrended_data = load_detrended_data()
    
    if detrended_data is None:
        logger.error("No detrended data available. Run detrending first.")
        return
    
    # Initialize transform and visualizer
    fourier = AdaptiveFourierTransform(min_window_size=20, max_window_size=120)
    visualizer = WaveVisualizer(save_dir='results')
    
    # Apply transform
    logger.info("Applying adaptive Fourier transform...")
    transform_result = fourier.transform(detrended_data, adaptive=True)
    
    # Log dominant cycles
    logger.info(f"Found {len(transform_result['dominant_cycles'])} dominant cycles:")
    for i, cycle in enumerate(transform_result['dominant_cycles']):
        logger.info(f"  Cycle {i+1}: Period = {cycle['period']:.2f}, Amplitude = {cycle['amplitude']:.4f}")
    
    # Visualize frequency spectrum
    visualizer.plot_fourier_spectrum(
        transform_result, 
        title="BTCUSD Frequency Spectrum",
        filename="btcusd_frequency_spectrum.png"
    )
    
    # Reconstruct signal with future prediction
    future_points = 30  # Predict 30 days into the future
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
    cycles_df.to_csv('data/processed/btcusd_dominant_cycles.csv', index=False)
    logger.info(f"Saved {len(dominant_cycles)} dominant cycles to data/processed/btcusd_dominant_cycles.csv")
    
    # Plot original vs reconstructed with future prediction
    plt.figure(figsize=(12, 8))
    
    # Plot past data
    plt.plot(detrended_data.values, label='Original Detrended', color='blue')
    plt.plot(reconstructed[:len(detrended_data)], label='Reconstructed', color='green', alpha=0.7)
    
    # Plot future prediction
    plt.plot(np.arange(len(detrended_data)-1, len(detrended_data) + future_points), 
             reconstructed[len(detrended_data)-1:], 'r--', label='Prediction')
    
    # Add vertical line at current time
    plt.axvline(x=len(detrended_data)-1, color='k', linestyle='--', alpha=0.3)
    
    plt.title('BTCUSD Detrended Data: Original vs Reconstructed with Prediction')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('results/btcusd_reconstruction_prediction.png')
    
    logger.info("Fourier analysis completed successfully")
    
    # Return results for potential further processing
    return {
        'transform_result': transform_result,
        'reconstructed': reconstructed,
        'future_points': future_points
    }

if __name__ == "__main__":
    run_fourier_analysis()