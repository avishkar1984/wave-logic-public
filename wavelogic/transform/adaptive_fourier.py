"""
Adaptive Fourier Transform Module
Implements adaptive Fourier techniques with sliding window optimization
"""

import numpy as np
import pandas as pd
from scipy import signal
import matplotlib.pyplot as plt
import logging

# Set up logging
logger = logging.getLogger(__name__)

class AdaptiveFourierTransform:
    """
    Implements adaptive Fourier transform techniques for financial time series analysis
    with dynamic window sizing and frequency band selection
    """
    
    def __init__(self, min_window_size=20, max_window_size=120, step_size=5):
        """
        Initialize the adaptive Fourier transform
        
        Args:
            min_window_size (int): Minimum window size for transform
            max_window_size (int): Maximum window size for transform
            step_size (int): Step size for window optimization
        """
        self.min_window_size = min_window_size
        self.max_window_size = max_window_size
        self.step_size = step_size
        logger.info(f"AdaptiveFourierTransform initialized with window range: {min_window_size}-{max_window_size}")
    
    def find_optimal_window(self, data):
        """
        Find the optimal window size for the given data segment
        
        Args:
            data (array-like): Input time series data
            
        Returns:
            int: Optimal window size
        """
        best_score = float('-inf')
        optimal_window = self.min_window_size
        
        # Try different window sizes
        for window_size in range(self.min_window_size, self.max_window_size + 1, self.step_size):
            if window_size >= len(data):
                break
                
            # Calculate FFT for this window size
            fft_result = np.abs(np.fft.rfft(data[-window_size:]))
            
            # Calculate score based on peak clarity and signal strength
            # Higher peaks with less noise get better scores
            peak_indices = signal.find_peaks(fft_result)[0]
            
            if len(peak_indices) > 0:
                peak_values = fft_result[peak_indices]
                non_peak_values = np.delete(fft_result, peak_indices)
                
                if len(non_peak_values) > 0:
                    # Score based on peak-to-noise ratio and peak count
                    peak_to_noise = np.mean(peak_values) / (np.mean(non_peak_values) + 1e-10)
                    peak_count_factor = np.exp(-0.1 * (len(peak_indices) - 3) ** 2)  # Prefer ~3 peaks
                    score = peak_to_noise * peak_count_factor
                    
                    if score > best_score:
                        best_score = score
                        optimal_window = window_size
        
        logger.debug(f"Optimal window size found: {optimal_window}")
        return optimal_window
    
    def transform(self, data, window_size=None, adaptive=True):
        """
        Apply adaptive Fourier transform to the input data
        
        Args:
            data (array-like): Input time series data
            window_size (int, optional): Fixed window size if adaptive=False
            adaptive (bool): Whether to use adaptive window sizing
            
        Returns:
            dict: Transform results including frequencies, amplitudes, phases, and dominant cycles
        """
        if isinstance(data, pd.Series):
            values = data.values
            index = data.index
        else:
            values = data
            index = None
        
        if adaptive:
            window_size = self.find_optimal_window(values)
        elif window_size is None:
            window_size = min(len(values), self.max_window_size)
        
        # Use only the most recent window_size data points
        segment = values[-window_size:]
        
        # Apply FFT
        fft_result = np.fft.rfft(segment)
        amplitudes = np.abs(fft_result)
        phases = np.angle(fft_result)
        
        # Calculate frequencies
        sample_freq = np.fft.rfftfreq(window_size)
        
        # Find dominant cycles (peaks in the spectrum)
        peak_indices, _ = signal.find_peaks(amplitudes, height=np.mean(amplitudes))
        
        # Sort peaks by amplitude
        sorted_peaks = sorted([(amplitudes[i], sample_freq[i], phases[i]) 
                              for i in peak_indices], reverse=True)
        
        dominant_cycles = []
        for amp, freq, phase in sorted_peaks[:5]:  # Top 5 dominant cycles
            if freq > 0:  # Skip DC component
                period = 1.0 / freq
                dominant_cycles.append({
                    'period': period,
                    'amplitude': amp,
                    'phase': phase,
                    'frequency': freq
                })
        
        result = {
            'frequencies': sample_freq,
            'amplitudes': amplitudes,
            'phases': phases,
            'window_size': window_size,
            'dominant_cycles': dominant_cycles
        }
        
        return result
    
    def reconstruct_signal(self, transform_result, length=None, future_points=0):
        """
        Reconstruct time series from Fourier components
        
        Args:
            transform_result (dict): Transform results from transform() method
            length (int, optional): Length of the reconstructed signal
            future_points (int): Number of future points to predict
            
        Returns:
            array: Reconstructed time series
        """
        if length is None:
            length = transform_result['window_size']
        
        total_length = length + future_points
        reconstructed = np.zeros(total_length)
        
        # Use only dominant cycles for reconstruction
        for cycle in transform_result['dominant_cycles']:
            freq = cycle['frequency']
            amp = cycle['amplitude']
            phase = cycle['phase']
            
            # Generate time points
            t = np.arange(total_length)
            
            # Add this component to the reconstruction
            reconstructed += amp * np.cos(2 * np.pi * freq * t + phase)
        
        return reconstructed
    
    def plot_spectrum(self, transform_result, title="Frequency Spectrum"):
        """
        Plot the frequency spectrum from transform results
        
        Args:
            transform_result (dict): Transform results from transform() method
            title (str): Plot title
        """
        plt.figure(figsize=(12, 6))
        
        # Plot the amplitude spectrum
        plt.subplot(1, 2, 1)
        plt.plot(transform_result['frequencies'], transform_result['amplitudes'])
        plt.title(f"{title} - Amplitude")
        plt.xlabel('Frequency (cycles/sample)')
        plt.ylabel('Amplitude')
        plt.grid(True)
        
        # Highlight dominant frequencies
        for cycle in transform_result['dominant_cycles']:
            plt.axvline(x=cycle['frequency'], color='r', linestyle='--', alpha=0.5)
        
        # Plot the phase spectrum
        plt.subplot(1, 2, 2)
        plt.plot(transform_result['frequencies'], transform_result['phases'])
        plt.title(f"{title} - Phase")
        plt.xlabel('Frequency (cycles/sample)')
        plt.ylabel('Phase (radians)')
        plt.grid(True)
        
        plt.tight_layout()
