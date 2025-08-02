"""
Wave Visualizer
Provides visualization tools for the WaveLogic trading system
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
import logging
from pathlib import Path
import os

# Set up logging
logger = logging.getLogger(__name__)

class WaveVisualizer:
    """
    Visualization tools for the WaveLogic trading system
    """
    
    def __init__(self, save_dir='results'):
        """
        Initialize the visualizer
        
        Args:
            save_dir (str): Directory to save visualization outputs
        """
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.style = {
            'figsize': (14, 10),
            'price_color': '#1f77b4',
            'trend_color': '#ff7f0e',
            'detrended_color': '#2ca02c',
            'buy_color': 'green',
            'sell_color': 'red',
            'neutral_color': 'gray',
            'grid': True,
            'alpha': 0.8
        }
        logger.info(f"WaveVisualizer initialized with save directory: {save_dir}")
    
    def plot_detrending_comparison(self, original_data, detrended_results, filename=None):
        """
        Plot comparison of different detrending methods
        
        Args:
            original_data (pandas.Series): Original price data
            detrended_results (dict): Dictionary of detrended data and trends
            filename (str, optional): Filename to save the plot
        """
        methods = list(detrended_results.keys())
        
        plt.figure(figsize=self.style['figsize'])
        
        # Original data
        plt.subplot(len(methods) + 1, 1, 1)
        plt.plot(original_data, color=self.style['price_color'])
        plt.title('Original Price Data')
        plt.grid(self.style['grid'])
        
        # Detrended data
        for i, method in enumerate(methods):
            detrended, trend = detrended_results[method]
            
            plt.subplot(len(methods) + 1, 1, i + 2)
            plt.plot(original_data, label='Original', alpha=0.3, color=self.style['price_color'])
            plt.plot(trend, label='Trend', linewidth=2, color=self.style['trend_color'])
            plt.title(f'{method.capitalize()} Detrending')
            plt.legend()
            plt.grid(self.style['grid'])
        
        plt.tight_layout()
        
        if filename:
            save_path = os.path.join(self.save_dir, filename)
            plt.savefig(save_path)
            logger.info(f"Saved detrending comparison to {save_path}")
        
        return plt.gcf()
    
    def plot_fourier_spectrum(self, transform_result, title="Frequency Spectrum", filename=None):
        """
        Plot the frequency spectrum from transform results
        
        Args:
            transform_result (dict): Transform results from AdaptiveFourierTransform
            title (str): Plot title
            filename (str, optional): Filename to save the plot
        """
        plt.figure(figsize=(12, 6))
        
        # Plot the amplitude spectrum
        plt.subplot(1, 2, 1)
        plt.plot(transform_result['frequencies'], transform_result['amplitudes'])
        plt.title(f"{title} - Amplitude")
        plt.xlabel('Frequency (cycles/sample)')
        plt.ylabel('Amplitude')
        plt.grid(self.style['grid'])
        
        # Highlight dominant frequencies
        for cycle in transform_result['dominant_cycles']:
            plt.axvline(x=cycle['frequency'], color='r', linestyle='--', alpha=0.5)
        
        # Plot the phase spectrum
        plt.subplot(1, 2, 2)
        plt.plot(transform_result['frequencies'], transform_result['phases'])
        plt.title(f"{title} - Phase")
        plt.xlabel('Frequency (cycles/sample)')
        plt.ylabel('Phase (radians)')
        plt.grid(self.style['grid'])
        
        plt.tight_layout()
        
        if filename:
            save_path = os.path.join(self.save_dir, filename)
            plt.savefig(save_path)
            logger.info(f"Saved Fourier spectrum to {save_path}")
        
        return plt.gcf()
    
    def plot_signal_dashboard(self, price_data, detrended_data, signal_result, 
                             reconstructed=None, future_points=0, filename=None):
        """
        Create a comprehensive dashboard visualization for trading signals
        
        Args:
            price_data (pandas.Series): Original price data
            detrended_data (pandas.Series): Detrended price data
            signal_result (dict): Signal information from WaveExpert
            reconstructed (array, optional): Reconstructed signal with future prediction
            future_points (int): Number of future points in the reconstruction
            filename (str, optional): Filename to save the plot
        """
        fig = plt.figure(figsize=(16, 12))
        gs = GridSpec(3, 2, figure=fig)
        
        # 1. Price chart with signal
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(price_data, label='Price', color=self.style['price_color'])
        
        # Add signal marker at the end
        signal = signal_result['signal']
        signal_color = self.style['buy_color'] if signal > 0 else self.style['sell_color'] if signal < 0 else self.style['neutral_color']
        signal_marker = '^' if signal > 0 else 'v' if signal < 0 else 'o'
        
        ax1.plot(price_data.index[-1], price_data.values[-1], marker=signal_marker, markersize=15, 
                color=signal_color, label=signal_result['description'])
        
        ax1.set_title('Price Chart with Trading Signal')
        ax1.legend()
        ax1.grid(self.style['grid'])
        
        # Format x-axis dates
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
        
        # 2. Detrended data
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.plot(detrended_data, label='Detrended', color=self.style['detrended_color'])
        ax2.set_title('Detrended Data')
        ax2.legend()
        ax2.grid(self.style['grid'])
        
        # 3. Reconstructed signal with prediction
        ax3 = fig.add_subplot(gs[1, 1])
        
        if reconstructed is not None and len(reconstructed) > 0:
            # Plot the past data (original vs reconstructed)
            ax3.plot(detrended_data.values, label='Original Detrended', color=self.style['detrended_color'])
            ax3.plot(reconstructed[:len(detrended_data)], label='Reconstructed', alpha=0.7, color='blue')
            
            # Plot the future prediction if available
            if future_points > 0:
                # Create future dates for x-axis
                last_date = detrended_data.index[-1]
                if isinstance(last_date, pd.Timestamp):
                    future_dates = [last_date + pd.Timedelta(days=i+1) for i in range(future_points)]
                    future_indices = np.arange(len(detrended_data), len(detrended_data) + future_points)
                    
                    # Plot prediction
                    ax3.plot(future_indices, reconstructed[len(detrended_data):], 'r--', label='Prediction')
                    
                    # Add vertical line at current time
                    ax3.axvline(x=len(detrended_data)-1, color='k', linestyle='--', alpha=0.3)
        
        ax3.set_title('Reconstructed Signal with Prediction')
        ax3.legend()
        ax3.grid(self.style['grid'])
        
        # 4. Rule contributions
        ax4 = fig.add_subplot(gs[2, :])
        
        rule_names = []
        confidences = []
        colors = []
        
        for rule_name, rule_data in signal_result['rule_signals'].items():
            rule_names.append(rule_name)
            
            # Scale confidence by weight and signal direction
            weighted_conf = rule_data['confidence'] * rule_data['weight'] * rule_data['signal']
            confidences.append(weighted_conf)
            
            # Set color based on signal direction
            if rule_data['signal'] > 0:
                colors.append(self.style['buy_color'])
            elif rule_data['signal'] < 0:
                colors.append(self.style['sell_color'])
            else:
                colors.append(self.style['neutral_color'])
        
        # Create horizontal bar chart
        y_pos = np.arange(len(rule_names))
        ax4.barh(y_pos, confidences, color=colors)
        ax4.set_yticks(y_pos)
        ax4.set_yticklabels(rule_names)
        ax4.set_xlabel('Weighted Confidence (negative = sell, positive = buy)')
        ax4.set_title('Rule Contributions to Signal')
        
        # Add threshold lines
        # Use the threshold from signal_result if available, otherwise use a default value
        threshold = signal_result.get('confidence_threshold', 0.65)  # Default to 0.65 if not present
        ax4.axvline(x=threshold, color='green', linestyle='--', alpha=0.5, label='Buy Threshold')
        ax4.axvline(x=-threshold, color='red', linestyle='--', alpha=0.5, label='Sell Threshold')
        ax4.legend()
        
        plt.tight_layout()
        
        if filename:
            save_path = os.path.join(self.save_dir, filename)
            plt.savefig(save_path)
            logger.info(f"Saved signal dashboard to {save_path}")
        
        return fig
    
    def plot_signals_history(self, signals_df, price_data=None, filename=None):
        """
        Plot historical trading signals
        
        Args:
            signals_df (pandas.DataFrame): DataFrame with historical signals
            price_data (pandas.Series, optional): Price data for the same period
            filename (str, optional): Filename to save the plot
        """
        plt.figure(figsize=self.style['figsize'])
        
        # If price data is provided, plot it
        if price_data is not None:
            plt.plot(price_data.index, price_data.values, label='Price', color=self.style['price_color'])
        else:
            # Plot just the prices from signals
            plt.plot(signals_df['date'], signals_df['price'], label='Price', color=self.style['price_color'])
        
        # Plot buy signals
        buy_signals = signals_df[signals_df['signal'] > 0]
        if not buy_signals.empty:
            plt.scatter(buy_signals['date'], buy_signals['price'], 
                       marker='^', color=self.style['buy_color'], s=100, label='Buy Signal')
        
        # Plot sell signals
        sell_signals = signals_df[signals_df['signal'] < 0]
        if not sell_signals.empty:
            plt.scatter(sell_signals['date'], sell_signals['price'], 
                       marker='v', color=self.style['sell_color'], s=100, label='Sell Signal')
        
        plt.title('Historical Trading Signals')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.legend()
        plt.grid(self.style['grid'])
        
        # Format x-axis dates
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(plt.gca().xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        
        if filename:
            save_path = os.path.join(self.save_dir, filename)
            plt.savefig(save_path)
            logger.info(f"Saved signals history to {save_path}")
        
        return plt.gcf()
