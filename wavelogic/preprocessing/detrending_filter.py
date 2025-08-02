"""
Detrending filter for preprocessing financial time series
"""
import numpy as np
import pandas as pd
from scipy import signal
import logging

logger = logging.getLogger(__name__)

class DetrendingFilter:
    """Implements various detrending methods for financial time series"""
    
    def __init__(self, method='polynomial'):
        """Initialize the detrending filter
        
        Args:
            method: Detrending method ('linear', 'polynomial', 'moving_average', 'hodrick_prescott')
        """
        self.method = method
        logger.info(f"DetrendingFilter initialized with method: {method}")
        
    def detrend(self, data, **kwargs):
        """Apply detrending to the input data
        
        Args:
            data: Input time series (pandas Series or numpy array)
            **kwargs: Additional parameters for specific detrending methods
            
        Returns:
            Detrended data and the trend component
        """
        if self.method == 'linear':
            return self._linear_detrend(data)
        elif self.method == 'polynomial':
            degree = kwargs.get('degree', 2)
            return self._polynomial_detrend(data, degree)
        elif self.method == 'moving_average':
            window = kwargs.get('window', 20)
            return self._moving_average_detrend(data, window)
        elif self.method == 'hodrick_prescott':
            lamb = kwargs.get('lambda', 1600)
            return self._hodrick_prescott_detrend(data, lamb)
        else:
            raise ValueError(f"Unknown detrending method: {self.method}")
    
    def _linear_detrend(self, data):
        """Apply linear detrending
        
        Args:
            data: Input time series
            
        Returns:
            Tuple of (detrended_data, trend)
        """
        x = np.arange(len(data))
        
        if isinstance(data, pd.Series):
            y = data.values
            idx = data.index
        else:
            y = data
            idx = None
        
        # Fit linear trend
        coeffs = np.polyfit(x, y, 1)
        trend = np.polyval(coeffs, x)
        
        # Remove trend
        detrended = y - trend
        
        if idx is not None:
            return pd.Series(detrended, index=idx), pd.Series(trend, index=idx)
        else:
            return detrended, trend
    
    def _polynomial_detrend(self, data, degree=2):
        """Apply polynomial detrending
        
        Args:
            data: Input time series
            degree: Degree of the polynomial
            
        Returns:
            Tuple of (detrended_data, trend)
        """
        x = np.arange(len(data))
        
        if isinstance(data, pd.Series):
            y = data.values
            idx = data.index
        else:
            y = data
            idx = None
        
        # Fit polynomial trend
        coeffs = np.polyfit(x, y, degree)
        trend = np.polyval(coeffs, x)
        
        # Remove trend
        detrended = y - trend
        
        if idx is not None:
            return pd.Series(detrended, index=idx), pd.Series(trend, index=idx)
        else:
            return detrended, trend
    
    def _moving_average_detrend(self, data, window=20):
        """Apply moving average detrending
        
        Args:
            data: Input time series
            window: Moving average window size
            
        Returns:
            Tuple of (detrended_data, trend)
        """
        if isinstance(data, pd.Series):
            y = data.values
            idx = data.index
            trend = pd.Series(data).rolling(window=window, center=True).mean()
            # Fill NaN values at the edges
            trend = trend.fillna(method='bfill').fillna(method='ffill')
            detrended = data - trend
            return detrended, trend
        else:
            # For numpy arrays
            y = np.array(data)
            # Create a simple moving average
            weights = np.ones(window) / window
            trend = np.convolve(y, weights, mode='same')
            
            # Fix the edges (convolution artifacts)
            half_window = window // 2
            for i in range(half_window):
                # Start edge
                if i < half_window:
                    window_size = i + half_window + 1
                    weights = np.ones(window_size) / window_size
                    trend[i] = np.sum(y[:window_size] * weights)
                
                # End edge
                if i < half_window:
                    window_size = i + half_window + 1
                    weights = np.ones(window_size) / window_size
                    trend[-(i+1)] = np.sum(y[-window_size:] * weights)
            
            detrended = y - trend
            return detrended, trend
    
    def _hodrick_prescott_detrend(self, data, lamb=1600):
        """Apply Hodrick-Prescott filter for detrending
        
        Args:
            data: Input time series
            lamb: Smoothing parameter
            
        Returns:
            Tuple of (detrended_data, trend)
        """
        try:
            from statsmodels.tsa.filters.hp_filter import hpfilter
            
            if isinstance(data, pd.Series):
                y = data.values
                idx = data.index
            else:
                y = data
                idx = None
            
            # Apply Hodrick-Prescott filter
            cycle, trend = hpfilter(y, lamb)
            
            if idx is not None:
                return pd.Series(cycle, index=idx), pd.Series(trend, index=idx)
            else:
                return cycle, trend
        except ImportError:
            logger.warning("statsmodels not installed. Using scipy signal for HP filter.")
            # Fallback to a simple implementation
            return self._polynomial_detrend(data, degree=3)