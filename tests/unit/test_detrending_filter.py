"""
Unit tests for the detrending filter
"""
import unittest
import numpy as np
import pandas as pd
from wavelogic.preprocessing.detrending_filter import DetrendingFilter

class TestDetrendingFilter(unittest.TestCase):
    
    def setUp(self):
        # Create sample data with a known trend
        x = np.linspace(0, 10, 100)
        trend = 2 * x + 3  # Linear trend: 2x + 3
        noise = np.random.normal(0, 1, 100)
        self.data = trend + noise
        self.series = pd.Series(self.data)
        
    def test_linear_detrend(self):
        # Test linear detrending
        detrend_filter = DetrendingFilter(method='linear')
        detrended, trend = detrend_filter.detrend(self.data)
        
        # Check that the trend is close to the original trend
        x = np.arange(len(self.data))
        expected_trend = 2 * x + 3
        self.assertTrue(np.allclose(trend, expected_trend, rtol=0.1))
        
        # Check that the detrended data has mean close to zero
        self.assertTrue(abs(np.mean(detrended)) < 0.5)
        
    def test_polynomial_detrend(self):
        # Create data with polynomial trend
        x = np.linspace(0, 10, 100)
        trend = 0.5 * x**2 + 2 * x + 3  # Quadratic trend
        noise = np.random.normal(0, 1, 100)
        data = trend + noise
        
        # Test polynomial detrending
        detrend_filter = DetrendingFilter(method='polynomial')
        detrended, recovered_trend = detrend_filter.detrend(data, degree=2)
        
        # Check that the trend is close to the original trend
        self.assertTrue(np.allclose(recovered_trend, trend, rtol=0.1))
        
        # Check that the detrended data has mean close to zero
        self.assertTrue(abs(np.mean(detrended)) < 0.5)
        
    def test_moving_average_detrend(self):
        # Test moving average detrending
        detrend_filter = DetrendingFilter(method='moving_average')
        detrended, trend = detrend_filter.detrend(self.data, window=10)
        
        # Check that the detrended data has mean close to zero
        self.assertTrue(abs(np.mean(detrended)) < 0.5)
        
    def test_pandas_series_input(self):
        # Test with pandas Series input
        detrend_filter = DetrendingFilter(method='linear')
        detrended, trend = detrend_filter.detrend(self.series)
        
        # Check that the output is also a pandas Series
        self.assertIsInstance(detrended, pd.Series)
        self.assertIsInstance(trend, pd.Series)
        
        # Check that the index is preserved
        self.assertTrue(detrended.index.equals(self.series.index))
        self.assertTrue(trend.index.equals(self.series.index))

if __name__ == '__main__':
    unittest.main()
