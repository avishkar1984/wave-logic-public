import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from wavelogic.transform.adaptive_fourier import AdaptiveFourierTransform
from wavelogic.preprocessing.detrending_filter import DetrendingFilter
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def evaluate_prediction_accuracy(price_data, window_size=120, prediction_horizon=30, step_size=10):
    """
    Perform walk-forward testing of Fourier-based predictions
    
    Args:
        price_data (pd.Series): Original price data
        window_size (int): Size of the rolling window for analysis
        prediction_horizon (int): Number of points to predict forward
        step_size (int): Number of points to move forward in each iteration
        
    Returns:
        dict: Dictionary containing performance metrics
    """
    # Initialize components
    detrend_filter = DetrendingFilter(method='hodrick_prescott')
    fourier = AdaptiveFourierTransform(min_window_size=20, max_window_size=window_size)
    
    # Prepare results containers
    actual_values = []
    predicted_values = []
    timestamps = []
    
    # Walk-forward analysis
    for i in range(window_size, len(price_data) - prediction_horizon, step_size):
        # Get the training window
        train_data = price_data.iloc[i-window_size:i]
        
        # Detrend the training data
        detrended, trend = detrend_filter.detrend(train_data)
        
        # Apply Fourier transform
        transform_result = fourier.transform(detrended, adaptive=True)
        
        # Create time array for reconstruction (past + future)
        t = np.arange(len(detrended) + prediction_horizon)
        
        # Reconstruct signal using dominant cycles
        reconstructed = np.zeros(len(t))
        for cycle in transform_result['dominant_cycles']:
            amplitude = cycle['amplitude']
            frequency = cycle['frequency']
            phase = cycle['phase']
            reconstructed += amplitude * np.cos(2 * np.pi * frequency * t + phase)
        
        # Get the prediction part
        prediction = reconstructed[-prediction_horizon:]
        
        # Get the actual future detrended values
        future_actual = price_data.iloc[i:i+prediction_horizon]
        future_detrended, _ = detrend_filter.detrend(future_actual)
        
        # Store results
        actual_values.append(future_detrended.values)
        predicted_values.append(prediction)
        timestamps.append(price_data.index[i])
    
    # Convert to arrays for easier analysis
    actual_array = np.vstack(actual_values)
    predicted_array = np.vstack(predicted_values)
    
    # Calculate metrics
    metrics = calculate_performance_metrics(actual_array, predicted_array)
    
    # Visualize results
    visualize_prediction_performance(actual_array, predicted_array, timestamps, prediction_horizon)
    
    return metrics

def calculate_performance_metrics(actual, predicted):
    """Calculate various performance metrics for predictions"""
    # Overall metrics
    mse = mean_squared_error(actual.flatten(), predicted.flatten())
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual.flatten(), predicted.flatten())
    r2 = r2_score(actual.flatten(), predicted.flatten())
    
    # Directional accuracy
    actual_direction = np.sign(np.diff(actual, axis=1))
    predicted_direction = np.sign(np.diff(predicted, axis=1))
    direction_match = np.mean(actual_direction == predicted_direction)
    
    # Horizon-specific metrics
    horizon_rmse = np.sqrt(np.mean((actual - predicted)**2, axis=0))
    
    return {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'Directional_Accuracy': direction_match,
        'Horizon_RMSE': horizon_rmse.tolist()
    }

def visualize_prediction_performance(actual, predicted, timestamps, horizon):
    """Visualize prediction performance"""
    # Plot overall RMSE by horizon
    plt.figure(figsize=(12, 6))
    horizon_rmse = np.sqrt(np.mean((actual - predicted)**2, axis=0))
    plt.plot(range(1, horizon+1), horizon_rmse)
    plt.title('RMSE by Prediction Horizon')
    plt.xlabel('Days Ahead')
    plt.ylabel('RMSE')
    plt.grid(True)
    plt.savefig('results/prediction_rmse_by_horizon.png')
    
    # Plot a few sample predictions
    num_samples = min(5, len(timestamps))
    plt.figure(figsize=(15, 10))
    for i in range(num_samples):
        plt.subplot(num_samples, 1, i+1)
        plt.plot(actual[i], label='Actual')
        plt.plot(predicted[i], label='Predicted')
        plt.title(f'Prediction from {timestamps[i]}')
        plt.legend()
        plt.grid(True)
    plt.tight_layout()
    plt.savefig('results/sample_predictions.png')
    
    # Plot directional accuracy
    actual_direction = np.sign(np.diff(actual, axis=1))
    predicted_direction = np.sign(np.diff(predicted, axis=1))
    direction_accuracy = np.mean(actual_direction == predicted_direction, axis=0)
    
    plt.figure(figsize=(12, 6))
    plt.plot(range(1, horizon), direction_accuracy)
    plt.title('Directional Accuracy by Horizon')
    plt.xlabel('Days Ahead')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.savefig('results/directional_accuracy_by_horizon.png')