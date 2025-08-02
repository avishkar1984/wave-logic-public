"""
Wave Expert System
Implements an expert rule engine for trading decisions based on wave analysis
"""

import numpy as np
import pandas as pd
import logging
from datetime import datetime, timedelta

# Set up logging
logger = logging.getLogger(__name__)

class WaveExpert:
    """
    Expert system for trading decisions based on wave analysis
    """
    
    def __init__(self, confidence_threshold=0.65):
        """
        Initialize the wave expert system
        
        Args:
            confidence_threshold (float): Threshold for signal confidence (0-1)
        """
        self.confidence_threshold = confidence_threshold
        self.rules = []
        self._setup_rules()
        logger.info(f"WaveExpert initialized with confidence threshold: {confidence_threshold}")
    
    def _setup_rules(self):
        """Set up the expert system rules"""
        # Rule format: (rule_function, weight)
        self.rules = [
            (self._rule_cycle_alignment, 0.4),
            (self._rule_momentum, 0.3),
            (self._rule_cycle_strength, 0.2),
            (self._rule_cycle_duration, 0.1)
        ]
        
        logger.info(f"Set up {len(self.rules)} trading rules")
    
    def _rule_cycle_alignment(self, cycles, price_data, detrended_data):
        """
        Rule: Check if multiple cycles are aligned in the same direction
        
        Returns:
            tuple: (signal, confidence) where signal is -1 (sell), 0 (neutral), or 1 (buy)
        """
        if len(cycles) < 2:
            return 0, 0.0
        
        # Calculate the current phase of each cycle
        current_phases = []
        for cycle in cycles:
            period = cycle['period']
            phase = cycle['phase']
            
            # Normalize to current position in the cycle
            current_phase = (len(detrended_data) % period) / period * 2 * np.pi + phase
            current_phase = current_phase % (2 * np.pi)
            current_phases.append(current_phase)
        
        # Count cycles in rising and falling phases
        rising = sum(1 for phase in current_phases if 0 <= phase < np.pi)
        falling = len(current_phases) - rising
        
        # Calculate alignment confidence
        if rising > falling:
            alignment_ratio = rising / len(current_phases)
            return 1, alignment_ratio
        elif falling > rising:
            alignment_ratio = falling / len(current_phases)
            return -1, alignment_ratio
        else:
            return 0, 0.5
    
    def _rule_momentum(self, cycles, price_data, detrended_data):
        """
        Rule: Check momentum based on recent price movements
        
        Returns:
            tuple: (signal, confidence) where signal is -1 (sell), 0 (neutral), or 1 (buy)
        """
        # Use the last 10 points for short-term momentum
        window = min(10, len(detrended_data))
        if window < 5:  # Need at least 5 points for meaningful momentum
            return 0, 0.0
            
        recent_data = detrended_data[-window:]
        
        # Calculate momentum indicators
        slope = np.polyfit(np.arange(window), recent_data, 1)[0]
        
        # Normalize the slope to a confidence value between 0 and 1
        max_expected_slope = np.std(detrended_data) * 0.5
        confidence = min(abs(slope) / max_expected_slope, 1.0)
        
        if slope > 0:
            return 1, confidence
        elif slope < 0:
            return -1, confidence
        else:
            return 0, 0.0
    
    def _rule_cycle_strength(self, cycles, price_data, detrended_data):
        """
        Rule: Evaluate the strength of dominant cycles
        
        Returns:
            tuple: (signal, confidence) where signal is -1 (sell), 0 (neutral), or 1 (buy)
        """
        if not cycles:
            return 0, 0.0
            
        # Calculate total amplitude and weighted direction
        total_amplitude = sum(cycle['amplitude'] for cycle in cycles)
        if total_amplitude == 0:
            return 0, 0.0
            
        # Calculate weighted direction based on cycle phase
        weighted_direction = 0
        for cycle in cycles:
            period = cycle['period']
            phase = cycle['phase']
            amplitude = cycle['amplitude']
            
            # Determine current position in cycle
            current_phase = (len(detrended_data) % period) / period * 2 * np.pi + phase
            current_phase = current_phase % (2 * np.pi)
            
            # Calculate direction: positive in first half of cycle, negative in second half
            if current_phase < np.pi:
                direction = 1
            else:
                direction = -1
                
            weighted_direction += direction * amplitude
            
        # Normalize to get confidence
        signal = 1 if weighted_direction > 0 else -1 if weighted_direction < 0 else 0
        confidence = min(abs(weighted_direction) / total_amplitude, 1.0)
        
        return signal, confidence
    
    def _rule_cycle_duration(self, cycles, price_data, detrended_data):
        """
        Rule: Consider where we are in the dominant cycle duration
        
        Returns:
            tuple: (signal, confidence) where signal is -1 (sell), 0 (neutral), or 1 (buy)
        """
        if not cycles:
            return 0, 0.0
            
        # Focus on the most dominant cycle
        dominant_cycle = cycles[0]
        period = dominant_cycle['period']
        phase = dominant_cycle['phase']
        
        # Calculate current position in the cycle (0 to 1)
        cycle_position = (len(detrended_data) % period) / period
        
        # Adjust for phase
        phase_offset = phase / (2 * np.pi)
        cycle_position = (cycle_position + phase_offset) % 1.0
        
        # Early in cycle (first 25%) - bullish
        if cycle_position < 0.25:
            return 1, 1.0 - (cycle_position / 0.25)
        # Late in cycle (last 25%) - bearish
        elif cycle_position > 0.75:
            return -1, (cycle_position - 0.75) / 0.25
        # Middle of cycle - less confident
        else:
            # Normalize to 0-1 range within the middle section
            mid_position = (cycle_position - 0.25) / 0.5
            if mid_position < 0.5:  # First half of middle section - still bullish but less confident
                return 1, 0.5 - mid_position
            else:  # Second half of middle section - becoming bearish
                return -1, mid_position - 0.5
    
    def generate_signal(self, cycles, price_data, detrended_data):
        """
        Generate trading signal based on expert rules
        
        Args:
            cycles (list): List of dominant cycles from Fourier analysis
            price_data (pandas.Series): Original price data
            detrended_data (pandas.Series): Detrended price data
            
        Returns:
            dict: Signal information including direction, confidence, and rule contributions
        """
        if not cycles or len(cycles) == 0:
            return {
                'signal': 0,
                'confidence': 0.0,
                'description': 'No cycles detected',
                'rule_signals': {}
            }
            
        # Apply each rule and collect signals
        rule_signals = {}
        weighted_signal = 0
        total_weight = 0
        
        for rule_func, weight in self.rules:
            rule_name = rule_func.__name__.replace('_rule_', '')
            signal, confidence = rule_func(cycles, price_data, detrended_data)
            
            rule_signals[rule_name] = {
                'signal': signal,
                'confidence': confidence,
                'weight': weight
            }
            
            weighted_signal += signal * confidence * weight
            total_weight += weight
            
        # Calculate overall signal and confidence
        if total_weight > 0:
            normalized_signal = weighted_signal / total_weight
        else:
            normalized_signal = 0
            
        # Determine final signal direction and confidence
        if normalized_signal > 0:
            signal = 1
            confidence = normalized_signal
        elif normalized_signal < 0:
            signal = -1
            confidence = -normalized_signal
        else:
            signal = 0
            confidence = 0.0
            
        # Generate signal description
        if signal == 1 and confidence >= self.confidence_threshold:
            description = f"BUY signal with {confidence:.2f} confidence"
        elif signal == -1 and confidence >= self.confidence_threshold:
            description = f"SELL signal with {confidence:.2f} confidence"
        else:
            description = f"NEUTRAL with {confidence:.2f} confidence"
            
        return {
            'signal': signal,
            'confidence': confidence,
            'description': description,
            'rule_signals': rule_signals,
            'threshold_met': confidence >= self.confidence_threshold
        }