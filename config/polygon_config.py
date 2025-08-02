"""
Polygon API Configuration
This module contains configuration settings for the Polygon API
"""

# Default configuration for Polygon API
DEFAULT_CONFIG = {
    # API settings
    "base_url": "https://api.polygon.io",
    
    # Default download parameters
    "default_ticker": "X:BTCUSD",
    "default_timespan": "day",
    "default_limit": 1000,
    
    # Rate limiting settings
    "rate_limit_per_minute": 5,  # Conservative limit to avoid hitting API rate limits
    
    # Retry settings
    "max_retries": 3,
    "retry_delay": 5,  # seconds
}

# Mapping of common crypto tickers
CRYPTO_TICKERS = {
    "BTC": "X:BTCUSD",
    # "ETH": "X:ETHUSD",
    # "LTC": "X:LTCUSD",
    # "XRP": "X:XRPUSD",
    # "BCH": "X:BCHUSD",
    # "ADA": "X:ADAUSD",
    # "DOT": "X:DOTUSD",
    # "LINK": "X:LINKUSD",
    # "BNB": "X:BNBUSD",
    # "DOGE": "X:DOGEUSD",
}

# Timespan mapping
TIMESPAN_MAPPING = {
    "1m": "minute",
    "1h": "hour",
    "1d": "day",
    "1w": "week",
    "1mo": "month",
    "1q": "quarter",
    "1y": "year",
}
