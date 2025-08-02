"""
Polygon API Data Downloader
This module provides functionality to download cryptocurrency data from Polygon.io API
"""

import os
import pandas as pd
from datetime import datetime, timedelta
import logging
from polygon import RESTClient

# Set up logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PolygonDownloader:
    """Class to download data from Polygon.io API"""
    
    def __init__(self, api_key):
        """
        Initialize the downloader with API key
        
        Args:
            api_key (str): Polygon.io API key
        """
        self.api_key = api_key
        self.client = RESTClient(api_key)
        
    def download_crypto_data(self, ticker="X:BTCUSD", 
                            timespan="day", 
                            from_date=None, 
                            to_date=None,
                            limit=50000,
                            output_dir=None):
        """
        Download cryptocurrency data from Polygon API in batches
        
        Args:
            ticker (str): Crypto ticker symbol (default: "X:BTCUSD")
            timespan (str): Time interval - minute, hour, day, week, month, quarter, year
            from_date (str): Start date in format YYYY-MM-DD
            to_date (str): End date in format YYYY-MM-DD
            limit (int): Maximum number of data points per request
            output_dir (str): Directory to save the data
            
        Returns:
            pandas.DataFrame: DataFrame containing the downloaded data
        """
        # Set default dates if not provided
        if not to_date:
            to_date = datetime.now().strftime("%Y-%m-%d")
        if not from_date:
            # Default to 1 year ago if not specified
            from_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        
        # Parse dates
        start_date = datetime.strptime(from_date, "%Y-%m-%d")
        end_date = datetime.strptime(to_date, "%Y-%m-%d")
        
        # Calculate total days
        total_days = (end_date - start_date).days
        
        logger.info(f"Downloading {ticker} data from {from_date} to {to_date} ({total_days} days)")
        
        # If the date range is <= 2 years (730 days), download in one batch
        if total_days <= 730:
            return self._download_single_batch(ticker, timespan, from_date, to_date, limit, output_dir)
        
        # Otherwise, download in 2-year batches
        return self._download_in_batches(ticker, timespan, start_date, end_date, limit, output_dir)

    def _download_single_batch(self, ticker, timespan, from_date, to_date, limit, output_dir):
        """Download data for a single batch (<=2 years)"""
        logger.info(f"Downloading single batch: {from_date} to {to_date}")
        
        try:
            # Use the polygon-api-client to fetch data
            aggs = []
            total_count = 0
            
            for agg in self.client.list_aggs(
                ticker=ticker,
                multiplier=1,
                timespan=timespan,
                from_=from_date,
                to=to_date,
                limit=limit
            ):
                aggs.append(agg)
                total_count += 1
                
                # Log progress every 100 records
                if total_count % 100 == 0:
                    current_date = datetime.fromtimestamp(agg.timestamp/1000)
                    logger.info(f"Retrieved {total_count} records, current date: {current_date}")
            
            logger.info(f"Total records retrieved from API: {total_count}")
            
            if not aggs:
                logger.warning(f"No data returned from Polygon API for {from_date} to {to_date}")
                return pd.DataFrame()
            
            # Convert to DataFrame
            df = pd.DataFrame([{
                'timestamp': datetime.fromtimestamp(agg.timestamp/1000),
                'open': agg.open,
                'high': agg.high,
                'low': agg.low,
                'close': agg.close,
                'volume': agg.volume,
                'transactions': getattr(agg, 'transactions', None)
            } for agg in aggs])
            
            # Set timestamp as index
            df.set_index('timestamp', inplace=True)
            
            # Log actual date range
            if not df.empty:
                logger.info(f"Actual date range in batch: {df.index.min()} to {df.index.max()}")
            
            return df
            
        except Exception as e:
            logger.error(f"Error downloading batch {from_date} to {to_date}: {e}")
            return pd.DataFrame()

    def _download_in_batches(self, ticker, timespan, start_date, end_date, limit, output_dir):
        """Download data in 2-year batches and combine"""
        all_dataframes = []
        current_start = start_date
        batch_number = 1
        
        while current_start < end_date:
            # Calculate end date for this batch (2 years from start or final end date, whichever is earlier)
            batch_end = min(current_start + timedelta(days=730), end_date)
            
            # Format dates for API call
            batch_start_str = current_start.strftime("%Y-%m-%d")
            batch_end_str = batch_end.strftime("%Y-%m-%d")
            
            logger.info(f"Downloading batch {batch_number}: {batch_start_str} to {batch_end_str}")
            
            # Download this batch
            batch_df = self._download_single_batch(
                ticker, timespan, batch_start_str, batch_end_str, limit, None
            )
            
            if not batch_df.empty:
                all_dataframes.append(batch_df)
                logger.info(f"Batch {batch_number} completed: {len(batch_df)} records")
            else:
                logger.warning(f"Batch {batch_number} returned no data")
            
            # Move to next batch
            current_start = batch_end + timedelta(days=1)
            batch_number += 1
            
            # Add a small delay between requests to be respectful to the API
            import time
            time.sleep(1)
        
        # Combine all dataframes
        if all_dataframes:
            combined_df = pd.concat(all_dataframes, axis=0)
            combined_df = combined_df.sort_index()  # Sort by timestamp
            
            # Remove any duplicate timestamps
            combined_df = combined_df[~combined_df.index.duplicated(keep='first')]
            
            logger.info(f"Combined all batches: {len(combined_df)} total records")
            logger.info(f"Final date range: {combined_df.index.min()} to {combined_df.index.max()}")
            
            # Save combined data if output directory is provided
            if output_dir:
                original_from = start_date.strftime("%Y-%m-%d")
                original_to = end_date.strftime("%Y-%m-%d")
                self._save_data(combined_df, ticker, timespan, original_from, original_to, output_dir)
            
            return combined_df
        else:
            logger.error("No data was downloaded from any batch")
            return pd.DataFrame()
    
    def _save_data(self, df, ticker, timespan, from_date, to_date, output_dir):
        """Save data to CSV file"""
        # Create directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Clean ticker symbol for filename
        clean_ticker = ticker.replace(":", "_")
        
        # Create filename
        filename = f"{clean_ticker}_{timespan}_{from_date}_to_{to_date}.csv"
        filepath = os.path.join(output_dir, filename)
        
        # Save to CSV
        df.to_csv(filepath)
        logger.info(f"Data saved to {filepath}")
