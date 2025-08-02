"""
Run Polygon Data Downloader
This script downloads BTCUSD data using the Polygon API
"""

import os
import argparse
import logging
from datetime import datetime, timedelta
from wavelogic.utils.polygon_downloader import PolygonDownloader

# Set up logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Download cryptocurrency data from Polygon.io')
    
    parser.add_argument('--api-key', type=str, help='Polygon API key (or set POLYGON_API_KEY env variable)')
    parser.add_argument('--ticker', type=str, default='X:BTCUSD', help='Crypto ticker symbol (default: X:BTCUSD)')
    parser.add_argument('--timespan', type=str, default='day', 
                        choices=['minute', 'hour', 'day', 'week', 'month', 'quarter', 'year'],
                        help='Time interval (default: day)')
    parser.add_argument('--from-date', type=str, help='Start date in format YYYY-MM-DD')
    parser.add_argument('--to-date', type=str, help='End date in format YYYY-MM-DD')
    parser.add_argument('--limit', type=int, default=1000000, help='Maximum number of data points per request')
    
    return parser.parse_args()

def main():
    """Main function to run the downloader"""
    args = parse_arguments()
    
    # Get API key from arguments or environment variable
    api_key = args.api_key or os.environ.get('POLYGON_API_KEY')
    
    if not api_key:
        logger.error("Polygon API key is required. Provide it via --api-key argument or POLYGON_API_KEY environment variable.")
        return
    
    # Set default dates if not provided
    to_date = args.to_date or datetime.now().strftime("%Y-%m-%d")
    from_date = args.from_date or (datetime.now() - timedelta(days=3000)).strftime("%Y-%m-%d")
    
    # Add debugging info
    logger.info(f"Requesting data from {from_date} to {to_date}")
    logger.info(f"Ticker: {args.ticker}, Timespan: {args.timespan}, Limit: {args.limit}")
    
    # Initialize downloader
    downloader = PolygonDownloader(api_key)
    
    # Set output directory
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")
    
    # Download data
    df = downloader.download_crypto_data(
        ticker=args.ticker,
        timespan=args.timespan,
        from_date=from_date,
        to_date=to_date,
        limit=args.limit,
        output_dir=output_dir
    )
    
    if not df.empty:
        logger.info(f"Data preview:\n{df.head()}")
        logger.info(f"Data shape: {df.shape}")
        logger.info(f"Date range in downloaded data: {df.index.min()} to {df.index.max()}")
    else:
        logger.warning("No data was downloaded.")

if __name__ == "__main__":
    main()
