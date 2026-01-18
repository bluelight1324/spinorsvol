"""
Historical Data Fetcher for EODHD.

Fetches end-of-day historical data when the market is closed.
Uses EODHD REST API for historical OHLCV data.
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, List
import logging

logger = logging.getLogger(__name__)


class EODHDHistoricalFetcher:
    """
    Fetch historical stock data from EODHD API.

    Used when market is closed to:
    1. Initialize the spinor state with recent price history
    2. Calculate baseline volatility
    3. Provide historical context for the UI
    """

    INDEX_SYMBOLS = {
        'SPX': 'GSPC.INDX',
        'NDX': 'NDX.INDX',
        'RUT': 'IWM.US',
        'VIX': 'VIX.INDX',
    }

    def __init__(self, api_key: str):
        """
        Initialize the fetcher.

        Args:
            api_key: EODHD API key
        """
        self.api_key = api_key.strip()
        self.base_url = "https://eodhd.com/api"
        self.session = requests.Session()
        self.cache: Dict[str, pd.DataFrame] = {}

    def _map_symbol(self, symbol: str) -> str:
        """Map symbol to EODHD format."""
        symbol = symbol.upper()
        if symbol in self.INDEX_SYMBOLS:
            return self.INDEX_SYMBOLS[symbol]
        elif not symbol.endswith('.US') and not symbol.endswith('.INDX'):
            return f"{symbol}.US"
        return symbol

    def get_historical_data(self,
                            symbol: str,
                            days: int = 365) -> pd.DataFrame:
        """
        Fetch historical OHLCV data.

        Args:
            symbol: Stock ticker (e.g., 'SPY', 'AAPL')
            days: Number of days of history to fetch

        Returns:
            DataFrame with OHLCV data and calculated returns
        """
        api_symbol = self._map_symbol(symbol)

        # Check cache
        cache_key = f"{api_symbol}_{days}"
        if cache_key in self.cache:
            logger.info(f"Using cached data for {symbol}")
            return self.cache[cache_key]

        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')

        url = f"{self.base_url}/eod/{api_symbol}"
        params = {
            'api_token': self.api_key,
            'from': start_date,
            'to': end_date,
            'period': 'd',
            'fmt': 'json'
        }

        logger.info(f"Fetching historical data for {symbol} ({days} days)...")

        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            if not data:
                raise ValueError(f"No data returned for {symbol}")

            df = pd.DataFrame(data)
            df['date'] = pd.to_datetime(df['date'])
            df.set_index('date', inplace=True)
            df = df.sort_index()

            # Calculate returns
            df['returns'] = df['adjusted_close'].pct_change()
            df['log_returns'] = np.log(df['adjusted_close'] / df['adjusted_close'].shift(1))

            # Calculate rolling volatility (21-day)
            df['volatility_21d'] = df['returns'].rolling(21).std() * np.sqrt(252)

            # Cache the result
            self.cache[cache_key] = df

            logger.info(f"Fetched {len(df)} days of data for {symbol}")
            return df

        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching historical data: {e}")
            raise

    def get_latest_price(self, symbol: str) -> Dict:
        """
        Get the latest available price for a symbol.

        Returns:
            Dictionary with price info
        """
        df = self.get_historical_data(symbol, days=30)

        if df.empty:
            return None

        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else latest

        return {
            'symbol': symbol.upper(),
            'price': float(latest['adjusted_close']),
            'open': float(latest['open']),
            'high': float(latest['high']),
            'low': float(latest['low']),
            'close': float(latest['close']),
            'volume': int(latest['volume']),
            'date': str(latest.name.date()),
            'change': float(latest['adjusted_close'] - prev['adjusted_close']),
            'change_pct': float((latest['adjusted_close'] / prev['adjusted_close'] - 1) * 100),
            'volatility': float(latest['volatility_21d']) if pd.notna(latest['volatility_21d']) else None
        }

    def get_volatility_stats(self, symbol: str, days: int = 252) -> Dict:
        """
        Calculate volatility statistics from historical data.

        Args:
            symbol: Stock ticker
            days: Days of history to use

        Returns:
            Dictionary with volatility statistics
        """
        df = self.get_historical_data(symbol, days=days)

        if df.empty or len(df) < 21:
            return None

        returns = df['returns'].dropna()

        # Calculate various volatility measures
        vol_daily = returns.std()
        vol_annual = vol_daily * np.sqrt(252)

        # Rolling volatilities
        vol_21d = df['volatility_21d'].iloc[-1] if pd.notna(df['volatility_21d'].iloc[-1]) else vol_annual
        vol_63d = returns.tail(63).std() * np.sqrt(252) if len(returns) >= 63 else vol_annual

        # Volatility percentile (where current vol ranks historically)
        rolling_vol = df['volatility_21d'].dropna()
        if len(rolling_vol) > 0:
            vol_percentile = (rolling_vol < vol_21d).mean() * 100
        else:
            vol_percentile = 50.0

        # High/Low volatility over period
        vol_high = rolling_vol.max() if len(rolling_vol) > 0 else vol_annual
        vol_low = rolling_vol.min() if len(rolling_vol) > 0 else vol_annual

        return {
            'symbol': symbol.upper(),
            'current_vol': float(vol_21d),
            'vol_21d': float(vol_21d),
            'vol_63d': float(vol_63d),
            'vol_annual': float(vol_annual),
            'vol_percentile': float(vol_percentile),
            'vol_high_1y': float(vol_high),
            'vol_low_1y': float(vol_low),
            'data_points': len(returns),
            'last_date': str(df.index[-1].date())
        }

    def get_prices_for_spinor(self, symbol: str, lookback: int = 100) -> List[float]:
        """
        Get price series for initializing the spinor detector.

        Args:
            symbol: Stock ticker
            lookback: Number of prices to return

        Returns:
            List of adjusted close prices
        """
        df = self.get_historical_data(symbol, days=lookback + 30)

        if df.empty:
            return []

        prices = df['adjusted_close'].tail(lookback).tolist()
        return prices

    def is_market_open(self) -> bool:
        """
        Check if US market is currently open.

        Returns:
            True if market is open, False otherwise
        """
        now = datetime.now()

        # Check if weekend
        if now.weekday() >= 5:  # Saturday = 5, Sunday = 6
            return False

        # Get current time in ET (approximate - doesn't handle DST perfectly)
        # For production, use pytz or zoneinfo
        utc_offset = -5  # EST (use -4 for EDT)
        et_hour = (now.hour + utc_offset) % 24

        # Market hours: 9:30 AM - 4:00 PM ET
        # Extended hours: 4:00 AM - 8:00 PM ET
        market_open = 9.5  # 9:30 AM
        market_close = 16  # 4:00 PM

        return market_open <= et_hour < market_close

    def get_market_status(self) -> Dict:
        """
        Get current market status.

        Returns:
            Dictionary with market status info
        """
        now = datetime.now()
        is_open = self.is_market_open()

        # Determine next open/close
        if is_open:
            status = "open"
            message = "Market is OPEN"
        elif now.weekday() >= 5:
            status = "weekend"
            message = "Market is closed (Weekend)"
        else:
            status = "closed"
            message = "Market is closed"

        return {
            'is_open': is_open,
            'status': status,
            'message': message,
            'timestamp': now.isoformat(),
            'note': 'Using historical data' if not is_open else 'Live data available'
        }

    def clear_cache(self):
        """Clear the data cache."""
        self.cache.clear()


def load_api_key(key_file: str = 'eodhdkey.txt') -> str:
    """Load EODHD API key from file."""
    paths = [
        Path(key_file),
        Path(__file__).parent.parent / 'data' / key_file,
        Path(__file__).parent.parent / key_file,
        Path('I:/stocksim/itoWentzell') / key_file
    ]

    for path in paths:
        if path.exists():
            return path.read_text().strip()

    raise FileNotFoundError(f"API key file not found. Searched: {paths}")


# Convenience function
def get_historical_fetcher() -> EODHDHistoricalFetcher:
    """Get a configured historical data fetcher."""
    api_key = load_api_key()
    return EODHDHistoricalFetcher(api_key)
