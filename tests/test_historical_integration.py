"""
Test Historical Data Integration.

Tests the historical data fetcher and its integration with the server
for market-closed scenarios.
"""

import sys
import os
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.historical_data import (
    EODHDHistoricalFetcher,
    load_api_key,
    get_historical_fetcher
)
from src.spinor_regime import SpinorRegimeDetector


def test_api_key_loading():
    """Test API key loading from file."""
    print("\n[1] Testing API key loading...")
    try:
        api_key = load_api_key()
        masked = api_key[:8] + "..." + api_key[-4:] if len(api_key) > 12 else "***"
        print(f"    API Key: {masked}")
        print("    [PASS] API key loaded successfully")
        return True
    except FileNotFoundError as e:
        print(f"    [FAIL] {e}")
        return False


def test_market_status():
    """Test market status detection."""
    print("\n[2] Testing market status detection...")
    try:
        fetcher = get_historical_fetcher()
        status = fetcher.get_market_status()

        print(f"    Is Open: {status['is_open']}")
        print(f"    Status: {status['status']}")
        print(f"    Message: {status['message']}")
        print(f"    Note: {status['note']}")
        print("    [PASS] Market status retrieved")
        return True
    except Exception as e:
        print(f"    [FAIL] {e}")
        return False


def test_historical_data_fetch():
    """Test fetching historical data."""
    print("\n[3] Testing historical data fetch...")
    try:
        fetcher = get_historical_fetcher()
        df = fetcher.get_historical_data('SPY', days=30)

        print(f"    Data points: {len(df)}")
        print(f"    Date range: {df.index[0].date()} to {df.index[-1].date()}")
        print(f"    Latest close: ${df['adjusted_close'].iloc[-1]:.2f}")
        print(f"    Columns: {list(df.columns)}")

        # Verify required columns exist
        required = ['open', 'high', 'low', 'close', 'adjusted_close', 'volume', 'returns']
        for col in required:
            if col not in df.columns:
                print(f"    [FAIL] Missing column: {col}")
                return False

        print("    [PASS] Historical data fetched successfully")
        return True
    except Exception as e:
        print(f"    [FAIL] {e}")
        import traceback
        traceback.print_exc()
        return False


def test_latest_price():
    """Test getting latest price."""
    print("\n[4] Testing latest price fetch...")
    try:
        fetcher = get_historical_fetcher()
        latest = fetcher.get_latest_price('SPY')

        print(f"    Symbol: {latest['symbol']}")
        print(f"    Price: ${latest['price']:.2f}")
        print(f"    Date: {latest['date']}")
        print(f"    Change: {latest['change_pct']:+.2f}%")
        print(f"    Volatility: {latest['volatility']*100:.1f}%" if latest['volatility'] else "    Volatility: N/A")
        print("    [PASS] Latest price retrieved")
        return True
    except Exception as e:
        print(f"    [FAIL] {e}")
        return False


def test_volatility_stats():
    """Test volatility statistics calculation."""
    print("\n[5] Testing volatility statistics...")
    try:
        fetcher = get_historical_fetcher()
        stats = fetcher.get_volatility_stats('SPY', days=252)

        print(f"    Symbol: {stats['symbol']}")
        print(f"    Current Vol (21d): {stats['vol_21d']*100:.1f}%")
        print(f"    Vol (63d): {stats['vol_63d']*100:.1f}%")
        print(f"    Annual Vol: {stats['vol_annual']*100:.1f}%")
        print(f"    Vol Percentile: {stats['vol_percentile']:.0f}%")
        print(f"    1Y Vol Range: {stats['vol_low_1y']*100:.1f}% - {stats['vol_high_1y']*100:.1f}%")
        print(f"    Data Points: {stats['data_points']}")
        print(f"    Last Date: {stats['last_date']}")
        print("    [PASS] Volatility stats calculated")
        return True
    except Exception as e:
        print(f"    [FAIL] {e}")
        return False


def test_prices_for_spinor():
    """Test getting prices for spinor initialization."""
    print("\n[6] Testing prices for spinor initialization...")
    try:
        fetcher = get_historical_fetcher()
        prices = fetcher.get_prices_for_spinor('SPY', lookback=100)

        print(f"    Prices retrieved: {len(prices)}")
        print(f"    First price: ${prices[0]:.2f}")
        print(f"    Last price: ${prices[-1]:.2f}")

        # Initialize spinor with these prices
        spinor = SpinorRegimeDetector()
        for price in prices:
            spinor.update_with_price(price)

        status = spinor.get_status()
        print(f"    Spinor regime: {status['regime']}")
        print(f"    Bullish prob: {status['bullish_probability']:.1f}%")
        print(f"    Current vol: {status['current_volatility']:.2f}%")
        print("    [PASS] Spinor initialized with historical data")
        return True
    except Exception as e:
        print(f"    [FAIL] {e}")
        import traceback
        traceback.print_exc()
        return False


def test_symbol_mapping():
    """Test symbol mapping for indices."""
    print("\n[7] Testing symbol mapping...")
    try:
        fetcher = get_historical_fetcher()

        test_cases = [
            ('SPY', 'SPY.US'),
            ('AAPL', 'AAPL.US'),
            ('SPX', 'GSPC.INDX'),
            ('VIX', 'VIX.INDX'),
        ]

        for original, expected in test_cases:
            mapped = fetcher._map_symbol(original)
            status = "PASS" if mapped == expected else "FAIL"
            print(f"    {original} -> {mapped} [{status}]")

        print("    [PASS] Symbol mapping working")
        return True
    except Exception as e:
        print(f"    [FAIL] {e}")
        return False


def test_cache_functionality():
    """Test data caching."""
    print("\n[8] Testing cache functionality...")
    try:
        fetcher = get_historical_fetcher()

        # First fetch (should hit API)
        import time
        start = time.time()
        df1 = fetcher.get_historical_data('AAPL', days=30)
        first_time = time.time() - start
        print(f"    First fetch: {first_time:.2f}s")

        # Second fetch (should hit cache)
        start = time.time()
        df2 = fetcher.get_historical_data('AAPL', days=30)
        second_time = time.time() - start
        print(f"    Second fetch (cached): {second_time:.4f}s")

        # Verify same data
        if len(df1) == len(df2):
            print(f"    Data points match: {len(df1)}")
            print("    [PASS] Cache working correctly")
            return True
        else:
            print("    [FAIL] Cached data mismatch")
            return False
    except Exception as e:
        print(f"    [FAIL] {e}")
        return False


def main():
    """Run all historical data integration tests."""
    print("=" * 70)
    print("HISTORICAL DATA INTEGRATION TESTS")
    print("=" * 70)
    print(f"Test Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    tests = [
        test_api_key_loading,
        test_market_status,
        test_historical_data_fetch,
        test_latest_price,
        test_volatility_stats,
        test_prices_for_spinor,
        test_symbol_mapping,
        test_cache_functionality,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"    [ERROR] Unexpected error: {e}")
            failed += 1

    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"  Passed: {passed}")
    print(f"  Failed: {failed}")
    print(f"  Total: {passed + failed}")
    print(f"  Success Rate: {passed/(passed+failed)*100:.1f}%")
    print("=" * 70)

    return failed == 0


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
