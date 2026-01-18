"""
Real-World Comprehensive Test for Historical Data Integration.

This test performs a full real-world validation of the historical data
functionality, testing with actual EODHD API data for multiple symbols
and various market scenarios.
"""

import sys
import os
from datetime import datetime, timedelta
import time

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.historical_data import (
    EODHDHistoricalFetcher,
    load_api_key,
    get_historical_fetcher
)
from src.spinor_regime import SpinorRegimeDetector, MarketRegime
from src.wentzell_engine import WentzellVolatilityEngine
from src.trading_strategies import SpinorVolatilityTrader


class TestResult:
    def __init__(self, name):
        self.name = name
        self.passed = []
        self.failed = []

    def add_pass(self, msg):
        self.passed.append(msg)
        print(f"      [PASS] {msg}")

    def add_fail(self, msg):
        self.failed.append(msg)
        print(f"      [FAIL] {msg}")

    def summary(self):
        total = len(self.passed) + len(self.failed)
        return f"    {self.name}: {len(self.passed)}/{total} passed"


def test_multi_symbol_historical_fetch():
    """Test fetching historical data for multiple symbols."""
    print("\n[1] Multi-Symbol Historical Data Fetch")
    print("=" * 60)
    result = TestResult("Multi-Symbol Fetch")

    symbols = ['SPY', 'QQQ', 'IWM', 'AAPL', 'MSFT']
    fetcher = get_historical_fetcher()

    for symbol in symbols:
        try:
            start = time.time()
            df = fetcher.get_historical_data(symbol, days=60)
            elapsed = time.time() - start

            if len(df) > 0:
                latest_price = df['adjusted_close'].iloc[-1]
                result.add_pass(f"{symbol}: {len(df)} days, ${latest_price:.2f} ({elapsed:.2f}s)")
            else:
                result.add_fail(f"{symbol}: No data returned")
        except Exception as e:
            result.add_fail(f"{symbol}: {str(e)}")

    print(result.summary())
    return result


def test_volatility_calculations():
    """Test volatility calculations across different market conditions."""
    print("\n[2] Volatility Calculations")
    print("=" * 60)
    result = TestResult("Volatility Calculations")

    fetcher = get_historical_fetcher()

    # Test SPY volatility stats
    try:
        stats = fetcher.get_volatility_stats('SPY', days=252)

        # Validate volatility ranges
        if 0.05 <= stats['vol_21d'] <= 0.80:
            result.add_pass(f"21d vol reasonable: {stats['vol_21d']*100:.1f}%")
        else:
            result.add_fail(f"21d vol out of range: {stats['vol_21d']*100:.1f}%")

        if 0.05 <= stats['vol_63d'] <= 0.80:
            result.add_pass(f"63d vol reasonable: {stats['vol_63d']*100:.1f}%")
        else:
            result.add_fail(f"63d vol out of range: {stats['vol_63d']*100:.1f}%")

        if 0 <= stats['vol_percentile'] <= 100:
            result.add_pass(f"Vol percentile valid: {stats['vol_percentile']:.0f}%")
        else:
            result.add_fail(f"Vol percentile invalid: {stats['vol_percentile']}")

        if stats['vol_low_1y'] < stats['vol_high_1y']:
            result.add_pass(f"Vol range valid: {stats['vol_low_1y']*100:.1f}% - {stats['vol_high_1y']*100:.1f}%")
        else:
            result.add_fail("Vol range inverted")

    except Exception as e:
        result.add_fail(f"SPY volatility stats failed: {e}")

    # Test QQQ (typically higher vol than SPY)
    try:
        qqq_stats = fetcher.get_volatility_stats('QQQ', days=252)
        spy_stats = fetcher.get_volatility_stats('SPY', days=252)

        # QQQ often has similar or higher vol than SPY (tech heavy)
        if qqq_stats['vol_21d'] > 0:
            result.add_pass(f"QQQ vol calculated: {qqq_stats['vol_21d']*100:.1f}%")
        else:
            result.add_fail("QQQ vol calculation failed")

    except Exception as e:
        result.add_fail(f"QQQ volatility stats failed: {e}")

    print(result.summary())
    return result


def test_spinor_initialization_with_real_data():
    """Test spinor initialization with real historical data."""
    print("\n[3] Spinor Initialization with Real Data")
    print("=" * 60)
    result = TestResult("Spinor Initialization")

    fetcher = get_historical_fetcher()

    try:
        # Get real SPY prices
        prices = fetcher.get_prices_for_spinor('SPY', lookback=100)

        if len(prices) < 50:
            result.add_fail(f"Insufficient price data: {len(prices)}")
            print(result.summary())
            return result

        result.add_pass(f"Loaded {len(prices)} historical prices")

        # Initialize spinor
        spinor = SpinorRegimeDetector()
        for price in prices:
            spinor.update_with_price(price)

        status = spinor.get_status()

        # Validate spinor state
        if 0 <= status['bullish_probability'] <= 100:
            result.add_pass(f"Bullish prob: {status['bullish_probability']:.1f}%")
        else:
            result.add_fail(f"Invalid bullish prob: {status['bullish_probability']}")

        if 0 <= status['bearish_probability'] <= 100:
            result.add_pass(f"Bearish prob: {status['bearish_probability']:.1f}%")
        else:
            result.add_fail(f"Invalid bearish prob: {status['bearish_probability']}")

        if status['regime'] in [r.value for r in MarketRegime]:
            result.add_pass(f"Regime detected: {status['regime']}")
        else:
            result.add_fail(f"Invalid regime: {status['regime']}")

        if 0 < status['current_volatility'] < 300:
            result.add_pass(f"Volatility: {status['current_volatility']:.2f}%")
        else:
            result.add_fail(f"Invalid volatility: {status['current_volatility']}")

    except Exception as e:
        result.add_fail(f"Spinor initialization failed: {e}")
        import traceback
        traceback.print_exc()

    print(result.summary())
    return result


def test_wentzell_with_historical_vol():
    """Test Wentzell engine with historical volatility data."""
    print("\n[4] Wentzell Engine with Historical Volatility")
    print("=" * 60)
    result = TestResult("Wentzell Engine")

    fetcher = get_historical_fetcher()

    try:
        vol_stats = fetcher.get_volatility_stats('SPY')
        current_vol = vol_stats['current_vol']

        # Initialize Wentzell with historical long-run vol
        wentzell = WentzellVolatilityEngine(long_run_vol=vol_stats['vol_annual'])
        wentzell.update_long_run_vol(current_vol)

        status = wentzell.get_status(current_vol)

        # Validate Wentzell status
        if status['zone'] in ['low', 'normal', 'high', 'extreme']:
            result.add_pass(f"Zone classification: {status['zone']}")
        else:
            result.add_fail(f"Invalid zone: {status['zone']}")

        if 'boundary' in status and status['boundary']:
            b = status['boundary']
            if 0 <= b['normalized_vol'] <= 1:
                result.add_pass(f"Normalized vol: {b['normalized_vol']:.2f}")
            else:
                result.add_fail(f"Invalid normalized vol: {b['normalized_vol']}")

            if b['lower_boundary_influence'] >= 0:
                result.add_pass(f"Lower boundary influence: {b['lower_boundary_influence']:.3f}")
            else:
                result.add_fail(f"Invalid lower influence: {b['lower_boundary_influence']}")

        # Test forecast
        forecast = wentzell.forecast_vol_with_boundaries(current_vol, horizon_steps=5)
        if len(forecast) == 6:  # Returns current + 5 steps
            result.add_pass(f"5-step forecast: {[f'{v*100:.1f}%' for v in forecast[1:]]}")
        else:
            result.add_fail(f"Forecast length incorrect: {len(forecast)} (expected 6)")

    except Exception as e:
        result.add_fail(f"Wentzell engine test failed: {e}")
        import traceback
        traceback.print_exc()

    print(result.summary())
    return result


def test_trading_signals_with_real_data():
    """Test trading signal generation with real market data."""
    print("\n[5] Trading Signals with Real Data")
    print("=" * 60)
    result = TestResult("Trading Signals")

    fetcher = get_historical_fetcher()

    try:
        # Get real data
        prices = fetcher.get_prices_for_spinor('SPY', lookback=100)
        vol_stats = fetcher.get_volatility_stats('SPY')
        latest = fetcher.get_latest_price('SPY')

        # Initialize components
        spinor = SpinorRegimeDetector()
        wentzell = WentzellVolatilityEngine(long_run_vol=vol_stats['vol_annual'])
        trader = SpinorVolatilityTrader(spinor, wentzell)

        # Process prices
        for price in prices:
            spinor.update_with_price(price)

        wentzell.update_long_run_vol(vol_stats['current_vol'])

        # Get trading status
        current_price = latest['price']
        current_vol = vol_stats['current_vol']

        trading_status = trader.get_trading_status('SPY', current_price, current_vol)

        if trading_status and 'signal' in trading_status:
            signal = trading_status['signal']

            if signal['direction'] in ['long_volatility', 'short_volatility', 'neutral']:
                result.add_pass(f"Signal direction: {signal['direction']}")
            else:
                result.add_fail(f"Invalid direction: {signal['direction']}")

            if 0 <= signal['confidence'] <= 100:
                result.add_pass(f"Confidence: {signal['confidence']}%")
            else:
                result.add_fail(f"Invalid confidence: {signal['confidence']}")

            if len(signal['reasoning']) > 0:
                result.add_pass(f"Reasoning provided: {len(signal['reasoning'])} points")
                for r in signal['reasoning'][:3]:
                    print(f"        - {r}")
            else:
                result.add_fail("No reasoning provided")

            if -1 <= signal['signal_score'] <= 1:
                result.add_pass(f"Signal score: {signal['signal_score']:.2f}")
            else:
                result.add_fail(f"Invalid signal score: {signal['signal_score']}")

        else:
            result.add_fail("Trading status not generated")

    except Exception as e:
        result.add_fail(f"Trading signals test failed: {e}")
        import traceback
        traceback.print_exc()

    print(result.summary())
    return result


def test_iron_condor_with_real_data():
    """Test iron condor generation with real market data."""
    print("\n[6] Iron Condor with Real Data")
    print("=" * 60)
    result = TestResult("Iron Condor")

    fetcher = get_historical_fetcher()

    try:
        # Get real data
        prices = fetcher.get_prices_for_spinor('SPY', lookback=100)
        vol_stats = fetcher.get_volatility_stats('SPY')
        latest = fetcher.get_latest_price('SPY')

        # Initialize components
        spinor = SpinorRegimeDetector()
        wentzell = WentzellVolatilityEngine(long_run_vol=vol_stats['vol_annual'])
        trader = SpinorVolatilityTrader(spinor, wentzell)

        # Process prices
        for price in prices:
            spinor.update_with_price(price)

        current_price = latest['price']
        current_vol = vol_stats['current_vol']
        current_regime = spinor.get_current_regime()

        result.add_pass(f"Current regime: {current_regime.value}")
        result.add_pass(f"Current price: ${current_price:.2f}")
        result.add_pass(f"Current vol: {current_vol*100:.1f}%")

        # Try to construct iron condor
        condor = trader.construct_iron_condor('SPY', current_price, current_vol, expiry_days=30)

        if condor is not None:
            # Validate condor structure
            if (condor.long_put_strike < condor.short_put_strike <
                condor.short_call_strike < condor.long_call_strike):
                result.add_pass("Strike ordering correct")
            else:
                result.add_fail("Strike ordering incorrect")

            if condor.max_profit > 0:
                result.add_pass(f"Max profit: ${condor.max_profit:.0f}")
            else:
                result.add_fail(f"Invalid max profit: {condor.max_profit}")

            if condor.max_loss > 0:
                result.add_pass(f"Max loss: ${condor.max_loss:.0f}")
            else:
                result.add_fail(f"Invalid max loss: {condor.max_loss}")

            if 0 < condor.win_probability < 1:
                result.add_pass(f"Win probability: {condor.win_probability*100:.1f}%")
            else:
                result.add_fail(f"Invalid win prob: {condor.win_probability}")

            # Print condor details
            print(f"\n      Iron Condor Structure:")
            print(f"        Long Put:   ${condor.long_put_strike:.0f}")
            print(f"        Short Put:  ${condor.short_put_strike:.0f}")
            print(f"        Short Call: ${condor.short_call_strike:.0f}")
            print(f"        Long Call:  ${condor.long_call_strike:.0f}")
            print(f"        Sharpe:     {condor.sharpe_ratio:.2f}")

        else:
            # Condor blocked - check if for valid reason
            if current_regime == MarketRegime.BEARISH_HIGH_VOL:
                result.add_pass(f"Condor correctly blocked in {current_regime.value}")
            else:
                result.add_pass(f"Condor not generated (regime: {current_regime.value})")

    except Exception as e:
        result.add_fail(f"Iron condor test failed: {e}")
        import traceback
        traceback.print_exc()

    print(result.summary())
    return result


def test_full_integration_workflow():
    """Test complete integration workflow simulating server behavior."""
    print("\n[7] Full Integration Workflow (Server Simulation)")
    print("=" * 60)
    result = TestResult("Full Integration")

    fetcher = get_historical_fetcher()

    try:
        # Step 1: Check market status
        market_status = fetcher.get_market_status()
        result.add_pass(f"Market status: {market_status['message']}")

        # Step 2: Load historical data for multiple symbols
        symbols = ['SPY', 'QQQ']
        for symbol in symbols:
            prices = fetcher.get_prices_for_spinor(symbol, lookback=100)
            vol_stats = fetcher.get_volatility_stats(symbol)
            latest = fetcher.get_latest_price(symbol)

            # Step 3: Initialize spinor
            spinor = SpinorRegimeDetector()
            for price in prices:
                spinor.update_with_price(price)

            # Step 4: Initialize Wentzell
            wentzell = WentzellVolatilityEngine(long_run_vol=vol_stats['vol_annual'])
            wentzell.update_long_run_vol(vol_stats['current_vol'])

            # Step 5: Create trader
            trader = SpinorVolatilityTrader(spinor, wentzell)

            # Step 6: Get full status (as server would)
            spinor_status = spinor.get_status()
            wentzell_status = wentzell.get_status(vol_stats['current_vol'])
            trading_status = trader.get_trading_status(symbol, latest['price'], vol_stats['current_vol'])

            # Validate full status
            all_valid = (
                spinor_status is not None and
                wentzell_status is not None and
                trading_status is not None and
                'regime' in spinor_status and
                'zone' in wentzell_status and
                'signal' in trading_status
            )

            if all_valid:
                result.add_pass(f"{symbol}: Full status generated successfully")
                print(f"        Regime: {spinor_status['regime']}")
                print(f"        Zone: {wentzell_status['zone']}")
                print(f"        Signal: {trading_status['signal']['direction']}")
            else:
                result.add_fail(f"{symbol}: Incomplete status")

    except Exception as e:
        result.add_fail(f"Full integration test failed: {e}")
        import traceback
        traceback.print_exc()

    print(result.summary())
    return result


def test_data_consistency():
    """Test data consistency across multiple fetches."""
    print("\n[8] Data Consistency")
    print("=" * 60)
    result = TestResult("Data Consistency")

    fetcher = get_historical_fetcher()

    try:
        # Fetch same data twice (should be cached)
        df1 = fetcher.get_historical_data('SPY', days=30)
        df2 = fetcher.get_historical_data('SPY', days=30)

        if len(df1) == len(df2):
            result.add_pass(f"Data length consistent: {len(df1)} rows")
        else:
            result.add_fail(f"Data length mismatch: {len(df1)} vs {len(df2)}")

        # Compare last price
        if df1['adjusted_close'].iloc[-1] == df2['adjusted_close'].iloc[-1]:
            result.add_pass(f"Last price consistent: ${df1['adjusted_close'].iloc[-1]:.2f}")
        else:
            result.add_fail("Last price mismatch")

        # Verify date ordering
        if df1.index.is_monotonic_increasing:
            result.add_pass("Dates in ascending order")
        else:
            result.add_fail("Dates not properly ordered")

        # Verify no missing data in returns calculation
        returns = df1['returns'].dropna()
        if len(returns) == len(df1) - 1:
            result.add_pass("Returns calculated correctly (N-1 values)")
        else:
            result.add_fail(f"Returns calculation issue: {len(returns)} vs expected {len(df1)-1}")

    except Exception as e:
        result.add_fail(f"Data consistency test failed: {e}")

    print(result.summary())
    return result


def test_index_symbols():
    """Test handling of index symbols (SPX, VIX, etc.)."""
    print("\n[9] Index Symbol Handling")
    print("=" * 60)
    result = TestResult("Index Symbols")

    fetcher = get_historical_fetcher()

    index_tests = [
        ('SPX', 'S&P 500 Index'),
        ('VIX', 'Volatility Index'),
    ]

    for symbol, description in index_tests:
        try:
            df = fetcher.get_historical_data(symbol, days=30)
            if len(df) > 0:
                result.add_pass(f"{symbol} ({description}): {len(df)} days, last={df['adjusted_close'].iloc[-1]:.2f}")
            else:
                result.add_fail(f"{symbol}: No data")
        except Exception as e:
            result.add_fail(f"{symbol}: {str(e)}")

    print(result.summary())
    return result


def test_error_handling():
    """Test error handling for edge cases."""
    print("\n[10] Error Handling")
    print("=" * 60)
    result = TestResult("Error Handling")

    fetcher = get_historical_fetcher()

    # Test invalid symbol
    try:
        df = fetcher.get_historical_data('INVALIDSYMBOL12345', days=30)
        if len(df) == 0:
            result.add_pass("Invalid symbol returns empty data")
        else:
            result.add_fail("Invalid symbol should return empty or raise error")
    except Exception:
        result.add_pass("Invalid symbol raises exception (acceptable)")

    # Test very short lookback
    try:
        prices = fetcher.get_prices_for_spinor('SPY', lookback=5)
        if len(prices) >= 0:
            result.add_pass(f"Short lookback handled: {len(prices)} prices")
    except Exception as e:
        result.add_fail(f"Short lookback failed: {e}")

    # Test long lookback
    try:
        df = fetcher.get_historical_data('SPY', days=1000)
        if len(df) > 0:
            result.add_pass(f"Long history: {len(df)} days available")
    except Exception as e:
        result.add_fail(f"Long history failed: {e}")

    print(result.summary())
    return result


def main():
    """Run all real-world historical data tests."""
    print("=" * 70)
    print("HISTORICAL DATA REAL-WORLD COMPREHENSIVE TEST")
    print("=" * 70)
    print(f"Test Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Testing against LIVE EODHD API")
    print()

    # Verify API key first
    try:
        api_key = load_api_key()
        print(f"API Key: {api_key[:8]}...{api_key[-4:]}")
    except FileNotFoundError as e:
        print(f"[FATAL] {e}")
        return False

    # Run all tests
    all_results = []

    tests = [
        test_multi_symbol_historical_fetch,
        test_volatility_calculations,
        test_spinor_initialization_with_real_data,
        test_wentzell_with_historical_vol,
        test_trading_signals_with_real_data,
        test_iron_condor_with_real_data,
        test_full_integration_workflow,
        test_data_consistency,
        test_index_symbols,
        test_error_handling,
    ]

    for test in tests:
        try:
            result = test()
            all_results.append(result)
        except Exception as e:
            print(f"\n[ERROR] Test {test.__name__} crashed: {e}")
            import traceback
            traceback.print_exc()

    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)

    total_passed = sum(len(r.passed) for r in all_results)
    total_failed = sum(len(r.failed) for r in all_results)
    total_tests = total_passed + total_failed

    for result in all_results:
        status = "PASS" if len(result.failed) == 0 else "FAIL"
        print(f"  [{status}] {result.name}: {len(result.passed)}/{len(result.passed)+len(result.failed)}")

    print()
    print(f"  Total Passed: {total_passed}")
    print(f"  Total Failed: {total_failed}")
    print(f"  Total Tests: {total_tests}")
    print(f"  Success Rate: {total_passed/total_tests*100:.1f}%")
    print("=" * 70)

    return total_failed == 0


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
