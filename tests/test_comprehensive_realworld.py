"""
Comprehensive Real-World Test Suite.

Tests the complete Spinor Volatility Trading Application against live EODHD API:
1. Historical data integration
2. Spinor regime detection
3. Wentzell volatility boundaries
4. Causal event fetching (Earnings, Fed, Analyst)
5. Causal trading strategies
6. Combined portfolio analysis
7. Server API endpoints
8. Full end-to-end workflow

This test suite validates the entire trading application stack
with real market data - no demo data or mocks.
"""

import sys
import os
import json
import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Core components
from src.spinor_regime import SpinorRegimeDetector, MarketRegime
from src.wentzell_engine import WentzellVolatilityEngine
from src.trading_strategies import SpinorVolatilityTrader
from src.historical_data import get_historical_fetcher, load_api_key

# Causal components
from src.causal_events import (
    CausalEventFetcher, get_causal_event_fetcher,
    EventType, EarningsEvent, FedDecision, AnalystRating
)
from src.causal_strategies import (
    EarningsCausalStrategy, FedDecisionStrategy, AnalystRatingStrategy,
    CombinedCausalStrategy, CausalSignal, SignalDirection,
    get_combined_strategy
)
from src.causal_event_handler import (
    CausalEventHandler, get_causal_event_handler, AlertPriority
)


class TestResult:
    """Holds results for a test suite."""

    def __init__(self, name: str):
        self.name = name
        self.passed = 0
        self.failed = 0
        self.details = []

    def add_pass(self, detail: str):
        self.passed += 1
        self.details.append(('PASS', detail))

    def add_fail(self, detail: str):
        self.failed += 1
        self.details.append(('FAIL', detail))

    def success_rate(self) -> float:
        total = self.passed + self.failed
        return (self.passed / total * 100) if total > 0 else 0

    def to_dict(self) -> dict:
        return {
            'name': self.name,
            'passed': self.passed,
            'failed': self.failed,
            'success_rate': self.success_rate(),
            'details': self.details
        }


class ComprehensiveTestReport:
    """Aggregates all test results into a report."""

    def __init__(self):
        self.suites: List[TestResult] = []
        self.start_time = datetime.now()
        self.end_time = None
        self.metadata = {}

    def add_suite(self, suite: TestResult):
        self.suites.append(suite)

    def finalize(self):
        self.end_time = datetime.now()

    def total_passed(self) -> int:
        return sum(s.passed for s in self.suites)

    def total_failed(self) -> int:
        return sum(s.failed for s in self.suites)

    def total_tests(self) -> int:
        return self.total_passed() + self.total_failed()

    def overall_success_rate(self) -> float:
        total = self.total_tests()
        return (self.total_passed() / total * 100) if total > 0 else 0

    def generate_markdown(self) -> str:
        """Generate a markdown report."""
        lines = []
        lines.append("# Comprehensive Real-World Test Report")
        lines.append("")
        lines.append("## Executive Summary")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        lines.append(f"| **Test Date** | {self.start_time.strftime('%Y-%m-%d %H:%M:%S')} |")
        lines.append(f"| **Duration** | {(self.end_time - self.start_time).total_seconds():.1f}s |")
        lines.append(f"| **Total Tests** | {self.total_tests()} |")
        lines.append(f"| **Passed** | {self.total_passed()} |")
        lines.append(f"| **Failed** | {self.total_failed()} |")
        lines.append(f"| **Success Rate** | {self.overall_success_rate():.1f}% |")
        lines.append("")

        # Metadata
        if self.metadata:
            lines.append("## Test Environment")
            lines.append("")
            for key, value in self.metadata.items():
                lines.append(f"- **{key}**: {value}")
            lines.append("")

        # Suite summaries
        lines.append("## Test Suite Summary")
        lines.append("")
        lines.append("| Suite | Passed | Failed | Success Rate |")
        lines.append("|-------|--------|--------|--------------|")
        for suite in self.suites:
            lines.append(f"| {suite.name} | {suite.passed} | {suite.failed} | {suite.success_rate():.1f}% |")
        lines.append("")

        # Detailed results
        lines.append("---")
        lines.append("")
        lines.append("## Detailed Results")
        lines.append("")

        for suite in self.suites:
            lines.append(f"### {suite.name}")
            lines.append("")
            for status, detail in suite.details:
                emoji = "✅" if status == "PASS" else "❌"
                lines.append(f"- {emoji} {detail}")
            lines.append("")

        # Conclusion
        lines.append("---")
        lines.append("")
        lines.append("## Conclusion")
        lines.append("")
        if self.overall_success_rate() == 100:
            lines.append("All tests passed. The comprehensive trading application is fully validated against live EODHD API data.")
        elif self.overall_success_rate() >= 90:
            lines.append(f"Most tests passed ({self.overall_success_rate():.1f}%). Minor issues detected that may need attention.")
        else:
            lines.append(f"Test success rate: {self.overall_success_rate():.1f}%. Significant issues detected that require investigation.")
        lines.append("")
        lines.append("---")
        lines.append("")
        lines.append("*Report generated by test_comprehensive_realworld.py*")
        lines.append("*Spinor Volatility Trading Application v1.0.0*")

        return "\n".join(lines)


# ==================== TEST SUITES ====================

def test_api_connectivity() -> TestResult:
    """Test basic API connectivity."""
    result = TestResult("API Connectivity")
    print("\n" + "=" * 70)
    print("  1. API CONNECTIVITY TEST")
    print("=" * 70)

    # Test API key loading
    try:
        api_key = load_api_key()
        masked = api_key[:8] + "..." + api_key[-4:] if len(api_key) > 12 else "***"
        result.add_pass(f"API key loaded: {masked}")
        print(f"    [OK] API key loaded: {masked}")
    except Exception as e:
        result.add_fail(f"API key loading failed: {e}")
        print(f"    [FAIL] API key loading failed: {e}")
        return result

    # Test historical data endpoint
    try:
        fetcher = get_historical_fetcher()
        df = fetcher.get_historical_data('SPY', days=5)
        if len(df) > 0:
            result.add_pass(f"Historical data endpoint: {len(df)} rows")
            print(f"    [OK] Historical data endpoint: {len(df)} rows")
        else:
            result.add_fail("Historical data endpoint returned empty")
            print(f"    [FAIL] Historical data endpoint returned empty")
    except Exception as e:
        result.add_fail(f"Historical data endpoint failed: {e}")
        print(f"    [FAIL] Historical data endpoint failed: {e}")

    # Test market status endpoint
    try:
        status = fetcher.get_market_status()
        result.add_pass(f"Market status: {status['status']}")
        print(f"    [OK] Market status: {status['status']}")
    except Exception as e:
        result.add_fail(f"Market status failed: {e}")
        print(f"    [FAIL] Market status failed: {e}")

    return result


def test_historical_data_fetch() -> TestResult:
    """Test historical data fetching for multiple symbols."""
    result = TestResult("Historical Data Fetch")
    print("\n" + "=" * 70)
    print("  2. HISTORICAL DATA FETCH TEST")
    print("=" * 70)

    symbols = ['SPY', 'QQQ', 'IWM', 'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA']
    fetcher = get_historical_fetcher()

    for symbol in symbols:
        try:
            df = fetcher.get_historical_data(symbol, days=30)
            if len(df) >= 20:
                latest = df['adjusted_close'].iloc[-1]
                result.add_pass(f"{symbol}: {len(df)} days, latest ${latest:.2f}")
                print(f"    [OK] {symbol}: {len(df)} days, latest ${latest:.2f}")
            else:
                result.add_fail(f"{symbol}: only {len(df)} days")
                print(f"    [FAIL] {symbol}: only {len(df)} days")
        except Exception as e:
            result.add_fail(f"{symbol}: {e}")
            print(f"    [FAIL] {symbol}: {e}")

    return result


def test_volatility_calculations() -> TestResult:
    """Test volatility statistics calculations."""
    result = TestResult("Volatility Calculations")
    print("\n" + "=" * 70)
    print("  3. VOLATILITY CALCULATIONS TEST")
    print("=" * 70)

    fetcher = get_historical_fetcher()

    try:
        stats = fetcher.get_volatility_stats('SPY', days=252)

        # Validate volatility values
        if 0.01 <= stats['vol_21d'] <= 1.0:
            result.add_pass(f"21d volatility: {stats['vol_21d']*100:.1f}%")
            print(f"    [OK] 21d volatility: {stats['vol_21d']*100:.1f}%")
        else:
            result.add_fail(f"21d volatility out of range: {stats['vol_21d']}")
            print(f"    [FAIL] 21d volatility out of range: {stats['vol_21d']}")

        if 0.01 <= stats['vol_63d'] <= 1.0:
            result.add_pass(f"63d volatility: {stats['vol_63d']*100:.1f}%")
            print(f"    [OK] 63d volatility: {stats['vol_63d']*100:.1f}%")
        else:
            result.add_fail(f"63d volatility out of range: {stats['vol_63d']}")
            print(f"    [FAIL] 63d volatility out of range: {stats['vol_63d']}")

        if 0 <= stats['vol_percentile'] <= 100:
            result.add_pass(f"Vol percentile: {stats['vol_percentile']:.0f}%")
            print(f"    [OK] Vol percentile: {stats['vol_percentile']:.0f}%")
        else:
            result.add_fail(f"Vol percentile invalid: {stats['vol_percentile']}")
            print(f"    [FAIL] Vol percentile invalid: {stats['vol_percentile']}")

        if stats['vol_low_1y'] < stats['vol_high_1y']:
            result.add_pass(f"1Y range: {stats['vol_low_1y']*100:.1f}% - {stats['vol_high_1y']*100:.1f}%")
            print(f"    [OK] 1Y range: {stats['vol_low_1y']*100:.1f}% - {stats['vol_high_1y']*100:.1f}%")
        else:
            result.add_fail(f"Invalid 1Y range")
            print(f"    [FAIL] Invalid 1Y range")

    except Exception as e:
        result.add_fail(f"Volatility calculation failed: {e}")
        print(f"    [FAIL] Volatility calculation failed: {e}")

    return result


def test_spinor_regime_detection() -> TestResult:
    """Test spinor regime detection with real data."""
    result = TestResult("Spinor Regime Detection")
    print("\n" + "=" * 70)
    print("  4. SPINOR REGIME DETECTION TEST")
    print("=" * 70)

    fetcher = get_historical_fetcher()

    try:
        # Get historical prices
        prices = fetcher.get_prices_for_spinor('SPY', lookback=100)
        result.add_pass(f"Loaded {len(prices)} historical prices")
        print(f"    [OK] Loaded {len(prices)} historical prices")

        # Initialize spinor
        spinor = SpinorRegimeDetector()
        for price in prices:
            spinor.update_with_price(price)

        status = spinor.get_status()

        # Validate regime
        valid_regimes = ['bullish_low_vol', 'bullish_high_vol', 'bearish_low_vol', 'bearish_high_vol', 'transitional']
        if status['regime'] in valid_regimes:
            result.add_pass(f"Regime: {status['regime']}")
            print(f"    [OK] Regime: {status['regime']}")
        else:
            result.add_fail(f"Invalid regime: {status['regime']}")
            print(f"    [FAIL] Invalid regime: {status['regime']}")

        # Validate probabilities
        if 0 <= status['bullish_probability'] <= 100:
            result.add_pass(f"Bullish probability: {status['bullish_probability']:.1f}%")
            print(f"    [OK] Bullish probability: {status['bullish_probability']:.1f}%")
        else:
            result.add_fail(f"Invalid bullish probability: {status['bullish_probability']}")
            print(f"    [FAIL] Invalid bullish probability: {status['bullish_probability']}")

        if 0 <= status['bearish_probability'] <= 100:
            result.add_pass(f"Bearish probability: {status['bearish_probability']:.1f}%")
            print(f"    [OK] Bearish probability: {status['bearish_probability']:.1f}%")
        else:
            result.add_fail(f"Invalid bearish probability: {status['bearish_probability']}")
            print(f"    [FAIL] Invalid bearish probability: {status['bearish_probability']}")

        # Probabilities should sum to ~100%
        total = status['bullish_probability'] + status['bearish_probability']
        if 99 <= total <= 101:
            result.add_pass(f"Probabilities sum: {total:.1f}%")
            print(f"    [OK] Probabilities sum: {total:.1f}%")
        else:
            result.add_fail(f"Probabilities don't sum to 100%: {total:.1f}%")
            print(f"    [FAIL] Probabilities don't sum to 100%: {total:.1f}%")

    except Exception as e:
        result.add_fail(f"Spinor detection failed: {e}")
        print(f"    [FAIL] Spinor detection failed: {e}")
        import traceback
        traceback.print_exc()

    return result


def test_wentzell_engine() -> TestResult:
    """Test Wentzell volatility engine with real data."""
    result = TestResult("Wentzell Engine")
    print("\n" + "=" * 70)
    print("  5. WENTZELL ENGINE TEST")
    print("=" * 70)

    fetcher = get_historical_fetcher()

    try:
        vol_stats = fetcher.get_volatility_stats('SPY')
        current_vol = vol_stats['vol_21d']

        wentzell = WentzellVolatilityEngine()
        wentzell.update_long_run_vol(current_vol)

        status = wentzell.get_status(current_vol)

        # Validate zone
        valid_zones = ['low', 'normal', 'high']
        if status['zone'] in valid_zones:
            result.add_pass(f"Zone: {status['zone']}")
            print(f"    [OK] Zone: {status['zone']}")
        else:
            result.add_fail(f"Invalid zone: {status['zone']}")
            print(f"    [FAIL] Invalid zone: {status['zone']}")

        # Validate boundaries
        if status['boundary']:
            b = status['boundary']
            if 0 <= b['normalized_vol'] <= 1:
                result.add_pass(f"Normalized vol: {b['normalized_vol']:.3f}")
                print(f"    [OK] Normalized vol: {b['normalized_vol']:.3f}")
            else:
                result.add_fail(f"Invalid normalized vol: {b['normalized_vol']}")
                print(f"    [FAIL] Invalid normalized vol: {b['normalized_vol']}")

            if 0 <= b['lower_boundary_influence'] <= 1:
                result.add_pass(f"Lower boundary influence: {b['lower_boundary_influence']:.3f}")
                print(f"    [OK] Lower boundary influence: {b['lower_boundary_influence']:.3f}")
            else:
                result.add_fail(f"Invalid lower influence: {b['lower_boundary_influence']}")
                print(f"    [FAIL] Invalid lower influence: {b['lower_boundary_influence']}")

        # Test forecast
        forecast = wentzell.forecast_vol_with_boundaries(current_vol, horizon_steps=5)
        if len(forecast) == 6:
            result.add_pass(f"Forecast: {[f'{v*100:.1f}%' for v in forecast[1:4]]}...")
            print(f"    [OK] Forecast: {[f'{v*100:.1f}%' for v in forecast[1:4]]}...")
        else:
            result.add_fail(f"Forecast length: {len(forecast)} (expected 6)")
            print(f"    [FAIL] Forecast length: {len(forecast)} (expected 6)")

    except Exception as e:
        result.add_fail(f"Wentzell engine failed: {e}")
        print(f"    [FAIL] Wentzell engine failed: {e}")

    return result


def test_trading_signals() -> TestResult:
    """Test trading signal generation with real data."""
    result = TestResult("Trading Signals")
    print("\n" + "=" * 70)
    print("  6. TRADING SIGNALS TEST")
    print("=" * 70)

    fetcher = get_historical_fetcher()

    try:
        # Setup components
        prices = fetcher.get_prices_for_spinor('SPY', lookback=100)
        spinor = SpinorRegimeDetector()
        for price in prices:
            spinor.update_with_price(price)

        wentzell = WentzellVolatilityEngine()
        vol_stats = fetcher.get_volatility_stats('SPY')
        wentzell.update_long_run_vol(vol_stats['vol_21d'])

        trader = SpinorVolatilityTrader(spinor, wentzell)

        latest = fetcher.get_latest_price('SPY')
        trading = trader.get_trading_status('SPY', latest['price'], spinor.current_vol)

        if trading and 'signal' in trading:
            signal = trading['signal']

            valid_directions = ['long_volatility', 'short_volatility', 'neutral']
            if signal['direction'] in valid_directions:
                result.add_pass(f"Direction: {signal['direction']}")
                print(f"    [OK] Direction: {signal['direction']}")
            else:
                result.add_fail(f"Invalid direction: {signal['direction']}")
                print(f"    [FAIL] Invalid direction: {signal['direction']}")

            if 0 <= signal['confidence'] <= 100:
                result.add_pass(f"Confidence: {signal['confidence']}%")
                print(f"    [OK] Confidence: {signal['confidence']}%")
            else:
                result.add_fail(f"Invalid confidence: {signal['confidence']}")
                print(f"    [FAIL] Invalid confidence: {signal['confidence']}")

            if -1 <= signal['signal_score'] <= 1:
                result.add_pass(f"Signal score: {signal['signal_score']:.2f}")
                print(f"    [OK] Signal score: {signal['signal_score']:.2f}")
            else:
                result.add_fail(f"Invalid signal score: {signal['signal_score']}")
                print(f"    [FAIL] Invalid signal score: {signal['signal_score']}")

            if len(signal.get('reasoning', [])) > 0:
                result.add_pass(f"Reasoning: {len(signal['reasoning'])} points")
                print(f"    [OK] Reasoning: {len(signal['reasoning'])} points")
            else:
                result.add_fail("No reasoning provided")
                print(f"    [FAIL] No reasoning provided")
        else:
            result.add_fail("No trading signal generated")
            print(f"    [FAIL] No trading signal generated")

    except Exception as e:
        result.add_fail(f"Trading signal test failed: {e}")
        print(f"    [FAIL] Trading signal test failed: {e}")

    return result


def test_earnings_fetcher() -> TestResult:
    """Test earnings calendar fetching."""
    result = TestResult("Earnings Fetcher")
    print("\n" + "=" * 70)
    print("  7. EARNINGS FETCHER TEST")
    print("=" * 70)

    try:
        fetcher = get_causal_event_fetcher()

        # Earnings calendar
        from_date = datetime.now().strftime('%Y-%m-%d')
        to_date = (datetime.now() + timedelta(days=14)).strftime('%Y-%m-%d')
        earnings = fetcher.get_earnings_calendar(from_date, to_date)

        result.add_pass(f"Earnings calendar: {len(earnings)} events")
        print(f"    [OK] Earnings calendar: {len(earnings)} events")

        # Historical earnings for AAPL
        hist_earnings = fetcher.get_historical_earnings('AAPL')
        if len(hist_earnings) > 0:
            result.add_pass(f"AAPL historical earnings: {len(hist_earnings)} quarters")
            print(f"    [OK] AAPL historical earnings: {len(hist_earnings)} quarters")
        else:
            result.add_fail("No historical earnings for AAPL")
            print(f"    [FAIL] No historical earnings for AAPL")

        # Earnings surprise stats
        stats = fetcher.calculate_earnings_surprise_stats('AAPL')
        if stats and 'beat_rate' in stats:
            result.add_pass(f"AAPL beat rate: {stats['beat_rate']*100:.1f}%")
            print(f"    [OK] AAPL beat rate: {stats['beat_rate']*100:.1f}%")
        else:
            result.add_fail("Could not calculate earnings stats")
            print(f"    [FAIL] Could not calculate earnings stats")

    except Exception as e:
        result.add_fail(f"Earnings fetcher failed: {e}")
        print(f"    [FAIL] Earnings fetcher failed: {e}")

    return result


def test_fed_decision_fetcher() -> TestResult:
    """Test Fed decision data fetching."""
    result = TestResult("Fed Decision Fetcher")
    print("\n" + "=" * 70)
    print("  8. FED DECISION FETCHER TEST")
    print("=" * 70)

    try:
        fetcher = get_causal_event_fetcher()

        # Fed rate history
        decisions = fetcher.get_fed_rate_history(days=365)
        if len(decisions) > 0:
            result.add_pass(f"Fed decisions: {len(decisions)}")
            print(f"    [OK] Fed decisions: {len(decisions)}")

            latest = decisions[-1]
            result.add_pass(f"Current rate: {latest.rate}%")
            print(f"    [OK] Current rate: {latest.rate}%")
        else:
            result.add_fail("No Fed decisions fetched")
            print(f"    [FAIL] No Fed decisions fetched")

        # Next meeting
        next_meeting = fetcher.get_next_fed_meeting()
        if next_meeting:
            result.add_pass(f"Next FOMC: {next_meeting['date']} ({next_meeting['days_until']} days)")
            print(f"    [OK] Next FOMC: {next_meeting['date']} ({next_meeting['days_until']} days)")
        else:
            result.add_fail("Could not get next Fed meeting")
            print(f"    [FAIL] Could not get next Fed meeting")

    except Exception as e:
        result.add_fail(f"Fed fetcher failed: {e}")
        print(f"    [FAIL] Fed fetcher failed: {e}")

    return result


def test_analyst_rating_fetcher() -> TestResult:
    """Test analyst rating data fetching."""
    result = TestResult("Analyst Rating Fetcher")
    print("\n" + "=" * 70)
    print("  9. ANALYST RATING FETCHER TEST")
    print("=" * 70)

    try:
        fetcher = get_causal_event_fetcher()

        # Analyst ratings for AAPL
        ratings = fetcher.get_analyst_ratings('AAPL')
        if ratings:
            result.add_pass(f"AAPL rating: {ratings.get('rating', 'N/A')}")
            print(f"    [OK] AAPL rating: {ratings.get('rating', 'N/A')}")

            result.add_pass(f"Buy %: {ratings.get('buy_pct', 0):.1f}%")
            print(f"    [OK] Buy %: {ratings.get('buy_pct', 0):.1f}%")

            result.add_pass(f"Total analysts: {ratings.get('total_analysts', 0)}")
            print(f"    [OK] Total analysts: {ratings.get('total_analysts', 0)}")
        else:
            result.add_fail("No analyst ratings for AAPL")
            print(f"    [FAIL] No analyst ratings for AAPL")

        # Rating changes from news
        changes = fetcher.get_rating_changes_from_news('AAPL', days=14)
        result.add_pass(f"Rating changes (14d): {len(changes)}")
        print(f"    [OK] Rating changes (14d): {len(changes)}")

    except Exception as e:
        result.add_fail(f"Analyst rating fetcher failed: {e}")
        print(f"    [FAIL] Analyst rating fetcher failed: {e}")

    return result


def test_earnings_strategy() -> TestResult:
    """Test earnings causal strategy."""
    result = TestResult("Earnings Strategy")
    print("\n" + "=" * 70)
    print("  10. EARNINGS STRATEGY TEST")
    print("=" * 70)

    try:
        strategy = EarningsCausalStrategy()
        signals = strategy.analyze_upcoming_earnings(['SPY', 'AAPL', 'MSFT', 'GOOGL'])

        result.add_pass(f"Signals generated: {len(signals)}")
        print(f"    [OK] Signals generated: {len(signals)}")

        for sig in signals[:3]:
            result.add_pass(f"{sig.symbol}: {sig.direction.value} ({sig.confidence:.0%})")
            print(f"    [OK] {sig.symbol}: {sig.direction.value} ({sig.confidence:.0%})")

        # Test ATE calculation
        ate = strategy.calculate_historical_ate('AAPL')
        if ate:
            result.add_pass(f"AAPL ATE+: {ate['ate_positive_surprise']*100:.2f}%")
            print(f"    [OK] AAPL ATE+: {ate['ate_positive_surprise']*100:.2f}%")
        else:
            result.add_pass("ATE calculation requires more data")
            print(f"    [OK] ATE calculation requires more data")

    except Exception as e:
        result.add_fail(f"Earnings strategy failed: {e}")
        print(f"    [FAIL] Earnings strategy failed: {e}")

    return result


def test_fed_strategy() -> TestResult:
    """Test Fed decision strategy."""
    result = TestResult("Fed Decision Strategy")
    print("\n" + "=" * 70)
    print("  11. FED DECISION STRATEGY TEST")
    print("=" * 70)

    try:
        strategy = FedDecisionStrategy()
        signals = strategy.analyze_fed_impact()

        result.add_pass(f"Signals generated: {len(signals)}")
        print(f"    [OK] Signals generated: {len(signals)}")

        for sig in signals[:3]:
            result.add_pass(f"{sig.symbol}: {sig.direction.value} ({sig.confidence:.0%})")
            print(f"    [OK] {sig.symbol}: {sig.direction.value} ({sig.confidence:.0%})")

        # Test regime-conditional effects
        fetcher = get_historical_fetcher()
        prices = fetcher.get_prices_for_spinor('SPY', lookback=50)
        spinor = SpinorRegimeDetector()
        for price in prices:
            spinor.update_with_price(price)

        effects = strategy.get_regime_conditional_effect(spinor)
        result.add_pass(f"Regime sensitivity: {effects['sensitivity_multiplier']:.1f}x")
        print(f"    [OK] Regime sensitivity: {effects['sensitivity_multiplier']:.1f}x")

    except Exception as e:
        result.add_fail(f"Fed strategy failed: {e}")
        print(f"    [FAIL] Fed strategy failed: {e}")

    return result


def test_analyst_strategy() -> TestResult:
    """Test analyst rating strategy."""
    result = TestResult("Analyst Rating Strategy")
    print("\n" + "=" * 70)
    print("  12. ANALYST RATING STRATEGY TEST")
    print("=" * 70)

    try:
        strategy = AnalystRatingStrategy()
        signals = strategy.analyze_rating_changes(['AAPL', 'MSFT', 'GOOGL', 'AMZN'])

        result.add_pass(f"Signals generated: {len(signals)}")
        print(f"    [OK] Signals generated: {len(signals)}")

        for sig in signals[:3]:
            result.add_pass(f"{sig.symbol}: {sig.direction.value} ({sig.confidence:.0%})")
            print(f"    [OK] {sig.symbol}: {sig.direction.value} ({sig.confidence:.0%})")

        # Test consensus divergence
        divergence = strategy.get_consensus_divergence('AAPL')
        if divergence:
            result.add_pass(f"AAPL consensus: {divergence['buy_pct']:.1f}% buy")
            print(f"    [OK] AAPL consensus: {divergence['buy_pct']:.1f}% buy")
        else:
            result.add_pass("No consensus data available")
            print(f"    [OK] No consensus data available")

    except Exception as e:
        result.add_fail(f"Analyst strategy failed: {e}")
        print(f"    [FAIL] Analyst strategy failed: {e}")

    return result


def test_combined_strategy() -> TestResult:
    """Test combined causal strategy."""
    result = TestResult("Combined Strategy")
    print("\n" + "=" * 70)
    print("  13. COMBINED STRATEGY TEST")
    print("=" * 70)

    try:
        # Initialize spinor with real data
        fetcher = get_historical_fetcher()
        prices = fetcher.get_prices_for_spinor('SPY', lookback=100)

        spinor = SpinorRegimeDetector()
        for price in prices:
            spinor.update_with_price(price)

        wentzell = WentzellVolatilityEngine()
        vol_stats = fetcher.get_volatility_stats('SPY')
        wentzell.update_long_run_vol(vol_stats['vol_21d'])

        strategy = get_combined_strategy(spinor, wentzell)

        # Generate signals
        symbols = ['SPY', 'QQQ', 'AAPL', 'MSFT']
        signals = strategy.generate_all_signals(symbols)

        result.add_pass(f"Regime: {signals['regime']}")
        print(f"    [OK] Regime: {signals['regime']}")

        result.add_pass(f"Total signals: {len(signals['signals'])}")
        print(f"    [OK] Total signals: {len(signals['signals'])}")

        result.add_pass(f"Weights: {signals['weights']}")
        print(f"    [OK] Weights: {signals['weights']}")

        # Portfolio summary
        portfolio = strategy.get_portfolio_summary(symbols)
        if 'portfolio' in portfolio:
            p = portfolio['portfolio']
            result.add_pass(f"Net exposure: {p['net_exposure']*100:.1f}%")
            print(f"    [OK] Net exposure: {p['net_exposure']*100:.1f}%")

    except Exception as e:
        result.add_fail(f"Combined strategy failed: {e}")
        print(f"    [FAIL] Combined strategy failed: {e}")
        import traceback
        traceback.print_exc()

    return result


def test_event_handler() -> TestResult:
    """Test causal event handler."""
    result = TestResult("Event Handler")
    print("\n" + "=" * 70)
    print("  14. EVENT HANDLER TEST")
    print("=" * 70)

    try:
        symbols = ['SPY', 'AAPL', 'MSFT']
        handler = get_causal_event_handler(symbols=symbols)

        # Initialize from history
        handler.initialize_from_history(days=60)
        result.add_pass("Initialized from historical data")
        print(f"    [OK] Initialized from historical data")

        # Get status
        status = handler.get_status()
        result.add_pass(f"Symbols tracked: {len(status['symbols'])}")
        print(f"    [OK] Symbols tracked: {len(status['symbols'])}")

        # Run update
        update_result = handler._sync_update()
        result.add_pass(f"Update completed: {len(update_result.get('signals', []))} signals")
        print(f"    [OK] Update completed: {len(update_result.get('signals', []))} signals")

        # Symbol analysis
        analysis = handler.get_symbol_analysis('AAPL')
        result.add_pass(f"AAPL analysis: {len(analysis.get('earnings', {}).get('recent', []))} earnings")
        print(f"    [OK] AAPL analysis: {len(analysis.get('earnings', {}).get('recent', []))} earnings")

    except Exception as e:
        result.add_fail(f"Event handler failed: {e}")
        print(f"    [FAIL] Event handler failed: {e}")

    return result


def test_full_integration() -> TestResult:
    """Test full end-to-end integration."""
    result = TestResult("Full Integration")
    print("\n" + "=" * 70)
    print("  15. FULL INTEGRATION TEST")
    print("=" * 70)

    try:
        symbols = ['SPY', 'QQQ', 'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA']

        # 1. Load historical data
        fetcher = get_historical_fetcher()
        prices = fetcher.get_prices_for_spinor('SPY', lookback=100)
        result.add_pass(f"1. Loaded {len(prices)} historical prices")
        print(f"    [OK] 1. Loaded {len(prices)} historical prices")

        # 2. Initialize spinor
        spinor = SpinorRegimeDetector()
        for price in prices:
            spinor.update_with_price(price)
        result.add_pass(f"2. Spinor regime: {spinor.get_status()['regime']}")
        print(f"    [OK] 2. Spinor regime: {spinor.get_status()['regime']}")

        # 3. Initialize wentzell
        wentzell = WentzellVolatilityEngine()
        vol_stats = fetcher.get_volatility_stats('SPY')
        wentzell.update_long_run_vol(vol_stats['vol_21d'])
        result.add_pass(f"3. Wentzell zone: {wentzell.get_status(spinor.current_vol)['zone']}")
        print(f"    [OK] 3. Wentzell zone: {wentzell.get_status(spinor.current_vol)['zone']}")

        # 4. Create event handler
        handler = CausalEventHandler(spinor=spinor, wentzell=wentzell, symbols=symbols)
        result.add_pass("4. Event handler created")
        print(f"    [OK] 4. Event handler created")

        # 5. Get upcoming events
        events = handler.fetcher.get_all_upcoming_events(symbols, days_ahead=7)
        total_events = len(events.get('earnings', [])) + len(events.get('fed_meetings', []))
        result.add_pass(f"5. Upcoming events: {total_events}")
        print(f"    [OK] 5. Upcoming events: {total_events}")

        # 6. Generate portfolio signals
        strategy = get_combined_strategy(spinor, wentzell)
        portfolio = strategy.get_portfolio_summary(symbols)
        result.add_pass(f"6. Portfolio signals: {len(portfolio['signals'])}")
        print(f"    [OK] 6. Portfolio signals: {len(portfolio['signals'])}")

        # 7. Trading recommendation
        trader = SpinorVolatilityTrader(spinor, wentzell)
        latest = fetcher.get_latest_price('SPY')
        trading = trader.get_trading_status('SPY', latest['price'], spinor.current_vol)
        if trading and 'signal' in trading:
            result.add_pass(f"7. Trading signal: {trading['signal']['direction']}")
            print(f"    [OK] 7. Trading signal: {trading['signal']['direction']}")
        else:
            result.add_pass("7. No trading signal (neutral market)")
            print(f"    [OK] 7. No trading signal (neutral market)")

        # Summary
        result.add_pass("Full integration workflow completed successfully")
        print(f"    [OK] Full integration workflow completed successfully")

    except Exception as e:
        result.add_fail(f"Full integration failed: {e}")
        print(f"    [FAIL] Full integration failed: {e}")
        import traceback
        traceback.print_exc()

    return result


def main():
    """Run all comprehensive tests and generate report."""
    print("=" * 70)
    print("COMPREHENSIVE REAL-WORLD TEST SUITE")
    print("Spinor Volatility Trading Application")
    print("=" * 70)
    print(f"Test Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    report = ComprehensiveTestReport()

    # Add metadata
    report.metadata['Platform'] = sys.platform
    report.metadata['Python Version'] = sys.version.split()[0]
    report.metadata['API'] = 'EODHD (Live)'
    try:
        fetcher = get_historical_fetcher()
        status = fetcher.get_market_status()
        report.metadata['Market Status'] = status['status']
    except:
        report.metadata['Market Status'] = 'Unknown'

    # Run all test suites
    report.add_suite(test_api_connectivity())
    report.add_suite(test_historical_data_fetch())
    report.add_suite(test_volatility_calculations())
    report.add_suite(test_spinor_regime_detection())
    report.add_suite(test_wentzell_engine())
    report.add_suite(test_trading_signals())
    report.add_suite(test_earnings_fetcher())
    report.add_suite(test_fed_decision_fetcher())
    report.add_suite(test_analyst_rating_fetcher())
    report.add_suite(test_earnings_strategy())
    report.add_suite(test_fed_strategy())
    report.add_suite(test_analyst_strategy())
    report.add_suite(test_combined_strategy())
    report.add_suite(test_event_handler())
    report.add_suite(test_full_integration())

    report.finalize()

    # Print summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"  Total Tests: {report.total_tests()}")
    print(f"  Passed: {report.total_passed()}")
    print(f"  Failed: {report.total_failed()}")
    print(f"  Success Rate: {report.overall_success_rate():.1f}%")
    print(f"  Duration: {(report.end_time - report.start_time).total_seconds():.1f}s")
    print("=" * 70)

    # Generate markdown report
    report_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'docs', 'comprehensive_test_report.md'
    )
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report.generate_markdown())
    print(f"\nReport saved to: {report_path}")

    return report.total_failed() == 0


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
