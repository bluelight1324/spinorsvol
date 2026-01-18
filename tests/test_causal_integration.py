"""
Test Causal Event Integration.

Comprehensive tests for the causal inference trading system:
- Event fetchers (earnings, Fed, analyst)
- Trading strategies
- Event handler
- Server endpoints
"""

import sys
import os
from datetime import datetime, timedelta
import asyncio

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
from src.spinor_regime import SpinorRegimeDetector
from src.wentzell_engine import WentzellVolatilityEngine
from src.historical_data import get_historical_fetcher


class TestResults:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.tests = []

    def add(self, name: str, passed: bool, details: str = ""):
        self.tests.append({
            'name': name,
            'passed': passed,
            'details': details
        })
        if passed:
            self.passed += 1
        else:
            self.failed += 1

    def summary(self):
        print("\n" + "=" * 70)
        print("TEST SUMMARY")
        print("=" * 70)
        print(f"  Passed: {self.passed}")
        print(f"  Failed: {self.failed}")
        print(f"  Total: {self.passed + self.failed}")
        print(f"  Success Rate: {self.passed/(self.passed+self.failed)*100:.1f}%")
        print("=" * 70)
        return self.failed == 0


results = TestResults()


def test_section(name):
    print(f"\n{'=' * 70}")
    print(f"  {name}")
    print("=" * 70)


# ==================== CAUSAL EVENT FETCHER TESTS ====================

def test_earnings_calendar():
    """Test fetching earnings calendar."""
    print("\n[1] Testing earnings calendar fetch...")
    try:
        fetcher = get_causal_event_fetcher()
        from_date = datetime.now().strftime('%Y-%m-%d')
        to_date = (datetime.now() + timedelta(days=30)).strftime('%Y-%m-%d')

        earnings = fetcher.get_earnings_calendar(from_date, to_date)

        print(f"    Earnings found: {len(earnings)}")
        if earnings:
            e = earnings[0]
            print(f"    First: {e.symbol} on {e.report_date}")

        results.add("Earnings calendar fetch", True, f"{len(earnings)} events")
        print("    [PASS]")
        return True
    except Exception as e:
        results.add("Earnings calendar fetch", False, str(e))
        print(f"    [FAIL] {e}")
        return False


def test_historical_earnings():
    """Test fetching historical earnings for a symbol."""
    print("\n[2] Testing historical earnings fetch...")
    try:
        fetcher = get_causal_event_fetcher()
        earnings = fetcher.get_historical_earnings('AAPL')

        print(f"    Historical earnings: {len(earnings)} quarters")
        if earnings:
            e = earnings[0]
            print(f"    Latest: {e.report_date} - EPS: {e.actual_eps}")

        results.add("Historical earnings fetch", len(earnings) > 0, f"{len(earnings)} quarters")
        print("    [PASS]" if earnings else "    [FAIL] No earnings found")
        return len(earnings) > 0
    except Exception as e:
        results.add("Historical earnings fetch", False, str(e))
        print(f"    [FAIL] {e}")
        return False


def test_earnings_surprise_stats():
    """Test earnings surprise statistics calculation."""
    print("\n[3] Testing earnings surprise stats...")
    try:
        fetcher = get_causal_event_fetcher()
        stats = fetcher.calculate_earnings_surprise_stats('AAPL')

        if stats:
            print(f"    Beat rate: {stats['beat_rate']*100:.1f}%")
            print(f"    Avg surprise: {stats['avg_surprise_pct']:.1f}%")
            results.add("Earnings surprise stats", True, f"Beat rate: {stats['beat_rate']:.0%}")
            print("    [PASS]")
            return True
        else:
            results.add("Earnings surprise stats", False, "No stats returned")
            print("    [FAIL] No stats")
            return False
    except Exception as e:
        results.add("Earnings surprise stats", False, str(e))
        print(f"    [FAIL] {e}")
        return False


def test_fed_rate_history():
    """Test fetching Fed rate history."""
    print("\n[4] Testing Fed rate history...")
    try:
        fetcher = get_causal_event_fetcher()
        decisions = fetcher.get_fed_rate_history(days=365)

        print(f"    Fed decisions: {len(decisions)}")
        if decisions:
            d = decisions[-1]
            print(f"    Current rate: {d.rate}%")
            print(f"    Last change: {d.rate_change:+.2f}%")

        results.add("Fed rate history", len(decisions) > 0, f"{len(decisions)} decisions")
        print("    [PASS]" if decisions else "    [FAIL]")
        return len(decisions) > 0
    except Exception as e:
        results.add("Fed rate history", False, str(e))
        print(f"    [FAIL] {e}")
        return False


def test_next_fed_meeting():
    """Test getting next Fed meeting."""
    print("\n[5] Testing next Fed meeting...")
    try:
        fetcher = get_causal_event_fetcher()
        meeting = fetcher.get_next_fed_meeting()

        if meeting:
            print(f"    Next meeting: {meeting['date']}")
            print(f"    Days until: {meeting['days_until']}")
            results.add("Next Fed meeting", True, f"{meeting['days_until']} days")
            print("    [PASS]")
            return True
        else:
            results.add("Next Fed meeting", False, "No meeting found")
            print("    [FAIL]")
            return False
    except Exception as e:
        results.add("Next Fed meeting", False, str(e))
        print(f"    [FAIL] {e}")
        return False


def test_analyst_ratings():
    """Test fetching analyst ratings."""
    print("\n[6] Testing analyst ratings...")
    try:
        fetcher = get_causal_event_fetcher()
        ratings = fetcher.get_analyst_ratings('AAPL')

        if ratings:
            print(f"    Rating: {ratings.get('rating')}")
            print(f"    Target: ${ratings.get('target_price')}")
            print(f"    Buy %: {ratings.get('buy_pct'):.1f}%")
            results.add("Analyst ratings", True, f"Buy: {ratings['buy_pct']:.0f}%")
            print("    [PASS]")
            return True
        else:
            results.add("Analyst ratings", False, "No ratings returned")
            print("    [FAIL]")
            return False
    except Exception as e:
        results.add("Analyst ratings", False, str(e))
        print(f"    [FAIL] {e}")
        return False


def test_rating_changes_news():
    """Test extracting rating changes from news."""
    print("\n[7] Testing rating changes from news...")
    try:
        fetcher = get_causal_event_fetcher()
        changes = fetcher.get_rating_changes_from_news('AAPL', days=14)

        print(f"    Rating changes found: {len(changes)}")
        if changes:
            c = changes[0]
            print(f"    Latest: {c.action} by {c.firm}")

        results.add("Rating changes from news", True, f"{len(changes)} changes")
        print("    [PASS]")
        return True
    except Exception as e:
        results.add("Rating changes from news", False, str(e))
        print(f"    [FAIL] {e}")
        return False


def test_upcoming_events():
    """Test fetching all upcoming events."""
    print("\n[8] Testing all upcoming events...")
    try:
        fetcher = get_causal_event_fetcher()
        events = fetcher.get_all_upcoming_events(
            symbols=['SPY', 'AAPL', 'MSFT'],
            days_ahead=14
        )

        earnings_count = len(events.get('earnings', []))
        fed_count = len(events.get('fed_meetings', []))
        ratings_count = len(events.get('analyst_ratings', []))

        print(f"    Earnings: {earnings_count}")
        print(f"    Fed meetings: {fed_count}")
        print(f"    Analyst ratings: {ratings_count}")

        results.add("All upcoming events", True, f"Total: {earnings_count + fed_count + ratings_count}")
        print("    [PASS]")
        return True
    except Exception as e:
        results.add("All upcoming events", False, str(e))
        print(f"    [FAIL] {e}")
        return False


# ==================== CAUSAL STRATEGY TESTS ====================

def test_earnings_strategy():
    """Test earnings causal strategy."""
    print("\n[9] Testing earnings strategy...")
    try:
        strategy = EarningsCausalStrategy()
        signals = strategy.analyze_upcoming_earnings(['SPY', 'AAPL', 'MSFT'])

        print(f"    Signals generated: {len(signals)}")
        for s in signals[:3]:
            print(f"    {s.symbol}: {s.direction.value} ({s.confidence:.0%})")

        results.add("Earnings strategy", True, f"{len(signals)} signals")
        print("    [PASS]")
        return True
    except Exception as e:
        results.add("Earnings strategy", False, str(e))
        print(f"    [FAIL] {e}")
        return False


def test_fed_strategy():
    """Test Fed decision strategy."""
    print("\n[10] Testing Fed decision strategy...")
    try:
        strategy = FedDecisionStrategy()
        signals = strategy.analyze_fed_impact()

        print(f"    Signals generated: {len(signals)}")
        for s in signals[:3]:
            print(f"    {s.symbol}: {s.direction.value} ({s.confidence:.0%})")

        results.add("Fed strategy", True, f"{len(signals)} signals")
        print("    [PASS]")
        return True
    except Exception as e:
        results.add("Fed strategy", False, str(e))
        print(f"    [FAIL] {e}")
        return False


def test_analyst_strategy():
    """Test analyst rating strategy."""
    print("\n[11] Testing analyst rating strategy...")
    try:
        strategy = AnalystRatingStrategy()
        signals = strategy.analyze_rating_changes(['AAPL', 'MSFT', 'GOOGL'])

        print(f"    Signals generated: {len(signals)}")
        for s in signals[:3]:
            print(f"    {s.symbol}: {s.direction.value} ({s.confidence:.0%})")

        results.add("Analyst strategy", True, f"{len(signals)} signals")
        print("    [PASS]")
        return True
    except Exception as e:
        results.add("Analyst strategy", False, str(e))
        print(f"    [FAIL] {e}")
        return False


def test_combined_strategy():
    """Test combined causal strategy."""
    print("\n[12] Testing combined causal strategy...")
    try:
        # Initialize spinor with historical data
        fetcher = get_historical_fetcher()
        prices = fetcher.get_prices_for_spinor('SPY', lookback=100)

        spinor = SpinorRegimeDetector()
        for price in prices:
            spinor.update_with_price(price)

        wentzell = WentzellVolatilityEngine()

        strategy = get_combined_strategy(spinor, wentzell)
        result = strategy.generate_all_signals(['SPY', 'AAPL', 'MSFT'])

        print(f"    Regime: {result['regime']}")
        print(f"    Signals: {result['signal_count']}")
        print(f"    Weights: {result['weights']}")

        results.add("Combined strategy", True, f"Regime: {result['regime']}")
        print("    [PASS]")
        return True
    except Exception as e:
        results.add("Combined strategy", False, str(e))
        print(f"    [FAIL] {e}")
        import traceback
        traceback.print_exc()
        return False


def test_portfolio_summary():
    """Test portfolio summary generation."""
    print("\n[13] Testing portfolio summary...")
    try:
        spinor = SpinorRegimeDetector()
        wentzell = WentzellVolatilityEngine()

        # Initialize with some data
        fetcher = get_historical_fetcher()
        prices = fetcher.get_prices_for_spinor('SPY', lookback=50)
        for price in prices:
            spinor.update_with_price(price)

        strategy = get_combined_strategy(spinor, wentzell)
        summary = strategy.get_portfolio_summary(['SPY', 'AAPL'])

        if 'portfolio' in summary:
            p = summary['portfolio']
            print(f"    Long exposure: {p['long_exposure']*100:.1f}%")
            print(f"    Short exposure: {p['short_exposure']*100:.1f}%")
            print(f"    Net exposure: {p['net_exposure']*100:.1f}%")
            print(f"    Expected P&L: {p['expected_pnl']*100:.2f}%")
            results.add("Portfolio summary", True, f"Net: {p['net_exposure']:.1%}")
            print("    [PASS]")
            return True
        else:
            results.add("Portfolio summary", False, "No portfolio data")
            print("    [FAIL]")
            return False
    except Exception as e:
        results.add("Portfolio summary", False, str(e))
        print(f"    [FAIL] {e}")
        return False


# ==================== CAUSAL EVENT HANDLER TESTS ====================

def test_event_handler_init():
    """Test event handler initialization."""
    print("\n[14] Testing event handler initialization...")
    try:
        handler = get_causal_event_handler(
            symbols=['SPY', 'AAPL', 'MSFT']
        )

        status = handler.get_status()
        print(f"    Running: {status['running']}")
        print(f"    Symbols: {status['symbols']}")

        results.add("Event handler init", True, f"{len(status['symbols'])} symbols")
        print("    [PASS]")
        return True
    except Exception as e:
        results.add("Event handler init", False, str(e))
        print(f"    [FAIL] {e}")
        return False


def test_event_handler_update():
    """Test event handler update."""
    print("\n[15] Testing event handler update...")
    try:
        handler = get_causal_event_handler(
            symbols=['SPY', 'AAPL']
        )

        # Initialize from history
        handler.initialize_from_history(days=60)

        # Run synchronous update
        result = handler._sync_update()

        print(f"    Events: {len(result.get('events', {}).get('earnings', []))} earnings")
        print(f"    Signals: {len(result.get('signals', []))}")
        print(f"    Alerts: {len(result.get('alerts', []))}")

        results.add("Event handler update", True)
        print("    [PASS]")
        return True
    except Exception as e:
        results.add("Event handler update", False, str(e))
        print(f"    [FAIL] {e}")
        return False


def test_symbol_analysis():
    """Test symbol-specific causal analysis."""
    print("\n[16] Testing symbol analysis...")
    try:
        handler = get_causal_event_handler()
        analysis = handler.get_symbol_analysis('AAPL')

        print(f"    Symbol: {analysis['symbol']}")
        print(f"    Earnings: {len(analysis['earnings']['recent'])} recent")
        if analysis['analyst']['current']:
            print(f"    Analyst consensus: {analysis['analyst']['current'].get('buy_pct', 0):.0f}% buy")

        results.add("Symbol analysis", True)
        print("    [PASS]")
        return True
    except Exception as e:
        results.add("Symbol analysis", False, str(e))
        print(f"    [FAIL] {e}")
        return False


def test_historical_ate():
    """Test historical Average Treatment Effect calculation."""
    print("\n[17] Testing historical ATE calculation...")
    try:
        strategy = EarningsCausalStrategy()
        ate = strategy.calculate_historical_ate('AAPL')

        if ate:
            print(f"    Positive surprise ATE: {ate['ate_positive_surprise']*100:.2f}%")
            print(f"    Negative surprise ATE: {ate['ate_negative_surprise']*100:.2f}%")
            print(f"    N (positive): {ate['n_positive']}")
            print(f"    N (negative): {ate['n_negative']}")
            results.add("Historical ATE", True, f"ATE+: {ate['ate_positive_surprise']:.2%}")
            print("    [PASS]")
            return True
        else:
            results.add("Historical ATE", False, "Insufficient data")
            print("    [FAIL] Insufficient data")
            return False
    except Exception as e:
        results.add("Historical ATE", False, str(e))
        print(f"    [FAIL] {e}")
        return False


def test_regime_conditional_effects():
    """Test regime-conditional Fed decision effects."""
    print("\n[18] Testing regime-conditional effects...")
    try:
        # Create spinor in specific regime
        spinor = SpinorRegimeDetector()
        fetcher = get_historical_fetcher()
        prices = fetcher.get_prices_for_spinor('SPY', lookback=100)
        for price in prices:
            spinor.update_with_price(price)

        strategy = FedDecisionStrategy()
        effects = strategy.get_regime_conditional_effect(spinor)

        print(f"    Regime: {effects['regime']}")
        print(f"    Sensitivity multiplier: {effects['sensitivity_multiplier']:.1f}x")
        print(f"    Adjusted ATE hawkish: {effects['adjusted_ate_hawkish']*100:.2f}%")
        print(f"    Adjusted ATE dovish: {effects['adjusted_ate_dovish']*100:.2f}%")

        results.add("Regime-conditional effects", True, f"Mult: {effects['sensitivity_multiplier']:.1f}x")
        print("    [PASS]")
        return True
    except Exception as e:
        results.add("Regime-conditional effects", False, str(e))
        print(f"    [FAIL] {e}")
        return False


def test_consensus_divergence():
    """Test analyst consensus divergence calculation."""
    print("\n[19] Testing consensus divergence...")
    try:
        strategy = AnalystRatingStrategy()
        divergence = strategy.get_consensus_divergence('AAPL')

        if divergence:
            print(f"    Buy %: {divergence['buy_pct']:.1f}%")
            print(f"    Sell %: {divergence['sell_pct']:.1f}%")
            print(f"    Total analysts: {divergence['total_analysts']}")
            print(f"    Contrarian signal: {divergence['contrarian_signal'] or 'None'}")
            results.add("Consensus divergence", True)
            print("    [PASS]")
            return True
        else:
            results.add("Consensus divergence", False, "No data")
            print("    [FAIL]")
            return False
    except Exception as e:
        results.add("Consensus divergence", False, str(e))
        print(f"    [FAIL] {e}")
        return False


def test_signal_serialization():
    """Test signal serialization to dict."""
    print("\n[20] Testing signal serialization...")
    try:
        signal = CausalSignal(
            symbol='AAPL',
            direction=SignalDirection.LONG,
            confidence=0.75,
            event_type=EventType.EARNINGS,
            event_date='2026-01-20',
            reasoning=['High beat rate', 'Positive momentum'],
            expected_return=0.025,
            stop_loss=0.05,
            take_profit=0.05,
            position_size=0.08
        )

        d = signal.to_dict()

        assert d['symbol'] == 'AAPL'
        assert d['direction'] == 'long'
        assert d['confidence'] == 0.75
        assert d['event_type'] == 'earnings'
        assert len(d['reasoning']) == 2

        print(f"    Serialized: {d['symbol']} {d['direction']} ({d['confidence']:.0%})")

        results.add("Signal serialization", True)
        print("    [PASS]")
        return True
    except Exception as e:
        results.add("Signal serialization", False, str(e))
        print(f"    [FAIL] {e}")
        return False


# ==================== INTEGRATION TESTS ====================

def test_full_workflow():
    """Test full causal analysis workflow."""
    print("\n[21] Testing full workflow...")
    try:
        symbols = ['SPY', 'AAPL', 'MSFT']

        # 1. Initialize spinor with historical data
        fetcher = get_historical_fetcher()
        prices = fetcher.get_prices_for_spinor('SPY', lookback=100)

        spinor = SpinorRegimeDetector()
        for price in prices:
            spinor.update_with_price(price)

        wentzell = WentzellVolatilityEngine()
        vol_stats = fetcher.get_volatility_stats('SPY')
        if vol_stats:
            wentzell.update_long_run_vol(vol_stats['vol_21d'])

        # 2. Create event handler
        handler = CausalEventHandler(
            spinor=spinor,
            wentzell=wentzell,
            symbols=symbols
        )

        # 3. Get full status
        status = handler.get_status()
        print(f"    Regime: {status['regime']}")

        # 4. Get symbol analysis
        analysis = handler.get_symbol_analysis('AAPL')
        print(f"    AAPL earnings: {len(analysis['earnings']['recent'])}")

        # 5. Generate portfolio signals
        strategy = get_combined_strategy(spinor, wentzell)
        portfolio = strategy.get_portfolio_summary(symbols)

        print(f"    Portfolio signals: {len(portfolio['signals'])}")
        print(f"    Net exposure: {portfolio['portfolio']['net_exposure']*100:.1f}%")

        results.add("Full workflow", True)
        print("    [PASS]")
        return True
    except Exception as e:
        results.add("Full workflow", False, str(e))
        print(f"    [FAIL] {e}")
        import traceback
        traceback.print_exc()
        return False


def test_multi_symbol_signals():
    """Test generating signals for multiple symbols."""
    print("\n[22] Testing multi-symbol signals...")
    try:
        symbols = ['SPY', 'QQQ', 'IWM', 'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA']

        strategy = get_combined_strategy()
        result = strategy.generate_all_signals(symbols)

        print(f"    Symbols: {len(symbols)}")
        print(f"    Total signals: {len(result['signals'])}")
        print(f"    By type: {result['signal_count']}")

        # Check signal validity
        for s in result['signals']:
            assert s['symbol'] in symbols
            assert 0 <= s['confidence'] <= 1
            assert s['direction'] in ['long', 'short', 'long_volatility', 'short_volatility', 'neutral']

        results.add("Multi-symbol signals", True, f"{len(result['signals'])} signals")
        print("    [PASS]")
        return True
    except Exception as e:
        results.add("Multi-symbol signals", False, str(e))
        print(f"    [FAIL] {e}")
        return False


def main():
    """Run all causal integration tests."""
    print("=" * 70)
    print("CAUSAL EVENT INTEGRATION TESTS")
    print("=" * 70)
    print(f"Test Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    test_section("CAUSAL EVENT FETCHER TESTS")
    test_earnings_calendar()
    test_historical_earnings()
    test_earnings_surprise_stats()
    test_fed_rate_history()
    test_next_fed_meeting()
    test_analyst_ratings()
    test_rating_changes_news()
    test_upcoming_events()

    test_section("CAUSAL STRATEGY TESTS")
    test_earnings_strategy()
    test_fed_strategy()
    test_analyst_strategy()
    test_combined_strategy()
    test_portfolio_summary()

    test_section("CAUSAL EVENT HANDLER TESTS")
    test_event_handler_init()
    test_event_handler_update()
    test_symbol_analysis()

    test_section("ADVANCED CAUSAL TESTS")
    test_historical_ate()
    test_regime_conditional_effects()
    test_consensus_divergence()
    test_signal_serialization()

    test_section("INTEGRATION TESTS")
    test_full_workflow()
    test_multi_symbol_signals()

    # Summary
    return results.summary()


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
