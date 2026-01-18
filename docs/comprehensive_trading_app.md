# Comprehensive Spinor Volatility Trading Application

## Overview

This document describes the comprehensive trading application that integrates:
1. Spinor-based regime detection (SU(2) framework)
2. Ito-Wentzell stochastic volatility modeling
3. Causal inference trading strategies (Earnings, Fed, Analyst)
4. Real-time EODHD WebSocket data integration
5. Historical data fallback when markets are closed

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Web UI (index.html)                         │
├─────────────────────────────────────────────────────────────────────┤
│  Price Display │ Spinor State │ Regime │ Signals │ Causal Events  │
└────────────────────────────────┬────────────────────────────────────┘
                                 │ WebSocket
                                 ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      SpinorTradingServer                            │
├─────────────────────────────────────────────────────────────────────┤
│  HTTP Endpoints           │  WebSocket Handler  │  EODHD Client    │
│  /api/status              │  Real-time updates  │  Live/Historical │
│  /api/causal/*            │  Alert broadcast    │  Market data     │
└────────────────────────────────┬────────────────────────────────────┘
                                 │
        ┌────────────────────────┼────────────────────────┐
        ▼                        ▼                        ▼
┌───────────────┐      ┌─────────────────┐      ┌─────────────────┐
│ SpinorRegime  │      │ WentzellEngine  │      │ CausalHandler   │
│ Detector      │      │                 │      │                 │
├───────────────┤      ├─────────────────┤      ├─────────────────┤
│ SU(2) State   │      │ Vol Boundaries  │      │ Event Fetcher   │
│ Probabilities │◄────►│ Reflections     │◄────►│ Strategies      │
│ Regime Class  │      │ Forecasting     │      │ Portfolio       │
└───────────────┘      └─────────────────┘      └─────────────────┘
```

## Components

### 1. Spinor Regime Detector (`src/spinor_regime.py`)

Uses SU(2) rotation matrices to model market state:

- **Bullish/Bearish Probability**: Derived from spinor amplitudes |α|² and |β|²
- **Phase**: Complex phase representing market momentum
- **Regime Classification**:
  - `bullish_low_vol`: Calm uptrend
  - `bullish_high_vol`: Volatile rally
  - `bearish_low_vol`: Quiet decline
  - `bearish_high_vol`: Panic/crisis
  - `transitional`: Regime change in progress

### 2. Wentzell Volatility Engine (`src/wentzell_engine.py`)

Implements Ito-Wentzell stochastic volatility with boundary conditions:

- **Lower Boundary** (5%): Reflection - volatility bounces back
- **Upper Boundary** (150%): Damping - extreme volatility mean-reverts faster
- **Long-run Volatility**: Estimated from historical data
- **Volatility Zones**: Low, Normal, High based on position in range

### 3. Causal Event System

#### Event Fetcher (`src/causal_events.py`)

Fetches market events from EODHD:

```python
# Event types
- EarningsEvent: Earnings announcements with surprise data
- FedDecision: Fed rate decisions and surprise classification
- AnalystRating: Analyst upgrades/downgrades
```

#### Causal Strategies (`src/causal_strategies.py`)

Implements proper causal inference methods:

**EarningsCausalStrategy**:
- Event study methodology with pre/post windows
- Historical Average Treatment Effect (ATE) calculation
- Beat rate and surprise pattern analysis

**FedDecisionStrategy**:
- Sector sensitivity to rate changes
- Regime-conditional effects
- Pre-meeting volatility positioning

**AnalystRatingStrategy**:
- Upgrade/downgrade CAR (Cumulative Abnormal Return)
- Consensus divergence (contrarian signals)
- Multiple rating aggregation

**CombinedCausalStrategy**:
- Aggregates all strategies
- Regime-weighted signal combination
- Portfolio-level risk management

#### Event Handler (`src/causal_event_handler.py`)

Real-time event monitoring:

```python
handler = CausalEventHandler(
    spinor=spinor,
    wentzell=wentzell,
    symbols=['SPY', 'AAPL', 'MSFT']
)
await handler.start()  # Monitors every 5 minutes
```

### 4. Trading Strategies (`src/trading_strategies.py`)

Generates actionable signals:

- **Volatility Direction**: Long/Short volatility based on regime
- **Iron Condor**: Option strategy when conditions favor
- **Position Sizing**: Risk-adjusted based on confidence

### 5. Server (`src/server.py`)

Async web server with:

- HTTP endpoints for status and control
- WebSocket for real-time updates
- EODHD WebSocket integration
- Historical data fallback

## API Endpoints

### Status & Control

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main UI |
| `/ws` | WebSocket | Real-time updates |
| `/api/status` | GET | Full application status |
| `/api/symbol` | POST | Change tracked symbol |
| `/api/reset` | POST | Reset application state |

### Causal Events

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/causal/status` | GET | Causal handler status |
| `/api/causal/signals` | GET | Active trading signals |
| `/api/causal/alerts` | GET | Recent alerts |
| `/api/causal/events` | GET | Upcoming events |
| `/api/causal/symbol/{symbol}` | GET | Symbol analysis |
| `/api/causal/portfolio` | GET | Portfolio summary |
| `/api/causal/refresh` | POST | Force refresh |

### Historical Data

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/market_status` | GET | Market open/closed |
| `/api/volatility_stats` | GET | Historical vol stats |
| `/api/history` | GET | Price history |

## WebSocket Messages

### Server → Client

```javascript
// Initial state
{ type: 'init', data: {...status} }

// Price tick
{ type: 'tick', data: { price, timestamp, volume, status } }

// Causal alert
{ type: 'causal_alert', data: { id, priority, title, message, signal } }

// New signal
{ type: 'causal_signal', data: { symbol, direction, confidence, ... } }
```

### Client → Server

```javascript
// Subscribe to symbol
{ type: 'subscribe', symbol: 'AAPL' }

// Request status
{ type: 'get_status' }
```

## Signal Types

| Direction | Description | When Used |
|-----------|-------------|-----------|
| `long` | Buy equity | Bullish earnings/rating |
| `short` | Sell equity | Bearish events |
| `long_volatility` | Buy vol (options) | Expect vol expansion |
| `short_volatility` | Sell vol (options) | Expect vol contraction |
| `neutral` | No position | Unclear conditions |

## Causal Inference Methodology

### Average Treatment Effect (ATE)

For earnings:
- ATE(positive surprise) = E[Return | Beat] - E[Return | No Event]
- Estimated from historical event windows

### Regime-Conditional Effects

Fed decisions affect differently by regime:
- Bullish low-vol: 0.5x sensitivity
- Bearish high-vol: 2.0x sensitivity

### Signal Weighting

By regime:
```python
regime_weights = {
    'bullish_low_vol': {'earnings': 0.5, 'fed': 0.2, 'analyst': 0.3},
    'bearish_high_vol': {'earnings': 0.2, 'fed': 0.5, 'analyst': 0.3},
    ...
}
```

## Running the Application

```bash
# Start with live EODHD data
python -m src.server

# Start with demo data
python -m src.server --demo
```

Server runs at `http://localhost:8080`

## Data Sources

- **Live Market Data**: EODHD WebSocket API
- **Historical Data**: EODHD REST API
- **Earnings Calendar**: EODHD Calendar API
- **Fundamentals**: EODHD Fundamentals API
- **News**: EODHD News API
- **Fed Rates**: Fallback to known historical rates

## Test Coverage

| Test Suite | Tests | Status |
|------------|-------|--------|
| Historical Data | 42 | ✅ 100% |
| Causal Integration | 22 | ✅ 100% |

## File Structure

```
spinorsvol/
├── src/
│   ├── spinor_regime.py      # SU(2) regime detector
│   ├── wentzell_engine.py    # Volatility boundaries
│   ├── trading_strategies.py  # Signal generation
│   ├── websocket_client.py   # EODHD WebSocket
│   ├── historical_data.py    # Historical fetcher
│   ├── causal_events.py      # Event fetchers
│   ├── causal_strategies.py  # Causal trading
│   ├── causal_event_handler.py # Real-time monitoring
│   └── server.py             # Web server
├── static/
│   └── index.html            # Web UI
├── tests/
│   ├── test_historical_integration.py
│   ├── test_historical_realworld.py
│   └── test_causal_integration.py
├── docs/
│   ├── spinor_volatility_trading_app.md
│   ├── historical_data_test_report.md
│   ├── causal_inference_trading_strategy.md
│   └── comprehensive_trading_app.md
└── data/
    └── eodhdkey.txt          # API key
```

## Future Enhancements

1. **Real FOMC Calendar**: Fetch from Federal Reserve website
2. **NLP for Ratings**: Extract target prices from news
3. **Multi-Asset**: Extend to FX, Commodities
4. **Backtesting**: Historical signal performance
5. **Risk Dashboard**: VaR, Greeks exposure

---

*Spinor Volatility Trading Application v1.0.0*
*Built with quantum-inspired market modeling and causal inference*
