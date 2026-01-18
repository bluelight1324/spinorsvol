# Building a Volatility Trading Application with Spinors, Ito Calculus, and Wentzell Boundary Conditions

## Executive Summary

This document describes how to build a sophisticated volatility trading application that combines three powerful mathematical frameworks:

1. **Spinors** - For encoding directional market states and regime detection
2. **Ito Calculus** - For stochastic differential equation modeling of price dynamics
3. **Wentzell Boundary Conditions** - For handling volatility at extreme market boundaries

The architecture leverages existing code from the `itoWentzell` project while extending it with spinor-based regime detection.

---

## Table of Contents

1. [Mathematical Foundations](#1-mathematical-foundations)
2. [System Architecture](#2-system-architecture)
3. [Core Components](#3-core-components)
4. [Implementation Guide](#4-implementation-guide)
5. [Trading Strategies](#5-trading-strategies)
6. [Code Integration from itoWentzell](#6-code-integration-from-itowentzell)
7. [Risk Management](#7-risk-management)
8. [Appendices](#appendices)

---

## 1. Mathematical Foundations

### 1.1 Spinors in Financial Markets

Spinors are mathematical objects that transform under rotations in a specific way - they require a 720° rotation to return to their original state, unlike vectors which require only 360°. In finance, we use spinors to encode **market regime states** with inherent directional asymmetry.

#### Market State Spinor Definition

A market state spinor ψ is defined as a two-component complex vector:

```
ψ = (ψ↑)   =  (α)  where |α|² + |β|² = 1
    (ψ↓)      (β)
```

Where:
- **ψ↑ (alpha)**: Amplitude for bullish/low-volatility regime
- **ψ↓ (beta)**: Amplitude for bearish/high-volatility regime

The probabilities are:
- P(bullish) = |α|²
- P(bearish) = |β|²

#### Spinor Rotation for Market Dynamics

Market transitions are modeled using SU(2) rotation matrices:

```
U(θ, φ, λ) = (cos(θ/2)·e^(-iφ/2)    -sin(θ/2)·e^(iλ/2) )
             (sin(θ/2)·e^(-iλ/2)     cos(θ/2)·e^(iφ/2)  )
```

Where:
- θ: Rotation angle (market trend strength)
- φ: Phase angle (momentum)
- λ: Precession angle (mean reversion tendency)

### 1.2 Ito Calculus Framework

The Ito-Wentzell formula extends classical Ito's lemma to handle stochastic volatility:

#### Standard Geometric Brownian Motion

```
dS(t) = μ·S(t)·dt + σ(t)·S(t)·dW(t)
```

Where:
- S(t): Stock price at time t
- μ: Drift (expected return)
- σ(t): Time-varying volatility
- dW(t): Wiener process increment

#### Ito's Lemma for a Function f(t, S)

```
df = (∂f/∂t + μS·∂f/∂S + ½σ²S²·∂²f/∂S²)dt + σS·∂f/∂S·dW
```

#### Ito-Wentzell Extension

When volatility itself is stochastic (σ = σ(t, ω)), we need the Ito-Wentzell formula:

```
df(t, X(t)) = (∂f/∂t + Lf)dt + ∂f/∂x·σ(t)dW(t) + ½·∂²f/∂x²·d⟨σ⟩_t
```

Where L is the infinitesimal generator and d⟨σ⟩_t captures the quadratic variation of volatility.

### 1.3 Wentzell Boundary Conditions

Wentzell (or Ventcel') boundary conditions describe behavior at the boundary of a domain - crucial for volatility which cannot go below zero and has practical upper limits.

#### General Wentzell Condition

At boundary ∂Ω:

```
α(x)·∂²u/∂n² + β(x)·∂u/∂n + γ(x)·u = g(x)
```

Where:
- α(x): Diffusion coefficient at boundary
- β(x): Drift coefficient at boundary
- γ(x): Reaction term
- ∂/∂n: Normal derivative

#### Application to Volatility Bounds

For volatility σ ∈ [σ_min, σ_max]:

**At lower boundary (σ → σ_min):**
```
∂σ/∂t = κ_low·(σ_target - σ) + reflection term
```
The process reflects upward, preventing negative volatility.

**At upper boundary (σ → σ_max):**
```
∂σ/∂t = κ_high·(σ_target - σ) + damping term
```
Mean reversion strengthens to prevent explosion.

---

## 2. System Architecture

### 2.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    VOLATILITY TRADING APPLICATION                    │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │   DATA LAYER │    │  MATH ENGINE │    │   TRADING ENGINE     │  │
│  │              │    │              │    │                      │  │
│  │ • EODHD API  │───▶│ • Spinor     │───▶│ • Signal Generation  │  │
│  │ • Options    │    │   Regime     │    │ • Position Sizing    │  │
│  │ • Historical │    │ • Ito-Wentz. │    │ • Order Management   │  │
│  │              │    │ • GARCH      │    │ • P&L Tracking       │  │
│  └──────────────┘    └──────────────┘    └──────────────────────┘  │
│         │                   │                       │               │
│         ▼                   ▼                       ▼               │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                     DATABASE LAYER                            │  │
│  │  • SQLite for predictions    • Time-series storage            │  │
│  │  • Options snapshots         • Trade history                  │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.2 Component Interaction Flow

```
Market Data → Spinor State Update → Volatility Forecast → Trade Signal → Execution
     │              │                      │                   │            │
     │              ▼                      ▼                   ▼            │
     │        Regime Detection      Ito-Wentzell          Risk Check       │
     │              │               Correction                 │            │
     │              ▼                      │                   ▼            │
     └──────────────────────────────────────────────────────────────────────┘
                                    Feedback Loop
```

---

## 3. Core Components

### 3.1 Spinor Regime Detector

```python
"""
Spinor-based market regime detection.

Uses quantum-inspired spinor mathematics to detect and track
market regime transitions with built-in directional asymmetry.
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, List
from enum import Enum


class MarketRegime(Enum):
    """Market regime states."""
    BULLISH_LOW_VOL = "bullish_low_vol"
    BULLISH_HIGH_VOL = "bullish_high_vol"
    BEARISH_LOW_VOL = "bearish_low_vol"
    BEARISH_HIGH_VOL = "bearish_high_vol"
    TRANSITIONAL = "transitional"


@dataclass
class SpinorState:
    """Market state represented as a spinor."""
    alpha: complex  # Bullish amplitude
    beta: complex   # Bearish amplitude

    @property
    def bullish_probability(self) -> float:
        """Probability of bullish regime."""
        return abs(self.alpha) ** 2

    @property
    def bearish_probability(self) -> float:
        """Probability of bearish regime."""
        return abs(self.beta) ** 2

    @property
    def phase(self) -> float:
        """Relative phase between components (momentum indicator)."""
        if abs(self.alpha) > 1e-10 and abs(self.beta) > 1e-10:
            return np.angle(self.alpha) - np.angle(self.beta)
        return 0.0

    def normalize(self) -> 'SpinorState':
        """Normalize the spinor to unit length."""
        norm = np.sqrt(abs(self.alpha)**2 + abs(self.beta)**2)
        if norm > 1e-10:
            return SpinorState(self.alpha / norm, self.beta / norm)
        return SpinorState(complex(1, 0), complex(0, 0))


class SpinorRegimeDetector:
    """
    Detect market regimes using spinor dynamics.

    The spinor evolves according to market data, with:
    - Returns affecting the rotation angle (θ)
    - Volatility affecting the phase (φ)
    - Mean reversion affecting precession (λ)
    """

    def __init__(self,
                 decay_rate: float = 0.95,
                 volatility_sensitivity: float = 2.0,
                 regime_threshold: float = 0.7):
        """
        Initialize the regime detector.

        Args:
            decay_rate: Exponential decay for spinor memory
            volatility_sensitivity: How strongly volatility affects phase
            regime_threshold: Probability threshold for regime classification
        """
        self.decay_rate = decay_rate
        self.volatility_sensitivity = volatility_sensitivity
        self.regime_threshold = regime_threshold

        # Initialize in neutral state (equal superposition)
        self.state = SpinorState(
            alpha=complex(1/np.sqrt(2), 0),
            beta=complex(1/np.sqrt(2), 0)
        )

        # History for analysis
        self.state_history: List[SpinorState] = []
        self.regime_history: List[MarketRegime] = []

    def _create_rotation_matrix(self,
                                 theta: float,
                                 phi: float,
                                 lam: float) -> np.ndarray:
        """
        Create SU(2) rotation matrix.

        Args:
            theta: Rotation angle (from returns)
            phi: Phase angle (from volatility)
            lam: Precession angle (from mean reversion)

        Returns:
            2x2 complex rotation matrix
        """
        cos_half = np.cos(theta / 2)
        sin_half = np.sin(theta / 2)

        return np.array([
            [cos_half * np.exp(-1j * phi / 2),
             -sin_half * np.exp(1j * lam / 2)],
            [sin_half * np.exp(-1j * lam / 2),
             cos_half * np.exp(1j * phi / 2)]
        ])

    def update(self,
               returns: float,
               volatility: float,
               long_run_vol: float) -> MarketRegime:
        """
        Update spinor state based on new market data.

        Args:
            returns: Latest return (can be daily or other frequency)
            volatility: Current volatility estimate
            long_run_vol: Long-run average volatility

        Returns:
            Current market regime classification
        """
        # Calculate rotation parameters
        # Returns drive the main rotation (bullish vs bearish)
        theta = np.tanh(returns * 10) * np.pi / 2  # Bounded rotation

        # Volatility affects the phase
        vol_ratio = volatility / long_run_vol if long_run_vol > 0 else 1.0
        phi = self.volatility_sensitivity * np.log(vol_ratio)

        # Mean reversion creates precession
        lam = (vol_ratio - 1) * np.pi / 4

        # Apply rotation
        U = self._create_rotation_matrix(theta, phi, lam)
        current_vector = np.array([self.state.alpha, self.state.beta])
        new_vector = U @ current_vector

        # Apply decay (memory effect)
        neutral = np.array([1/np.sqrt(2), 1/np.sqrt(2)])
        new_vector = self.decay_rate * new_vector + (1 - self.decay_rate) * neutral

        # Update state
        self.state = SpinorState(
            alpha=complex(new_vector[0]),
            beta=complex(new_vector[1])
        ).normalize()

        # Record history
        self.state_history.append(self.state)

        # Classify regime
        regime = self._classify_regime(volatility, long_run_vol)
        self.regime_history.append(regime)

        return regime

    def _classify_regime(self,
                         volatility: float,
                         long_run_vol: float) -> MarketRegime:
        """Classify current market regime based on spinor state."""
        bullish_prob = self.state.bullish_probability
        is_high_vol = volatility > long_run_vol * 1.2

        if bullish_prob > self.regime_threshold:
            return (MarketRegime.BULLISH_HIGH_VOL if is_high_vol
                    else MarketRegime.BULLISH_LOW_VOL)
        elif bullish_prob < (1 - self.regime_threshold):
            return (MarketRegime.BEARISH_HIGH_VOL if is_high_vol
                    else MarketRegime.BEARISH_LOW_VOL)
        else:
            return MarketRegime.TRANSITIONAL

    def get_regime_duration(self) -> int:
        """Get duration of current regime in periods."""
        if not self.regime_history:
            return 0

        current = self.regime_history[-1]
        duration = 1

        for regime in reversed(self.regime_history[:-1]):
            if regime == current:
                duration += 1
            else:
                break

        return duration

    def get_transition_probability(self) -> float:
        """
        Estimate probability of regime transition.

        Based on spinor phase and distance from pure states.
        """
        # Distance from pure bullish and bearish states
        dist_bullish = abs(self.state.alpha - 1.0)
        dist_bearish = abs(self.state.beta - 1.0)

        # If close to a pure state, transition is less likely
        min_dist = min(dist_bullish, dist_bearish)

        # Phase indicates momentum - rapid phase changes suggest instability
        phase_velocity = 0.0
        if len(self.state_history) >= 2:
            phase_velocity = abs(
                self.state_history[-1].phase - self.state_history[-2].phase
            )

        # Combine factors
        transition_prob = 0.5 * min_dist + 0.3 * np.tanh(phase_velocity)

        return np.clip(transition_prob, 0, 1)
```

### 3.2 Ito-Wentzell Volatility Engine

This component builds on the existing `ito_wentzell_garch.py` from the itoWentzell project:

```python
"""
Extended Ito-Wentzell engine with Wentzell boundary conditions.

Extends the base ItoWentzellPredictor with:
- Volatility boundary handling
- Spinor regime integration
- Enhanced correction terms
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from dataclasses import dataclass

# Import from itoWentzell project
import sys
sys.path.insert(0, 'I:/stocksim/itoWentzell')
from ito_wentzell_garch import ItoWentzellPredictor, PredictionResult


@dataclass
class WentzellBoundaryParams:
    """Parameters for Wentzell boundary conditions."""
    vol_min: float = 0.05      # Minimum volatility (5%)
    vol_max: float = 1.50      # Maximum volatility (150%)
    reflection_strength: float = 0.8   # Lower boundary reflection
    damping_strength: float = 0.6      # Upper boundary damping
    mean_reversion_kappa: float = 2.0  # Mean reversion speed at boundary


class WentzellVolatilityEngine:
    """
    Volatility engine with Wentzell boundary conditions.

    Handles:
    1. Volatility bounds (preventing negative or explosive vol)
    2. Enhanced mean reversion at boundaries
    3. Smooth transition through boundary regions
    """

    def __init__(self,
                 boundary_params: WentzellBoundaryParams = None,
                 long_run_vol: float = 0.20):
        """
        Initialize the Wentzell engine.

        Args:
            boundary_params: Boundary condition parameters
            long_run_vol: Long-run average volatility
        """
        self.params = boundary_params or WentzellBoundaryParams()
        self.long_run_vol = long_run_vol

    def apply_boundary_conditions(self,
                                   vol: float,
                                   vol_change: float) -> Tuple[float, float]:
        """
        Apply Wentzell boundary conditions to volatility.

        Args:
            vol: Current volatility
            vol_change: Proposed volatility change

        Returns:
            Tuple of (adjusted_vol, effective_change)
        """
        proposed_vol = vol + vol_change

        # Lower boundary: reflection
        if proposed_vol < self.params.vol_min:
            # Wentzell reflection: bounce back with some energy loss
            excess = self.params.vol_min - proposed_vol
            reflected_change = excess * self.params.reflection_strength
            adjusted_vol = self.params.vol_min + reflected_change

            # Add mean reversion kick
            mr_term = self.params.mean_reversion_kappa * (
                self.long_run_vol - self.params.vol_min
            )
            adjusted_vol += mr_term * 0.01  # Small dt

            return adjusted_vol, adjusted_vol - vol

        # Upper boundary: damping
        elif proposed_vol > self.params.vol_max:
            # Wentzell damping: strong mean reversion
            excess = proposed_vol - self.params.vol_max
            damped_excess = excess * (1 - self.params.damping_strength)

            # Enhanced mean reversion at upper boundary
            mr_term = self.params.mean_reversion_kappa * 2 * (
                self.long_run_vol - self.params.vol_max
            )

            adjusted_vol = self.params.vol_max + damped_excess + mr_term * 0.01
            adjusted_vol = min(adjusted_vol, self.params.vol_max * 1.1)  # Hard cap

            return adjusted_vol, adjusted_vol - vol

        # Interior: no adjustment needed
        return proposed_vol, vol_change

    def get_boundary_proximity(self, vol: float) -> Dict[str, float]:
        """
        Calculate proximity to boundaries.

        Returns factors that can be used to adjust trading strategies.
        """
        vol_range = self.params.vol_max - self.params.vol_min
        normalized_vol = (vol - self.params.vol_min) / vol_range

        # Distance to boundaries (0 = at boundary, 1 = at opposite boundary)
        dist_to_lower = normalized_vol
        dist_to_upper = 1 - normalized_vol

        # Boundary influence (exponential decay from boundary)
        lower_influence = np.exp(-5 * dist_to_lower)
        upper_influence = np.exp(-5 * dist_to_upper)

        return {
            'normalized_vol': normalized_vol,
            'dist_to_lower': dist_to_lower,
            'dist_to_upper': dist_to_upper,
            'lower_boundary_influence': lower_influence,
            'upper_boundary_influence': upper_influence,
            'in_boundary_zone': lower_influence > 0.2 or upper_influence > 0.2
        }


class ExtendedItoWentzellPredictor(ItoWentzellPredictor):
    """
    Extended predictor with spinor regime and Wentzell boundaries.

    Combines:
    - Base Ito-Wentzell GARCH predictions
    - Spinor-based regime detection
    - Wentzell boundary conditions for volatility
    """

    def __init__(self,
                 returns: pd.Series,
                 current_price: float,
                 spinor_detector: 'SpinorRegimeDetector' = None,
                 wentzell_engine: 'WentzellVolatilityEngine' = None):
        """
        Initialize extended predictor.

        Args:
            returns: Historical returns series
            current_price: Current stock price
            spinor_detector: Spinor regime detector (creates new if None)
            wentzell_engine: Wentzell boundary engine (creates new if None)
        """
        super().__init__(returns, current_price)

        # Initialize spinor detector
        self.spinor = spinor_detector or SpinorRegimeDetector()

        # Calculate long-run volatility for Wentzell engine
        long_run_vol = returns.std() * np.sqrt(252)
        self.wentzell = wentzell_engine or WentzellVolatilityEngine(
            long_run_vol=long_run_vol
        )

        # Calibrate spinor from historical data
        self._calibrate_spinor()

    def _calibrate_spinor(self):
        """Calibrate spinor state from historical returns."""
        # Rolling volatility
        rolling_vol = self.returns.rolling(21).std() * np.sqrt(252)
        rolling_vol = rolling_vol.dropna()

        long_run_vol = rolling_vol.mean()

        # Update spinor with historical data
        for i in range(len(rolling_vol)):
            idx = rolling_vol.index[i]
            ret = self.returns.loc[idx] if idx in self.returns.index else 0
            vol = rolling_vol.iloc[i]
            self.spinor.update(ret, vol, long_run_vol)

    def get_regime_adjusted_prediction(self,
                                        horizon_days: int = 21
                                        ) -> Dict[str, PredictionResult]:
        """
        Generate predictions with regime and boundary adjustments.

        Args:
            horizon_days: Prediction horizon

        Returns:
            Regime-adjusted predictions for each model
        """
        # Get base predictions
        base_predictions = self.predict(horizon_days=horizon_days)

        # Get current regime
        current_regime = self.spinor.regime_history[-1] if self.spinor.regime_history else None
        transition_prob = self.spinor.get_transition_probability()

        # Adjust predictions based on regime
        adjusted_predictions = {}

        for model_name, pred in base_predictions.items():
            # Get volatility with boundary check
            vol = pred.volatility_annual
            boundary_info = self.wentzell.get_boundary_proximity(vol)

            # Regime-based adjustments
            regime_adjustment = self._calculate_regime_adjustment(
                current_regime,
                transition_prob,
                boundary_info
            )

            # Adjust expected return
            adjusted_return = pred.expected_return * (1 + regime_adjustment)
            adjusted_price = self.current_price * (1 + adjusted_return)

            # Widen confidence intervals if in transition or boundary zone
            ci_multiplier = 1.0
            if transition_prob > 0.3:
                ci_multiplier *= (1 + 0.5 * transition_prob)
            if boundary_info['in_boundary_zone']:
                ci_multiplier *= 1.2

            # Create adjusted prediction
            adjusted_ci = {}
            for ci_name, (lower, upper) in pred.confidence_intervals.items():
                center = (lower + upper) / 2
                half_width = (upper - lower) / 2 * ci_multiplier
                adjusted_ci[ci_name] = (center - half_width, center + half_width)

            adjusted_predictions[model_name] = PredictionResult(
                model_name=f"{model_name}_Regime",
                current_price=pred.current_price,
                expected_price=adjusted_price,
                expected_return=adjusted_return,
                volatility_annual=vol,
                confidence_intervals=adjusted_ci,
                horizon_days=horizon_days
            )

        return adjusted_predictions

    def _calculate_regime_adjustment(self,
                                      regime: 'MarketRegime',
                                      transition_prob: float,
                                      boundary_info: Dict) -> float:
        """Calculate return adjustment based on regime state."""
        if regime is None:
            return 0.0

        base_adjustment = {
            MarketRegime.BULLISH_LOW_VOL: 0.05,
            MarketRegime.BULLISH_HIGH_VOL: 0.02,
            MarketRegime.BEARISH_LOW_VOL: -0.03,
            MarketRegime.BEARISH_HIGH_VOL: -0.08,
            MarketRegime.TRANSITIONAL: 0.0
        }.get(regime, 0.0)

        # Reduce adjustment if transition likely
        stability = 1 - transition_prob
        adjustment = base_adjustment * stability

        # Boundary effects: reduce confidence in predictions
        if boundary_info['lower_boundary_influence'] > 0.3:
            # Near vol floor: expect vol to rise, slightly bearish
            adjustment -= 0.02 * boundary_info['lower_boundary_influence']
        elif boundary_info['upper_boundary_influence'] > 0.3:
            # Near vol ceiling: expect vol to fall, slightly bullish
            adjustment += 0.02 * boundary_info['upper_boundary_influence']

        return adjustment
```

### 3.3 Volatility Trading Strategies

```python
"""
Volatility trading strategies using spinor signals.

Implements:
- Iron Condor strategies based on volatility regime
- Volatility mean reversion trades
- Regime-aware position sizing
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from enum import Enum


class TradeDirection(Enum):
    """Trade direction for volatility."""
    LONG_VOL = "long_volatility"
    SHORT_VOL = "short_volatility"
    NEUTRAL = "neutral"


@dataclass
class VolatilityTrade:
    """Represents a volatility trade."""
    symbol: str
    direction: TradeDirection
    entry_vol: float
    target_vol: float
    stop_vol: float
    position_size: float
    strategy_name: str
    regime: str
    confidence: float
    expected_pnl: float
    max_loss: float


@dataclass
class IronCondorTrade:
    """Iron Condor options strategy."""
    symbol: str
    expiry_days: int
    short_call_strike: float
    long_call_strike: float
    short_put_strike: float
    long_put_strike: float
    premium_collected: float
    max_profit: float
    max_loss: float
    breakeven_upper: float
    breakeven_lower: float
    win_probability: float
    sharpe_ratio: float


class SpinorVolatilityTrader:
    """
    Volatility trader using spinor regime signals.

    Generates trade recommendations based on:
    - Current spinor state (regime)
    - Volatility level relative to bounds
    - Transition probabilities
    """

    def __init__(self,
                 spinor_detector: 'SpinorRegimeDetector',
                 wentzell_engine: 'WentzellVolatilityEngine',
                 risk_per_trade: float = 0.02):
        """
        Initialize trader.

        Args:
            spinor_detector: Spinor regime detector
            wentzell_engine: Wentzell boundary engine
            risk_per_trade: Risk per trade as fraction of capital
        """
        self.spinor = spinor_detector
        self.wentzell = wentzell_engine
        self.risk_per_trade = risk_per_trade

    def generate_volatility_signal(self,
                                    current_vol: float,
                                    forecast_vol: float) -> TradeDirection:
        """
        Generate volatility trading signal.

        Args:
            current_vol: Current implied/realized volatility
            forecast_vol: Forecasted volatility from models

        Returns:
            Trade direction signal
        """
        # Get boundary proximity
        boundary = self.wentzell.get_boundary_proximity(current_vol)

        # Get regime info
        regime = (self.spinor.regime_history[-1]
                  if self.spinor.regime_history else None)
        bullish_prob = self.spinor.state.bullish_probability
        transition_prob = self.spinor.get_transition_probability()

        # Signal logic
        signal_score = 0.0

        # Volatility mean reversion component
        vol_zscore = (current_vol - self.wentzell.long_run_vol) / (
            self.wentzell.long_run_vol * 0.3  # Approximate vol-of-vol
        )

        if vol_zscore > 1.5:  # Vol is high
            signal_score -= 0.4  # Short vol signal
        elif vol_zscore < -1.5:  # Vol is low
            signal_score += 0.4  # Long vol signal

        # Boundary proximity component
        if boundary['lower_boundary_influence'] > 0.3:
            signal_score += 0.3 * boundary['lower_boundary_influence']
        elif boundary['upper_boundary_influence'] > 0.3:
            signal_score -= 0.3 * boundary['upper_boundary_influence']

        # Regime component
        if regime == MarketRegime.BEARISH_HIGH_VOL:
            # In crisis: vol likely to stay high or increase
            signal_score += 0.2
        elif regime == MarketRegime.BULLISH_LOW_VOL:
            # Complacency: vol likely to mean revert up eventually
            signal_score += 0.1

        # Transition probability: be cautious if regime changing
        if transition_prob > 0.4:
            signal_score *= 0.5  # Reduce conviction

        # Convert to direction
        if signal_score > 0.3:
            return TradeDirection.LONG_VOL
        elif signal_score < -0.3:
            return TradeDirection.SHORT_VOL
        else:
            return TradeDirection.NEUTRAL

    def construct_iron_condor(self,
                              symbol: str,
                              spot_price: float,
                              current_vol: float,
                              expiry_days: int,
                              wing_width: float = 0.10
                              ) -> Optional[IronCondorTrade]:
        """
        Construct iron condor based on regime.

        Args:
            symbol: Stock symbol
            spot_price: Current stock price
            current_vol: Current volatility
            expiry_days: Days to expiration
            wing_width: Strike width as fraction of spot

        Returns:
            Iron condor trade specification or None
        """
        # Only construct iron condors in certain regimes
        regime = (self.spinor.regime_history[-1]
                  if self.spinor.regime_history else None)

        if regime in [MarketRegime.TRANSITIONAL,
                      MarketRegime.BEARISH_HIGH_VOL]:
            # Too risky for iron condors
            return None

        # Calculate strikes using volatility and boundary info
        boundary = self.wentzell.get_boundary_proximity(current_vol)

        # Expected move based on volatility
        T = expiry_days / 365
        expected_move = spot_price * current_vol * np.sqrt(T)

        # Adjust for regime
        regime_multiplier = {
            MarketRegime.BULLISH_LOW_VOL: 0.9,
            MarketRegime.BULLISH_HIGH_VOL: 1.1,
            MarketRegime.BEARISH_LOW_VOL: 1.0,
        }.get(regime, 1.0)

        expected_move *= regime_multiplier

        # Short strikes at ~1 sigma
        short_call = spot_price + expected_move
        short_put = spot_price - expected_move

        # Long strikes (wings)
        long_call = short_call * (1 + wing_width)
        long_put = short_put * (1 - wing_width)

        # Round to standard strikes
        def round_strike(s):
            if s < 50:
                return round(s * 2) / 2
            elif s < 200:
                return round(s)
            else:
                return round(s / 5) * 5

        short_call = round_strike(short_call)
        short_put = round_strike(short_put)
        long_call = round_strike(long_call)
        long_put = round_strike(long_put)

        # Estimate premium using Black-Scholes (simplified)
        # In production, use actual option prices
        premium_estimate = expected_move * 0.15 * 2  # Rough estimate
        max_profit = premium_estimate
        max_loss = (long_call - short_call) * 100 - premium_estimate

        # Win probability from lognormal distribution
        from scipy import stats
        d_upper = np.log(short_call / spot_price) / (current_vol * np.sqrt(T))
        d_lower = np.log(short_put / spot_price) / (current_vol * np.sqrt(T))
        win_prob = stats.norm.cdf(d_upper) - stats.norm.cdf(d_lower)

        # Sharpe ratio estimate
        expected_pnl = win_prob * max_profit - (1 - win_prob) * max_loss
        pnl_std = np.sqrt(
            win_prob * max_profit**2 + (1 - win_prob) * max_loss**2 -
            expected_pnl**2
        )
        sharpe = expected_pnl / pnl_std if pnl_std > 0 else 0

        return IronCondorTrade(
            symbol=symbol,
            expiry_days=expiry_days,
            short_call_strike=short_call,
            long_call_strike=long_call,
            short_put_strike=short_put,
            long_put_strike=long_put,
            premium_collected=premium_estimate,
            max_profit=max_profit,
            max_loss=max_loss,
            breakeven_upper=short_call + premium_estimate / 100,
            breakeven_lower=short_put - premium_estimate / 100,
            win_probability=win_prob,
            sharpe_ratio=sharpe
        )

    def calculate_position_size(self,
                                capital: float,
                                trade: VolatilityTrade) -> float:
        """
        Calculate position size based on risk budget and regime.

        Args:
            capital: Available capital
            trade: Proposed trade

        Returns:
            Position size (notional amount)
        """
        # Base risk allocation
        risk_budget = capital * self.risk_per_trade

        # Adjust for regime stability
        transition_prob = self.spinor.get_transition_probability()
        regime_factor = 1 - 0.5 * transition_prob

        # Adjust for confidence
        confidence_factor = trade.confidence

        # Calculate max position based on stop loss
        if trade.max_loss > 0:
            max_position = risk_budget / trade.max_loss
        else:
            max_position = risk_budget * 0.1  # Conservative fallback

        # Apply adjustments
        position = max_position * regime_factor * confidence_factor

        return position
```

---

## 4. Implementation Guide

### 4.1 Project Setup

```bash
# Create project structure
mkdir -p spinorsvol/{src,data,docs,tests}
cd spinorsvol

# Install dependencies
pip install numpy pandas scipy matplotlib arch requests
pip install tensorflow  # Optional for LSTM-GARCH
```

### 4.2 Directory Structure

```
spinorsvol/
├── src/
│   ├── __init__.py
│   ├── spinor_regime.py       # Spinor regime detector
│   ├── wentzell_engine.py     # Wentzell boundary conditions
│   ├── extended_predictor.py  # Extended Ito-Wentzell predictor
│   ├── trading_strategies.py  # Trading strategy implementations
│   └── gui.py                 # Optional GUI
├── data/
│   ├── eodhdkey.txt          # API key
│   └── equity-pool.csv       # Symbols to scan
├── docs/
│   └── spinor_volatility_trading_app.md  # This document
├── tests/
│   └── test_spinor.py        # Unit tests
└── main.py                    # Application entry point
```

### 4.3 Main Application Entry Point

```python
"""
Main entry point for the Spinor Volatility Trading Application.

Combines spinor regime detection, Ito-Wentzell predictions,
and Wentzell boundary conditions for volatility trading.
"""

import sys
sys.path.insert(0, 'I:/stocksim/itoWentzell')

import numpy as np
import pandas as pd
from pathlib import Path

# Import from itoWentzell
from ito_wentzell_garch import (
    EODHDDataFetcher,
    ItoWentzellPredictor,
    load_api_key,
    display_predictions
)

# Import local modules (from src/)
from src.spinor_regime import SpinorRegimeDetector, MarketRegime
from src.wentzell_engine import WentzellVolatilityEngine, WentzellBoundaryParams
from src.extended_predictor import ExtendedItoWentzellPredictor
from src.trading_strategies import SpinorVolatilityTrader, TradeDirection


def run_analysis(symbol: str, horizon_days: int = 21):
    """
    Run complete analysis pipeline.

    Args:
        symbol: Stock ticker
        horizon_days: Prediction horizon
    """
    print("=" * 70)
    print(f"SPINOR VOLATILITY TRADING ANALYSIS: {symbol.upper()}")
    print("=" * 70)

    # Load data
    api_key = load_api_key()
    fetcher = EODHDDataFetcher(api_key)

    print(f"\nFetching data for {symbol}...")
    data = fetcher.get_historical_data(symbol, days=730)
    returns = data['log_returns'].dropna()
    current_price = data['adjusted_close'].iloc[-1]

    print(f"Data points: {len(returns)}")
    print(f"Current price: ${current_price:.2f}")

    # Initialize components
    spinor = SpinorRegimeDetector()
    wentzell = WentzellVolatilityEngine(
        boundary_params=WentzellBoundaryParams(),
        long_run_vol=returns.std() * np.sqrt(252)
    )

    # Create extended predictor
    predictor = ExtendedItoWentzellPredictor(
        returns=returns,
        current_price=current_price,
        spinor_detector=spinor,
        wentzell_engine=wentzell
    )

    # Fit models
    print("\nFitting volatility models...")
    predictor.fit_all_models(use_lstm=False)  # Set True if TensorFlow available

    # Get regime-adjusted predictions
    print("\nGenerating regime-adjusted predictions...")
    predictions = predictor.get_regime_adjusted_prediction(horizon_days)

    # Display results
    display_predictions(predictions)

    # Show regime information
    print("\n" + "=" * 70)
    print("SPINOR REGIME ANALYSIS")
    print("=" * 70)

    if spinor.regime_history:
        current_regime = spinor.regime_history[-1]
        print(f"\nCurrent Regime: {current_regime.value}")
        print(f"Regime Duration: {spinor.get_regime_duration()} periods")
        print(f"Transition Probability: {spinor.get_transition_probability():.1%}")
        print(f"Bullish Probability: {spinor.state.bullish_probability:.1%}")
        print(f"Bearish Probability: {spinor.state.bearish_probability:.1%}")

    # Trading signals
    print("\n" + "=" * 70)
    print("TRADING SIGNALS")
    print("=" * 70)

    trader = SpinorVolatilityTrader(spinor, wentzell)

    # Get current vol from first available model
    if predictions:
        first_model = list(predictions.keys())[0]
        current_vol = predictions[first_model].volatility_annual
        forecast_vol = current_vol * 0.95  # Simple mean reversion forecast

        signal = trader.generate_volatility_signal(current_vol, forecast_vol)
        print(f"\nVolatility Signal: {signal.value}")

        # Boundary analysis
        boundary = wentzell.get_boundary_proximity(current_vol)
        print(f"Volatility Level: {current_vol:.1%}")
        print(f"Distance to Lower Bound: {boundary['dist_to_lower']:.1%}")
        print(f"Distance to Upper Bound: {boundary['dist_to_upper']:.1%}")

        if boundary['in_boundary_zone']:
            print("WARNING: In volatility boundary zone - increased uncertainty")

        # Iron condor recommendation
        condor = trader.construct_iron_condor(
            symbol=symbol,
            spot_price=current_price,
            current_vol=current_vol,
            expiry_days=30
        )

        if condor:
            print("\n--- Iron Condor Recommendation ---")
            print(f"Short Call: ${condor.short_call_strike:.2f}")
            print(f"Long Call:  ${condor.long_call_strike:.2f}")
            print(f"Short Put:  ${condor.short_put_strike:.2f}")
            print(f"Long Put:   ${condor.long_put_strike:.2f}")
            print(f"Max Profit: ${condor.max_profit:.2f}")
            print(f"Max Loss:   ${condor.max_loss:.2f}")
            print(f"Win Prob:   {condor.win_probability:.1%}")
            print(f"Sharpe:     {condor.sharpe_ratio:.2f}")
        else:
            print("\nNo iron condor recommended in current regime")

    return predictions, predictor, trader


if __name__ == '__main__':
    symbol = sys.argv[1] if len(sys.argv) > 1 else 'SPY'
    horizon = int(sys.argv[2]) if len(sys.argv) > 2 else 21

    try:
        predictions, predictor, trader = run_analysis(symbol, horizon)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
```

---

## 5. Trading Strategies

### 5.1 Volatility Mean Reversion Strategy

**Concept**: Volatility tends to mean revert. When volatility is significantly above its long-run average, short volatility; when below, go long.

**Spinor Enhancement**: Use the spinor regime to confirm the mean reversion trade:
- In BULLISH_LOW_VOL regime: Be patient going long vol - may stay low longer
- In BEARISH_HIGH_VOL regime: Don't rush to short vol - crisis can persist
- TRANSITIONAL regime: Reduce position sizes

**Wentzell Enhancement**:
- Near lower boundary: Vol more likely to bounce up (go long with higher confidence)
- Near upper boundary: Vol more likely to revert down (short with higher confidence)

### 5.2 Iron Condor Strategy

**Concept**: Sell out-of-the-money puts and calls, buy further OTM options for protection.

**Spinor Signal Rules**:
| Regime | Action | Strike Width | Position Size |
|--------|--------|--------------|---------------|
| BULLISH_LOW_VOL | Enter | Narrow | Full |
| BULLISH_HIGH_VOL | Enter | Wide | Reduced |
| BEARISH_LOW_VOL | Enter | Standard | Standard |
| BEARISH_HIGH_VOL | Avoid | - | - |
| TRANSITIONAL | Avoid | - | - |

### 5.3 Regime Transition Trades

**Concept**: Trade the transition between regimes.

**Setup**: When transition probability exceeds 40%:
1. Reduce existing positions
2. Prepare for new regime trades
3. Consider straddles for high-uncertainty periods

### 5.4 Boundary Approach Trades

**Concept**: When volatility approaches Wentzell boundaries, expect mean reversion to strengthen.

**Lower Boundary Approach** (Vol → 5%):
- Long volatility via VIX calls or long straddles
- High probability of vol increase

**Upper Boundary Approach** (Vol → 150%):
- Short volatility via VIX puts or iron condors
- High probability of vol decrease

---

## 6. Code Integration from itoWentzell

The following modules from the itoWentzell project should be imported:

### 6.1 Core Modules

| Module | Purpose | Key Classes |
|--------|---------|-------------|
| `ito_wentzell_garch.py` | Base predictor | `ItoWentzellPredictor`, `PredictionResult`, `EODHDDataFetcher` |
| `eodhd_options.py` | Options data | `EODHDOptionsClient`, `fetch_options_for_stock` |
| `prediction_database.py` | Data storage | `PredictionDatabase`, `save_prediction_to_db` |

### 6.2 Import Pattern

```python
import sys
sys.path.insert(0, 'I:/stocksim/itoWentzell')

from ito_wentzell_garch import (
    ItoWentzellPredictor,
    PredictionResult,
    EODHDDataFetcher,
    load_api_key,
    display_predictions
)

from eodhd_options import (
    EODHDOptionsClient,
    fetch_options_for_stock
)

from prediction_database import (
    PredictionDatabase,
    save_prediction_to_db
)
```

### 6.3 GARCH Models Integration

The itoWentzell project imports GARCH models from the GarchHestonVol project:

```python
# Path already configured in ito_wentzell_garch.py
from src.models.garch_model import GARCHModel
from src.models.advanced_volatility import EGARCHModel, HARRVModel
from src.models.lstm_garch_model import LSTMGARCHModel  # Optional
```

---

## 7. Risk Management

### 7.1 Position Sizing

Use the spinor transition probability to adjust position sizes:

```python
def adjust_position_for_regime(base_position: float,
                               spinor: SpinorRegimeDetector) -> float:
    """Adjust position size based on regime uncertainty."""
    transition_prob = spinor.get_transition_probability()
    regime_stability = 1 - transition_prob

    # Reduce position as transition probability increases
    return base_position * regime_stability
```

### 7.2 Stop Loss Rules

| Regime | Stop Loss (% of position) | Notes |
|--------|--------------------------|-------|
| BULLISH_LOW_VOL | 3% | Tight stops, low vol environment |
| BULLISH_HIGH_VOL | 6% | Wider stops for volatility |
| BEARISH_LOW_VOL | 4% | Moderate stops |
| BEARISH_HIGH_VOL | 8% | Wide stops, high volatility |
| TRANSITIONAL | 5% | Standard |

### 7.3 Volatility Boundary Risk

When volatility approaches boundaries:
- **Lower boundary**: Risk of sudden spike (volatility explosion)
- **Upper boundary**: Risk of rapid collapse (volatility crush)

Use Wentzell boundary proximity to add buffer to position sizing:

```python
def boundary_risk_adjustment(vol: float,
                             wentzell: WentzellVolatilityEngine) -> float:
    """Reduce position size near boundaries."""
    boundary = wentzell.get_boundary_proximity(vol)

    if boundary['in_boundary_zone']:
        # Reduce position by up to 40% near boundaries
        max_influence = max(boundary['lower_boundary_influence'],
                           boundary['upper_boundary_influence'])
        return 1 - 0.4 * max_influence
    return 1.0
```

---

## Appendices

### A. Mathematical Derivations

#### A.1 Spinor Evolution Equation

The spinor state evolves according to:

```
dψ/dt = -iHψ
```

Where H is the Hamiltonian operator constructed from market observables:

```
H = ω_0 σ_z + ω_1 σ_x + ω_2 σ_y
```

With Pauli matrices σ_i and frequencies ω_i derived from returns and volatility.

#### A.2 Wentzell Boundary Derivation

For a diffusion process X(t) at boundary ∂Ω, the Wentzell condition:

```
L_∂u + αu = f on ∂Ω
```

Where L_∂ is the tangential operator and α is the killing rate. For volatility at σ_min:

```
∂σ/∂t = κ(σ̄ - σ_min) + γ|∂σ/∂t|
```

The reflection term γ|∂σ/∂t| ensures the process bounces back.

### B. API Reference

See the inline docstrings in the source code for complete API documentation.

### C. Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `spinor_decay_rate` | 0.95 | Memory decay for spinor state |
| `vol_min` | 0.05 | Minimum volatility boundary |
| `vol_max` | 1.50 | Maximum volatility boundary |
| `regime_threshold` | 0.70 | Probability threshold for regime |
| `risk_per_trade` | 0.02 | Risk budget per trade |

### D. References

1. Kunita, H. (1982). "Stochastic Differential Equations and Stochastic Flows of Diffeomorphisms"
2. Wentzell, A.D. (1959). "On boundary conditions for multidimensional diffusion processes"
3. Bollerslev, T. (1986). "Generalized Autoregressive Conditional Heteroskedasticity"
4. Nielsen, M.A. & Chuang, I.L. (2000). "Quantum Computation and Quantum Information"

---

*Document Version: 1.0*
*Created: January 2026*
*Based on itoWentzell project v1.7*
