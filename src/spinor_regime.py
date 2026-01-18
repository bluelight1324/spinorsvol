"""
Spinor-based market regime detection.

Uses quantum-inspired spinor mathematics to detect and track
market regime transitions with built-in directional asymmetry.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, List, Optional
from enum import Enum
from datetime import datetime


class MarketRegime(Enum):
    """Market regime states."""
    BULLISH_LOW_VOL = "bullish_low_vol"
    BULLISH_HIGH_VOL = "bullish_high_vol"
    BEARISH_LOW_VOL = "bearish_low_vol"
    BEARISH_HIGH_VOL = "bearish_high_vol"
    TRANSITIONAL = "transitional"

    @property
    def display_name(self) -> str:
        """Human-readable name."""
        names = {
            "bullish_low_vol": "Bullish (Low Vol)",
            "bullish_high_vol": "Bullish (High Vol)",
            "bearish_low_vol": "Bearish (Low Vol)",
            "bearish_high_vol": "Bearish (High Vol)",
            "transitional": "Transitional"
        }
        return names.get(self.value, self.value)

    @property
    def color(self) -> str:
        """Color for UI display."""
        colors = {
            "bullish_low_vol": "#22c55e",      # Green
            "bullish_high_vol": "#84cc16",     # Lime
            "bearish_low_vol": "#f97316",      # Orange
            "bearish_high_vol": "#ef4444",     # Red
            "transitional": "#a855f7"          # Purple
        }
        return colors.get(self.value, "#6b7280")


@dataclass
class SpinorState:
    """Market state represented as a spinor."""
    alpha: complex  # Bullish amplitude
    beta: complex   # Bearish amplitude
    timestamp: datetime = field(default_factory=datetime.now)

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
            return SpinorState(
                self.alpha / norm,
                self.beta / norm,
                self.timestamp
            )
        return SpinorState(complex(1, 0), complex(0, 0), self.timestamp)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            'alpha_real': self.alpha.real,
            'alpha_imag': self.alpha.imag,
            'beta_real': self.beta.real,
            'beta_imag': self.beta.imag,
            'bullish_prob': self.bullish_probability,
            'bearish_prob': self.bearish_probability,
            'phase': self.phase,
            'timestamp': self.timestamp.isoformat()
        }


class SpinorRegimeDetector:
    """
    Detect market regimes using spinor dynamics.

    The spinor evolves according to market data, with:
    - Returns affecting the rotation angle (θ)
    - Volatility affecting the phase (φ)
    - Mean reversion affecting precession (λ)
    """

    def __init__(self,
                 decay_rate: float = 0.92,
                 volatility_sensitivity: float = 2.0,
                 regime_threshold: float = 0.55,
                 lookback_window: int = 20):
        """
        Initialize the regime detector.

        Args:
            decay_rate: Exponential decay for spinor memory
            volatility_sensitivity: How strongly volatility affects phase
            regime_threshold: Probability threshold for regime classification
            lookback_window: Window for calculating rolling volatility
        """
        self.decay_rate = decay_rate
        self.volatility_sensitivity = volatility_sensitivity
        self.regime_threshold = regime_threshold
        self.lookback_window = lookback_window

        # Initialize in neutral state (equal superposition)
        self.state = SpinorState(
            alpha=complex(1/np.sqrt(2), 0),
            beta=complex(1/np.sqrt(2), 0)
        )

        # History for analysis
        self.state_history: List[SpinorState] = []
        self.regime_history: List[MarketRegime] = []
        self.returns_history: List[float] = []
        self.prices_history: List[float] = []

        # Volatility tracking
        self.long_run_vol: float = 0.20  # Default 20% annual vol
        self.current_vol: float = 0.20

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

    def update_with_price(self, price: float) -> MarketRegime:
        """
        Update spinor state with a new price tick.

        Args:
            price: New price observation

        Returns:
            Current market regime
        """
        # Handle invalid prices
        if price <= 0:
            return self.get_current_regime()

        self.prices_history.append(price)

        # Calculate return if we have previous price
        if len(self.prices_history) >= 2:
            prev_price = self.prices_history[-2]
            if prev_price <= 0:
                return self.get_current_regime()
            ret = (price - prev_price) / prev_price
            self.returns_history.append(ret)

            # Update volatility estimate
            if len(self.returns_history) >= self.lookback_window:
                recent_returns = self.returns_history[-self.lookback_window:]
                # Annualized volatility - scale based on data frequency
                # For daily data: sqrt(252), for tick: higher scaling
                raw_vol = np.std(recent_returns) * np.sqrt(252)

                # Clamp to reasonable range [1%, 200%]
                self.current_vol = np.clip(raw_vol, 0.01, 2.0)

                # Update long-run vol with slow decay
                self.long_run_vol = 0.99 * self.long_run_vol + 0.01 * self.current_vol
                self.long_run_vol = np.clip(self.long_run_vol, 0.05, 1.5)

            return self.update(ret, self.current_vol, self.long_run_vol)

        return MarketRegime.TRANSITIONAL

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
        # Use bounded sigmoid for smooth transition
        return_signal = np.tanh(returns * 100)  # Strong sensitivity

        # Volatility affects the phase (momentum indicator)
        vol_ratio = volatility / long_run_vol if long_run_vol > 0 else 1.0
        vol_ratio = np.clip(vol_ratio, 0.1, 10.0)
        phi = self.volatility_sensitivity * np.log(vol_ratio)

        # Create target state based on return direction
        # Bullish: alpha high, beta low
        # Bearish: alpha low, beta high
        if return_signal > 0.1:
            # Bullish signal - increase alpha
            target_alpha = 0.5 + 0.4 * return_signal
            target_beta = 1.0 - target_alpha
        elif return_signal < -0.1:
            # Bearish signal - increase beta
            target_beta = 0.5 + 0.4 * (-return_signal)
            target_alpha = 1.0 - target_beta
        else:
            # Neutral
            target_alpha = 0.5
            target_beta = 0.5

        # Add phase rotation for momentum tracking
        phase = np.exp(1j * phi * 0.1)
        target = np.array([target_alpha * phase, target_beta])

        # Blend current state with target (exponential moving average)
        current_vector = np.array([self.state.alpha, self.state.beta])
        new_vector = self.decay_rate * current_vector + (1 - self.decay_rate) * target

        # Update state
        self.state = SpinorState(
            alpha=complex(new_vector[0]),
            beta=complex(new_vector[1])
        ).normalize()

        # Record history (keep limited size)
        self.state_history.append(self.state)
        if len(self.state_history) > 1000:
            self.state_history = self.state_history[-500:]

        # Classify regime
        regime = self._classify_regime(volatility, long_run_vol)
        self.regime_history.append(regime)
        if len(self.regime_history) > 1000:
            self.regime_history = self.regime_history[-500:]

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

    def get_current_regime(self) -> MarketRegime:
        """Get current regime."""
        if self.regime_history:
            return self.regime_history[-1]
        return MarketRegime.TRANSITIONAL

    def get_status(self) -> dict:
        """Get current status as dictionary for API."""
        regime = self.get_current_regime()
        return {
            'regime': regime.value,
            'regime_display': regime.display_name,
            'regime_color': regime.color,
            'bullish_probability': round(self.state.bullish_probability * 100, 1),
            'bearish_probability': round(self.state.bearish_probability * 100, 1),
            'transition_probability': round(self.get_transition_probability() * 100, 1),
            'regime_duration': self.get_regime_duration(),
            'current_volatility': round(self.current_vol * 100, 2),
            'long_run_volatility': round(self.long_run_vol * 100, 2),
            'spinor_state': self.state.to_dict(),
            'phase': round(self.state.phase, 4)
        }

    def reset(self):
        """Reset the detector to initial state."""
        self.state = SpinorState(
            alpha=complex(1/np.sqrt(2), 0),
            beta=complex(1/np.sqrt(2), 0)
        )
        self.state_history = []
        self.regime_history = []
        self.returns_history = []
        self.prices_history = []
        self.long_run_vol = 0.20
        self.current_vol = 0.20
