"""
Volatility trading strategies using spinor signals.

Implements:
- Iron Condor strategies based on volatility regime
- Volatility mean reversion trades
- Regime-aware position sizing
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from enum import Enum
from datetime import datetime

from .spinor_regime import SpinorRegimeDetector, MarketRegime
from .wentzell_engine import WentzellVolatilityEngine


class TradeDirection(Enum):
    """Trade direction for volatility."""
    LONG_VOL = "long_volatility"
    SHORT_VOL = "short_volatility"
    NEUTRAL = "neutral"

    @property
    def display_name(self) -> str:
        names = {
            "long_volatility": "Long Volatility",
            "short_volatility": "Short Volatility",
            "neutral": "Neutral"
        }
        return names.get(self.value, self.value)

    @property
    def color(self) -> str:
        colors = {
            "long_volatility": "#22c55e",
            "short_volatility": "#ef4444",
            "neutral": "#6b7280"
        }
        return colors.get(self.value, "#6b7280")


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
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict:
        return {
            'symbol': self.symbol,
            'direction': self.direction.value,
            'direction_display': self.direction.display_name,
            'direction_color': self.direction.color,
            'entry_vol': round(self.entry_vol * 100, 2),
            'target_vol': round(self.target_vol * 100, 2),
            'stop_vol': round(self.stop_vol * 100, 2),
            'position_size': round(self.position_size, 2),
            'strategy_name': self.strategy_name,
            'regime': self.regime,
            'confidence': round(self.confidence * 100, 1),
            'expected_pnl': round(self.expected_pnl, 2),
            'max_loss': round(self.max_loss, 2),
            'timestamp': self.timestamp.isoformat()
        }


@dataclass
class IronCondorTrade:
    """Iron Condor options strategy."""
    symbol: str
    expiry_days: int
    spot_price: float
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
    regime: str
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict:
        return {
            'symbol': self.symbol,
            'expiry_days': self.expiry_days,
            'spot_price': round(self.spot_price, 2),
            'short_call_strike': round(self.short_call_strike, 2),
            'long_call_strike': round(self.long_call_strike, 2),
            'short_put_strike': round(self.short_put_strike, 2),
            'long_put_strike': round(self.long_put_strike, 2),
            'premium_collected': round(self.premium_collected, 2),
            'max_profit': round(self.max_profit, 2),
            'max_loss': round(self.max_loss, 2),
            'breakeven_upper': round(self.breakeven_upper, 2),
            'breakeven_lower': round(self.breakeven_lower, 2),
            'win_probability': round(self.win_probability * 100, 1),
            'sharpe_ratio': round(self.sharpe_ratio, 2),
            'regime': self.regime,
            'timestamp': self.timestamp.isoformat()
        }


class SpinorVolatilityTrader:
    """
    Volatility trader using spinor regime signals.

    Generates trade recommendations based on:
    - Current spinor state (regime)
    - Volatility level relative to bounds
    - Transition probabilities
    """

    def __init__(self,
                 spinor_detector: SpinorRegimeDetector,
                 wentzell_engine: WentzellVolatilityEngine,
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

        # Trade history
        self.trade_history: List[VolatilityTrade] = []
        self.condor_history: List[IronCondorTrade] = []

    def generate_volatility_signal(self,
                                    current_vol: float,
                                    forecast_vol: Optional[float] = None
                                    ) -> Dict:
        """
        Generate volatility trading signal.

        Args:
            current_vol: Current implied/realized volatility
            forecast_vol: Forecasted volatility from models

        Returns:
            Signal dictionary with direction, confidence, and reasoning
        """
        if forecast_vol is None:
            forecast_vol = self.wentzell.long_run_vol

        # Get boundary proximity
        boundary = self.wentzell.get_boundary_proximity(current_vol)

        # Get regime info
        regime = self.spinor.get_current_regime()
        bullish_prob = self.spinor.state.bullish_probability
        transition_prob = self.spinor.get_transition_probability()

        # Signal logic
        signal_score = 0.0
        reasoning = []

        # Volatility mean reversion component
        vol_zscore = (current_vol - self.wentzell.long_run_vol) / (
            self.wentzell.long_run_vol * 0.3  # Approximate vol-of-vol
        )

        if vol_zscore > 1.5:  # Vol is high
            signal_score -= 0.4  # Short vol signal
            reasoning.append(f"Vol elevated (z={vol_zscore:.1f})")
        elif vol_zscore < -1.5:  # Vol is low
            signal_score += 0.4  # Long vol signal
            reasoning.append(f"Vol depressed (z={vol_zscore:.1f})")

        # Boundary proximity component
        if boundary['lower_boundary_influence'] > 0.3:
            signal_score += 0.3 * boundary['lower_boundary_influence']
            reasoning.append("Near lower vol boundary")
        elif boundary['upper_boundary_influence'] > 0.3:
            signal_score -= 0.3 * boundary['upper_boundary_influence']
            reasoning.append("Near upper vol boundary")

        # Regime component
        if regime == MarketRegime.BEARISH_HIGH_VOL:
            signal_score += 0.2
            reasoning.append("Bearish high-vol regime (vol may persist)")
        elif regime == MarketRegime.BULLISH_LOW_VOL:
            signal_score += 0.1
            reasoning.append("Bullish low-vol regime (complacency risk)")
        elif regime == MarketRegime.BULLISH_HIGH_VOL:
            signal_score -= 0.1
            reasoning.append("Bullish high-vol (vol may decrease)")

        # Transition probability: be cautious if regime changing
        if transition_prob > 0.4:
            signal_score *= 0.5
            reasoning.append(f"High transition prob ({transition_prob:.0%})")

        # Convert to direction
        if signal_score > 0.3:
            direction = TradeDirection.LONG_VOL
        elif signal_score < -0.3:
            direction = TradeDirection.SHORT_VOL
        else:
            direction = TradeDirection.NEUTRAL

        confidence = min(0.9, abs(signal_score))

        return {
            'direction': direction.value,
            'direction_display': direction.display_name,
            'direction_color': direction.color,
            'confidence': round(confidence * 100, 1),
            'signal_score': round(signal_score, 3),
            'reasoning': reasoning,
            'current_vol': round(current_vol * 100, 2),
            'forecast_vol': round(forecast_vol * 100, 2),
            'regime': regime.value,
            'regime_display': regime.display_name,
            'transition_prob': round(transition_prob * 100, 1)
        }

    def construct_iron_condor(self,
                              symbol: str,
                              spot_price: float,
                              current_vol: float,
                              expiry_days: int = 30,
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
        regime = self.spinor.get_current_regime()

        # Don't construct in risky regimes (but allow if volatility is reasonable)
        if regime == MarketRegime.BEARISH_HIGH_VOL:
            return None

        # Validate inputs
        if spot_price <= 0 or current_vol <= 0 or expiry_days <= 0:
            return None

        # Calculate strikes using volatility
        T = expiry_days / 365
        expected_move = spot_price * current_vol * np.sqrt(T)

        # Ensure expected_move is positive and reasonable
        expected_move = max(expected_move, spot_price * 0.01)  # At least 1%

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

        # Estimate premium (simplified)
        premium_estimate = expected_move * 0.15 * 2
        max_profit = premium_estimate
        max_loss = (long_call - short_call) * 100 - premium_estimate

        # Win probability from lognormal distribution
        try:
            from scipy import stats
            vol_sqrt_T = current_vol * np.sqrt(T)
            if vol_sqrt_T > 0 and short_call > 0 and short_put > 0 and spot_price > 0:
                d_upper = np.log(short_call / spot_price) / vol_sqrt_T
                d_lower = np.log(short_put / spot_price) / vol_sqrt_T
                win_prob = stats.norm.cdf(d_upper) - stats.norm.cdf(d_lower)
                win_prob = np.clip(win_prob, 0.1, 0.99)  # Keep in reasonable range
            else:
                win_prob = 0.68
        except (ImportError, ValueError, RuntimeWarning):
            # Fallback approximation
            win_prob = 0.68  # Approximate 1-sigma

        # Sharpe ratio estimate
        expected_pnl = win_prob * max_profit - (1 - win_prob) * max_loss
        pnl_std = np.sqrt(
            win_prob * max_profit**2 + (1 - win_prob) * max_loss**2 -
            expected_pnl**2
        )
        sharpe = expected_pnl / pnl_std if pnl_std > 0 else 0

        condor = IronCondorTrade(
            symbol=symbol,
            expiry_days=expiry_days,
            spot_price=spot_price,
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
            sharpe_ratio=sharpe,
            regime=regime.value
        )

        self.condor_history.append(condor)
        return condor

    def calculate_position_size(self,
                                capital: float,
                                max_loss: float,
                                confidence: float) -> float:
        """
        Calculate position size based on risk budget and regime.

        Args:
            capital: Available capital
            max_loss: Maximum loss per unit
            confidence: Signal confidence (0-1)

        Returns:
            Position size (units)
        """
        # Base risk allocation
        risk_budget = capital * self.risk_per_trade

        # Adjust for regime stability
        transition_prob = self.spinor.get_transition_probability()
        regime_factor = 1 - 0.5 * transition_prob

        # Adjust for confidence
        confidence_factor = confidence

        # Calculate position
        if max_loss > 0:
            max_position = risk_budget / max_loss
        else:
            max_position = risk_budget * 0.1

        position = max_position * regime_factor * confidence_factor

        return max(0, position)

    def get_trading_status(self,
                           symbol: str,
                           spot_price: float,
                           current_vol: float) -> Dict:
        """Get complete trading status for UI."""
        signal = self.generate_volatility_signal(current_vol)
        condor = self.construct_iron_condor(symbol, spot_price, current_vol)

        return {
            'signal': signal,
            'iron_condor': condor.to_dict() if condor else None,
            'regime': self.spinor.get_current_regime().value,
            'can_trade_condor': condor is not None,
            'recent_trades': [t.to_dict() for t in self.trade_history[-5:]],
            'recent_condors': [c.to_dict() for c in self.condor_history[-5:]]
        }
