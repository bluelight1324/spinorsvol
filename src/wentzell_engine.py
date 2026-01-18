"""
Wentzell Boundary Conditions for Volatility.

Implements volatility bounds with proper boundary behavior:
- Reflection at lower boundary (prevents negative vol)
- Damping at upper boundary (prevents vol explosion)
- Enhanced mean reversion near boundaries
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple, Optional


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

        # Track volatility history
        self.vol_history: list = []
        self.boundary_events: list = []

    def update_long_run_vol(self, vol: float, alpha: float = 0.01):
        """Update long-run volatility with exponential smoothing."""
        self.long_run_vol = (1 - alpha) * self.long_run_vol + alpha * vol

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

            self.boundary_events.append({
                'type': 'lower_reflection',
                'original': proposed_vol,
                'adjusted': adjusted_vol
            })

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

            self.boundary_events.append({
                'type': 'upper_damping',
                'original': proposed_vol,
                'adjusted': adjusted_vol
            })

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

        # Volatility zone classification
        if normalized_vol < 0.2:
            zone = "low"
        elif normalized_vol > 0.8:
            zone = "high"
        else:
            zone = "normal"

        return {
            'normalized_vol': round(normalized_vol, 4),
            'dist_to_lower': round(dist_to_lower, 4),
            'dist_to_upper': round(dist_to_upper, 4),
            'lower_boundary_influence': round(lower_influence, 4),
            'upper_boundary_influence': round(upper_influence, 4),
            'in_boundary_zone': lower_influence > 0.2 or upper_influence > 0.2,
            'zone': zone,
            'vol_min': self.params.vol_min,
            'vol_max': self.params.vol_max,
            'long_run_vol': round(self.long_run_vol, 4)
        }

    def forecast_vol_with_boundaries(self,
                                      current_vol: float,
                                      horizon_steps: int = 21,
                                      kappa: float = 0.1) -> list:
        """
        Forecast volatility with Wentzell boundary handling.

        Uses Ornstein-Uhlenbeck mean reversion with boundary adjustments.

        Args:
            current_vol: Current volatility
            horizon_steps: Number of steps to forecast
            kappa: Mean reversion speed

        Returns:
            List of forecasted volatility values
        """
        # Ensure starting vol is within bounds
        vol = np.clip(current_vol, self.params.vol_min, self.params.vol_max)
        forecasts = [vol]

        for _ in range(horizon_steps):
            # Mean reversion drift
            drift = kappa * (self.long_run_vol - vol)

            # Apply boundary conditions
            vol, _ = self.apply_boundary_conditions(vol, drift)

            # Extra safety: ensure we stay in bounds
            vol = np.clip(vol, self.params.vol_min, self.params.vol_max)
            forecasts.append(vol)

        return forecasts

    def get_vol_signal(self, current_vol: float) -> Dict:
        """
        Generate volatility trading signal based on boundaries.

        Returns:
            Signal dictionary with direction and confidence
        """
        boundary = self.get_boundary_proximity(current_vol)

        # Calculate mean reversion expectation
        vol_zscore = (current_vol - self.long_run_vol) / (self.long_run_vol * 0.3)

        signal = {
            'direction': 'neutral',
            'confidence': 0.0,
            'expected_move': 0.0,
            'reasoning': []
        }

        # Near lower boundary - expect vol increase
        if boundary['lower_boundary_influence'] > 0.3:
            signal['direction'] = 'long_vol'
            signal['confidence'] = min(0.8, boundary['lower_boundary_influence'])
            signal['expected_move'] = self.long_run_vol - current_vol
            signal['reasoning'].append(f"Near lower boundary ({current_vol:.1%})")

        # Near upper boundary - expect vol decrease
        elif boundary['upper_boundary_influence'] > 0.3:
            signal['direction'] = 'short_vol'
            signal['confidence'] = min(0.8, boundary['upper_boundary_influence'])
            signal['expected_move'] = self.long_run_vol - current_vol
            signal['reasoning'].append(f"Near upper boundary ({current_vol:.1%})")

        # Interior - use mean reversion
        elif abs(vol_zscore) > 1.5:
            if vol_zscore > 0:
                signal['direction'] = 'short_vol'
                signal['confidence'] = min(0.6, vol_zscore / 4)
                signal['reasoning'].append(f"Vol elevated (z={vol_zscore:.1f})")
            else:
                signal['direction'] = 'long_vol'
                signal['confidence'] = min(0.6, -vol_zscore / 4)
                signal['reasoning'].append(f"Vol depressed (z={vol_zscore:.1f})")

            signal['expected_move'] = self.long_run_vol - current_vol

        return signal

    def get_status(self, current_vol: float) -> Dict:
        """Get current status for API."""
        boundary = self.get_boundary_proximity(current_vol)
        signal = self.get_vol_signal(current_vol)

        return {
            'current_vol': round(current_vol * 100, 2),
            'long_run_vol': round(self.long_run_vol * 100, 2),
            'vol_min': round(self.params.vol_min * 100, 2),
            'vol_max': round(self.params.vol_max * 100, 2),
            'boundary': boundary,
            'signal': signal,
            'zone': boundary['zone'],
            'in_boundary_zone': boundary['in_boundary_zone']
        }
