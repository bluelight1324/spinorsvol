"""
Causal Event Data Fetchers for EODHD.

Fetches and processes event data for causal inference trading:
- Earnings announcements
- Fed rate decisions
- Analyst upgrades/downgrades
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class EventType(Enum):
    EARNINGS = "earnings"
    FED_DECISION = "fed_decision"
    ANALYST_RATING = "analyst_rating"


@dataclass
class EarningsEvent:
    """Earnings announcement event."""
    symbol: str
    report_date: datetime
    actual_eps: Optional[float]
    consensus_eps: Optional[float]
    surprise: Optional[float]
    surprise_pct: Optional[float]
    revenue: Optional[float]
    revenue_estimate: Optional[float]
    period: str  # Q1, Q2, Q3, Q4
    year: int

    def to_dict(self) -> dict:
        return {
            'type': 'earnings',
            'symbol': self.symbol,
            'report_date': self.report_date.isoformat() if self.report_date else None,
            'actual_eps': self.actual_eps,
            'consensus_eps': self.consensus_eps,
            'surprise': self.surprise,
            'surprise_pct': self.surprise_pct,
            'revenue': self.revenue,
            'revenue_estimate': self.revenue_estimate,
            'period': self.period,
            'year': self.year
        }


@dataclass
class FedDecision:
    """Fed rate decision event."""
    date: datetime
    rate: float
    rate_change: float
    prior_rate: float
    expected_change: float
    surprise_type: str  # 'hawkish', 'dovish', 'as_expected'

    def to_dict(self) -> dict:
        return {
            'type': 'fed_decision',
            'date': self.date.isoformat(),
            'rate': self.rate,
            'rate_change': self.rate_change,
            'prior_rate': self.prior_rate,
            'expected_change': self.expected_change,
            'surprise_type': self.surprise_type
        }


@dataclass
class AnalystRating:
    """Analyst rating change event."""
    symbol: str
    date: datetime
    action: str  # 'upgrade', 'downgrade', 'initiate', 'reiterate'
    from_rating: Optional[str]
    to_rating: Optional[str]
    firm: str
    target_price: Optional[float]
    prior_target: Optional[float]

    def to_dict(self) -> dict:
        return {
            'type': 'analyst_rating',
            'symbol': self.symbol,
            'date': self.date.isoformat(),
            'action': self.action,
            'from_rating': self.from_rating,
            'to_rating': self.to_rating,
            'firm': self.firm,
            'target_price': self.target_price,
            'prior_target': self.prior_target
        }


class CausalEventFetcher:
    """
    Fetches causal event data from EODHD API.

    Provides data for:
    1. Earnings announcements (calendar and fundamentals)
    2. Fed rate decisions (macro indicators)
    3. Analyst ratings (fundamentals and news)
    """

    def __init__(self, api_key: str):
        self.api_key = api_key.strip()
        self.base_url = "https://eodhd.com/api"
        self.session = requests.Session()
        self.cache: Dict[str, any] = {}

    # ==================== EARNINGS ====================

    def get_earnings_calendar(self,
                              from_date: str = None,
                              to_date: str = None,
                              symbols: List[str] = None) -> List[EarningsEvent]:
        """
        Fetch earnings calendar from EODHD.

        Args:
            from_date: Start date (YYYY-MM-DD)
            to_date: End date (YYYY-MM-DD)
            symbols: Optional list of symbols to filter

        Returns:
            List of EarningsEvent objects
        """
        if from_date is None:
            from_date = datetime.now().strftime('%Y-%m-%d')
        if to_date is None:
            to_date = (datetime.now() + timedelta(days=30)).strftime('%Y-%m-%d')

        url = f"{self.base_url}/calendar/earnings"
        params = {
            'api_token': self.api_key,
            'from': from_date,
            'to': to_date,
            'fmt': 'json'
        }

        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            events = []
            earnings_list = data.get('earnings', []) if isinstance(data, dict) else data

            for item in earnings_list:
                symbol = item.get('code', item.get('symbol', ''))
                if symbols and symbol not in symbols:
                    continue

                # Calculate surprise
                actual = item.get('actual')
                estimate = item.get('estimate')
                surprise = None
                surprise_pct = None

                if actual is not None and estimate is not None and estimate != 0:
                    surprise = actual - estimate
                    surprise_pct = (surprise / abs(estimate)) * 100

                event = EarningsEvent(
                    symbol=symbol,
                    report_date=datetime.strptime(item.get('report_date', item.get('date', '')), '%Y-%m-%d') if item.get('report_date') or item.get('date') else None,
                    actual_eps=actual,
                    consensus_eps=estimate,
                    surprise=surprise,
                    surprise_pct=surprise_pct,
                    revenue=item.get('revenue'),
                    revenue_estimate=item.get('revenue_estimate'),
                    period=item.get('period', 'Q?'),
                    year=item.get('year', datetime.now().year)
                )
                events.append(event)

            logger.info(f"Fetched {len(events)} earnings events")
            return events

        except Exception as e:
            logger.error(f"Error fetching earnings calendar: {e}")
            return []

    def get_historical_earnings(self, symbol: str) -> List[EarningsEvent]:
        """
        Get historical earnings from company fundamentals.

        Args:
            symbol: Stock ticker

        Returns:
            List of historical EarningsEvent objects
        """
        url = f"{self.base_url}/fundamentals/{symbol}.US"
        params = {'api_token': self.api_key, 'fmt': 'json'}

        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            events = []
            earnings = data.get('Earnings', {}).get('History', {})

            for date_str, earning in earnings.items():
                actual = earning.get('epsActual')
                estimate = earning.get('epsEstimate')
                surprise = None
                surprise_pct = None

                if actual is not None and estimate is not None and estimate != 0:
                    surprise = actual - estimate
                    surprise_pct = (surprise / abs(estimate)) * 100

                event = EarningsEvent(
                    symbol=symbol,
                    report_date=datetime.strptime(date_str, '%Y-%m-%d') if date_str else None,
                    actual_eps=actual,
                    consensus_eps=estimate,
                    surprise=surprise,
                    surprise_pct=surprise_pct,
                    revenue=earning.get('revenue'),
                    revenue_estimate=earning.get('revenueEstimate'),
                    period=earning.get('period', 'Q?'),
                    year=int(date_str[:4]) if date_str else datetime.now().year
                )
                events.append(event)

            # Sort by date descending
            events.sort(key=lambda x: x.report_date if x.report_date else datetime.min, reverse=True)
            logger.info(f"Fetched {len(events)} historical earnings for {symbol}")
            return events

        except Exception as e:
            logger.error(f"Error fetching historical earnings for {symbol}: {e}")
            return []

    def calculate_earnings_surprise_stats(self, symbol: str, lookback: int = 8) -> Dict:
        """
        Calculate earnings surprise statistics for a symbol.

        Args:
            symbol: Stock ticker
            lookback: Number of quarters to analyze

        Returns:
            Dictionary with surprise statistics
        """
        events = self.get_historical_earnings(symbol)[:lookback]

        if not events:
            return None

        surprises = [e.surprise_pct for e in events if e.surprise_pct is not None]

        if not surprises:
            return None

        beat_count = sum(1 for s in surprises if s > 2)
        miss_count = sum(1 for s in surprises if s < -2)
        inline_count = len(surprises) - beat_count - miss_count

        return {
            'symbol': symbol,
            'quarters_analyzed': len(surprises),
            'avg_surprise_pct': np.mean(surprises),
            'std_surprise_pct': np.std(surprises),
            'beat_rate': beat_count / len(surprises) if surprises else 0,
            'miss_rate': miss_count / len(surprises) if surprises else 0,
            'inline_rate': inline_count / len(surprises) if surprises else 0,
            'max_beat': max(surprises) if surprises else None,
            'max_miss': min(surprises) if surprises else None
        }

    # ==================== FED DECISIONS ====================

    def get_fed_rate_history(self, days: int = 365) -> List[FedDecision]:
        """
        Get Fed Funds Rate history from EODHD macro indicators.

        Args:
            days: Number of days of history

        Returns:
            List of FedDecision objects
        """
        # Try different EODHD endpoint formats
        endpoints = [
            (f"{self.base_url}/macro-indicator/USA", {'indicator': 'interest_rate'}),
            (f"{self.base_url}/economic-events", {'country': 'US', 'type': 'interest_rate'}),
        ]

        for url, extra_params in endpoints:
            params = {
                'api_token': self.api_key,
                'fmt': 'json',
                **extra_params
            }

            try:
                response = self.session.get(url, params=params, timeout=30)
                if response.status_code == 404:
                    continue
                response.raise_for_status()
                data = response.json()

                if not data:
                    continue

                decisions = []
                prev_rate = None

                for item in sorted(data, key=lambda x: x.get('Date', x.get('date', ''))):
                    date_str = item.get('Date', item.get('date'))
                    rate = item.get('Value', item.get('actual'))

                    if date_str and rate is not None:
                        try:
                            date = datetime.strptime(date_str[:10], '%Y-%m-%d')
                        except:
                            continue

                        # Only include recent data
                        if (datetime.now() - date).days > days:
                            prev_rate = rate
                            continue

                        rate_change = rate - prev_rate if prev_rate is not None else 0

                        # Classify surprise
                        if rate_change > 0.125:
                            surprise_type = 'hawkish'
                        elif rate_change < -0.125:
                            surprise_type = 'dovish'
                        else:
                            surprise_type = 'as_expected'

                        decision = FedDecision(
                            date=date,
                            rate=rate,
                            rate_change=rate_change,
                            prior_rate=prev_rate if prev_rate else rate,
                            expected_change=0,
                            surprise_type=surprise_type
                        )
                        decisions.append(decision)
                        prev_rate = rate

                if decisions:
                    logger.info(f"Fetched {len(decisions)} Fed decisions")
                    return decisions

            except Exception as e:
                logger.debug(f"Endpoint {url} failed: {e}")
                continue

        # Fallback: Return synthetic Fed rate data based on known values
        # This is necessary as EODHD may not have macro indicator access for all API tiers
        logger.warning("Using fallback Fed rate data")
        return self._get_fallback_fed_rates(days)

    def _get_fallback_fed_rates(self, days: int) -> List[FedDecision]:
        """Return fallback Fed rate data based on known historical values."""
        # Known Fed rate history (approximate FOMC decision dates and rates)
        known_rates = [
            ('2024-09-18', 5.00),
            ('2024-11-07', 4.75),
            ('2024-12-18', 4.50),
            ('2025-01-29', 4.50),
            ('2025-03-19', 4.25),
            ('2025-05-07', 4.25),
            ('2025-06-18', 4.00),
            ('2025-07-30', 4.00),
            ('2025-09-17', 3.75),
            ('2025-11-05', 3.75),
            ('2025-12-17', 3.50),
        ]

        decisions = []
        prev_rate = None
        cutoff = datetime.now() - timedelta(days=days)

        for date_str, rate in known_rates:
            date = datetime.strptime(date_str, '%Y-%m-%d')
            if date < cutoff:
                prev_rate = rate
                continue

            rate_change = rate - prev_rate if prev_rate is not None else 0

            if rate_change > 0.125:
                surprise_type = 'hawkish'
            elif rate_change < -0.125:
                surprise_type = 'dovish'
            else:
                surprise_type = 'as_expected'

            decisions.append(FedDecision(
                date=date,
                rate=rate,
                rate_change=rate_change,
                prior_rate=prev_rate if prev_rate else rate,
                expected_change=0,
                surprise_type=surprise_type
            ))
            prev_rate = rate

        return decisions

    def get_current_fed_rate(self) -> Optional[float]:
        """Get the current Fed Funds Rate."""
        decisions = self.get_fed_rate_history(days=30)
        if decisions:
            return decisions[-1].rate
        return None

    def get_next_fed_meeting(self) -> Optional[Dict]:
        """
        Get next FOMC meeting date.

        Note: EODHD doesn't have FOMC calendar, so we use known 2026 dates.
        In production, would fetch from Federal Reserve website.
        """
        # FOMC 2026 meeting dates (approximate)
        fomc_dates = [
            '2026-01-28', '2026-03-18', '2026-05-06', '2026-06-17',
            '2026-07-29', '2026-09-16', '2026-11-04', '2026-12-16'
        ]

        today = datetime.now().date()
        for date_str in fomc_dates:
            meeting_date = datetime.strptime(date_str, '%Y-%m-%d').date()
            if meeting_date >= today:
                return {
                    'date': date_str,
                    'days_until': (meeting_date - today).days
                }
        return None

    # ==================== ANALYST RATINGS ====================

    def get_analyst_ratings(self, symbol: str) -> Dict:
        """
        Get current analyst ratings summary.

        Args:
            symbol: Stock ticker

        Returns:
            Dictionary with ratings summary
        """
        url = f"{self.base_url}/fundamentals/{symbol}.US"
        params = {'api_token': self.api_key, 'fmt': 'json'}

        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            ratings = data.get('AnalystRatings', {})

            if not ratings:
                return None

            total = (
                ratings.get('StrongBuy', 0) +
                ratings.get('Buy', 0) +
                ratings.get('Hold', 0) +
                ratings.get('Sell', 0) +
                ratings.get('StrongSell', 0)
            )

            return {
                'symbol': symbol,
                'rating': ratings.get('Rating'),
                'target_price': ratings.get('TargetPrice'),
                'strong_buy': ratings.get('StrongBuy', 0),
                'buy': ratings.get('Buy', 0),
                'hold': ratings.get('Hold', 0),
                'sell': ratings.get('Sell', 0),
                'strong_sell': ratings.get('StrongSell', 0),
                'total_analysts': total,
                'buy_pct': (ratings.get('StrongBuy', 0) + ratings.get('Buy', 0)) / total * 100 if total > 0 else 0,
                'sell_pct': (ratings.get('Sell', 0) + ratings.get('StrongSell', 0)) / total * 100 if total > 0 else 0
            }

        except Exception as e:
            logger.error(f"Error fetching analyst ratings for {symbol}: {e}")
            return None

    def get_rating_changes_from_news(self,
                                      symbol: str = None,
                                      days: int = 7) -> List[AnalystRating]:
        """
        Extract analyst rating changes from news feed.

        Args:
            symbol: Stock ticker (optional, fetches all if None)
            days: Number of days to look back

        Returns:
            List of AnalystRating objects
        """
        url = f"{self.base_url}/news"
        params = {
            'api_token': self.api_key,
            'limit': 100,
            'fmt': 'json'
        }

        if symbol:
            params['s'] = f"{symbol}.US"

        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            news = response.json()

            ratings = []
            cutoff_date = datetime.now() - timedelta(days=days)

            upgrade_keywords = ['upgrade', 'raises', 'raises target', 'outperform', 'overweight', 'buy rating']
            downgrade_keywords = ['downgrade', 'lowers', 'lowers target', 'underperform', 'underweight', 'sell rating']
            initiate_keywords = ['initiates', 'starts coverage', 'begins coverage']

            for article in news:
                title = article.get('title', '').lower()
                date_str = article.get('date', '')

                if not date_str:
                    continue

                try:
                    article_date = datetime.strptime(date_str[:10], '%Y-%m-%d')
                except:
                    continue

                if article_date < cutoff_date:
                    continue

                # Determine action type
                action = None
                if any(kw in title for kw in upgrade_keywords):
                    action = 'upgrade'
                elif any(kw in title for kw in downgrade_keywords):
                    action = 'downgrade'
                elif any(kw in title for kw in initiate_keywords):
                    action = 'initiate'

                if action:
                    # Extract symbol from article if not provided
                    article_symbols = article.get('symbols', [])
                    article_symbol = symbol or (article_symbols[0] if article_symbols else 'UNKNOWN')

                    rating = AnalystRating(
                        symbol=article_symbol.replace('.US', ''),
                        date=article_date,
                        action=action,
                        from_rating=None,  # Would need NLP to extract
                        to_rating=None,
                        firm=article.get('source', 'Unknown'),
                        target_price=None,  # Would need NLP to extract
                        prior_target=None
                    )
                    ratings.append(rating)

            logger.info(f"Found {len(ratings)} rating changes in news")
            return ratings

        except Exception as e:
            logger.error(f"Error fetching rating changes: {e}")
            return []

    # ==================== COMBINED EVENT FEED ====================

    def get_all_upcoming_events(self,
                                 symbols: List[str] = None,
                                 days_ahead: int = 7) -> Dict[str, List]:
        """
        Get all upcoming causal events for given symbols.

        Args:
            symbols: List of symbols to track
            days_ahead: Days to look ahead

        Returns:
            Dictionary with events by type
        """
        from_date = datetime.now().strftime('%Y-%m-%d')
        to_date = (datetime.now() + timedelta(days=days_ahead)).strftime('%Y-%m-%d')

        events = {
            'earnings': [],
            'fed_meetings': [],
            'analyst_ratings': []
        }

        # Earnings
        earnings = self.get_earnings_calendar(from_date, to_date, symbols)
        events['earnings'] = [e.to_dict() for e in earnings]

        # Fed meetings
        next_fed = self.get_next_fed_meeting()
        if next_fed and next_fed['days_until'] <= days_ahead:
            events['fed_meetings'].append(next_fed)

        # Analyst ratings (recent changes)
        if symbols:
            for symbol in symbols:
                ratings = self.get_rating_changes_from_news(symbol, days=days_ahead)
                events['analyst_ratings'].extend([r.to_dict() for r in ratings])

        return events

    def get_event_impact_data(self,
                               symbol: str,
                               event_date: str,
                               event_type: EventType) -> Dict:
        """
        Get price data around an event for impact analysis.

        Args:
            symbol: Stock ticker
            event_date: Event date (YYYY-MM-DD)
            event_type: Type of event

        Returns:
            Dictionary with pre/post event returns
        """
        from .historical_data import get_historical_fetcher

        fetcher = get_historical_fetcher()

        try:
            # Get price data around event
            df = fetcher.get_historical_data(symbol, days=60)

            if df.empty:
                return None

            event_dt = pd.Timestamp(event_date)

            # Find event index
            if event_dt not in df.index:
                # Find closest date
                closest_idx = df.index.get_indexer([event_dt], method='nearest')[0]
                event_idx = closest_idx
            else:
                event_idx = df.index.get_loc(event_dt)

            # Pre-event returns [-5, -1]
            pre_start = max(0, event_idx - 5)
            pre_returns = df['returns'].iloc[pre_start:event_idx].sum()

            # Event day return
            event_return = df['returns'].iloc[event_idx] if event_idx < len(df) else 0

            # Post-event returns [+1, +5]
            post_end = min(len(df), event_idx + 6)
            post_returns = df['returns'].iloc[event_idx + 1:post_end].sum()

            # CAR (Cumulative Abnormal Return)
            # Simplified: using raw returns instead of market-adjusted
            car = event_return + post_returns

            return {
                'symbol': symbol,
                'event_date': event_date,
                'event_type': event_type.value,
                'pre_event_return': float(pre_returns),
                'event_day_return': float(event_return),
                'post_event_return': float(post_returns),
                'car': float(car),
                'pre_event_vol': float(df['returns'].iloc[pre_start:event_idx].std() * np.sqrt(252)) if event_idx > pre_start else 0
            }

        except Exception as e:
            logger.error(f"Error calculating event impact: {e}")
            return None


def get_causal_event_fetcher() -> CausalEventFetcher:
    """Get a configured causal event fetcher."""
    from .historical_data import load_api_key
    api_key = load_api_key()
    return CausalEventFetcher(api_key)
