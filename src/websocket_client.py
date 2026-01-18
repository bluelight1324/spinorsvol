"""
EODHD WebSocket Client for Real-Time Market Data.

Connects to EODHD's WebSocket API for streaming price data.
Supports US equities, Forex, and Crypto.
"""

import asyncio
import json
import logging
from typing import Callable, Optional, Dict, List, Set
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path

try:
    import websockets
    WEBSOCKETS_AVAILABLE = True
except ImportError:
    WEBSOCKETS_AVAILABLE = False
    print("Warning: websockets library not installed. Run: pip install websockets")


class MarketType(Enum):
    """Supported market types."""
    US_TRADES = "us"
    US_QUOTES = "us-quote"
    FOREX = "forex"
    CRYPTO = "crypto"


@dataclass
class PriceTick:
    """Represents a price tick from the WebSocket."""
    symbol: str
    price: float
    volume: Optional[float] = None
    bid: Optional[float] = None
    ask: Optional[float] = None
    timestamp: datetime = field(default_factory=datetime.now)
    market_status: str = "unknown"
    raw_data: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            'symbol': self.symbol,
            'price': self.price,
            'volume': self.volume,
            'bid': self.bid,
            'ask': self.ask,
            'timestamp': self.timestamp.isoformat(),
            'market_status': self.market_status
        }


class EODHDWebSocketClient:
    """
    WebSocket client for EODHD real-time data.

    Handles connection, subscription, and message parsing for
    US stocks, Forex, and Crypto markets.
    """

    BASE_URL = "wss://ws.eodhistoricaldata.com/ws"

    def __init__(self,
                 api_key: str,
                 market_type: MarketType = MarketType.US_TRADES,
                 on_tick: Optional[Callable[[PriceTick], None]] = None,
                 on_error: Optional[Callable[[Exception], None]] = None,
                 on_connect: Optional[Callable[[], None]] = None,
                 on_disconnect: Optional[Callable[[], None]] = None):
        """
        Initialize the WebSocket client.

        Args:
            api_key: EODHD API key
            market_type: Type of market data to stream
            on_tick: Callback for each price tick
            on_error: Callback for errors
            on_connect: Callback when connected
            on_disconnect: Callback when disconnected
        """
        self.api_key = api_key.strip()
        self.market_type = market_type
        self.on_tick = on_tick
        self.on_error = on_error
        self.on_connect = on_connect
        self.on_disconnect = on_disconnect

        self.ws = None
        self.connected = False
        self.subscribed_symbols: Set[str] = set()
        self.reconnect_attempts = 0
        self.max_reconnect_attempts = 5

        # Price cache
        self.latest_prices: Dict[str, PriceTick] = {}

        # Logging
        self.logger = logging.getLogger(__name__)

    @property
    def url(self) -> str:
        """Get the WebSocket URL."""
        return f"{self.BASE_URL}/{self.market_type.value}?api_token={self.api_key}"

    async def connect(self):
        """Establish WebSocket connection."""
        if not WEBSOCKETS_AVAILABLE:
            raise ImportError("websockets library required. Install with: pip install websockets")

        try:
            self.ws = await websockets.connect(
                self.url,
                ping_interval=20,
                ping_timeout=10,
                close_timeout=5
            )
            self.connected = True
            self.reconnect_attempts = 0
            self.logger.info(f"Connected to EODHD WebSocket ({self.market_type.value})")

            if self.on_connect:
                self.on_connect()

            # Resubscribe to symbols if reconnecting
            if self.subscribed_symbols:
                await self._subscribe(list(self.subscribed_symbols))

        except Exception as e:
            self.logger.error(f"Connection error: {e}")
            if self.on_error:
                self.on_error(e)
            raise

    async def disconnect(self):
        """Close WebSocket connection."""
        if self.ws:
            self.connected = False
            await self.ws.close()
            self.ws = None
            self.logger.info("Disconnected from EODHD WebSocket")

            if self.on_disconnect:
                self.on_disconnect()

    async def subscribe(self, symbols: List[str]):
        """
        Subscribe to symbols.

        Args:
            symbols: List of symbols to subscribe to
        """
        self.subscribed_symbols.update(symbols)
        if self.connected and self.ws:
            await self._subscribe(symbols)

    async def _subscribe(self, symbols: List[str]):
        """Internal subscribe method."""
        message = {
            "action": "subscribe",
            "symbols": ",".join(symbols)
        }
        await self.ws.send(json.dumps(message))
        self.logger.info(f"Subscribed to: {symbols}")

    async def unsubscribe(self, symbols: List[str]):
        """
        Unsubscribe from symbols.

        Args:
            symbols: List of symbols to unsubscribe from
        """
        for s in symbols:
            self.subscribed_symbols.discard(s)

        if self.connected and self.ws:
            message = {
                "action": "unsubscribe",
                "symbols": ",".join(symbols)
            }
            await self.ws.send(json.dumps(message))
            self.logger.info(f"Unsubscribed from: {symbols}")

    def _parse_message(self, data: dict) -> Optional[PriceTick]:
        """Parse incoming WebSocket message into PriceTick."""
        try:
            symbol = data.get('s', '')
            if not symbol:
                return None

            # Parse based on market type
            if self.market_type == MarketType.US_TRADES:
                tick = PriceTick(
                    symbol=symbol,
                    price=float(data.get('p', 0)),
                    volume=float(data.get('v', 0)),
                    market_status=data.get('ms', 'unknown'),
                    timestamp=datetime.fromtimestamp(data.get('t', 0) / 1000),
                    raw_data=data
                )
            elif self.market_type == MarketType.US_QUOTES:
                bid = float(data.get('bp', 0))
                ask = float(data.get('ap', 0))
                tick = PriceTick(
                    symbol=symbol,
                    price=(bid + ask) / 2 if bid and ask else bid or ask,
                    bid=bid,
                    ask=ask,
                    volume=float(data.get('bs', 0)) + float(data.get('as', 0)),
                    timestamp=datetime.fromtimestamp(data.get('t', 0) / 1000),
                    raw_data=data
                )
            elif self.market_type == MarketType.FOREX:
                bid = float(data.get('b', 0))
                ask = float(data.get('a', 0))
                tick = PriceTick(
                    symbol=symbol,
                    price=(bid + ask) / 2,
                    bid=bid,
                    ask=ask,
                    timestamp=datetime.fromtimestamp(data.get('t', 0) / 1000),
                    raw_data=data
                )
            elif self.market_type == MarketType.CRYPTO:
                tick = PriceTick(
                    symbol=symbol,
                    price=float(data.get('p', 0)),
                    volume=float(data.get('q', 0)),
                    timestamp=datetime.fromtimestamp(data.get('t', 0) / 1000),
                    raw_data=data
                )
            else:
                return None

            # Cache latest price
            self.latest_prices[symbol] = tick
            return tick

        except Exception as e:
            self.logger.error(f"Error parsing message: {e}")
            return None

    async def listen(self):
        """
        Listen for incoming messages.

        This is the main event loop for receiving data.
        """
        if not self.connected or not self.ws:
            raise RuntimeError("Not connected. Call connect() first.")

        try:
            async for message in self.ws:
                try:
                    data = json.loads(message)

                    # Handle status messages
                    if 'status_code' in data:
                        self.logger.info(f"Status: {data}")
                        continue

                    # Parse price tick
                    tick = self._parse_message(data)
                    if tick and self.on_tick:
                        self.on_tick(tick)

                except json.JSONDecodeError:
                    self.logger.warning(f"Invalid JSON: {message}")
                except Exception as e:
                    self.logger.error(f"Error processing message: {e}")

        except websockets.ConnectionClosed as e:
            self.logger.warning(f"Connection closed: {e}")
            self.connected = False

            if self.on_disconnect:
                self.on_disconnect()

            # Attempt reconnect
            if self.reconnect_attempts < self.max_reconnect_attempts:
                self.reconnect_attempts += 1
                self.logger.info(f"Reconnecting... (attempt {self.reconnect_attempts})")
                await asyncio.sleep(2 ** self.reconnect_attempts)  # Exponential backoff
                await self.connect()
                await self.listen()

        except Exception as e:
            self.logger.error(f"Listen error: {e}")
            if self.on_error:
                self.on_error(e)

    def get_latest_price(self, symbol: str) -> Optional[PriceTick]:
        """Get the latest cached price for a symbol."""
        return self.latest_prices.get(symbol)

    def get_all_prices(self) -> Dict[str, PriceTick]:
        """Get all cached prices."""
        return self.latest_prices.copy()


def load_api_key(key_file: str = 'eodhdkey.txt') -> str:
    """Load EODHD API key from file."""
    # Try multiple locations
    paths = [
        Path(key_file),
        Path(__file__).parent.parent / 'data' / key_file,
        Path(__file__).parent.parent / key_file,
        Path('I:/stocksim/itoWentzell') / key_file
    ]

    for path in paths:
        if path.exists():
            return path.read_text().strip()

    raise FileNotFoundError(f"API key file not found. Searched: {paths}")


# Demo mode for testing without API key
class DemoWebSocketClient:
    """
    Demo WebSocket client that generates simulated data.

    Used for testing when EODHD API is not available.
    """

    DEMO_SYMBOLS = ['AAPL', 'MSFT', 'TSLA', 'SPY', 'QQQ']

    def __init__(self,
                 on_tick: Optional[Callable[[PriceTick], None]] = None,
                 tick_interval: float = 1.0):
        self.on_tick = on_tick
        self.tick_interval = tick_interval
        self.running = False
        self.subscribed_symbols: Set[str] = set()

        # Simulated prices
        self.prices = {
            'AAPL': 180.0,
            'MSFT': 420.0,
            'TSLA': 250.0,
            'SPY': 500.0,
            'QQQ': 430.0
        }

        self.latest_prices: Dict[str, PriceTick] = {}

    async def connect(self):
        """Simulate connection."""
        self.running = True

    async def disconnect(self):
        """Simulate disconnection."""
        self.running = False

    async def subscribe(self, symbols: List[str]):
        """Subscribe to symbols."""
        self.subscribed_symbols.update(symbols)

    async def unsubscribe(self, symbols: List[str]):
        """Unsubscribe from symbols."""
        self.subscribed_symbols -= set(symbols)

    async def listen(self):
        """Generate simulated price ticks."""
        while self.running:
            for symbol in self.subscribed_symbols:
                if symbol in self.prices:
                    # Random walk
                    change = np.random.normal(0, 0.001) * self.prices[symbol]
                    self.prices[symbol] += change

                    tick = PriceTick(
                        symbol=symbol,
                        price=self.prices[symbol],
                        volume=np.random.randint(100, 10000),
                        market_status='open'
                    )
                    self.latest_prices[symbol] = tick

                    if self.on_tick:
                        self.on_tick(tick)

            await asyncio.sleep(self.tick_interval)

    def get_latest_price(self, symbol: str) -> Optional[PriceTick]:
        return self.latest_prices.get(symbol)

    def get_all_prices(self) -> Dict[str, PriceTick]:
        return self.latest_prices.copy()


# Import numpy for demo client
import numpy as np
