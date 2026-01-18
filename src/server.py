"""
Web Server for Spinor Volatility Trading Application.

Provides:
- HTTP server for web UI
- WebSocket server for real-time updates to clients
- Integration with EODHD WebSocket for market data
"""

import asyncio
import json
import logging
from pathlib import Path
from typing import Dict, Set, Optional
from datetime import datetime
import threading

try:
    from aiohttp import web
    import aiohttp
    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False
    print("Warning: aiohttp not installed. Run: pip install aiohttp")

from .spinor_regime import SpinorRegimeDetector, MarketRegime
from .wentzell_engine import WentzellVolatilityEngine, WentzellBoundaryParams
from .trading_strategies import SpinorVolatilityTrader
from .websocket_client import (
    EODHDWebSocketClient,
    DemoWebSocketClient,
    MarketType,
    PriceTick,
    load_api_key
)
from .historical_data import EODHDHistoricalFetcher, get_historical_fetcher
from .causal_event_handler import (
    CausalEventHandler, CausalEventWebSocketHandler, get_causal_event_handler
)
from .causal_strategies import get_combined_strategy
import numpy as np


class NumpyJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def numpy_safe_json(obj):
    """Convert object to JSON string, handling numpy types."""
    return json.dumps(obj, cls=NumpyJSONEncoder)


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TradingAppState:
    """Holds the application state for a trading session."""

    def __init__(self):
        # Components
        self.spinor = SpinorRegimeDetector()
        self.wentzell = WentzellVolatilityEngine()
        self.trader = SpinorVolatilityTrader(self.spinor, self.wentzell)

        # Market data
        self.current_symbol: str = "SPY"
        self.current_price: float = 0.0
        self.prices_history: list = []
        self.max_history = 500

        # Data mode tracking
        self.data_mode: str = "initializing"  # "live", "historical", "demo", "initializing"
        self.last_data_time: datetime = None
        self.historical_data_loaded: bool = False
        self.volatility_stats: dict = None

        # Causal event handler
        self.causal_handler: CausalEventHandler = None

        # Connected WebSocket clients
        self.clients: Set[web.WebSocketResponse] = set()

        # Lock for thread safety
        self.lock = asyncio.Lock()

    async def update_price(self, tick: PriceTick):
        """Update state with new price tick."""
        async with self.lock:
            self.current_price = tick.price
            self.prices_history.append({
                'price': tick.price,
                'timestamp': tick.timestamp.isoformat(),
                'volume': tick.volume
            })

            # Keep history bounded
            if len(self.prices_history) > self.max_history:
                self.prices_history = self.prices_history[-self.max_history:]

            # Update spinor with new price
            self.spinor.update_with_price(tick.price)

            # Update Wentzell long-run vol
            if self.spinor.current_vol > 0:
                self.wentzell.update_long_run_vol(self.spinor.current_vol)

    def get_full_status(self) -> dict:
        """Get complete status for UI update."""
        regime_status = self.spinor.get_status()
        wentzell_status = self.wentzell.get_status(self.spinor.current_vol)

        trading_status = None
        if self.current_price > 0:
            trading_status = self.trader.get_trading_status(
                self.current_symbol,
                self.current_price,
                self.spinor.current_vol
            )

        return {
            'timestamp': datetime.now().isoformat(),
            'symbol': self.current_symbol,
            'price': round(self.current_price, 2),
            'regime': regime_status,
            'wentzell': wentzell_status,
            'trading': trading_status,
            'prices_history': self.prices_history[-100:],  # Last 100 for chart
            'data_mode': self.data_mode,
            'historical_loaded': self.historical_data_loaded,
            'volatility_stats': self.volatility_stats,
            'last_data_time': self.last_data_time.isoformat() if self.last_data_time else None,
            'causal': self.causal_handler.get_status() if self.causal_handler else None
        }

    def reset(self):
        """Reset all state."""
        self.spinor.reset()
        self.wentzell = WentzellVolatilityEngine()
        self.trader = SpinorVolatilityTrader(self.spinor, self.wentzell)
        self.prices_history = []
        self.current_price = 0.0
        # Re-initialize causal handler with new spinor/wentzell
        if self.causal_handler:
            self.causal_handler.spinor = self.spinor
            self.causal_handler.wentzell = self.wentzell


class SpinorTradingServer:
    """
    Main server class for the trading application.

    Handles:
    - HTTP requests for static files and API
    - WebSocket connections for real-time updates
    - EODHD WebSocket integration for market data
    """

    def __init__(self,
                 host: str = "localhost",
                 port: int = 8080,
                 use_demo: bool = False):
        """
        Initialize the server.

        Args:
            host: Server host
            port: Server port
            use_demo: Use demo data instead of live EODHD feed
        """
        self.host = host
        self.port = port
        self.use_demo = use_demo

        self.app = web.Application()
        self.state = TradingAppState()

        # EODHD client
        self.eodhd_client = None
        self.eodhd_task = None

        # Causal event WebSocket handler
        self.causal_ws_handler = None

        # Setup routes
        self._setup_routes()

    def _setup_routes(self):
        """Setup HTTP and WebSocket routes."""
        self.app.router.add_get('/', self._handle_index)
        self.app.router.add_get('/ws', self._handle_websocket)
        self.app.router.add_get('/api/status', self._handle_status)
        self.app.router.add_post('/api/symbol', self._handle_symbol_change)
        self.app.router.add_post('/api/reset', self._handle_reset)
        self.app.router.add_get('/api/history', self._handle_history)
        self.app.router.add_get('/api/market_status', self._handle_market_status)
        self.app.router.add_get('/api/volatility_stats', self._handle_volatility_stats)

        # Causal event endpoints
        self.app.router.add_get('/api/causal/status', self._handle_causal_status)
        self.app.router.add_get('/api/causal/signals', self._handle_causal_signals)
        self.app.router.add_get('/api/causal/alerts', self._handle_causal_alerts)
        self.app.router.add_get('/api/causal/events', self._handle_causal_events)
        self.app.router.add_get('/api/causal/symbol/{symbol}', self._handle_causal_symbol)
        self.app.router.add_post('/api/causal/refresh', self._handle_causal_refresh)
        self.app.router.add_get('/api/causal/portfolio', self._handle_causal_portfolio)

        # Static files
        static_path = Path(__file__).parent.parent / 'static'
        if static_path.exists():
            self.app.router.add_static('/static/', static_path)

    async def _handle_index(self, request: web.Request) -> web.Response:
        """Serve the main HTML page."""
        html_path = Path(__file__).parent.parent / 'static' / 'index.html'
        if html_path.exists():
            return web.FileResponse(html_path)

        # Fallback: return embedded HTML
        return web.Response(
            text=self._get_embedded_html(),
            content_type='text/html'
        )

    async def _handle_websocket(self, request: web.Request) -> web.WebSocketResponse:
        """Handle WebSocket connections from UI clients."""
        ws = web.WebSocketResponse()
        await ws.prepare(request)

        self.state.clients.add(ws)
        logger.info(f"Client connected. Total clients: {len(self.state.clients)}")

        try:
            # Send initial state
            await ws.send_str(numpy_safe_json({
                'type': 'init',
                'data': self.state.get_full_status()
            }))

            # Handle incoming messages
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                        await self._handle_client_message(ws, data)
                    except json.JSONDecodeError:
                        pass
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    logger.error(f"WebSocket error: {ws.exception()}")

        finally:
            self.state.clients.discard(ws)
            logger.info(f"Client disconnected. Total clients: {len(self.state.clients)}")

        return ws

    async def _handle_client_message(self, ws: web.WebSocketResponse, data: dict):
        """Handle messages from UI clients."""
        msg_type = data.get('type')

        if msg_type == 'subscribe':
            symbol = data.get('symbol', 'SPY')
            await self._change_symbol(symbol)

        elif msg_type == 'get_status':
            await ws.send_str(numpy_safe_json({
                'type': 'status',
                'data': self.state.get_full_status()
            }))

    async def _handle_status(self, request: web.Request) -> web.Response:
        """API endpoint for current status."""
        return web.json_response(self.state.get_full_status(), dumps=numpy_safe_json)

    async def _handle_symbol_change(self, request: web.Request) -> web.Response:
        """API endpoint to change symbol."""
        data = await request.json()
        symbol = data.get('symbol', 'SPY').upper()
        await self._change_symbol(symbol)
        return web.json_response({'status': 'ok', 'symbol': symbol})

    async def _handle_reset(self, request: web.Request) -> web.Response:
        """API endpoint to reset state."""
        self.state.reset()
        await self._broadcast({'type': 'reset'})
        return web.json_response({'status': 'ok'})

    async def _handle_history(self, request: web.Request) -> web.Response:
        """API endpoint for price history."""
        return web.json_response({
            'history': self.state.prices_history,
            'symbol': self.state.current_symbol
        })

    async def _handle_market_status(self, request: web.Request) -> web.Response:
        """API endpoint for market status."""
        try:
            fetcher = get_historical_fetcher()
            status = fetcher.get_market_status()
            return web.json_response(status)
        except Exception as e:
            return web.json_response({'error': str(e)}, status=500)

    async def _handle_volatility_stats(self, request: web.Request) -> web.Response:
        """API endpoint for volatility statistics."""
        try:
            fetcher = get_historical_fetcher()
            stats = fetcher.get_volatility_stats(self.state.current_symbol)
            return web.json_response(stats)
        except Exception as e:
            return web.json_response({'error': str(e)}, status=500)

    async def _handle_causal_status(self, request: web.Request) -> web.Response:
        """API endpoint for causal event handler status."""
        if not self.state.causal_handler:
            return web.json_response({'error': 'Causal handler not initialized'}, status=503)
        return web.json_response(self.state.causal_handler.get_status())

    async def _handle_causal_signals(self, request: web.Request) -> web.Response:
        """API endpoint for active causal trading signals."""
        if not self.state.causal_handler:
            return web.json_response({'error': 'Causal handler not initialized'}, status=503)
        return web.json_response({
            'signals': self.state.causal_handler.get_signals(),
            'timestamp': datetime.now().isoformat()
        })

    async def _handle_causal_alerts(self, request: web.Request) -> web.Response:
        """API endpoint for causal event alerts."""
        if not self.state.causal_handler:
            return web.json_response({'error': 'Causal handler not initialized'}, status=503)

        priority = request.query.get('priority')
        limit = int(request.query.get('limit', 50))

        from .causal_event_handler import AlertPriority
        priority_enum = AlertPriority(priority) if priority else None

        return web.json_response({
            'alerts': self.state.causal_handler.get_alerts(priority_enum, limit),
            'timestamp': datetime.now().isoformat()
        })

    async def _handle_causal_events(self, request: web.Request) -> web.Response:
        """API endpoint for upcoming causal events."""
        if not self.state.causal_handler:
            return web.json_response({'error': 'Causal handler not initialized'}, status=503)
        return web.json_response({
            'events': self.state.causal_handler.get_events(),
            'timestamp': datetime.now().isoformat()
        })

    async def _handle_causal_symbol(self, request: web.Request) -> web.Response:
        """API endpoint for symbol-specific causal analysis."""
        if not self.state.causal_handler:
            return web.json_response({'error': 'Causal handler not initialized'}, status=503)

        symbol = request.match_info['symbol'].upper()
        try:
            analysis = self.state.causal_handler.get_symbol_analysis(symbol)
            return web.json_response(analysis)
        except Exception as e:
            return web.json_response({'error': str(e)}, status=500)

    async def _handle_causal_refresh(self, request: web.Request) -> web.Response:
        """API endpoint to refresh causal event data."""
        if not self.state.causal_handler:
            return web.json_response({'error': 'Causal handler not initialized'}, status=503)

        try:
            result = await self.state.causal_handler.update()
            return web.json_response({
                'status': 'refreshed',
                'result': result,
                'timestamp': datetime.now().isoformat()
            })
        except Exception as e:
            return web.json_response({'error': str(e)}, status=500)

    async def _handle_causal_portfolio(self, request: web.Request) -> web.Response:
        """API endpoint for full portfolio analysis with causal signals."""
        if not self.state.causal_handler:
            return web.json_response({'error': 'Causal handler not initialized'}, status=503)

        try:
            symbols = request.query.get('symbols')
            if symbols:
                symbol_list = [s.strip().upper() for s in symbols.split(',')]
            else:
                symbol_list = self.state.causal_handler.symbols

            strategy = get_combined_strategy(
                self.state.spinor,
                self.state.wentzell
            )
            portfolio = strategy.get_portfolio_summary(symbol_list)
            return web.json_response(portfolio, dumps=numpy_safe_json)
        except Exception as e:
            logger.error(f"Portfolio analysis error: {e}")
            return web.json_response({'error': str(e)}, status=500)

    async def _change_symbol(self, symbol: str):
        """Change the subscribed symbol."""
        if self.state.current_symbol == symbol:
            return

        old_symbol = self.state.current_symbol
        self.state.current_symbol = symbol
        self.state.reset()

        # Update EODHD subscription
        if self.eodhd_client:
            await self.eodhd_client.unsubscribe([old_symbol])
            await self.eodhd_client.subscribe([symbol])

        # Load historical data for the new symbol
        await self._load_symbol_historical_data(symbol)

        await self._broadcast({
            'type': 'symbol_change',
            'symbol': symbol
        })

        # Broadcast updated status
        await self._broadcast({
            'type': 'status',
            'data': self.state.get_full_status()
        })

    async def _broadcast(self, message: dict):
        """Broadcast message to all connected clients."""
        if not self.state.clients:
            return

        # Remove dead connections
        dead = set()
        for ws in self.state.clients:
            try:
                await ws.send_str(numpy_safe_json(message))
            except Exception:
                dead.add(ws)

        self.state.clients -= dead

    def _on_price_tick(self, tick: PriceTick):
        """Callback for EODHD price ticks."""
        if tick.symbol != self.state.current_symbol:
            return

        # Schedule the async update
        asyncio.create_task(self._process_tick(tick))

    async def _process_tick(self, tick: PriceTick):
        """Process a price tick and broadcast update."""
        # Switch to live mode when receiving real ticks
        if self.state.data_mode == "historical":
            logger.info("="*50)
            logger.info("SWITCHING TO LIVE MODE - Receiving real-time data!")
            logger.info("="*50)
            self.state.data_mode = "live"

        self.state.last_data_time = tick.timestamp
        await self.state.update_price(tick)

        # Broadcast to clients
        await self._broadcast({
            'type': 'tick',
            'data': {
                'price': tick.price,
                'timestamp': tick.timestamp.isoformat(),
                'volume': tick.volume,
                'status': self.state.get_full_status()
            }
        })

    async def _load_historical_data(self, symbol: str):
        """Load historical data to initialize the spinor state when market is closed."""
        try:
            logger.info("="*50)
            logger.info("LOADING HISTORICAL DATA")
            logger.info("="*50)

            fetcher = get_historical_fetcher()

            # Get market status
            market_status = fetcher.get_market_status()
            logger.info(f"Market Status: {market_status['message']}")

            # Get historical prices for spinor initialization
            logger.info(f"Fetching historical prices for {symbol}...")
            prices = fetcher.get_prices_for_spinor(symbol, lookback=100)

            if not prices:
                logger.warning(f"No historical prices found for {symbol}")
                return False

            logger.info(f"Loaded {len(prices)} historical prices")

            # Initialize spinor with historical prices
            for price in prices:
                self.state.spinor.update_with_price(price)

            # Get latest price info
            latest = fetcher.get_latest_price(symbol)
            if latest:
                self.state.current_price = latest['price']
                self.state.last_data_time = datetime.fromisoformat(latest['date'])
                logger.info(f"Latest price: ${latest['price']:.2f} from {latest['date']}")

            # Get volatility statistics
            vol_stats = fetcher.get_volatility_stats(symbol)
            if vol_stats:
                self.state.volatility_stats = vol_stats
                logger.info(f"Current volatility: {vol_stats['current_vol']*100:.1f}%")
                logger.info(f"Volatility percentile: {vol_stats['vol_percentile']:.0f}%")

                # Update Wentzell engine with historical volatility
                self.wentzell_params_from_history(vol_stats)

            # Build price history for UI
            df = fetcher.get_historical_data(symbol, days=100)
            if not df.empty:
                self.state.prices_history = []
                for idx, row in df.tail(100).iterrows():
                    self.state.prices_history.append({
                        'price': float(row['adjusted_close']),
                        'timestamp': idx.isoformat(),
                        'volume': int(row['volume'])
                    })

            self.state.historical_data_loaded = True
            self.state.data_mode = "historical"

            # Initialize causal event handler with spinor/wentzell
            await self._initialize_causal_handler()

            logger.info("Historical data loaded successfully")
            logger.info(f"Spinor state: {self.state.spinor.get_current_regime().value}")
            logger.info(f"Current vol: {self.state.spinor.current_vol*100:.1f}%")
            logger.info("="*50)

            return True

        except Exception as e:
            logger.error(f"Error loading historical data: {e}")
            import traceback
            traceback.print_exc()
            return False

    def wentzell_params_from_history(self, vol_stats: dict):
        """Update Wentzell engine parameters based on historical volatility stats."""
        if not vol_stats:
            return

        # Update long-run volatility estimate
        self.state.wentzell.update_long_run_vol(vol_stats['current_vol'])

        # Log boundary information
        logger.info(f"Wentzell boundaries: {self.state.wentzell.params.vol_min*100:.0f}% - {self.state.wentzell.params.vol_max*100:.0f}%")
        logger.info(f"Historical vol range: {vol_stats['vol_low_1y']*100:.1f}% - {vol_stats['vol_high_1y']*100:.1f}%")

    async def _load_symbol_historical_data(self, symbol: str):
        """Load historical data for a symbol change."""
        try:
            logger.info(f"Loading historical data for {symbol}...")
            fetcher = get_historical_fetcher()

            # Get historical prices for spinor initialization
            prices = fetcher.get_prices_for_spinor(symbol, lookback=100)
            if prices:
                for price in prices:
                    self.state.spinor.update_with_price(price)
                logger.info(f"Loaded {len(prices)} prices for {symbol}")

            # Get latest price info
            latest = fetcher.get_latest_price(symbol)
            if latest:
                self.state.current_price = latest['price']
                self.state.last_data_time = datetime.fromisoformat(latest['date'])

            # Get volatility statistics
            vol_stats = fetcher.get_volatility_stats(symbol)
            if vol_stats:
                self.state.volatility_stats = vol_stats
                self.wentzell_params_from_history(vol_stats)

            # Build price history for UI
            df = fetcher.get_historical_data(symbol, days=100)
            if not df.empty:
                self.state.prices_history = []
                for idx, row in df.tail(100).iterrows():
                    self.state.prices_history.append({
                        'price': float(row['adjusted_close']),
                        'timestamp': idx.isoformat(),
                        'volume': int(row['volume'])
                    })

            self.state.historical_data_loaded = True
            self.state.data_mode = "historical"
            logger.info(f"Symbol changed to {symbol}")

        except Exception as e:
            logger.error(f"Error loading data for {symbol}: {e}")

    async def _initialize_causal_handler(self):
        """Initialize the causal event handler."""
        try:
            logger.info("="*50)
            logger.info("INITIALIZING CAUSAL EVENT HANDLER")
            logger.info("="*50)

            # Create handler with spinor and wentzell
            symbols = ['SPY', 'QQQ', 'IWM', 'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA']
            self.state.causal_handler = CausalEventHandler(
                spinor=self.state.spinor,
                wentzell=self.state.wentzell,
                symbols=symbols
            )

            # Create WebSocket handler for real-time alerts
            self.causal_ws_handler = CausalEventWebSocketHandler(self.state.causal_handler)

            # Register callback to broadcast causal alerts to clients
            def on_causal_alert(alert):
                asyncio.create_task(self._broadcast({
                    'type': 'causal_alert',
                    'data': alert.to_dict()
                }))

            def on_causal_signal(signal):
                asyncio.create_task(self._broadcast({
                    'type': 'causal_signal',
                    'data': signal.to_dict()
                }))

            self.state.causal_handler.add_alert_callback(on_causal_alert)
            self.state.causal_handler.add_signal_callback(on_causal_signal)

            # Start monitoring (updates every 5 minutes)
            await self.state.causal_handler.start(update_interval=300)

            logger.info(f"Causal handler initialized for symbols: {symbols}")
            logger.info("="*50)

        except Exception as e:
            logger.error(f"Error initializing causal handler: {e}")
            import traceback
            traceback.print_exc()

    async def _start_eodhd_client(self):
        """Start the EODHD WebSocket client."""
        try:
            if self.use_demo:
                logger.info("Starting demo data feed (--demo flag used)...")
                self.state.data_mode = "demo"
                self.eodhd_client = DemoWebSocketClient(
                    on_tick=self._on_price_tick,
                    tick_interval=1.0
                )
            else:
                # Check market status first
                try:
                    fetcher = get_historical_fetcher()
                    market_status = fetcher.get_market_status()

                    if not market_status['is_open']:
                        logger.info("="*50)
                        logger.info(f"MARKET CLOSED: {market_status['message']}")
                        logger.info("Loading historical data for volatility modeling...")
                        logger.info("="*50)

                        # Load historical data
                        await self._load_historical_data(self.state.current_symbol)

                        # Broadcast initial state to any connected clients
                        await self._broadcast({
                            'type': 'init',
                            'data': self.state.get_full_status()
                        })

                        # Still try to connect to EODHD for when market opens
                        logger.info("Connecting to EODHD WebSocket (will receive data when market opens)...")
                    else:
                        logger.info("="*50)
                        logger.info("MARKET OPEN - Loading recent history then connecting live...")
                        logger.info("="*50)

                        # Load some historical context even when market is open
                        await self._load_historical_data(self.state.current_symbol)
                        self.state.data_mode = "live"  # Override to live mode

                except Exception as hist_error:
                    logger.warning(f"Could not load historical data: {hist_error}")
                    logger.info("Proceeding with live connection only...")

                logger.info("="*50)
                logger.info("CONNECTING TO EODHD WEBSOCKET")
                logger.info("="*50)
                api_key = load_api_key()
                logger.info(f"API key loaded: {api_key[:8]}...{api_key[-4:]}")
                self.eodhd_client = EODHDWebSocketClient(
                    api_key=api_key,
                    market_type=MarketType.US_TRADES,
                    on_tick=self._on_price_tick
                )

            await self.eodhd_client.connect()
            logger.info(f"Connected. Subscribing to {self.state.current_symbol}...")
            await self.eodhd_client.subscribe([self.state.current_symbol])

            if self.state.data_mode == "historical":
                logger.info("Listening for market data (will switch to LIVE when market opens)...")
            else:
                logger.info("Listening for LIVE market data from EODHD...")
                self.state.data_mode = "live"

            await self.eodhd_client.listen()

        except Exception as e:
            logger.error(f"EODHD client error: {e}")
            if not self.use_demo:
                # Do NOT fall back to demo mode - require explicit --demo flag
                logger.error("="*50)
                logger.error("EODHD connection failed!")
                logger.error("Check your API key in data/eodhdkey.txt")
                logger.error("Use --demo flag if you want simulated data.")
                logger.error("="*50)
                raise

    async def start(self):
        """Start the server."""
        if not AIOHTTP_AVAILABLE:
            raise ImportError("aiohttp required. Install with: pip install aiohttp")

        # Start EODHD client in background
        self.eodhd_task = asyncio.create_task(self._start_eodhd_client())

        # Start web server
        runner = web.AppRunner(self.app)
        await runner.setup()

        site = web.TCPSite(runner, self.host, self.port)
        await site.start()

        logger.info(f"Server running at http://{self.host}:{self.port}")
        logger.info("Press Ctrl+C to stop")

        # Keep running
        try:
            while True:
                await asyncio.sleep(3600)
        except asyncio.CancelledError:
            pass
        finally:
            if self.eodhd_client:
                await self.eodhd_client.disconnect()
            await runner.cleanup()

    def _get_embedded_html(self) -> str:
        """Return embedded HTML as fallback."""
        return """<!DOCTYPE html>
<html>
<head>
    <title>Spinor Volatility Trading</title>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }
        .container { max-width: 1400px; margin: 0 auto; }
        h1 { color: #38bdf8; }
        .card { background: #1e293b; border-radius: 8px; padding: 20px; margin-bottom: 20px; }
        .status { display: inline-block; padding: 4px 12px; border-radius: 9999px; font-size: 14px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Spinor Volatility Trading</h1>
        <div class="card">
            <p>Loading... Please ensure static/index.html exists or check console for errors.</p>
        </div>
    </div>
</body>
</html>"""


def run_server(host: str = "localhost", port: int = 8080, use_demo: bool = False):
    """Run the trading server."""
    server = SpinorTradingServer(host=host, port=port, use_demo=use_demo)
    asyncio.run(server.start())


if __name__ == '__main__':
    import sys
    use_demo = '--demo' in sys.argv
    run_server(use_demo=use_demo)
