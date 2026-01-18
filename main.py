"""
Spinor Volatility Trading Application

Main entry point for the web-based volatility trading app using:
- Spinors for market regime detection
- Ito-Wentzell framework for volatility modeling
- Wentzell boundary conditions for volatility bounds
- EODHD WebSocket API for real-time market data

Usage:
    python main.py [--demo] [--host HOST] [--port PORT]

Options:
    --demo      Use simulated data instead of live EODHD feed
    --host      Server host (default: localhost)
    --port      Server port (default: 8080)
"""

import sys
import argparse
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_dependencies():
    """Check that required packages are installed."""
    missing = []

    try:
        import numpy
    except ImportError:
        missing.append('numpy')

    try:
        import aiohttp
    except ImportError:
        missing.append('aiohttp')

    try:
        import websockets
    except ImportError:
        missing.append('websockets')

    if missing:
        logger.error(f"Missing required packages: {', '.join(missing)}")
        logger.error("Install them with: pip install " + ' '.join(missing))
        return False

    return True


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Spinor Volatility Trading Application'
    )
    parser.add_argument(
        '--demo',
        action='store_true',
        help='Use demo/simulated data instead of live EODHD feed'
    )
    parser.add_argument(
        '--host',
        type=str,
        default='localhost',
        help='Server host (default: localhost)'
    )
    parser.add_argument(
        '--port',
        type=int,
        default=8080,
        help='Server port (default: 8080)'
    )

    args = parser.parse_args()

    # Check dependencies
    if not check_dependencies():
        sys.exit(1)

    # Import server (after dependency check)
    from src.server import run_server

    # Print startup banner
    print("""
    +---------------------------------------------------------------+
    |                                                               |
    |   SPINOR                                                      |
    |                                                               |
    |   Volatility Trading with Ito-Wentzell Framework              |
    |                                                               |
    +---------------------------------------------------------------+
    """)

    if args.demo:
        print("    Mode: DEMO MODE (Simulated Data)")
        print("    WARNING: Using simulated data, NOT connected to EODHD")
    else:
        print("    Mode: LIVE MODE")
        print("    Data Source: EODHD WebSocket API (Real-time market data)")
        print("    API Key: data/eodhdkey.txt")

    print(f"    Server: http://{args.host}:{args.port}")
    print()
    print("    Open the URL above in your browser to access the trading UI.")
    print("    Press Ctrl+C to stop the server.")
    print()

    if not args.demo:
        print("    NOTE: US Market Hours: 9:30 AM - 4:00 PM ET (Mon-Fri)")
        print("          Extended Hours: 4:00 AM - 8:00 PM ET")
        print()

    # Run server
    try:
        run_server(
            host=args.host,
            port=args.port,
            use_demo=args.demo
        )
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
    except Exception as e:
        logger.error(f"Server error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
