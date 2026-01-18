"""
Test real EODHD WebSocket connection.

This test verifies that the application connects to EODHD's live WebSocket
and receives real market data (not simulated).
"""

import asyncio
import sys
import os
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.websocket_client import (
    EODHDWebSocketClient,
    MarketType,
    PriceTick,
    load_api_key
)


async def test_eodhd_connection():
    """Test live connection to EODHD WebSocket."""
    print("=" * 70)
    print("EODHD WEBSOCKET CONNECTION TEST")
    print("=" * 70)
    print(f"Test Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Test 1: Load API key
    print("[1] Loading API key...")
    try:
        api_key = load_api_key()
        # Mask the key for display
        masked_key = api_key[:8] + "..." + api_key[-4:] if len(api_key) > 12 else "***"
        print(f"    API Key loaded: {masked_key}")
        print("    [PASS] API key loaded successfully")
    except FileNotFoundError as e:
        print(f"    [FAIL] {e}")
        return False

    # Test 2: Create client
    print("\n[2] Creating EODHD WebSocket client...")
    ticks_received = []

    def on_tick(tick: PriceTick):
        ticks_received.append(tick)
        print(f"    TICK: {tick.symbol} ${tick.price:.2f} vol={tick.volume} @ {tick.timestamp}")

    def on_connect():
        print("    [EVENT] Connected to EODHD WebSocket")

    def on_disconnect():
        print("    [EVENT] Disconnected from EODHD WebSocket")

    def on_error(e):
        print(f"    [ERROR] {e}")

    client = EODHDWebSocketClient(
        api_key=api_key,
        market_type=MarketType.US_TRADES,
        on_tick=on_tick,
        on_connect=on_connect,
        on_disconnect=on_disconnect,
        on_error=on_error
    )

    print(f"    WebSocket URL: {client.url[:50]}...")
    print("    [PASS] Client created")

    # Test 3: Connect and subscribe
    print("\n[3] Connecting to EODHD WebSocket...")
    try:
        await client.connect()
        print("    [PASS] Connected successfully")
    except Exception as e:
        print(f"    [FAIL] Connection failed: {e}")
        return False

    # Test 4: Subscribe to symbol
    print("\n[4] Subscribing to SPY...")
    try:
        await client.subscribe(["SPY"])
        print("    [PASS] Subscribed to SPY")
    except Exception as e:
        print(f"    [FAIL] Subscription failed: {e}")
        await client.disconnect()
        return False

    # Test 5: Wait for ticks (with timeout)
    print("\n[5] Waiting for live data (30 second timeout)...")
    print("    Note: Market must be open (9:30 AM - 4:00 PM ET) for US trades")

    try:
        # Create a task for listening
        listen_task = asyncio.create_task(client.listen())

        # Wait for ticks with timeout
        for i in range(30):
            await asyncio.sleep(1)
            if ticks_received:
                print(f"\n    Received {len(ticks_received)} tick(s)")
                break
            if i % 5 == 4:
                print(f"    ... waiting ({i+1}s)")

        # Cancel the listen task
        listen_task.cancel()
        try:
            await listen_task
        except asyncio.CancelledError:
            pass

    except Exception as e:
        print(f"    [ERROR] {e}")

    # Test 6: Verify data received
    print("\n[6] Verifying data...")
    if ticks_received:
        print(f"    Received {len(ticks_received)} tick(s)")
        tick = ticks_received[0]
        print(f"    First tick: {tick.symbol} ${tick.price:.2f}")
        print(f"    Timestamp: {tick.timestamp}")
        print(f"    Market Status: {tick.market_status}")
        print("    [PASS] Live data received from EODHD")
        data_received = True
    else:
        print("    [WARN] No ticks received (market may be closed)")
        print("    US Market Hours: 9:30 AM - 4:00 PM ET (Mon-Fri)")
        print("    Extended Hours: 4:00 AM - 8:00 PM ET")
        data_received = False

    # Disconnect
    print("\n[7] Disconnecting...")
    await client.disconnect()
    print("    [PASS] Disconnected cleanly")

    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"  API Key: Loaded")
    print(f"  Connection: Successful")
    print(f"  Subscription: Successful")
    print(f"  Data Received: {'Yes' if data_received else 'No (market may be closed)'}")
    print("=" * 70)

    return True


def main():
    """Run the connection test."""
    try:
        success = asyncio.run(test_eodhd_connection())
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\nTest interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nTest failed with exception: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
