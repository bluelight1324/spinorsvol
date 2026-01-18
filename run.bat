@echo off
echo Starting Spinor Volatility Trading Application...
echo.

REM Check if running in demo mode
if "%1"=="--demo" (
    echo Running in DEMO mode (simulated data)
    python main.py --demo
) else (
    echo Running in LIVE mode (EODHD WebSocket)
    echo Make sure data\eodhdkey.txt contains your API key
    python main.py
)

pause
