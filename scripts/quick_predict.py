# -*- coding: utf-8 -*-
"""
TSLA Quick Predictor - Fast and Simple
Usage: python quick_predict.py
"""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta

def get_tsla_prediction():
    """Quick prediction with support/resistance levels"""

    print("\n" + "="*60)
    print("TSLA QUICK PREDICTOR")
    print("="*60)

    # Get data
    print("\nFetching data...")
    ticker = yf.Ticker("TSLA")
    df = ticker.history(period="3mo")

    if df.empty:
        print("Error: Could not fetch data")
        return

    # Current info
    current = df['Close'].iloc[-1]
    prev = df['Close'].iloc[-2]
    change = current - prev
    change_pct = (change / prev) * 100

    print(f"\nCurrent Date: {df.index[-1].strftime('%Y-%m-%d')}")
    print(f"Current Price: ${current:.2f}")
    print(f"Change: ${change:+.2f} ({change_pct:+.2f}%)")

    # Calculate levels
    print("\n" + "="*60)
    print("SUPPORT & RESISTANCE LEVELS")
    print("="*60)

    recent_20 = df.tail(20)
    high = recent_20['High'].max()
    low = recent_20['Low'].min()
    close = current

    # Pivot points
    pivot = (high + low + close) / 3
    r1 = 2 * pivot - low
    r2 = pivot + (high - low)
    s1 = 2 * pivot - high
    s2 = pivot - (high - low)

    # Moving averages
    ma5 = df['Close'].tail(5).mean()
    ma10 = df['Close'].tail(10).mean()
    ma20 = df['Close'].tail(20).mean()
    ma50 = df['Close'].tail(50).mean()

    print(f"\nRESISTANCE = SELL TARGETS (price may fall here):")
    print(f"  R2: ${r2:.2f} - Strong resistance, big move if broken")
    print(f"  R1: ${r1:.2f} - First sell target")
    print(f"\nPIVOT (middle price): ${pivot:.2f}")
    print(f"\nSUPPORT = BUY TARGETS (price may bounce here):")
    print(f"  S1: ${s1:.2f} - First buy target")
    print(f"  S2: ${s2:.2f} - Strong support, big drop if broken")
    print(f"\nMoving Averages:")
    print(f"  MA5:  ${ma5:.2f}")
    print(f"  MA10: ${ma10:.2f}")
    print(f"  MA20: ${ma20:.2f}")
    print(f"  MA50: ${ma50:.2f}")

    # Simple prediction using momentum and MA
    print("\n" + "="*60)
    print("TOMORROW'S PREDICTION")
    print("="*60)

    # Method 1: Linear regression on last 10 days
    last_10 = df['Close'].tail(10).values
    x = np.arange(len(last_10))
    slope = np.polyfit(x, last_10, 1)[0]

    # Method 2: Exponential moving average
    ema = df['Close'].ewm(span=10).mean().iloc[-1]

    # Method 3: Momentum
    momentum = df['Close'].pct_change(5).iloc[-1]

    # Weighted prediction
    trend_pred = current + slope
    ema_pred = ema * 1.01 if current > ema else ema * 0.99
    momentum_pred = current * (1 + momentum * 0.3)

    predicted = (trend_pred * 0.4 + ema_pred * 0.3 + momentum_pred * 0.3)

    tomorrow_date = (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')
    pred_change = predicted - current
    pred_change_pct = (pred_change / current) * 100

    print(f"\nDate: {tomorrow_date}")
    print(f"Predicted Price: ${predicted:.2f}")
    print(f"Expected Change: ${pred_change:+.2f} ({pred_change_pct:+.2f}%)")

    # Trading signals
    print("\n" + "="*60)
    print("TRADING SIGNALS")
    print("="*60)

    signals = []

    # Trend analysis
    if current > ma5 > ma10 > ma20:
        signals.append("Strong uptrend (all MAs aligned)")
        trend = "BULLISH"
    elif current < ma5 < ma10 < ma20:
        signals.append("Strong downtrend (all MAs aligned)")
        trend = "BEARISH"
    elif current > ma20:
        signals.append("Above MA20 - bullish bias")
        trend = "BULLISH"
    else:
        signals.append("Below MA20 - bearish bias")
        trend = "BEARISH"

    # Price position
    if current < s1:
        signals.append("Below S1 - oversold, watch for bounce")
    elif current > r1:
        signals.append("Above R1 - strong, but watch for resistance")
    elif s1 < current < pivot:
        signals.append("Between S1 and Pivot - neutral/weak")
    elif pivot < current < r1:
        signals.append("Between Pivot and R1 - neutral/strong")

    # Prediction vs current
    if predicted > r1:
        signals.append(f"Expected to break R1 (${r1:.2f})")
        action = "BUY signal - breakout expected"
    elif predicted > pivot and current < pivot:
        signals.append(f"Expected to break pivot (${pivot:.2f})")
        action = "BUY signal - bullish reversal"
    elif predicted < s1:
        signals.append(f"May break S1 (${s1:.2f})")
        action = "SELL signal - bearish breakdown"
    elif predicted < pivot and current > pivot:
        signals.append(f"May fall below pivot (${pivot:.2f})")
        action = "SELL signal - bearish reversal"
    else:
        if abs(pred_change_pct) < 1:
            action = "HOLD - minimal movement expected"
        elif pred_change_pct > 0:
            action = "WEAK BUY - slight upside"
        else:
            action = "WEAK SELL - slight downside"

    print(f"\nTrend: {trend}")
    print(f"Action: {action}")
    print(f"\nKey Signals:")
    for i, sig in enumerate(signals, 1):
        print(f"  {i}. {sig}")

    # Key levels for trading
    print("\n" + "="*60)
    print("TRADING PLAN (KEY INFO!)")
    print("="*60)
    print(f"\nCurrent Price: ${current:.2f}")
    print(f"Tomorrow Expected: ${predicted:.2f}")
    print(f"\nIF YOU BUY:")
    print(f"  Entry: ${current:.2f}")
    print(f"  Stop Loss: ${s1:.2f} (sell here to limit loss)")
    print(f"  Take Profit 1: ${r1:.2f} (sell some here)")
    print(f"  Take Profit 2: ${r2:.2f} (sell rest here, big gain)")

    # Risk/Reward
    risk = current - s1
    reward = r1 - current
    if risk > 0:
        rr_ratio = reward / risk
        print(f"\nRisk/Reward: {rr_ratio:.2f}:1")
        print(f"  (Risk ${risk:.2f} to make ${reward:.2f})")
        if rr_ratio >= 2:
            print("  Rating: EXCELLENT - Can make 2x+ what you risk")
        elif rr_ratio >= 1:
            print("  Rating: GOOD - Can make more than you risk")
        else:
            print("  Rating: POOR - Risk more than reward, wait")

    print("\n" + "="*60)
    print("DISCLAIMER: For educational purposes only. Not financial advice.")
    print("="*60 + "\n")

if __name__ == "__main__":
    try:
        get_tsla_prediction()
    except Exception as e:
        print(f"\nError: {e}")
        print("Please check your internet connection and try again.")
