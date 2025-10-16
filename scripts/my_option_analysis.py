# -*- coding: utf-8 -*-
"""
Your TSLA Option Analysis
450 Call expiring 10/17
"""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime
from scipy.stats import norm

def black_scholes_call(S, K, T, r, sigma):
    """Calculate Black-Scholes call option price"""
    if T <= 0:
        return max(S - K, 0)
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    call_price = S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    return call_price

def calculate_greeks(S, K, T, r, sigma):
    """Calculate option Greeks"""
    if T <= 0:
        return {'delta': 1 if S > K else 0, 'gamma': 0, 'theta': 0, 'vega': 0}

    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)

    delta = norm.cdf(d1)
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
             - r * K * np.exp(-r*T) * norm.cdf(d2)) / 365
    vega = S * norm.pdf(d1) * np.sqrt(T) / 100

    return {'delta': delta, 'gamma': gamma, 'theta': theta, 'vega': vega}

print("="*70)
print("YOUR TSLA OPTION ANALYSIS")
print("="*70)

# Your option details
STRIKE = 450
PREMIUM = 2.57
CONTRACTS = 4
EXPIRY_DATE = datetime(2024, 10, 17)

# Calculate days to expiration
today = datetime.now()
days_to_expiry = (EXPIRY_DATE - today).days

print(f"\nYour Position:")
print(f"  Type: CALL")
print(f"  Strike: ${STRIKE}")
print(f"  Premium Paid: ${PREMIUM}")
print(f"  Contracts: {CONTRACTS}")
print(f"  Expiration: {EXPIRY_DATE.strftime('%Y-%m-%d')} ({days_to_expiry} days)")
print(f"  Total Investment: ${PREMIUM * 100 * CONTRACTS:.2f}")

# Get current stock price
print(f"\nFetching TSLA data...")
ticker = yf.Ticker("TSLA")
df = ticker.history(period="3mo")
current_price = df['Close'].iloc[-1]

# Calculate historical volatility
returns = df['Close'].pct_change().dropna()
hist_vol = returns.std() * np.sqrt(252)

# Predict tomorrow's price
last_10 = df['Close'].tail(10).values
x = np.arange(len(last_10))
slope = np.polyfit(x, last_10, 1)[0]
predicted_price = current_price + slope

print(f"\nStock Info:")
print(f"  Current Price: ${current_price:.2f}")
print(f"  Tomorrow Prediction: ${predicted_price:.2f}")
print(f"  Historical Vol: {hist_vol*100:.1f}%")

# Calculate option values
T = days_to_expiry / 365.0
r = 0.05
iv = hist_vol

current_option_value = black_scholes_call(current_price, STRIKE, T, r, iv)
greeks = calculate_greeks(current_price, STRIKE, T, r, iv)

print("\n" + "="*70)
print("CURRENT POSITION VALUE")
print("="*70)

current_total_value = current_option_value * 100 * CONTRACTS
total_cost = PREMIUM * 100 * CONTRACTS
current_pl = current_total_value - total_cost

print(f"\nCurrent Option Price: ${current_option_value:.2f}")
print(f"Current Total Value: ${current_total_value:.2f}")
print(f"Your Cost Basis: ${total_cost:.2f}")
print(f"Current P/L: ${current_pl:+.2f} ({(current_pl/total_cost)*100:+.1f}%)")

if current_pl > 0:
    print("Status: IN PROFIT")
else:
    print("Status: AT LOSS")

# Greeks
print(f"\nGreeks (per contract):")
print(f"  Delta: {greeks['delta']:.3f} (${greeks['delta']*100:.2f} per $1 stock move)")
print(f"  Theta: ${greeks['theta']:.2f}/day (${greeks['theta']*100*CONTRACTS:.2f}/day total)")
print(f"  Gamma: {greeks['gamma']:.4f}")
print(f"  Vega: ${greeks['vega']:.2f} per 1% IV change")

# Tomorrow's prediction
print("\n" + "="*70)
print("TOMORROW'S PREDICTION")
print("="*70)

T_tomorrow = (days_to_expiry - 1) / 365.0

if T_tomorrow > 0:
    tomorrow_option_value = black_scholes_call(predicted_price, STRIKE, T_tomorrow, r, iv)
    tomorrow_total_value = tomorrow_option_value * 100 * CONTRACTS
    tomorrow_pl = tomorrow_total_value - total_cost

    expected_change = tomorrow_total_value - current_total_value

    print(f"\nStock: ${current_price:.2f} -> ${predicted_price:.2f}")
    print(f"Option: ${current_option_value:.2f} -> ${tomorrow_option_value:.2f}")
    print(f"Total Value: ${current_total_value:.2f} -> ${tomorrow_total_value:.2f}")
    print(f"Expected Change: ${expected_change:+.2f}")
    print(f"Tomorrow P/L: ${tomorrow_pl:+.2f}")

    # Breakdown
    stock_effect = greeks['delta'] * (predicted_price - current_price) * 100 * CONTRACTS
    theta_effect = greeks['theta'] * 100 * CONTRACTS
    print(f"\nBreakdown:")
    print(f"  From stock movement: ${stock_effect:+.2f}")
    print(f"  From time decay: ${theta_effect:+.2f}")
    print(f"  Net effect: ${stock_effect + theta_effect:+.2f}")
else:
    print("\nOption expires tomorrow or today!")

# Scenarios
print("\n" + "="*70)
print("WHAT IF SCENARIOS (at expiration)")
print("="*70)

scenarios = [
    ("Stock drops -5%", current_price * 0.95),
    ("Stock drops -2%", current_price * 0.98),
    ("Stock stays flat", current_price),
    ("Stock rises +2%", current_price * 1.02),
    ("Stock rises +5%", current_price * 1.05),
    ("Stock rises +10%", current_price * 1.10),
]

print(f"\n{'Scenario':<20} {'Stock Price':<12} {'Option Value':<15} {'Total P/L':<15}")
print("-" * 70)

for scenario_name, scenario_price in scenarios:
    # At expiration, option value is intrinsic value only
    intrinsic_value = max(scenario_price - STRIKE, 0)
    total_value = intrinsic_value * 100 * CONTRACTS
    pl = total_value - total_cost

    print(f"{scenario_name:<20} ${scenario_price:<11.2f} ${intrinsic_value:<14.2f} ${pl:+14.2f}")

# Break-even
print("\n" + "="*70)
print("BREAK-EVEN ANALYSIS")
print("="*70)

breakeven_price = STRIKE + PREMIUM
print(f"\nBreak-even Price: ${breakeven_price:.2f}")
print(f"Current Price: ${current_price:.2f}")

if current_price < breakeven_price:
    needed = breakeven_price - current_price
    needed_pct = (needed / current_price) * 100
    print(f"Need to rise: ${needed:.2f} (+{needed_pct:.1f}%)")
else:
    profit_zone = current_price - breakeven_price
    print(f"Already ${profit_zone:.2f} above break-even!")

# Probability analysis
print("\n" + "="*70)
print("PROBABILITY ANALYSIS")
print("="*70)

# Simple probability based on current price vs strike
if current_price > STRIKE:
    print(f"\nStatus: IN THE MONEY (ITM)")
    print(f"Intrinsic Value: ${current_price - STRIKE:.2f}")
    print(f"Time Value: ${current_option_value - (current_price - STRIKE):.2f}")
    itm_amount = current_price - STRIKE
    print(f"Currently ${itm_amount:.2f} in the money")
elif current_price > STRIKE * 0.95:
    print(f"\nStatus: NEAR THE MONEY")
    print(f"Need ${STRIKE - current_price:.2f} to reach strike")
    print(f"That's {((STRIKE - current_price)/current_price)*100:.1f}% move")
else:
    print(f"\nStatus: OUT OF THE MONEY (OTM)")
    print(f"Need ${STRIKE - current_price:.2f} to reach strike")
    print(f"That's {((STRIKE - current_price)/current_price)*100:.1f}% move")

# Risk metrics
print("\n" + "="*70)
print("RISK METRICS")
print("="*70)

max_loss = total_cost
print(f"\nMax Loss: ${max_loss:.2f} (100% of investment)")
print(f"Max Gain: UNLIMITED")
print(f"Days until expiration: {days_to_expiry}")

daily_theta_loss = abs(greeks['theta'] * 100 * CONTRACTS)
print(f"Daily time decay: ${daily_theta_loss:.2f}")
print(f"Total theta risk to expiry: ${daily_theta_loss * days_to_expiry:.2f}")

# Recommendation
print("\n" + "="*70)
print("RECOMMENDATION")
print("="*70)

if days_to_expiry <= 2:
    print("\n!!! URGENT: Expires in 2 days or less!")
    print("Time decay is VERY HIGH")

if current_price >= breakeven_price:
    print("\nPROFITABLE POSITION")
    if current_price > STRIKE * 1.05:
        print("Recommendation: TAKE PROFIT - deep ITM, lock in gains")
    else:
        print("Recommendation: HOLD or TAKE PARTIAL PROFIT")
elif current_price >= STRIKE:
    print("\nBREAKEVEN ZONE")
    print("Recommendation: MONITOR CLOSELY, consider selling if no upside expected")
else:
    print("\nLOSING POSITION")
    if days_to_expiry < 5:
        print("Recommendation: CONSIDER CUTTING LOSS - little time left")
    elif predicted_price > STRIKE:
        print("Recommendation: HOLD - prediction shows potential to reach strike")
    else:
        print("Recommendation: HIGH RISK - evaluate if you still believe in upside")

# Final summary
print("\n" + "="*70)
print("SUMMARY")
print("="*70)

print(f"\nTo make money at expiration:")
print(f"  Stock must be above: ${breakeven_price:.2f}")
print(f"  Current distance: ${current_price - breakeven_price:+.2f}")

if current_pl > 0:
    print(f"\nIf you sell NOW, you profit: ${current_pl:.2f}")
else:
    print(f"\nIf you sell NOW, you lose: ${abs(current_pl):.2f}")

print(f"\nEvery day, time decay costs you: ${daily_theta_loss:.2f}")

print("\n" + "="*70)
print("DISCLAIMER: For educational purposes only. Not financial advice.")
print("="*70 + "\n")
