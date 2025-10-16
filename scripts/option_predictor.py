# -*- coding: utf-8 -*-
"""
TSLA Option Predictor
Analyzes options and predicts profitability
"""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from scipy.stats import norm

def black_scholes_call(S, K, T, r, sigma):
    """Calculate Black-Scholes call option price"""
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    call_price = S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    return call_price

def black_scholes_put(S, K, T, r, sigma):
    """Calculate Black-Scholes put option price"""
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    put_price = K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)
    return put_price

def calculate_greeks(S, K, T, r, sigma, option_type='call'):
    """Calculate option Greeks"""
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)

    # Delta
    if option_type == 'call':
        delta = norm.cdf(d1)
    else:
        delta = norm.cdf(d1) - 1

    # Gamma
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))

    # Theta (per day)
    if option_type == 'call':
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
                 - r * K * np.exp(-r*T) * norm.cdf(d2)) / 365
    else:
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
                 + r * K * np.exp(-r*T) * norm.cdf(-d2)) / 365

    # Vega (per 1% change in IV)
    vega = S * norm.pdf(d1) * np.sqrt(T) / 100

    return {
        'delta': delta,
        'gamma': gamma,
        'theta': theta,
        'vega': vega
    }

def predict_stock_price(ticker, days_ahead=1):
    """Quick stock price prediction"""
    stock = yf.Ticker(ticker)
    df = stock.history(period="3mo")

    current = df['Close'].iloc[-1]

    # Simple prediction using momentum
    last_10 = df['Close'].tail(10).values
    x = np.arange(len(last_10))
    slope = np.polyfit(x, last_10, 1)[0]

    predicted = current + slope * days_ahead

    # Calculate volatility
    returns = df['Close'].pct_change().dropna()
    volatility = returns.std() * np.sqrt(252)  # Annualized

    return current, predicted, volatility

def analyze_option():
    """Main option analysis function"""
    print("\n" + "="*70)
    print("TSLA OPTION ANALYZER")
    print("="*70)

    # Get stock data
    ticker = "TSLA"
    print(f"\nFetching {ticker} data...")

    try:
        current_price, predicted_price, hist_vol = predict_stock_price(ticker)

        print(f"\nStock Info:")
        print(f"  Current Price: ${current_price:.2f}")
        print(f"  Tomorrow Prediction: ${predicted_price:.2f}")
        print(f"  Historical Volatility: {hist_vol*100:.1f}%")

    except Exception as e:
        print(f"Error fetching data: {e}")
        # Use defaults for demo
        current_price = 435.0
        predicted_price = 435.0
        hist_vol = 0.50

    print("\n" + "="*70)
    print("YOUR OPTION DETAILS")
    print("="*70)

    # Get user input
    print("\nPlease enter your option details:")

    option_type = input("Option Type (call/put) [default: call]: ").lower() or "call"

    strike_input = input(f"Strike Price [default: {current_price:.0f}]: ")
    strike = float(strike_input) if strike_input else current_price

    days_input = input("Days to Expiration [default: 30]: ")
    days = int(days_input) if days_input else 30

    premium_input = input("Premium Paid (per share) [optional]: ")
    premium = float(premium_input) if premium_input else None

    iv_input = input(f"Implied Volatility (%) [default: {hist_vol*100:.0f}]: ")
    iv = float(iv_input)/100 if iv_input else hist_vol

    contracts_input = input("Number of Contracts [default: 1]: ")
    contracts = int(contracts_input) if contracts_input else 1

    # Calculate
    print("\n" + "="*70)
    print("OPTION ANALYSIS")
    print("="*70)

    T = days / 365.0  # Time to expiration in years
    r = 0.05  # Risk-free rate

    # Current option price
    if option_type == 'call':
        current_option_price = black_scholes_call(current_price, strike, T, r, iv)
    else:
        current_option_price = black_scholes_put(current_price, strike, T, r, iv)

    print(f"\nCurrent Theoretical Price: ${current_option_price:.2f}")

    if premium:
        print(f"Your Purchase Price: ${premium:.2f}")
        if current_option_price > premium:
            print(f"Current P/L: ${(current_option_price - premium)*100*contracts:.2f} (profit)")
        else:
            print(f"Current P/L: ${(current_option_price - premium)*100*contracts:.2f} (loss)")

    # Greeks
    greeks = calculate_greeks(current_price, strike, T, r, iv, option_type)

    print(f"\nGreeks:")
    print(f"  Delta: {greeks['delta']:.4f} (${greeks['delta']:.2f} per $1 stock move)")
    print(f"  Gamma: {greeks['gamma']:.4f} (delta change per $1 stock move)")
    print(f"  Theta: ${greeks['theta']:.2f} (daily time decay)")
    print(f"  Vega: ${greeks['vega']:.2f} (per 1% IV change)")

    # Predict tomorrow
    print("\n" + "="*70)
    print("TOMORROW'S PREDICTION")
    print("="*70)

    T_tomorrow = (days - 1) / 365.0

    if T_tomorrow > 0:
        if option_type == 'call':
            tomorrow_price = black_scholes_call(predicted_price, strike, T_tomorrow, r, iv)
        else:
            tomorrow_price = black_scholes_put(predicted_price, strike, T_tomorrow, r, iv)

        price_change = tomorrow_price - current_option_price
        pct_change = (price_change / current_option_price) * 100

        print(f"\nStock Movement: ${current_price:.2f} -> ${predicted_price:.2f}")
        print(f"Option Price: ${current_option_price:.2f} -> ${tomorrow_price:.2f}")
        print(f"Expected Change: ${price_change:.2f} ({pct_change:+.1f}%)")

        if premium:
            tomorrow_pl = (tomorrow_price - premium) * 100 * contracts
            print(f"Expected P/L: ${tomorrow_pl:.2f}")

        # Expected daily P/L breakdown
        print(f"\nP/L Breakdown:")
        stock_effect = greeks['delta'] * (predicted_price - current_price)
        print(f"  From stock move: ${stock_effect:.2f}")
        print(f"  From time decay: ${greeks['theta']:.2f}")
        print(f"  Total expected: ${stock_effect + greeks['theta']:.2f}")
    else:
        print("\nOption expires today!")

    # Scenarios
    print("\n" + "="*70)
    print("PRICE SCENARIOS")
    print("="*70)

    scenarios = [
        ("Strong Down", current_price * 0.95),
        ("Down", current_price * 0.98),
        ("Flat", current_price),
        ("Up", current_price * 1.02),
        ("Strong Up", current_price * 1.05)
    ]

    print(f"\n{'Scenario':<15} {'Stock Price':<12} {'Option Price':<12} {'P/L':<15}")
    print("-" * 70)

    for scenario_name, scenario_price in scenarios:
        if T_tomorrow > 0:
            if option_type == 'call':
                scenario_option = black_scholes_call(scenario_price, strike, T_tomorrow, r, iv)
            else:
                scenario_option = black_scholes_put(scenario_price, strike, T_tomorrow, r, iv)

            if premium:
                scenario_pl = (scenario_option - premium) * 100 * contracts
                pl_str = f"${scenario_pl:+.2f}"
            else:
                scenario_change = scenario_option - current_option_price
                pl_str = f"${scenario_change:+.2f}"

            print(f"{scenario_name:<15} ${scenario_price:<11.2f} ${scenario_option:<11.2f} {pl_str:<15}")

    # Break-even analysis
    print("\n" + "="*70)
    print("BREAK-EVEN ANALYSIS")
    print("="*70)

    if premium:
        if option_type == 'call':
            breakeven = strike + premium
            print(f"\nBreak-even Price: ${breakeven:.2f}")
            print(f"Stock needs to rise to ${breakeven:.2f} (from ${current_price:.2f})")
            needed_move = ((breakeven - current_price) / current_price) * 100
            print(f"Required move: +{needed_move:.1f}%")
        else:
            breakeven = strike - premium
            print(f"\nBreak-even Price: ${breakeven:.2f}")
            print(f"Stock needs to fall to ${breakeven:.2f} (from ${current_price:.2f})")
            needed_move = ((current_price - breakeven) / current_price) * 100
            print(f"Required move: -{needed_move:.1f}%")

    # Risk assessment
    print("\n" + "="*70)
    print("RISK ASSESSMENT")
    print("="*70)

    if premium:
        max_loss = premium * 100 * contracts
        print(f"\nMax Loss: ${max_loss:.2f} (premium paid)")

        if option_type == 'call':
            print(f"Max Gain: UNLIMITED")
            if predicted_price > strike:
                prob_itm = "HIGH"
            elif predicted_price > strike * 0.95:
                prob_itm = "MEDIUM"
            else:
                prob_itm = "LOW"
        else:
            max_gain = (strike - premium) * 100 * contracts
            print(f"Max Gain: ${max_gain:.2f}")
            if predicted_price < strike:
                prob_itm = "HIGH"
            elif predicted_price < strike * 1.05:
                prob_itm = "MEDIUM"
            else:
                prob_itm = "LOW"

        print(f"Probability of Profit: {prob_itm}")
        print(f"Time Decay: ${abs(greeks['theta'] * 100 * contracts):.2f} per day")
        print(f"Days until expiration: {days}")
        total_theta_risk = abs(greeks['theta'] * 100 * contracts * days)
        print(f"Total time decay risk: ${total_theta_risk:.2f}")

    # Recommendation
    print("\n" + "="*70)
    print("RECOMMENDATION")
    print("="*70)

    if days < 7:
        print("\nWARNING: Very close to expiration - high risk!")

    if option_type == 'call':
        if predicted_price > strike * 1.02:
            print("\nOutlook: BULLISH - Stock likely to rise")
            print("Recommendation: HOLD or BUY more calls")
        elif predicted_price > strike:
            print("\nOutlook: NEUTRAL/BULLISH")
            print("Recommendation: HOLD, monitor closely")
        else:
            print("\nOutlook: BEARISH - Stock may not reach strike")
            print("Recommendation: Consider SELLING if profitable")
    else:
        if predicted_price < strike * 0.98:
            print("\nOutlook: BEARISH - Stock likely to fall")
            print("Recommendation: HOLD or BUY more puts")
        elif predicted_price < strike:
            print("\nOutlook: NEUTRAL/BEARISH")
            print("Recommendation: HOLD, monitor closely")
        else:
            print("\nOutlook: BULLISH - Stock may not fall to strike")
            print("Recommendation: Consider SELLING if profitable")

    print("\n" + "="*70)
    print("DISCLAIMER: For educational purposes only. Not financial advice.")
    print("="*70 + "\n")

if __name__ == "__main__":
    try:
        analyze_option()
    except KeyboardInterrupt:
        print("\n\nAnalysis cancelled.")
    except Exception as e:
        print(f"\nError: {e}")
