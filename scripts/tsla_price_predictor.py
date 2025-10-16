# -*- coding: utf-8 -*-
"""
TSLA Price Predictor
Predicts tomorrow's price with support/resistance levels
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import yfinance as yf
from datetime import datetime, timedelta


# ======================== CONFIG ========================
class Config:
    ticker = "TSLA"
    period = "1y"  # Shorter period for more recent data
    train_days = 60  # Use last 60 days for features
    seed = 42


# ======================== TECHNICAL LEVELS ========================
def calculate_support_resistance(df, window=20):
    """Calculate support and resistance levels using pivot points and moving averages"""
    recent = df.tail(window)

    # Classic pivot points
    high = recent['High'].max()
    low = recent['Low'].min()
    close = df['Close'].iloc[-1]
    pivot = (high + low + close) / 3

    # Resistance levels
    r1 = 2 * pivot - low
    r2 = pivot + (high - low)
    r3 = high + 2 * (pivot - low)

    # Support levels
    s1 = 2 * pivot - high
    s2 = pivot - (high - low)
    s3 = low - 2 * (high - pivot)

    # Volume-weighted levels
    recent_prices = recent['Close'].values
    recent_volume = recent['Volume'].values
    vwap = np.average(recent_prices, weights=recent_volume)

    # Key moving averages as support/resistance
    ma20 = df['Close'].tail(20).mean()
    ma50 = df['Close'].tail(50).mean() if len(df) >= 50 else ma20

    return {
        'pivot': pivot,
        'resistance_1': r1,
        'resistance_2': r2,
        'resistance_3': r3,
        'support_1': s1,
        'support_2': s2,
        'support_3': s3,
        'vwap': vwap,
        'ma20': ma20,
        'ma50': ma50,
        'current_price': close,
        'recent_high': high,
        'recent_low': low
    }


# ======================== FEATURE ENGINEERING ========================
def create_features(df):
    """Create features for regression model"""
    df = df.copy()

    # Price features
    df['returns'] = df['Close'].pct_change()
    df['log_returns'] = np.log(df['Close'] / df['Close'].shift(1))

    # Moving averages
    for period in [5, 10, 20, 50]:
        df[f'ma_{period}'] = df['Close'].rolling(period).mean()
        df[f'ma_{period}_ratio'] = df['Close'] / df[f'ma_{period}']

    # Volatility
    df['volatility_10'] = df['returns'].rolling(10).std()
    df['volatility_20'] = df['returns'].rolling(20).std()

    # High-Low range
    df['hl_ratio'] = df['High'] / df['Low']
    df['hl_range'] = (df['High'] - df['Low']) / df['Close']

    # Volume features
    df['volume_ma'] = df['Volume'].rolling(20).mean()
    df['volume_ratio'] = df['Volume'] / df['volume_ma']

    # RSI
    delta = df['Close'].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df['rsi'] = 100 - 100 / (1 + rs)

    # MACD
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()

    # Bollinger Bands
    bb_ma = df['Close'].rolling(20).mean()
    bb_std = df['Close'].rolling(20).std()
    df['bb_upper'] = bb_ma + 2 * bb_std
    df['bb_lower'] = bb_ma - 2 * bb_std
    df['bb_position'] = (df['Close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])

    # Momentum
    df['momentum_5'] = df['Close'].pct_change(5)
    df['momentum_10'] = df['Close'].pct_change(10)

    # Lag features
    for lag in [1, 2, 3, 5, 10]:
        df[f'close_lag_{lag}'] = df['Close'].shift(lag)
        df[f'return_lag_{lag}'] = df['returns'].shift(lag)

    # Target: next day's close price
    df['target'] = df['Close'].shift(-1)

    return df.dropna()


# ======================== MODEL ========================
def train_price_model(df, cfg):
    """Train regression model to predict next day's price"""
    feature_cols = [col for col in df.columns if col not in
                    ['Open', 'High', 'Low', 'Close', 'Volume', 'target', 'returns', 'log_returns']]

    X = df[feature_cols]
    y = df['target']

    # Use recent data for training
    train_size = int(len(X) * 0.85)
    X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
    y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train ensemble of regressors
    gb = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        random_state=cfg.seed
    )
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=cfg.seed
    )

    print("Training models...")
    gb.fit(X_train_scaled, y_train)
    rf.fit(X_train_scaled, y_train)

    # Evaluate
    gb_pred = gb.predict(X_test_scaled)
    rf_pred = rf.predict(X_test_scaled)
    ensemble_pred = (gb_pred + rf_pred) / 2

    mae = mean_absolute_error(y_test, ensemble_pred)
    rmse = np.sqrt(mean_squared_error(y_test, ensemble_pred))
    r2 = r2_score(y_test, ensemble_pred)
    mape = np.mean(np.abs((y_test - ensemble_pred) / y_test)) * 100

    print(f"\nModel Performance (Test Set):")
    print(f"  MAE: ${mae:.2f}")
    print(f"  RMSE: ${rmse:.2f}")
    print(f"  R²: {r2:.4f}")
    print(f"  MAPE: {mape:.2f}%")

    return gb, rf, scaler, feature_cols


# ======================== PREDICTION ========================
def predict_tomorrow(df, gb_model, rf_model, scaler, feature_cols):
    """Predict tomorrow's price"""
    latest_features = df[feature_cols].iloc[-1:].values
    latest_scaled = scaler.transform(latest_features)

    gb_pred = gb_model.predict(latest_scaled)[0]
    rf_pred = rf_model.predict(latest_scaled)[0]
    ensemble_pred = (gb_pred + rf_pred) / 2

    # Calculate prediction confidence interval (using ensemble std)
    predictions = [gb_pred, rf_pred]
    pred_std = np.std(predictions)
    confidence_lower = ensemble_pred - 1.96 * pred_std
    confidence_upper = ensemble_pred + 1.96 * pred_std

    return {
        'predicted_price': ensemble_pred,
        'gb_prediction': gb_pred,
        'rf_prediction': rf_pred,
        'confidence_lower': confidence_lower,
        'confidence_upper': confidence_upper,
        'prediction_std': pred_std
    }


# ======================== TRADING SIGNALS ========================
def generate_signals(current_price, predicted_price, levels):
    """Generate trading signals based on prediction and support/resistance"""
    price_change = predicted_price - current_price
    price_change_pct = (price_change / current_price) * 100

    signals = []

    # Determine trend
    if predicted_price > current_price:
        trend = "BULLISH (UP)"
        if predicted_price > levels['resistance_1']:
            signals.append(f"Strong breakout expected above R1 (${levels['resistance_1']:.2f})")
        elif predicted_price > levels['pivot']:
            signals.append(f"Price expected to break pivot (${levels['pivot']:.2f})")
    else:
        trend = "BEARISH (DOWN)"
        if predicted_price < levels['support_1']:
            signals.append(f"May break below S1 (${levels['support_1']:.2f})")
        elif predicted_price < levels['pivot']:
            signals.append(f"Price may fall below pivot (${levels['pivot']:.2f})")

    # Key levels to watch
    if current_price < levels['ma20'] and predicted_price > levels['ma20']:
        signals.append(f"Expected to cross above MA20 (${levels['ma20']:.2f}) - bullish signal")
    elif current_price > levels['ma20'] and predicted_price < levels['ma20']:
        signals.append(f"May cross below MA20 (${levels['ma20']:.2f}) - bearish signal")

    # Action recommendation
    if abs(price_change_pct) < 1:
        action = "HOLD - Minimal movement expected"
    elif price_change_pct > 2:
        action = "CONSIDER BUY - Strong upside expected"
    elif price_change_pct > 0:
        action = "CAUTIOUS BUY - Moderate upside expected"
    elif price_change_pct < -2:
        action = "CONSIDER SELL - Strong downside expected"
    else:
        action = "CAUTIOUS SELL - Moderate downside expected"

    return {
        'trend': trend,
        'action': action,
        'price_change': price_change,
        'price_change_pct': price_change_pct,
        'signals': signals
    }


# ======================== VISUALIZATION ========================
def plot_prediction(df, prediction, levels):
    """Visualize price prediction with support/resistance levels"""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Recent price chart
    recent_data = df.tail(30)
    axes[0].plot(recent_data.index, recent_data['Close'], 'b-', linewidth=2, label='Historical Price')

    # Add prediction point
    tomorrow = recent_data.index[-1] + timedelta(days=1)
    axes[0].plot([recent_data.index[-1], tomorrow],
                 [recent_data['Close'].iloc[-1], prediction['predicted_price']],
                 'r--', linewidth=2, label='Prediction')
    axes[0].scatter(tomorrow, prediction['predicted_price'],
                   color='red', s=100, zorder=5, label='Tomorrow Prediction')

    # Confidence interval
    axes[0].fill_between([tomorrow], [prediction['confidence_lower']],
                         [prediction['confidence_upper']], alpha=0.3, color='red')

    # Support/Resistance levels
    axes[0].axhline(y=levels['resistance_2'], color='r', linestyle=':', alpha=0.5, label='R2')
    axes[0].axhline(y=levels['resistance_1'], color='r', linestyle='--', alpha=0.7, label='R1')
    axes[0].axhline(y=levels['pivot'], color='purple', linestyle='-', linewidth=2, label='Pivot')
    axes[0].axhline(y=levels['support_1'], color='g', linestyle='--', alpha=0.7, label='S1')
    axes[0].axhline(y=levels['support_2'], color='g', linestyle=':', alpha=0.5, label='S2')
    axes[0].axhline(y=levels['ma20'], color='orange', linestyle='-.', alpha=0.7, label='MA20')

    axes[0].set_title('TSLA Price Prediction with Support/Resistance Levels', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Price ($)')
    axes[0].legend(loc='best')
    axes[0].grid(True, alpha=0.3)

    # Volume
    axes[1].bar(recent_data.index, recent_data['Volume'], alpha=0.5, color='blue')
    axes[1].set_title('Volume', fontsize=12)
    axes[1].set_ylabel('Volume')
    axes[1].set_xlabel('Date')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# ======================== MAIN ========================
def main():
    cfg = Config()

    print("="*70)
    print(f"TSLA STOCK PRICE PREDICTOR - {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("="*70)

    # Load data
    print(f"\nLoading {cfg.ticker} data...")
    df = yf.download(cfg.ticker, period=cfg.period, auto_adjust=True)

    # Handle MultiIndex
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    print(f"Data loaded: {len(df)} days")

    # Create features
    print("\nCalculating technical indicators...")
    df_features = create_features(df)
    print(f"Features created: {len(df_features.columns)} features")

    # Train model
    gb_model, rf_model, scaler, feature_cols = train_price_model(df_features, cfg)

    # Calculate support/resistance levels
    print("\n" + "="*70)
    print("TECHNICAL LEVELS")
    print("="*70)
    levels = calculate_support_resistance(df)

    print(f"\nCurrent Price: ${levels['current_price']:.2f}")
    print(f"Recent High: ${levels['recent_high']:.2f}")
    print(f"Recent Low: ${levels['recent_low']:.2f}")
    print(f"\nResistance Levels:")
    print(f"  R3: ${levels['resistance_3']:.2f}")
    print(f"  R2: ${levels['resistance_2']:.2f}")
    print(f"  R1: ${levels['resistance_1']:.2f} <-- Key resistance")
    print(f"\nPivot Point: ${levels['pivot']:.2f}")
    print(f"\nSupport Levels:")
    print(f"  S1: ${levels['support_1']:.2f} <-- Key support")
    print(f"  S2: ${levels['support_2']:.2f}")
    print(f"  S3: ${levels['support_3']:.2f}")
    print(f"\nMoving Averages:")
    print(f"  MA20: ${levels['ma20']:.2f}")
    print(f"  MA50: ${levels['ma50']:.2f}")
    print(f"  VWAP: ${levels['vwap']:.2f}")

    # Predict tomorrow
    print("\n" + "="*70)
    print("TOMORROW'S PREDICTION")
    print("="*70)
    prediction = predict_tomorrow(df_features, gb_model, rf_model, scaler, feature_cols)

    tomorrow_date = (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')
    print(f"\nDate: {tomorrow_date}")
    print(f"Predicted Close: ${prediction['predicted_price']:.2f}")
    print(f"  GB Model: ${prediction['gb_prediction']:.2f}")
    print(f"  RF Model: ${prediction['rf_prediction']:.2f}")
    print(f"  95% Confidence Interval: ${prediction['confidence_lower']:.2f} - ${prediction['confidence_upper']:.2f}")

    # Generate trading signals
    print("\n" + "="*70)
    print("TRADING ANALYSIS")
    print("="*70)
    signals = generate_signals(levels['current_price'], prediction['predicted_price'], levels)

    print(f"\nTrend: {signals['trend']}")
    print(f"Price Change: ${signals['price_change']:.2f} ({signals['price_change_pct']:+.2f}%)")
    print(f"\nRecommendation: {signals['action']}")

    if signals['signals']:
        print("\nKey Signals:")
        for i, signal in enumerate(signals['signals'], 1):
            print(f"  {i}. {signal}")

    # Key trading levels for tomorrow
    print("\n" + "="*70)
    print("KEY LEVELS TO WATCH TOMORROW")
    print("="*70)
    print(f"Target Price: ${prediction['predicted_price']:.2f}")
    print(f"Stop Loss (below): ${levels['support_1']:.2f}")
    print(f"Take Profit (above): ${levels['resistance_1']:.2f}")

    # Visualize
    print("\nGenerating chart...")
    plot_prediction(df, prediction, levels)

    return prediction, levels, signals


if __name__ == "__main__":
    main()
