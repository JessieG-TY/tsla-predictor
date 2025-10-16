# -*- coding: utf-8 -*-
"""
TSLA Indicator Model
Features: MACD, Bollinger Bands, Volume
Predict next-day up/down and simple backtest.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, classification_report
from sklearn.preprocessing import StandardScaler
import joblib

import yfinance as yf


# ======================== CONFIG ========================
class Config:
    ticker = "TSLA"
    period = "5y"
    macd_fast = 12
    macd_slow = 26
    macd_signal = 9
    bb_window = 20
    bb_std = 2.0
    vol_window = 20
    rsi_window = 14
    atr_window = 14
    stoch_window = 14
    adx_window = 14
    proba_threshold = 0.55
    train_splits = 5
    seed = 42
    commission = 0.001  # 0.1% trading cost
    lag_periods = [1, 3, 5]  # lag features


# ======================== INDICATORS ========================
def rsi(close, window=14):
    delta = close.diff()
    up = delta.clip(lower=0)
    dn = -delta.clip(upper=0)
    roll_up = up.ewm(alpha=1/window, adjust=False).mean()
    roll_dn = dn.ewm(alpha=1/window, adjust=False).mean()
    rs = roll_up / (roll_dn + 1e-9)
    return 100 - 100 / (1 + rs)


def atr(high, low, close, window=14):
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(window).mean()


def stochastic(high, low, close, window=14):
    """Stochastic Oscillator"""
    lowest_low = low.rolling(window).min()
    highest_high = high.rolling(window).max()
    stoch_k = 100 * (close - lowest_low) / (highest_high - lowest_low + 1e-9)
    stoch_d = stoch_k.rolling(3).mean()
    return stoch_k, stoch_d


def obv(close, volume):
    """On-Balance Volume"""
    obv_series = (np.sign(close.diff()) * volume).fillna(0).cumsum()
    return obv_series


def adx(high, low, close, window=14):
    """Average Directional Index"""
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm[plus_dm < 0] = 0
    minus_dm[minus_dm < 0] = 0

    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr_val = tr.ewm(alpha=1/window, adjust=False).mean()

    plus_di = 100 * (plus_dm.ewm(alpha=1/window, adjust=False).mean() / atr_val)
    minus_di = 100 * (minus_dm.ewm(alpha=1/window, adjust=False).mean() / atr_val)

    dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-9)
    adx_val = dx.ewm(alpha=1/window, adjust=False).mean()
    return adx_val


def add_indicators(df, cfg):
    # Ensure we're working with a copy to avoid SettingWithCopyWarning
    df = df.copy()

    df["ret"] = df["Close"].pct_change()
    df["target_up"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    # MACD
    ema_fast = df["Close"].ewm(span=cfg.macd_fast, adjust=False).mean()
    ema_slow = df["Close"].ewm(span=cfg.macd_slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal = macd_line.ewm(span=cfg.macd_signal, adjust=False).mean()
    df["macd"] = macd_line
    df["macd_signal"] = signal
    df["macd_hist"] = macd_line - signal

    # Bollinger Bands
    ma = df["Close"].rolling(cfg.bb_window).mean()
    std = df["Close"].rolling(cfg.bb_window).std()
    df["bb_pct"] = (df["Close"] - (ma - cfg.bb_std * std)) / ((ma + cfg.bb_std * std) - (ma - cfg.bb_std * std))

    # Volume features
    df["vol_ma"] = df["Volume"].rolling(cfg.vol_window).mean()
    df["vol_ratio"] = df["Volume"] / df["vol_ma"]

    # RSI + ATR
    df["rsi"] = rsi(df["Close"], window=cfg.rsi_window)
    df["atr"] = atr(df["High"], df["Low"], df["Close"], window=cfg.atr_window)

    # Stochastic
    df["stoch_k"], df["stoch_d"] = stochastic(df["High"], df["Low"], df["Close"], window=cfg.stoch_window)

    # OBV
    df["obv"] = obv(df["Close"], df["Volume"])
    df["obv_ema"] = df["obv"].ewm(span=20, adjust=False).mean()

    # ADX
    df["adx"] = adx(df["High"], df["Low"], df["Close"], window=cfg.adx_window)

    # Price momentum features
    df["mom_5"] = df["Close"].pct_change(5)
    df["mom_10"] = df["Close"].pct_change(10)
    df["mom_20"] = df["Close"].pct_change(20)

    # Lag features
    for lag in cfg.lag_periods:
        df[f"ret_lag_{lag}"] = df["ret"].shift(lag)
        df[f"vol_lag_{lag}"] = df["vol_ratio"].shift(lag)

    # Interaction features
    df["rsi_macd"] = df["rsi"] * df["macd_hist"]
    df["bb_vol"] = df["bb_pct"] * df["vol_ratio"]

    return df.dropna()


# ======================== MODEL ========================
def build_dataset(df):
    # Expanded feature set
    base_features = ["macd", "macd_signal", "macd_hist", "bb_pct", "vol_ratio", "rsi", "atr",
                     "stoch_k", "stoch_d", "obv_ema", "adx", "mom_5", "mom_10", "mom_20"]

    lag_features = [f"ret_lag_{lag}" for lag in [1, 3, 5]]
    lag_features += [f"vol_lag_{lag}" for lag in [1, 3, 5]]

    interaction_features = ["rsi_macd", "bb_vol"]

    all_features = base_features + lag_features + interaction_features
    X = df[all_features]
    y = df["target_up"]
    return X, y


def train_model(X, y, cfg, use_tuning=True):
    """Train model with optional hyperparameter tuning and feature scaling"""
    # Normalize features
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)

    if use_tuning:
        print("Running hyperparameter tuning...")
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7, 10],
            'learning_rate': [0.01, 0.05, 0.1],
            'min_samples_split': [2, 5, 10],
            'subsample': [0.8, 0.9, 1.0]
        }
        tscv = TimeSeriesSplit(n_splits=3)
        base_model = GradientBoostingClassifier(random_state=cfg.seed)
        search = RandomizedSearchCV(
            base_model, param_grid, n_iter=20, cv=tscv,
            scoring='roc_auc', random_state=cfg.seed, n_jobs=-1
        )
        search.fit(X_scaled, y)
        print(f"Best params: {search.best_params_}")
        print(f"Best CV AUC: {search.best_score_:.4f}")
        best_model = search.best_estimator_
    else:
        # Train with cross-validation
        tscv = TimeSeriesSplit(n_splits=cfg.train_splits)
        best_auc = -1
        best_model = None
        for i, (train_idx, val_idx) in enumerate(tscv.split(X_scaled), 1):
            model = GradientBoostingClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                random_state=cfg.seed
            )
            model.fit(X_scaled.iloc[train_idx], y.iloc[train_idx])
            proba = model.predict_proba(X_scaled.iloc[val_idx])[:, 1]
            auc = roc_auc_score(y.iloc[val_idx], proba)
            print(f"Fold {i} AUC: {auc:.4f}")
            if auc > best_auc:
                best_auc, best_model = auc, model

    return best_model, scaler


def train_ensemble(X, y, cfg):
    """Train ensemble of multiple models"""
    print("Training ensemble model...")
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)

    # Individual models
    gb = GradientBoostingClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05, random_state=cfg.seed
    )
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_split=5, random_state=cfg.seed
    )

    # Voting ensemble
    ensemble = VotingClassifier(
        estimators=[('gb', gb), ('rf', rf)],
        voting='soft'
    )

    # Train with time series CV
    tscv = TimeSeriesSplit(n_splits=cfg.train_splits)
    best_auc = -1
    best_model = None

    for i, (train_idx, val_idx) in enumerate(tscv.split(X_scaled), 1):
        ensemble.fit(X_scaled.iloc[train_idx], y.iloc[train_idx])
        proba = ensemble.predict_proba(X_scaled.iloc[val_idx])[:, 1]
        auc = roc_auc_score(y.iloc[val_idx], proba)
        print(f"Ensemble Fold {i} AUC: {auc:.4f}")
        if auc > best_auc:
            best_auc, best_model = auc, ensemble

    return best_model, scaler


def evaluate(model, X, y, scaler=None):
    """Evaluate model with scaled features"""
    if scaler:
        X_scaled = pd.DataFrame(scaler.transform(X), columns=X.columns, index=X.index)
    else:
        X_scaled = X

    proba = model.predict_proba(X_scaled)[:, 1]
    preds = (proba > 0.5).astype(int)
    print("\nAccuracy:", accuracy_score(y, preds))
    print("Precision:", precision_score(y, preds, zero_division=0))
    print("Recall:", recall_score(y, preds, zero_division=0))
    print("AUC:", roc_auc_score(y, proba))
    print("\nReport:")
    print(classification_report(y, preds, zero_division=0))


def calculate_metrics(returns, risk_free_rate=0.02):
    """Calculate performance metrics"""
    total_return = (1 + returns).prod() - 1
    annual_return = (1 + total_return) ** (252 / len(returns)) - 1
    annual_vol = returns.std() * np.sqrt(252)
    sharpe = (annual_return - risk_free_rate) / annual_vol if annual_vol > 0 else 0

    # Max drawdown
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    max_dd = drawdown.min()

    # Win rate
    win_rate = (returns > 0).sum() / len(returns) if len(returns) > 0 else 0

    return {
        'Total Return': total_return,
        'Annual Return': annual_return,
        'Annual Volatility': annual_vol,
        'Sharpe Ratio': sharpe,
        'Max Drawdown': max_dd,
        'Win Rate': win_rate
    }


def backtest(model, df, cfg, scaler=None):
    """Enhanced backtest with transaction costs and risk metrics"""
    X, y = build_dataset(df)

    if scaler:
        X_scaled = pd.DataFrame(scaler.transform(X), columns=X.columns, index=X.index)
    else:
        X_scaled = X

    df = df.copy()
    df["pred_proba"] = model.predict_proba(X_scaled)[:, 1]
    df["signal"] = (df["pred_proba"] > cfg.proba_threshold).astype(int)

    # Calculate returns with transaction costs
    position_change = df["signal"].diff().fillna(df["signal"])
    transaction_costs = position_change.abs() * cfg.commission

    df["strategy_ret"] = df["signal"].shift(1) * df["ret"] - transaction_costs
    df["eq_strategy"] = (1 + df["strategy_ret"]).cumprod()
    df["eq_hold"] = (df["Close"] / df["Close"].iloc[0])

    # Calculate metrics
    strategy_metrics = calculate_metrics(df["strategy_ret"].dropna())
    hold_metrics = calculate_metrics(df["ret"].dropna())

    print("\n" + "="*50)
    print("BACKTEST SUMMARY")
    print("="*50)
    print("\nStrategy Performance:")
    for k, v in strategy_metrics.items():
        print(f"  {k}: {v:.4f}")

    print("\nBuy & Hold Performance:")
    for k, v in hold_metrics.items():
        print(f"  {k}: {v:.4f}")

    print(f"\nFinal Equity (Strategy): {df['eq_strategy'].iloc[-1]:.2f}x")
    print(f"Final Equity (Buy & Hold): {df['eq_hold'].iloc[-1]:.2f}x")

    # Trading statistics
    trades = position_change[position_change != 0]
    print(f"\nTotal Trades: {len(trades)}")
    print(f"Average Holding Period: {len(df) / len(trades):.1f} days" if len(trades) > 0 else "N/A")

    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # Equity curves
    axes[0].plot(df.index, df["eq_strategy"], label="Strategy", linewidth=2)
    axes[0].plot(df.index, df["eq_hold"], label="Buy & Hold", linewidth=2, alpha=0.7)
    axes[0].set_title("TSLA Backtest - Equity Curves", fontsize=14, fontweight='bold')
    axes[0].set_ylabel("Equity Multiplier")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Drawdown
    cumulative = (1 + df["strategy_ret"]).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    axes[1].fill_between(df.index, drawdown, 0, alpha=0.3, color='red')
    axes[1].set_title("Strategy Drawdown", fontsize=14, fontweight='bold')
    axes[1].set_ylabel("Drawdown")
    axes[1].set_xlabel("Date")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    return df


def plot_feature_importance(model, feature_names, top_n=15):
    """Plot feature importance"""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'estimators_'):
        # For ensemble, average importance
        importances = np.mean([est.feature_importances_ for est in model.estimators_], axis=0)
    else:
        print("Model doesn't support feature importance")
        return

    indices = np.argsort(importances)[::-1][:top_n]

    plt.figure(figsize=(10, 6))
    plt.title("Feature Importance", fontsize=14, fontweight='bold')
    plt.barh(range(top_n), importances[indices])
    plt.yticks(range(top_n), [feature_names[i] for i in indices])
    plt.xlabel("Importance")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()

    print("\nTop 10 Features:")
    for i in range(min(10, len(indices))):
        idx = indices[i]
        print(f"  {i+1}. {feature_names[idx]}: {importances[idx]:.4f}")


def save_model(model, scaler, cfg, path="../models"):
    """Save trained model and scaler"""
    import os
    os.makedirs(path, exist_ok=True)
    model_path = os.path.join(path, f"{cfg.ticker}_model.pkl")
    scaler_path = os.path.join(path, f"{cfg.ticker}_scaler.pkl")

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"\nModel saved to {model_path}")
    print(f"Scaler saved to {scaler_path}")


def load_model(cfg, path="../models"):
    """Load trained model and scaler"""
    import os
    model_path = os.path.join(path, f"{cfg.ticker}_model.pkl")
    scaler_path = os.path.join(path, f"{cfg.ticker}_scaler.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    print(f"Model loaded from {model_path}")
    return model, scaler


# ======================== MAIN ========================
def main(use_ensemble=False, use_tuning=False):
    cfg = Config()
    print(f"Loading {cfg.ticker} data...")
    df = yf.download(cfg.ticker, period=cfg.period, auto_adjust=True)

    # Handle MultiIndex columns from yfinance
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    print(f"Data shape: {df.shape}")

    print("\nCalculating indicators...")
    df = add_indicators(df, cfg)
    print(f"Data shape after indicators: {df.shape}")

    split = int(len(df) * 0.8)
    train, test = df.iloc[:split], df.iloc[split:]
    Xtr, ytr = build_dataset(train)
    Xte, yte = build_dataset(test)

    print(f"\nTraining set: {len(Xtr)} samples")
    print(f"Test set: {len(Xte)} samples")
    print(f"Features: {len(Xtr.columns)}")

    # Train model
    if use_ensemble:
        print("\n" + "="*50)
        print("TRAINING ENSEMBLE MODEL")
        print("="*50)
        model, scaler = train_ensemble(Xtr, ytr, cfg)
    else:
        print("\n" + "="*50)
        print("TRAINING GRADIENT BOOSTING MODEL")
        print("="*50)
        model, scaler = train_model(Xtr, ytr, cfg, use_tuning=use_tuning)

    # Evaluate
    print("\n" + "="*50)
    print("TEST SET EVALUATION")
    print("="*50)
    evaluate(model, Xte, yte, scaler)

    # Feature importance
    print("\n" + "="*50)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*50)
    plot_feature_importance(model, Xtr.columns)

    # Backtest on full period
    print("\n" + "="*50)
    print("BACKTESTING ON FULL PERIOD")
    print("="*50)
    X_full, y_full = build_dataset(df)
    X_full_scaled = pd.DataFrame(scaler.transform(X_full), columns=X_full.columns, index=X_full.index)
    model.fit(X_full_scaled, y_full)
    backtest(model, df, cfg, scaler)

    # Save model
    save_model(model, scaler, cfg)

    return model, scaler, df


if __name__ == "__main__":
    # Options: use_ensemble=True for ensemble model, use_tuning=True for hyperparameter tuning
    main(use_ensemble=True)
