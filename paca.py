import os
import sys
import joblib
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.common.exceptions import APIError

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=SCRIPT_DIR / ".env")

API_KEY = (os.getenv("ALPACA_API_KEY") or "").strip()
SECRET_KEY = (os.getenv("ALPACA_SECRET_KEY") or "").strip()
RAW_URL = (os.getenv("ALPACA_BASE_URL") or "https://paper-api.alpaca.markets").strip()
BASE_URL = RAW_URL.removesuffix("/v2").rstrip("/")
IS_PAPER = "paper" in BASE_URL.lower()

if not API_KEY or not SECRET_KEY:
    raise RuntimeError("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set in .env or GitHub Secrets.")

trading_client = TradingClient(API_KEY, SECRET_KEY, paper=IS_PAPER)
data_client = StockHistoricalDataClient(API_KEY, SECRET_KEY)

# Train exclusively on TSLA's historical pattern, then trade across the watchlist
TRAIN_SYMBOL = "TSLA"
TRADE_SYMBOLS = ["TSLA", "NVDA", "AAPL", "MSFT", "AMD", "META", "AMZN", "GOOGL", "PLTR", "COIN"]
MODEL_PATH = SCRIPT_DIR / "tsla_trained_multi_model.joblib"

TRAIN_START = datetime(2025, 1, 2, 14, 0, tzinfo=timezone.utc)
TRAIN_END = datetime(2026, 1, 31, 0, 55, tzinfo=timezone.utc)


def fetch_bars(symbols, start_dt, end_dt):
    """Fetches 5-minute OHLCV bars for one or multiple symbols."""
    req = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame(5, TimeFrameUnit.Minute),
        start=start_dt,
        end=end_dt,
        feed="iex",
    )
    bars = data_client.get_stock_bars(req).df
    if bars.empty:
        return pd.DataFrame()
    df = bars.reset_index().rename(columns={"timestamp": "ts_utc"})
    return df[["symbol", "ts_utc", "open", "high", "low", "close", "volume"]].sort_values(["symbol", "ts_utc"])


def _build_session_features(day_df):
    """Computes intraday features within a single trading session so overnight gaps never distort rolling windows."""
    o, h, l, c, v = day_df["open"], day_df["high"], day_df["low"], day_df["close"], day_df["volume"]

    ret_1 = c.pct_change(1)
    ret_3 = c.pct_change(3)
    ret_6 = c.pct_change(6)
    ret_12 = c.pct_change(12)
    bar_body = (c - o) / (o + 1e-9)
    bar_range = (h - l) / (c + 1e-9)

    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=5).mean() + 1e-9
    ema_9 = c.ewm(span=9, adjust=False).mean()
    ema_21 = c.ewm(span=21, adjust=False).mean()
    vwap = (c * v).rolling(24, min_periods=5).sum() / (v.rolling(24, min_periods=5).sum() + 1e-9)

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=5).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=5).mean() + 1e-9
    rsi = 100 - (100 / (1 + gain / loss))
    bb_z = (c - c.rolling(20, min_periods=5).mean()) / (c.rolling(20, min_periods=5).std() + 1e-9)
    vol_ratio = v / (v.rolling(20, min_periods=5).mean() + 1e-9)

    X = pd.DataFrame(
        {
            "ret_1": ret_1,
            "ret_3": ret_3,
            "ret_6": ret_6,
            "ret_12": ret_12,
            "bar_body": bar_body,
            "bar_range": bar_range,
            "ema_spread": (ema_9 - ema_21) / atr,
            "vwap_dist": (c - vwap) / atr,
            "rsi_norm": (rsi - 50.0) / 50.0,
            "bb_z": bb_z,
            "vol_ratio": vol_ratio,
            "atr_pct": atr / (c + 1e-9),
        },
        index=day_df.index,
    )

    # Intraday forward 6-bar (30-minute) return (does not cross into next trading day)
    y = (c.shift(-6) - c) / (c + 1e-9)
    return X, y


def build_features(df):
    """Builds scale-invariant intraday features grouped by US/Eastern trading date."""
    df = df.sort_values("ts_utc").copy()
    df["trade_date"] = df["ts_utc"].dt.tz_convert("America/New_York").dt.date

    X_parts = []
    y_parts = []
    for _, day_df in df.groupby("trade_date", sort=True):
        X_day, y_day = _build_session_features(day_df)
        X_parts.append(X_day)
        y_parts.append(y_day)

    X = pd.concat(X_parts).sort_index().replace([np.inf, -np.inf], np.nan)
    y = pd.concat(y_parts).sort_index().replace([np.inf, -np.inf], np.nan)
    return df, X, y


def train_from_tsla():
    """Trains Ridge Linear Regression purely on TSLA's historical dataset."""
    print(f"Fetching {TRAIN_SYMBOL} 5-minute bars ({TRAIN_START.date()} to {TRAIN_END.date()}) to train cross-symbol model...")
    df = fetch_bars(TRAIN_SYMBOL, TRAIN_START, TRAIN_END)
    if df.empty:
        raise RuntimeError(f"No historical bars returned for {TRAIN_SYMBOL}.")

    _, X, y = build_features(df)
    valid = X.notna().all(axis=1) & y.notna()
    X_clean, y_clean = X[valid], y[valid]

    split = int(len(X_clean) * 0.80)
    purge = 6
    X_train, y_train = X_clean.iloc[:split], y_clean.iloc[:split]
    X_test, y_test = X_clean.iloc[split + purge :], y_clean.iloc[split + purge :]

    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    model.fit(X_train, y_train)

    oos_preds = model.predict(X_test)
    oos_corr = float(np.corrcoef(oos_preds, y_test)[0, 1]) if len(y_test) > 5 else 0.0
    if np.isnan(oos_corr):
        oos_corr = 0.0

    bundle = {
        "train_symbol": TRAIN_SYMBOL,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "bars_trained": len(X_train),
        "oos_corr": oos_corr,
        "model": model,
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"Trained Ridge Linear Regression on {len(X_train):,} {TRAIN_SYMBOL} bars | OOS Corr: {oos_corr:+.4f}")
    return bundle


def run_multi_symbol_bot(bundle):
    account = trading_client.get_account()
    equity = float(account.equity)
    buying_power = float(account.buying_power)
    print(f"\nConnected to Alpaca ({'PAPER' if IS_PAPER else 'LIVE'} mode) | Account #{account.account_number}")
    print(f"Equity: ${equity:,.2f} | Buying Power: ${buying_power:,.2f} | Model OOS Corr: {bundle['oos_corr']:+.4f}")

    # Fetch recent 5-minute bars for all symbols in the watchlist
    now = datetime.now(timezone.utc)
    recent_df = fetch_bars(TRADE_SYMBOLS, now - timedelta(days=5), now)
    if recent_df.empty:
        print("No recent live bars returned for watchlist.")
        return

    forecasts = []
    for sym in TRADE_SYMBOLS:
        sym_df = recent_df[recent_df["symbol"] == sym]
        if len(sym_df) < 20:
            continue
        _, X_live, _ = build_features(sym_df)
        clean_X = X_live.dropna()
        if clean_X.empty:
            continue

        latest_X = clean_X.iloc[[-1]]
        pred_return = float(bundle["model"].predict(latest_X)[0])
        momentum_15m = float(latest_X["ret_3"].iloc[0])
        latest_price = float(sym_df["close"].iloc[-1])

        forecasts.append(
            {
                "symbol": sym,
                "price": latest_price,
                "pred_return": pred_return,
                "momentum_15m": momentum_15m,
            }
        )

    forecasts.sort(key=lambda item: item["pred_return"], reverse=True)

    print(f"\n--- WATCHLIST FORECASTS (LEARNED FROM {bundle['train_symbol']}) ---")
    for f in forecasts:
        print(
            f"  {f['symbol']:6s} | Price: ${f['price']:8.2f} | "
            f"30-Min Forecast: {f['pred_return']*100:+6.3f}% | "
            f"15-Min Mom: {f['momentum_15m']*100:+6.3f}%"
        )

    if not trading_client.get_clock().is_open:
        print("\nUS stock market is currently closed (open 9:30 AM - 4:00 PM ET / 8:30 AM - 3:00 PM CT, Mon-Fri).")
        return

    buy_threshold = 0.0008       # +0.08% minimum expected 30-min return to clear spread/slippage
    sell_threshold = -0.0006     # -0.06% forecast exit trigger
    take_profit_pct = 2.5        # +2.5% take-profit
    stop_loss_pct = -1.5         # -1.5% stop-loss
    max_positions = 6
    max_new_orders_per_run = 3
    pred_map = {f["symbol"]: f for f in forecasts}

    # Block any symbol that currently has an open/pending order to avoid duplicates & wash trades
    open_orders = trading_client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
    blocked_symbols = {order.symbol for order in open_orders}
    if blocked_symbols:
        print(f"Skipping symbols with open orders: {', '.join(sorted(blocked_symbols))}")

    # 1. Manage existing filled positions
    active_positions = 0
    for pos in trading_client.get_all_positions():
        sym = pos.symbol
        pl_pct = float(pos.unrealized_plpc) * 100
        info = pred_map.get(sym)

        # Always keep currently held or just-closed symbols blocked for the rest of this run
        blocked_symbols.add(sym)

        # Skip closing if an order is already open for this symbol
        if any(o.symbol == sym for o in open_orders):
            active_positions += 1
            print(f"Pending order active for {sym} ({pl_pct:+.2f}% unrealized P&L)")
            continue

        try:
            if pl_pct >= take_profit_pct:
                trading_client.close_position(sym)
                print(f"ALPACA TAKE-PROFIT: Sold {pos.qty} {sym} (+{pl_pct:.2f}%)")
            elif pl_pct <= stop_loss_pct:
                trading_client.close_position(sym)
                print(f"ALPACA STOP-LOSS: Sold {pos.qty} {sym} ({pl_pct:.2f}%)")
            elif info and info["pred_return"] < sell_threshold:
                trading_client.close_position(sym)
                print(f"ALPACA SELL SIGNAL: Sold {pos.qty} {sym} (Forecast {info['pred_return']*100:+.3f}%)")
            else:
                active_positions += 1
                print(f"Holding {pos.qty} {sym} ({pl_pct:+.2f}% unrealized P&L)")
        except APIError as e:
            active_positions += 1
            print(f"ALPACA CLOSE ERROR ({sym}): {e}")

    # 2. Buy top-ranked symbols that meet bullish criteria and aren't blocked
    orders_placed = 0
    for f in forecasts:
        if active_positions >= max_positions or orders_placed >= max_new_orders_per_run:
            break

        sym = f["symbol"]
        if sym in blocked_symbols:
            continue

        is_bullish = f["pred_return"] >= buy_threshold and f["momentum_15m"] > 0
        if not is_bullish:
            continue

        buying_power = float(trading_client.get_account().buying_power)
        alloc = min(equity * 0.12, buying_power * 0.30)
        qty = int(alloc // f["price"])

        if qty >= 1 and buying_power >= f["price"] * qty:
            try:
                sub = trading_client.submit_order(
                    MarketOrderRequest(
                        symbol=sym,
                        qty=qty,
                        side=OrderSide.BUY,
                        time_in_force=TimeInForce.DAY,
                    )
                )
                blocked_symbols.add(sym)
                active_positions += 1
                orders_placed += 1
                print(
                    f"ALPACA BUY EXECUTED: {qty} share(s) of {sym} @ ${f['price']:.2f} | "
                    f"Forecast: {f['pred_return']*100:+.3f}% | Order ID: {sub.id}"
                )
            except APIError as e:
                print(f"ALPACA BUY SKIPPED ({sym}): {e}")

    if orders_placed == 0:
        print("No new buy signals met threshold on this run.")


if __name__ == "__main__":
    force_train = "--train" in sys.argv or not MODEL_PATH.exists()
    bundle = train_from_tsla() if force_train else joblib.load(MODEL_PATH)
    run_multi_symbol_bot(bundle)