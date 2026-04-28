import os
import time
import requests
import pandas as pd
import numpy as np
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

# ==============================
# CONFIG
# ==============================
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

INSTRUMENTS = {
    "GOLD": "GC=F",
    "US500": "^GSPC",
}

TIMEFRAME = "1h"
HIGHER_TIMEFRAME = "1d"
HIGHER_TREND_RSI_MIN = 50
LOOKBACK_BARS = 300
CHECK_EVERY_SECONDS = 60
BREAKOUT_LOOKBACK = 5
SWING_LOOKBACK = 5
SL_BUFFER_PCT = 0.001
RISK_REWARD = 2.0
RSI_THRESHOLD = 55
SUPER_TREND_LENGTH = 10
SUPER_TREND_MULT = 3.0
EMA_LENGTH = 24
RSI_LENGTH = 14
STOCH_RSI_RSI_LENGTH = 14
STOCH_RSI_STOCH_LENGTH = 14
STOCH_RSI_K = 3
STOCH_RSI_D = 3
USE_STOCH_RSI_FILTER = False
STATE_FILE = "signal_bot_state.json"
LOCAL_TIMEZONE = "Europe/Warsaw"
NEWS_BLOCK_MINUTES_BEFORE = 30
NEWS_BLOCK_MINUTES_AFTER = 30

TRADING_HOURS = {
    "GOLD": {"start_hour": 0, "end_hour": 24},
    "US500": {"start_hour": 0, "end_hour": 24},
}

# Add important USD/FED/FOMC events here in UTC.
NEWS_WINDOWS_UTC = [
    # (datetime(2026, 4, 1, 18, 30, tzinfo=timezone.utc), "FOMC speech"),
]


@dataclass
class Signal:
    instrument: str
    timeframe: str
    signal_type: str
    entry: float
    sl: float
    tp: float
    rr: float
    reason: str
    bar_time: str


def validate_config() -> None:
    missing = []
    if not TELEGRAM_BOT_TOKEN:
        missing.append("TELEGRAM_BOT_TOKEN")
    if not TELEGRAM_CHAT_ID:
        missing.append("TELEGRAM_CHAT_ID")
    if missing:
        raise RuntimeError(
            "Missing environment variables: "
            + ", ".join(missing)
            + ". Set them before starting the bot."
        )


def send_telegram_message(text: str) -> None:
    validate_config()
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "Markdown",
    }
    response = requests.post(url, json=payload, timeout=15)
    response.raise_for_status()


def load_state() -> dict:
    import json
    if not os.path.exists(STATE_FILE):
        return {"active_signals": {}, "last_processed_bar": {}}
    with open(STATE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_state(state: dict) -> None:
    import json
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def round_price(x: float) -> float:
    return round(float(x), 2)


def in_news_block(now_utc: datetime) -> tuple[bool, str]:
    for event_time, event_name in NEWS_WINDOWS_UTC:
        start = event_time - timedelta(minutes=NEWS_BLOCK_MINUTES_BEFORE)
        end = event_time + timedelta(minutes=NEWS_BLOCK_MINUTES_AFTER)
        if start <= now_utc <= end:
            return True, event_name
    return False, ""


def in_trading_hours(instrument: str, now_utc: datetime) -> bool:
    cfg = TRADING_HOURS[instrument]
    local_dt = now_utc.astimezone(ZoneInfo(LOCAL_TIMEZONE))
    return cfg["start_hour"] <= local_dt.hour < cfg["end_hour"]


def fetch_ohlcv_yfinance(symbol: str, interval: str = "1h", lookback_bars: int = 300) -> pd.DataFrame:
    import yfinance as yf

    period = "90d" if interval == "1h" else "730d"
    df = yf.download(symbol, period=period, interval=interval, auto_adjust=False, progress=False)
    if df.empty:
        raise ValueError(f"No data downloaded for {symbol}")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.rename(columns=str.lower)
    df = df[["open", "high", "low", "close", "volume"]].copy()
    df.dropna(inplace=True)
    df = df.tail(lookback_bars).copy()
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    result = 100 - (100 / (1 + rs))
    return result.fillna(0)


def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()


def supertrend(df: pd.DataFrame, length: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    out = df.copy()
    out["atr"] = atr(out, length)
    hl2 = (out["high"] + out["low"]) / 2
    out["upperband"] = hl2 + multiplier * out["atr"]
    out["lowerband"] = hl2 - multiplier * out["atr"]

    final_upper = out["upperband"].copy()
    final_lower = out["lowerband"].copy()
    st = pd.Series(index=out.index, dtype=float)
    trend = pd.Series(index=out.index, dtype=int)

    for i in range(len(out)):
        if i == 0:
            st.iloc[i] = np.nan
            trend.iloc[i] = 1
            continue

        if final_upper.iloc[i] > final_upper.iloc[i - 1] and out["close"].iloc[i - 1] <= final_upper.iloc[i - 1]:
            final_upper.iloc[i] = final_upper.iloc[i - 1]
        if final_lower.iloc[i] < final_lower.iloc[i - 1] and out["close"].iloc[i - 1] >= final_lower.iloc[i - 1]:
            final_lower.iloc[i] = final_lower.iloc[i - 1]

        prev_st = st.iloc[i - 1]
        if pd.isna(prev_st):
            if out["close"].iloc[i] <= final_upper.iloc[i]:
                st.iloc[i] = final_upper.iloc[i]
                trend.iloc[i] = -1
            else:
                st.iloc[i] = final_lower.iloc[i]
                trend.iloc[i] = 1
            continue

        if prev_st == final_upper.iloc[i - 1]:
            if out["close"].iloc[i] <= final_upper.iloc[i]:
                st.iloc[i] = final_upper.iloc[i]
                trend.iloc[i] = -1
            else:
                st.iloc[i] = final_lower.iloc[i]
                trend.iloc[i] = 1
        else:
            if out["close"].iloc[i] >= final_lower.iloc[i]:
                st.iloc[i] = final_lower.iloc[i]
                trend.iloc[i] = 1
            else:
                st.iloc[i] = final_upper.iloc[i]
                trend.iloc[i] = -1

    out["supertrend"] = st
    out["supertrend_trend"] = trend
    return out[["supertrend", "supertrend_trend"]]


def stoch_rsi(series: pd.Series, rsi_length: int = 14, stoch_length: int = 14, k: int = 3, d: int = 3) -> pd.DataFrame:
    r = rsi(series, rsi_length)
    min_rsi = r.rolling(stoch_length).min()
    max_rsi = r.rolling(stoch_length).max()
    stoch = 100 * (r - min_rsi) / (max_rsi - min_rsi).replace(0, np.nan)
    k_line = stoch.rolling(k).mean()
    d_line = k_line.rolling(d).mean()
    return pd.DataFrame({"stoch_rsi_k": k_line.fillna(0), "stoch_rsi_d": d_line.fillna(0)})


def enrich_indicators(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["ema24"] = ema(x["close"], EMA_LENGTH)
    x["rsi14"] = rsi(x["close"], RSI_LENGTH)
    st = supertrend(x, SUPER_TREND_LENGTH, SUPER_TREND_MULT)
    x = x.join(st)
    sr = stoch_rsi(x["close"], STOCH_RSI_RSI_LENGTH, STOCH_RSI_STOCH_LENGTH, STOCH_RSI_K, STOCH_RSI_D)
    x = x.join(sr)
    return x

def higher_timeframe_trend_ok(instrument: str) -> tuple[bool, str]:
    symbol = INSTRUMENTS[instrument]
    htf = fetch_ohlcv_yfinance(symbol, interval=HIGHER_TIMEFRAME, lookback_bars=200)
    htf = enrich_indicators(htf)
    row = htf.iloc[-2]

    cond_price_above_ema = row["close"] > row["ema24"]
    cond_supertrend_buy = row["supertrend_trend"] == 1
    cond_rsi = row["rsi14"] >= HIGHER_TREND_RSI_MIN

    ok = cond_price_above_ema and cond_supertrend_buy and cond_rsi
    reason = (
        f"HTF close>EMA24={cond_price_above_ema}, "
        f"HTF ST BUY={cond_supertrend_buy}, "
        f"HTF RSI={row['rsi14']:.1f}"
    )
    return ok, reason


def breakout_level(df: pd.DataFrame, idx: int, lookback: int) -> float:
    start = max(0, idx - lookback)
    return float(df["high"].iloc[start:idx].max())


def swing_low_level(df: pd.DataFrame, idx: int, lookback: int) -> float:
    start = max(0, idx - lookback)
    return float(df["low"].iloc[start:idx].min())


def build_long_signal(instrument: str, df: pd.DataFrame) -> Signal | None:
    if len(df) < max(BREAKOUT_LOOKBACK, SWING_LOOKBACK) + 30:
        return None

    htf_ok, htf_reason = higher_timeframe_trend_ok(instrument)
    if not htf_ok:
        return None

    i = len(df) - 2
    row = df.iloc[i]
    prev_row = df.iloc[i - 1]
    prev_breakout_level = breakout_level(df, i, BREAKOUT_LOOKBACK)
    swing_low = swing_low_level(df, i, SWING_LOOKBACK)

    cond_price_above_ema = row["close"] > row["ema24"]
    cond_supertrend_buy = row["supertrend_trend"] == 1
    cond_rsi = row["rsi14"] > RSI_THRESHOLD

    broke_recently = prev_row["high"] >= prev_breakout_level * 0.999
    retested_level = row["low"] <= prev_breakout_level * 1.0015
    reclaimed_level = row["close"] > prev_breakout_level
    bullish_close = row["close"] > row["open"]

    cond_breakout_retest = (
        broke_recently and retested_level and reclaimed_level and bullish_close
    )

    cond_stoch = True
    if USE_STOCH_RSI_FILTER:
        cond_stoch = row["stoch_rsi_k"] > row["stoch_rsi_d"]

    if not (
        cond_price_above_ema
        and cond_supertrend_buy
        and cond_rsi
        and cond_breakout_retest
        and cond_stoch
    ):
        return None

    entry = float(row["close"])
    sl = swing_low * (1 - SL_BUFFER_PCT)
    risk = entry - sl
    if risk <= 0:
        return None
    tp = entry + RISK_REWARD * risk

    reason_bits = [
        "close > EMA24",
        "SuperTrend BUY",
        f"RSI14 {row['rsi14']:.1f} > {RSI_THRESHOLD}",
        f"retest + reclaim > {prev_breakout_level:.2f}",
        "bullish close",
        htf_reason,
    ]
    if USE_STOCH_RSI_FILTER:
        reason_bits.append(
            f"StochRSI K>D ({row['stoch_rsi_k']:.1f}>{row['stoch_rsi_d']:.1f})"
        )

    return Signal(
        instrument=instrument,
        timeframe="H1",
        signal_type="LONG",
        entry=round_price(entry),
        sl=round_price(sl),
        tp=round_price(tp),
        rr=RISK_REWARD,
        reason=" | ".join(reason_bits),
        bar_time=str(df.index[i]),
    )


def make_signal_message(signal: Signal) -> str:
    return (
        f"🟢 *{signal.signal_type} SIGNAL* — *{signal.instrument} {signal.timeframe}*\n"
        f"Entry: `{signal.entry}`\n"
        f"SL: `{signal.sl}`\n"
        f"TP: `{signal.tp}`\n"
        f"RR: `{signal.rr}`\n"
        f"Bar time UTC: `{signal.bar_time}`\n"
        f"Reason: {signal.reason}"
    )


def make_be_message(instrument: str, timeframe: str, entry: float, current: float) -> str:
    return (
        f"🟡 *MOVE SL TO BE* — *{instrument} {timeframe}*\n"
        f"Entry: `{round_price(entry)}`\n"
        f"Current: `{round_price(current)}`\n"
        f"Price reached 1R. Consider moving SL to breakeven."
    )


def make_close_message(instrument: str, timeframe: str, reason: str, current: float) -> str:
    emoji = "🔴" if reason == "SL" else "✅"
    return (
        f"{emoji} *SIGNAL CLOSED* — *{instrument} {timeframe}*\n"
        f"Reason: `{reason}`\n"
        f"Current: `{round_price(current)}`"
    )


def active_key(instrument: str, timeframe: str) -> str:
    return f"{instrument}_{timeframe}"


def process_instrument(instrument: str, symbol: str, state: dict) -> None:
    now_utc = datetime.now(timezone.utc)

    if not in_trading_hours(instrument, now_utc):
        print(f"[INFO] {instrument}: outside trading hours")
        return

    blocked, event_name = in_news_block(now_utc)
    if blocked:
        print(f"[INFO] {instrument}: signal blocked by news window ({event_name})")
        return

    df = fetch_ohlcv_yfinance(symbol, interval=TIMEFRAME, lookback_bars=LOOKBACK_BARS)
    df = enrich_indicators(df)

    key = active_key(instrument, "H1")
    active = state["active_signals"].get(key)

    # LIVE management of an active signal on every loop
    current_live_close = float(df["close"].iloc[-1])

    if active:
        entry = active["entry"]
        sl = active["sl"]
        tp = active["tp"]
        risk = entry - sl
        be_sent = active.get("be_sent", False)

        if risk > 0 and not be_sent and current_live_close >= entry + risk:
            send_telegram_message(make_be_message(instrument, "H1", entry, current_live_close))
            active["be_sent"] = True

        if current_live_close <= sl:
            send_telegram_message(make_close_message(instrument, "H1", "SL", current_live_close))
            state["active_signals"].pop(key, None)
            return

        if current_live_close >= tp:
            send_telegram_message(make_close_message(instrument, "H1", "TP", current_live_close))
            state["active_signals"].pop(key, None)
            return

        state["active_signals"][key] = active

    # New signals only on closed H1 candle
    last_closed_bar_time = str(df.index[-2])
    if state["last_processed_bar"].get(key) == last_closed_bar_time:
        return

    state["last_processed_bar"][key] = last_closed_bar_time

    # Do not open another signal if one is already active
    if key in state["active_signals"]:
        return

    signal = build_long_signal(instrument, df)
    if signal is None:
        return

    send_telegram_message(make_signal_message(signal))
    state["active_signals"][key] = {
        "instrument": signal.instrument,
        "timeframe": signal.timeframe,
        "entry": signal.entry,
        "sl": signal.sl,
        "tp": signal.tp,
        "bar_time": signal.bar_time,
        "be_sent": False,
    }

def main() -> None:
    state = load_state()
    print("[INFO] Signal bot started.")
    print(f"[INFO] Instruments: {list(INSTRUMENTS.keys())}")

    while True:
        try:
            for instrument, symbol in INSTRUMENTS.items():
                try:
                    process_instrument(instrument, symbol, state)
                except Exception as exc:
                    print(f"[ERROR] Failed for {instrument}: {exc}")
            save_state(state)
        except KeyboardInterrupt:
            print("[INFO] Bot stopped by user.")
            break
        except Exception as exc:
            print(f"[ERROR] Main loop error: {exc}")

        time.sleep(CHECK_EVERY_SECONDS)



if __name__ == "__main__":
    main()
