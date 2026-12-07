import os
import io
import math
import sqlite3
import asyncio
import logging
import re
import threading
import time as time_module
from contextlib import contextmanager
from datetime import datetime, time, timedelta, timezone

import requests
import numpy as np
import pandas as pd
import mplfinance as mpf
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from biquote import Biquote
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, ReplyKeyboardMarkup, KeyboardButton
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes, CallbackQueryHandler

# ============================================================
# Configuration
# ============================================================
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
DB_PATH = os.environ.get("BOT_DB_PATH", "bot_data.db")
CHART_CANDLES = 150
LOOKBACK_ZONES = 150
MAX_DATA_LIMIT = 1000  # فقط برای دریافت زنده Biquote و Tracker داخلی 1m
HISTORY_CANDLES = 9000  # حداقل تاریخچه درخواستی از Dukascopy
PROP_RISK_PCT = 0.5
PROP_DAILY_LOSS_LIMIT_PCT = 3.0
PROP_MAX_DRAWDOWN_PCT = 6.0
HISTORICAL_CACHE_DIR = os.environ.get("HISTORICAL_CACHE_DIR", "historical_cache")
HISTORICAL_CACHE_TTL = 300
SYMBOLS = ["EURUSD", "GBPUSD", "AUDUSD", "XAUUSD"]
ANALYSIS_TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h", "4h", "1d"]
BACKTEST_TIMEFRAMES = ["15m", "1h", "4h"]
# سازگاری با بخش‌های قدیمی‌تر کد؛ این فهرست مخصوص تحلیل بازار است.
TIMEFRAMES = ANALYSIS_TIMEFRAMES
DUKASCOPY_FEED_VERSION = int(os.environ.get("DUKASCOPY_FEED_VERSION", "2"))
STRATEGIES = ["ICT", "SMC", "COMBINED", "PROP"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("trading-bot")
bq = Biquote()
_HISTORICAL_CACHE = {}
_HISTORICAL_LOCK = threading.RLock()


# ============================================================
# Database
# ============================================================
@contextmanager
def db_connect():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with db_connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS journal (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, date TEXT,
            symbol TEXT, tf TEXT, strategy TEXT, signal TEXT, entry REAL, sl REAL,
            tp1 REAL, tp2 REAL, tp3 REAL, status TEXT, note TEXT, image_id TEXT)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS users (
            user_id INTEGER PRIMARY KEY, auto_scan INTEGER DEFAULT 0,
            scan_interval INTEGER DEFAULT 30, scan_tf TEXT DEFAULT '15m',
            atr_mult REAL DEFAULT 1.5, rr_ratio REAL DEFAULT 2.0,
            dxy_filter INTEGER DEFAULT 0)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS scan_state (
            user_id INTEGER NOT NULL, symbol TEXT NOT NULL, tf TEXT NOT NULL,
            signal_key TEXT NOT NULL, created_at TEXT NOT NULL,
            PRIMARY KEY(user_id, symbol, tf))""")
        # Migration امن برای دیتابیس‌های قدیمی که ستون DXY را ندارند.
        user_columns = {row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
        if "dxy_filter" not in user_columns:
            conn.execute("ALTER TABLE users ADD COLUMN dxy_filter INTEGER DEFAULT 0")
        conn.execute("UPDATE users SET scan_tf='15m' WHERE scan_tf NOT IN ('1m','5m','15m','30m','1h','4h','1d')")


def get_user_settings(user_id):
    with db_connect() as conn:
        row = conn.execute("SELECT auto_scan, scan_interval, scan_tf, atr_mult, rr_ratio, dxy_filter FROM users WHERE user_id=?", (user_id,)).fetchone()
        if row is None:
            conn.execute("INSERT OR IGNORE INTO users(user_id) VALUES(?)", (user_id,))
            row = (0, 30, "15m", 1.5, 2.0, 0)
    settings = dict(zip(["auto_scan", "scan_interval", "scan_tf", "atr_mult", "rr_ratio", "dxy_filter"], row))
    if settings["scan_tf"] not in TIMEFRAMES:
        settings["scan_tf"] = "15m"
        update_user_setting(user_id, "scan_tf", "15m")
    return settings


def update_user_setting(user_id, setting, value):
    allowed = {"auto_scan", "scan_interval", "scan_tf", "atr_mult", "rr_ratio", "dxy_filter"}
    if setting not in allowed:
        raise ValueError("تنظیم نامعتبر است")
    with db_connect() as conn:
        conn.execute(f"UPDATE users SET {setting}=? WHERE user_id=?", (value, user_id))


# ============================================================
# Market data normalization / validation
# ============================================================
def fetch_ohlc(symbol, interval, limit=MAX_DATA_LIMIT):
    raw = bq.ohlc(symbol, interval=interval, limit=limit)
    if raw is None:
        raise ValueError(f"منبع داده برای {symbol} داده‌ای برنگرداند")
    if isinstance(raw, pd.DataFrame):
        df = raw.copy()
    else:
        if isinstance(raw, dict):
            # پاسخ SDK یا envelope مستقیم REST
            raw = raw.get("bars", raw.get("data", raw.get("candles", raw)))
        df = pd.DataFrame(raw)
    if df.empty:
        raise ValueError(f"داده {symbol} در تایم‌فریم {interval} خالی است")

    df.columns = [str(c).strip().lower() for c in df.columns]
    if "isopen" in df.columns:
        open_mask = df["isopen"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
        df = df.loc[~open_mask].copy()
    aliases = {"opentime": "time", "timestamp": "time", "datetime": "time", "vol": "volume", "tickvolume": "volume"}
    df.rename(columns={k: v for k, v in aliases.items() if k in df.columns and v not in df.columns}, inplace=True)
    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"ساختار داده Biquote نامعتبر است؛ ستون‌های مفقود: {', '.join(missing)}")
    for col in required + (["volume"] if "volume" in df.columns else []):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(subset=required, inplace=True)

    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True)
        df.dropna(subset=["time"], inplace=True)
        df.sort_values("time", inplace=True)
        df.set_index("time", inplace=True)
    else:
        df.sort_index(inplace=True)
    df = df[~df.index.duplicated(keep="last")]
    df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}, inplace=True)
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    if len(df) < 60:
        raise ValueError(f"داده کافی نیست: فقط {len(df)} کندل دریافت شد")
    if not np.isfinite(df[["Open", "High", "Low", "Close"]].to_numpy()).all():
        raise ValueError("داده قیمت دارای مقدار نامعتبر است")
    return df



def _normalize_historical_frame(raw, symbol, interval):
    """Normalize Dukascopy Candle objects/DataFrames to the bot's OHLC schema."""
    if isinstance(raw, pd.DataFrame):
        frame = raw.copy()
    else:
        records = []
        for candle in raw:
            if isinstance(candle, dict):
                records.append(candle)
            else:
                records.append({
                    key: getattr(candle, key, None)
                    for key in ("timestamp", "time", "open", "high", "low", "close", "volume")
                })
        frame = pd.DataFrame(records)
    if frame.empty:
        raise ValueError(f"Dukascopy برای {symbol} ({interval}) داده‌ای برنگرداند")
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    aliases = {"time": "timestamp", "datetime": "timestamp", "date": "timestamp", "vol": "volume"}
    for old, new in aliases.items():
        if old in frame.columns and new not in frame.columns:
            frame.rename(columns={old: new}, inplace=True)
    if "timestamp" in frame.columns:
        ts = frame.pop("timestamp")
    elif isinstance(frame.index, pd.DatetimeIndex):
        ts = pd.Series(frame.index, index=frame.index)
    else:
        raise ValueError("Dukascopy timestamp معتبر ارائه نکرد")
    if pd.api.types.is_numeric_dtype(ts):
        numeric_ts = pd.to_numeric(ts, errors="coerce")
        median = numeric_ts.dropna().abs().median() if numeric_ts.notna().any() else 0
        unit = "ms" if median > 1e11 else "s"
        index = pd.to_datetime(numeric_ts, unit=unit, utc=True, errors="coerce")
    else:
        index = pd.to_datetime(ts, utc=True, errors="coerce")
    frame.index = pd.DatetimeIndex(index, name="time")
    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError("ستون‌های قیمت در داده Dukascopy ناقص است: " + ", ".join(missing))
    for col in required + (["volume"] if "volume" in frame.columns else []):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame.dropna(subset=required, inplace=True)
    frame.sort_index(inplace=True)
    frame = frame[~frame.index.duplicated(keep="last")]
    frame.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}, inplace=True)
    if "Volume" not in frame.columns:
        frame["Volume"] = 0.0
    frame = frame[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    if not np.isfinite(frame[["Open", "High", "Low", "Close"]].to_numpy()).all():
        raise ValueError("داده Dukascopy شامل قیمت نامعتبر است")
    frame = drop_incomplete_last_candle(frame, interval)
    return frame


def fetch_historical_ohlc(symbol, interval, limit=HISTORY_CANDLES, force_refresh=False):
    """Fetch archived closed candles from Dukascopy; Biquote remains the live source."""
    if symbol not in SYMBOLS:
        raise ValueError(f"نماد {symbol} در فهرست مجاز نیست")
    tf_map = {
        "1m": (1, "MINUTE", 1),
        "5m": (5, "MINUTE", 5),
        "15m": (15, "MINUTE", 15),
        "30m": (30, "MINUTE", 30),
        "1h": (1, "HOUR", 60),
        "4h": (4, "HOUR", 240),
        "1d": (1, "DAY", 1440),
    }
    if interval not in tf_map:
        raise ValueError(f"تایم‌فریم تاریخی نامعتبر است: {interval}")
    limit = max(250, int(limit))
    key = (symbol, interval, limit)
    now = datetime.now(timezone.utc)
    with _HISTORICAL_LOCK:
        cached = _HISTORICAL_CACHE.get(key)
        if cached and not force_refresh and (time_module.time() - cached[0] < HISTORICAL_CACHE_TTL):
            return cached[1].copy()

        os.makedirs(HISTORICAL_CACHE_DIR, exist_ok=True)
        cache_file = os.path.join(HISTORICAL_CACHE_DIR, f"{symbol}_{interval}_{limit}.csv")
        if not force_refresh and os.path.exists(cache_file):
            try:
                if time_module.time() - os.path.getmtime(cache_file) < HISTORICAL_CACHE_TTL:
                    cached_df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
                    cached_df.index = pd.to_datetime(cached_df.index, utc=True, errors="coerce")
                    cached_df = cached_df.dropna().tail(limit)
                    if len(cached_df) >= limit:
                        _HISTORICAL_CACHE[key] = (time_module.time(), cached_df)
                        return cached_df.copy()
            except Exception:
                log.warning("Historical cache read failed for %s %s", symbol, interval)

        try:
            import dukascopy_python as duka
        except ImportError as exc:
            raise RuntimeError("کتابخانه dukascopy-python نصب نیست؛ requirements.txt باید به‌روزرسانی شود") from exc

        interval_value, unit_name, minutes = tf_map[interval]
        unit = getattr(duka.TimeUnit, unit_name)

        # از شناسه رسمی ابزارها استفاده می‌کنیم؛ مخصوصاً XAUUSD که باید به‌عنوان فلز شناخته شود.
        try:
            from dukascopy_python import instruments as duka_instruments
            instrument_const = f"I_{symbol[:3]}_{symbol[3:]}"
            instrument = getattr(duka_instruments, instrument_const)
        except (ImportError, AttributeError):
            # فرمت استاندارد Dukascopy در API جدید، مانند EUR-USD و XAU-USD است.
            instrument = f"{symbol[:3]}-{symbol[3:]}"

        # Dukascopy در نوامبر/دسامبر 2026 درخواست‌های Feed V2 را بدون
        # Origin/Referer نمودار زنده با HTTP 403 مسدود کرده است.
        # این هدرها باید روی هر Request اعمال شوند، نه فقط روی Session.
        def patched_dukascopy_session():
            session = duka.create_session(retries=7)
            original_send = session.send

            def send_with_chart_headers(request, *args, **kwargs):
                request.headers.update({
                    "Origin": "https://chart.dukascopy.com",
                    "Referer": "https://chart.dukascopy.com",
                })
                return original_send(request, *args, **kwargs)

            session.send = send_with_chart_headers
            return session

        # بازار FX در آخر هفته تعطیل است؛ بازه تقویمی را برای پوشش تعداد کندل درخواستی بزرگ‌تر می‌گیریم.
        calendar_days = int(np.ceil((limit * minutes / 1440.0) * (7.0 / 5.0) * 1.15)) + 7
        end = now.replace(second=0, microsecond=0)
        start = end - timedelta(days=calendar_days)

        def download_with_feed(feed_version):
            candles = duka.fetch_candles(
                instrument=instrument,
                interval=interval_value,
                time_unit=unit,
                offer_side=duka.OfferSide.BID,
                start=start,
                end=end,
                version=feed_version,
                create_session=patched_dukascopy_session,
            )
            return list(candles)

        try:
            rows = download_with_feed(DUKASCOPY_FEED_VERSION)
        except Exception as exc:
            # اگر Feed V2 همچنان از سمت CloudFront رد شد، یک بار Feed V1 را امتحان می‌کنیم.
            # خطاهای دیگر را پنهان نمی‌کنیم تا داده ناقص/نامعتبر وارد تحلیل نشود.
            if DUKASCOPY_FEED_VERSION == 2 and ("403" in str(exc) or "Request blocked" in str(exc)):
                log.warning("Dukascopy V2 returned HTTP 403 for %s %s; retrying with V1", symbol, interval)
                try:
                    rows = download_with_feed(1)
                except Exception as fallback_exc:
                    raise RuntimeError(
                        f"دریافت تاریخچه Dukascopy برای {symbol} ({interval}) با Feed V2 و V1 ناموفق بود: {fallback_exc}"
                    ) from fallback_exc
            else:
                raise RuntimeError(f"دریافت تاریخچه Dukascopy برای {symbol} ({interval}) ناموفق بود: {exc}") from exc
        if not rows:
            raise ValueError(f"Dukascopy برای {symbol} ({interval}) کندلی برنگرداند")
        frame = _normalize_historical_frame(rows, symbol, interval).tail(limit)
        if len(frame) < limit:
            raise ValueError(
                f"تاریخچه Dukascopy کامل نیست: {len(frame)} کندل از {limit} کندل درخواستی برای {symbol} ({interval}) دریافت شد؛ بک‌تست با داده ناقص اجرا نشد"
            )
        try:
            frame.to_csv(cache_file)
        except Exception:
            log.warning("Historical cache write failed for %s %s", symbol, interval)
        _HISTORICAL_CACHE[key] = (time_module.time(), frame.copy())
        return frame.copy()

def add_indicators(df):
    out = df.copy()
    prev_close = out["Close"].shift(1)
    tr = pd.concat([(out["High"] - out["Low"]), (out["High"] - prev_close).abs(), (out["Low"] - prev_close).abs()], axis=1).max(axis=1)
    out["ATR"] = tr.rolling(14, min_periods=14).mean()
    out["EMA50"] = out["Close"].ewm(span=50, adjust=False).mean()
    out["EMA200"] = out["Close"].ewm(span=200, adjust=False).mean()
    return out


def _zone_state(df, origin_idx, lower, upper, direction):
    """Fresh = untouched; Touched = touched and rejected back with trend.

    A wick that runs through the distal edge invalidates the block. A mere overlap
    without a rejection is Pending and is deliberately not treated as a valid retest.
    """
    later = df.iloc[origin_idx + 1:]
    if later.empty:
        return "Fresh"
    touched = False
    rejected = False
    for _, candle in later.iterrows():
        low, high = float(candle["Low"]), float(candle["High"])
        close, opn = float(candle["Close"]), float(candle["Open"])
        overlaps = low <= upper and high >= lower
        if not overlaps:
            continue
        touched = True
        # عبور از لبه دور زون با سایه نیز زون را باطل می‌کند.
        crossed = low < lower if direction == "Bullish" else high > upper
        if crossed:
            return "Invalidated"
        # برخورد معتبر فقط وقتی است که کندل در جهت روند از زون پس زده شود.
        if direction == "Bullish":
            rejection = close > upper and close > opn
        else:
            rejection = close < lower and close < opn
        if rejection:
            rejected = True
    if rejected:
        return "Touched"
    return "Pending" if touched else "Fresh"


def find_swings(df, left=3, right=3):
    highs, lows = [], []
    h = df["High"].to_numpy()
    l = df["Low"].to_numpy()
    # فقط پیوت‌هایی که کندل‌های سمت راستشان بسته شده‌اند.
    for i in range(left, len(df) - right):
        if h[i] == np.max(h[i-left:i+right+1]) and np.sum(h[i-left:i+right+1] == h[i]) == 1:
            highs.append((i, float(h[i])))
        if l[i] == np.min(l[i-left:i+right+1]) and np.sum(l[i-left:i+right+1] == l[i]) == 1:
            lows.append((i, float(l[i])))
    return highs, lows


def _structure_events(df, left=3, right=3):
    """Return confirmed swing-break events without using pivots before right-side confirmation."""
    highs, lows = find_swings(df, left, right)
    high_by_confirm = {}
    low_by_confirm = {}
    for idx, price in highs:
        high_by_confirm.setdefault(idx + right, []).append((idx, price))
    for idx, price in lows:
        low_by_confirm.setdefault(idx + right, []).append((idx, price))

    active_high = active_low = None
    broken_high_idx = broken_low_idx = None
    last_direction = None
    events = []
    for i in range(1, len(df)):
        for pivot in high_by_confirm.get(i, []):
            active_high = pivot
        for pivot in low_by_confirm.get(i, []):
            active_low = pivot
        previous_close = float(df["Close"].iloc[i - 1])
        close = float(df["Close"].iloc[i])
        bullish = (active_high is not None and active_high[0] != broken_high_idx
                   and previous_close <= active_high[1] and close > active_high[1])
        bearish = (active_low is not None and active_low[0] != broken_low_idx
                   and previous_close >= active_low[1] and close < active_low[1])
        # If one candle closes through both opposing swing levels, direction is ambiguous.
        if bullish == bearish:
            continue
        direction = "BULLISH" if bullish else "BEARISH"
        pivot = active_high if bullish else active_low
        if bullish:
            broken_high_idx = pivot[0]
        else:
            broken_low_idx = pivot[0]
        event_type = "CHoCH" if last_direction and direction != last_direction else "BOS"
        events.append({"idx": i, "direction": direction, "type": event_type,
                       "level": float(pivot[1]),
                       "color": "#2563eb" if bullish else "#6b7280"})
        last_direction = direction
    return events, active_high, active_low


def detect_structure(df):
    """Classify the latest confirmed close-break as BOS or CHoCH."""
    if len(df) < 12:
        return "RANGING", None, None, None
    events, swing_high, swing_low = _structure_events(df)
    latest = events[-1] if events and events[-1]["idx"] == len(df) - 1 else None
    if latest is None:
        return "RANGING", None, swing_high, swing_low
    return latest["direction"], dict(latest), swing_high, swing_low


def detect_recent_structure(df, max_age=30):
    """Use the latest confirmed BOS/CHoCH while it remains structurally relevant."""
    if len(df) < 12:
        return "RANGING", None, None, None
    events, swing_high, swing_low = _structure_events(df)
    latest = next((event for event in reversed(events)
                   if len(df) - 1 - int(event["idx"]) <= max_age), None)
    if latest is None:
        return "RANGING", None, swing_high, swing_low
    return latest["direction"], dict(latest), swing_high, swing_low


def detect_order_blocks(df, lookback=LOOKBACK_ZONES, max_zones=12):
    """Detect structure-confirmed OBs with a practical displacement threshold.

    The prior implementation required a 1.2-ATR candle and searched only three
    preceding candles. This missed valid blocks formed by a multi-candle impulse.
    OBs remain tied to a confirmed close-break. Only untouched blocks or blocks
    with a confirmed rejection are retained; pending taps and breached blocks are excluded.
    """
    obs = []
    start = max(6, len(df) - lookback)
    structure_events, _, _ = _structure_events(df)
    for event in structure_events:
        impulse_idx = int(event["idx"])
        if impulse_idx < start:
            continue
        candle = df.iloc[impulse_idx]
        atr = float(candle["ATR"]) if np.isfinite(candle["ATR"]) else 0.0
        if atr <= 0:
            continue
        direction = "Bullish" if event["direction"] == "BULLISH" else "Bearish"
        candle_direction = "Bullish" if candle["Close"] > candle["Open"] else "Bearish"
        if direction != candle_direction:
            continue
        body = abs(float(candle["Close"] - candle["Open"]))
        candle_range = float(candle["High"] - candle["Low"])
        # شکست ساختار خودش تأیید اصلی است؛ آستانه جابه‌جایی را طوری می‌گیریم
        # که OBهای معتبر با حرکت چندکندلی از دست نروند.
        if body < 0.5 * atr and candle_range < 0.8 * atr:
            continue
        # آخرین کندل مخالف در هفت کندل قبل از شکست ساختار.
        source_idx = None
        for j in range(impulse_idx - 1, max(impulse_idx - 8, -1), -1):
            source = df.iloc[j]
            opposite = (source["Close"] < source["Open"] if direction == "Bullish"
                        else source["Close"] > source["Open"])
            if opposite:
                source_idx = j
                break
        if source_idx is None:
            continue
        source = df.iloc[source_idx]
        lower, upper = float(source["Low"]), float(source["High"])
        if not np.isfinite([lower, upper]).all() or upper <= lower:
            continue
        state = _zone_state(df, source_idx, lower, upper, direction)
        if state in ("Fresh", "Touched"):
            obs.append({"zone": (lower, upper), "idx": source_idx,
                        "impulse_idx": impulse_idx, "type": direction,
                        "status": state, "confirmed": True})
    # جدیدترین‌ها؛ یک OB برای یک کندل مبدأ تکرار نشود.
    unique = {}
    for ob in sorted(obs, key=lambda x: x["impulse_idx"], reverse=True):
        unique.setdefault((ob["idx"], ob["type"]), ob)
    return list(unique.values())[:max_zones]


def detect_fvgs(df, lookback=LOOKBACK_ZONES, max_zones=8):
    fvgs = []
    start = max(2, len(df) - lookback)
    for i in range(start, len(df)):
        # سه کندل: کندل اول i-2 و کندل سوم i
        if df["Low"].iloc[i] > df["High"].iloc[i-2]:
            lower, upper, direction = float(df["High"].iloc[i-2]), float(df["Low"].iloc[i]), "Bullish"
        elif df["High"].iloc[i] < df["Low"].iloc[i-2]:
            lower, upper, direction = float(df["High"].iloc[i]), float(df["Low"].iloc[i-2]), "Bearish"
        else:
            continue
        if upper <= lower:
            continue
        state = _zone_state(df, i, lower, upper, direction)
        if state in ("Fresh", "Touched"):
            fvgs.append({"zone": (lower, upper), "idx": i, "type": direction, "status": state})
    return sorted(fvgs, key=lambda x: x["idx"], reverse=True)[:max_zones]


def liquidity_levels(df, atr):
    highs, lows = find_swings(df.tail(90).reset_index(drop=True), 2, 2)
    tol = max(float(atr) * 0.12, 1e-9)
    levels = []
    for kind, pivots in (("EQH", highs), ("EQL", lows)):
        for a in range(len(pivots)):
            for b in range(a + 1, len(pivots)):
                if abs(pivots[a][1] - pivots[b][1]) <= tol:
                    levels.append({"type": kind, "level": (pivots[a][1] + pivots[b][1]) / 2,
                                   "start_idx": pivots[a][0], "end_idx": pivots[b][0]})
                    break
            if levels and levels[-1]["type"] == kind:
                break
    return levels


def detect_liquidity_sweep(df, levels):
    if len(df) < 2:
        return None
    candle = df.iloc[-1]
    for level in levels:
        price_level = level["level"]
        if level["type"] == "EQL" and candle["Low"] < price_level and candle["Close"] > price_level:
            return {"type": "BULLISH_SWEEP", "level": price_level}
        if level["type"] == "EQH" and candle["High"] > price_level and candle["Close"] < price_level:
            return {"type": "BEARISH_SWEEP", "level": price_level}
    return None


def drop_incomplete_last_candle(df, interval, now=None):
    """Drop the newest bar only when its timestamp proves it is still forming.

    Biquote timestamps are treated as candle-open times. If timestamps are absent,
    callers must not silently pretend the final bar is closed.
    """
    if not isinstance(df.index, pd.DatetimeIndex) or len(df) == 0:
        raise ValueError("برای تأیید بسته‌شدن کندل، timestamp معتبر از منبع داده لازم است")
    delta = timeframe_delta(interval)
    now = now or pd.Timestamp.now(tz="UTC")
    last_time = df.index[-1]
    if last_time.tzinfo is None:
        last_time = last_time.tz_localize("UTC")
    else:
        last_time = last_time.tz_convert("UTC")
    if last_time + delta > now:
        closed = df.iloc[:-1].copy()
        if len(closed) < 60:
            raise ValueError("پس از حذف کندل در حال تشکیل، داده بسته‌شده کافی نیست")
        return closed
    return df.copy()


def get_mtf_context(symbol):
    """Use Dukascopy historical candles for stable 1H/4H context."""
    directions = {}
    for tf in ("4h", "1h"):
        try:
            raw = fetch_historical_ohlc(symbol, tf, HISTORY_CANDLES)
            higher = add_indicators(drop_incomplete_last_candle(raw, tf))
            higher["EMA100"] = higher["Close"].ewm(span=100, adjust=False).mean()
            last = higher.iloc[-1]
            directions[tf] = ("BULLISH" if last["EMA50"] > last["EMA100"]
                              else "BEARISH" if last["EMA50"] < last["EMA100"] else "NEUTRAL")
        except Exception as exc:
            log.warning("Historical %s MTF unavailable for %s: %s", tf, symbol, exc)
            return "UNAVAILABLE"
    if directions["4h"] == directions["1h"] and directions["4h"] in ("BULLISH", "BEARISH"):
        return directions["4h"]
    if {directions["4h"], directions["1h"]} == {"BULLISH", "BEARISH"}:
        return "CONFLICT"
    return "MIXED"


def historical_mtf_context(ohlc_4h, ohlc_1h, signal_close_time):
    """Return 4H/1H direction from only fully closed candles, without repeated EMA recomputation."""
    directions = []
    for frame, tf in ((ohlc_4h, "4h"), (ohlc_1h, "1h")):
        if not isinstance(frame.index, pd.DatetimeIndex):
            return "UNAVAILABLE"
        close_times = frame.index + timeframe_delta(tf)
        idx = int(close_times.searchsorted(signal_close_time, side="right") - 1)
        if idx < 99:
            return "UNAVAILABLE"
        row = frame.iloc[idx]
        if "EMA50" in frame.columns and "EMA100" in frame.columns:
            ema50, ema100 = float(row["EMA50"]), float(row["EMA100"])
        else:
            available = frame.iloc[:idx + 1]["Close"]
            ema50 = available.ewm(span=50, adjust=False).mean().iloc[-1]
            ema100 = available.ewm(span=100, adjust=False).mean().iloc[-1]
        directions.append("BULLISH" if ema50 > ema100 else "BEARISH" if ema50 < ema100 else "NEUTRAL")
    if directions[0] == directions[1] and directions[0] in ("BULLISH", "BEARISH"):
        return directions[0]
    if set(directions) == {"BULLISH", "BEARISH"}:
        return "CONFLICT"
    return "MIXED"


def analyze_dataframe(df, symbol, interval, strategy, settings, mtf="UNAVAILABLE", drop_last=False, price_override=None):
    df = add_indicators(df)
    # در تحلیل زنده آخرین کندل کنار گذاشته می‌شود؛ در بک‌تست همه کندل‌های ورودی بسته‌شده‌اند.
    work = df.iloc[:-1].copy() if drop_last and len(df) > 3 else df.copy()
    if len(work) < 60:
        raise ValueError("پس از کنار گذاشتن کندل باز، داده بسته‌شده کافی نیست")
    last = work.iloc[-1]
    price = float(price_override) if price_override is not None else float(last["Close"])
    atr = float(last["ATR"])
    if not np.isfinite(atr) or atr <= 0:
        raise ValueError("ATR معتبر محاسبه نشد")

    # EMA100 به‌جای EMA200 انتخاب شده چون سقف تاریخچه برخی تایم‌فریم‌های Biquote کمتر از ۲۰۰ کندل است.
    ema100 = work["Close"].ewm(span=100, adjust=False).mean().iloc[-1]
    trend = "BULLISH" if last["EMA50"] > ema100 else "BEARISH"
    structure, bos, swing_high, swing_low = detect_recent_structure(work, max_age=30)
    obs = detect_order_blocks(work)
    fvgs = detect_fvgs(work)
    eq_levels = liquidity_levels(work, atr)
    liquidity_sweep = detect_liquidity_sweep(work, eq_levels)

    range_df = work.tail(50)
    dealing_high, dealing_low = float(range_df["High"].max()), float(range_df["Low"].min())
    midpoint = (dealing_high + dealing_low) / 2
    pd_zone = "DISCOUNT" if price < midpoint else "PREMIUM"

    # امتیاز کیفیت ستاپ (۰ تا ۱۰۰)؛ این عدد احتمال برد نیست.
    # شواهد مستقل امتیاز می‌گیرند؛ Sweep دیگر قفل اجباری PROP نیست.
    score = 0
    reasons = []
    direction = "BULLISH" if structure == "BULLISH" else "BEARISH" if structure == "BEARISH" else None
    body = abs(float(last["Close"] - last["Open"]))
    aligned_obs = [o for o in obs if direction and o["type"] == ("Bullish" if direction == "BULLISH" else "Bearish")]
    aligned_fvgs = [f for f in fvgs if direction and f["type"] == ("Bullish" if direction == "BULLISH" else "Bearish")]
    expected_sweep = "BULLISH_SWEEP" if direction == "BULLISH" else "BEARISH_SWEEP"
    sweep_aligned = bool(direction and liquidity_sweep and liquidity_sweep["type"] == expected_sweep)

    # ورود فقط روی برگشت تأییدشده از OB/FVG مجاز است؛ صرف وجود زون سیگنال نمی‌دهد.
    ob_retest_confirmed = False
    if direction:
        for ob in aligned_obs:
            lo, hi = ob["zone"]
            if direction == "BULLISH":
                # کل محدوده کندل باید با زون هم‌پوشانی داشته باشد؛ نفوذ سایه تا زیر کف OB
                # اگر قیمت بالای زون بسته شود، رد معتبر/جمع‌آوری نقدینگی محسوب می‌شود.
                valid_touch = (float(last["Low"]) <= hi and float(last["High"]) >= lo
                               and float(last["Close"]) > hi and float(last["Close"]) > float(last["Open"]))
            else:
                valid_touch = (float(last["High"]) >= lo and float(last["Low"]) <= hi
                               and float(last["Close"]) < lo and float(last["Close"]) < float(last["Open"]))
            if valid_touch:
                ob_retest_confirmed = True
                break

    fvg_retest_confirmed = False
    if direction:
        for zone in aligned_fvgs:
            lo, hi = zone["zone"]
            if direction == "BULLISH":
                # کل محدوده کندل باید با زون هم‌پوشانی داشته باشد؛ نفوذ سایه تا زیر کف OB
                # اگر قیمت بالای زون بسته شود، رد معتبر/جمع‌آوری نقدینگی محسوب می‌شود.
                valid_touch = (float(last["Low"]) <= hi and float(last["High"]) >= lo
                               and float(last["Close"]) > hi and float(last["Close"]) > float(last["Open"]))
            else:
                valid_touch = (float(last["High"]) >= lo and float(last["Low"]) <= hi
                               and float(last["Close"]) < lo and float(last["Close"]) < float(last["Open"]))
            if valid_touch:
                fvg_retest_confirmed = True
                break


    if direction:
        score += 20
        reasons.append("شکست ساختار معتبر در جهت ستاپ (+20)")
    if direction and trend == direction:
        score += 15
        reasons.append("روند EMA50/EMA100 هم‌جهت ساختار است (+15)")
    if body >= 1.0 * atr:
        score += 10
        reasons.append("قدرت کندل تأیید حداقل یک ATR است (+10)")
    elif body >= (0.6 if strategy == "PROP" else 0.8) * atr:
        score += 6
        reasons.append("قدرت کندل تأیید قابل قبول است (+6)")

    if aligned_obs:
        fresh_ob = any(o["status"] == "Fresh" for o in aligned_obs)
        points = 15 if fresh_ob else 9
        score += points
        reasons.append(f"OB هم‌جهت {'دست‌نخورده' if fresh_ob else 'برخوردکرده'} موجود است (+{points})")
    if ob_retest_confirmed:
        score += 20
        reasons.append("برخورد کنترل‌شده به OB و برگشت تأییدشده در جهت روند (+20)")
    elif aligned_obs:
        reasons.append("OB معتبر وجود دارد، اما هنوز برگشت تأییدشده روی آن رخ نداده است")
    if fvg_retest_confirmed:
        score += 12
        reasons.append("برخورد و برگشت تأییدشده از FVG (+12)")
    if aligned_fvgs:
        fresh_fvg = any(f["status"] == "Fresh" for f in aligned_fvgs)
        points = 12 if fresh_fvg else 7
        score += points
        reasons.append(f"FVG هم‌جهت {'دست‌نخورده' if fresh_fvg else 'برخوردکرده'} موجود است (+{points})")
    if eq_levels:
        reasons.append(f"سطح نقدینگی {eq_levels[0]['type']} شناسایی شده")
    if sweep_aligned:
        score += 12
        reasons.append("Sweep نقدینگی هم‌جهت تأیید شد (+12)")
    if (direction == "BULLISH" and pd_zone == "DISCOUNT") or (direction == "BEARISH" and pd_zone == "PREMIUM"):
        score += 6
        reasons.append(f"قیمت در ناحیه مناسب {pd_zone} قرار دارد (+6)")
    if mtf == direction and direction:
        score += 10
        reasons.append("روند 4H و 1H هم‌جهت ستاپ است (+10)")
    elif mtf in ("BULLISH", "BEARISH") and direction and mtf != direction:
        reasons.append("هشدار: روند تایم‌فریم بالاتر خلاف جهت ستاپ است")

    score = min(score, 100)
    signal, entry, sl, tp1, tp2, tp3 = "WAIT", None, None, None, None, None
    tps = [None] * 10
    has_ob = bool(aligned_obs)
    has_fvg = bool(aligned_fvgs)

    if strategy in ("SMC", "PROP"):
        zone_confirmation = ob_retest_confirmed
    elif strategy == "ICT":
        zone_confirmation = fvg_retest_confirmed and sweep_aligned
    else:  # COMBINED
        zone_confirmation = ob_retest_confirmed or fvg_retest_confirmed

    direction_confirmed = direction is not None and trend == direction
    momentum_floor = 0.35 if strategy == "PROP" else 0.5
    candle_range = max(float(last["High"] - last["Low"]), 1e-12)
    close_location = (float(last["Close"]) - float(last["Low"])) / candle_range
    candle_rejection = ((direction == "BULLISH" and close_location >= 0.70)
                        or (direction == "BEARISH" and close_location <= 0.30))
    momentum_confirmed = body >= momentum_floor * atr and candle_rejection

    def distance_to_nearest_zone(zones):
        return min((max(lo - price, 0.0, price - hi) for lo, hi in zones), default=float("inf"))

    ob_distance = distance_to_nearest_zone([z["zone"] for z in aligned_obs])
    fvg_distance = distance_to_nearest_zone([z["zone"] for z in aligned_fvgs])
    if strategy == "SMC":
        late_entry_ok = ob_distance <= 2.5 * atr
    elif strategy == "ICT":
        late_entry_ok = fvg_distance <= 2.5 * atr
    elif strategy == "PROP":
        late_entry_ok = min(ob_distance, fvg_distance) <= 1.0 * atr
    else:
        late_entry_ok = min(ob_distance, fvg_distance) <= 2.5 * atr

    # ورود فقط وقتی مجاز است که 1H و 4H با جهت معامله همسو باشند.
    mtf_acceptable = (mtf == direction) or (strategy == "PROP" and mtf == "MIXED")
    score_floor = 65
    mandatory = bool(direction_confirmed and momentum_confirmed and zone_confirmation
                     and mtf_acceptable and late_entry_ok)

    if mandatory and score >= score_floor:
        entry = price
        risk = float(settings.get("atr_mult", 1.5)) * atr
        if direction == "BULLISH":
            signal, sl = "BUY", entry - risk
            tps = [entry + risk * multiple for multiple in range(1, 11)]
        else:
            signal, sl = "SELL", entry + risk
            tps = [entry - risk * multiple for multiple in range(1, 11)]
        tp1, tp2, tp3 = tps[0], tps[1], tps[2]
        levels_valid = (all(np.isfinite(v) for v in (entry, sl, *tps))
                        and ((signal == "BUY" and sl < entry < tps[0] < tps[1] < tps[-1])
                             or (signal == "SELL" and sl > entry > tps[0] > tps[1] > tps[-1])))
        if not levels_valid:
            signal, entry, sl, tp1, tp2, tp3 = "WAIT", None, None, None, None, None
            tps = [None] * 10
            reasons.append("سطوح ورود و مدیریت ریسک معتبر نیستند؛ سیگنال لغو شد")
        else:
            reasons.append("شروط اصلی جهت، روند، مومنتوم و زون برقرار است؛ سیگنال صادر شد")
    else:
        if not direction:
            reasons.append("شکست ساختار معتبر وجود ندارد؛ ورود مسدود است")
        if direction and trend != direction:
            reasons.append("روند تایم‌فریم با جهت ساختار هم‌سو نیست")
        if not zone_confirmation:
            if strategy in ("SMC", "PROP"):
                if aligned_obs:
                    reasons.append("ورود مسدود شد: زون OB هم‌جهت وجود دارد، اما برگشت تأییدی از آن ثبت نشده است")
                else:
                    reasons.append("ورود مسدود شد: برای این استراتژی OB هم‌جهت معتبر وجود ندارد؛ FVG به‌تنهایی مجوز ورود نیست")
            elif strategy == "ICT":
                if aligned_fvgs and not sweep_aligned:
                    reasons.append("ورود مسدود شد: برگشت تأییدی از FVG همراه با Sweep هم‌جهت وجود ندارد")
                elif aligned_fvgs:
                    reasons.append("ورود مسدود شد: برگشت تأییدی از FVG ثبت نشده است")
                else:
                    reasons.append("ورود مسدود شد: FVG هم‌جهت معتبر وجود ندارد")
            else:
                reasons.append("ورود مسدود شد: برگشت تأییدی از OB یا FVG هم‌جهت ثبت نشده است")
        if not momentum_confirmed:
            reasons.append(f"قدرت کندل برای ورود کافی نیست (حداقل {momentum_floor:.1f} ATR)")
        if not mtf_acceptable:
            if mtf == "UNAVAILABLE":
                reasons.append("داده 4H/1H در دسترس نیست؛ وضعیت MTF قابل ارزیابی نیست")
            elif mtf == "MIXED":
                reasons.append("جهت روند 4H و 1H کاملاً مشخص یا همسو نیست")
            elif mtf == "CONFLICT":
                reasons.append("روند 4H و 1H خلاف یکدیگر است؛ ورود مسدود شد")
            else:
                reasons.append("روند تایم‌فریم بالاتر خلاف جهت ستاپ است")
        if not late_entry_ok:
            reasons.append("قیمت از نزدیک‌ترین زون هم‌جهت بیش از حد فاصله گرفته؛ ورود دیرهنگام مسدود شد")
        if score < score_floor:
            reasons.append(f"امتیاز کیفیت ستاپ به حداقل {score_floor} نرسیده است")

    digits = 2 if "XAU" in symbol else (3 if "JPY" in symbol else 5)
    return {
        "signal": signal, "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "tp3": tp3,
        **{f"tp{i+1}": tps[i] for i in range(10)},
        "obs": obs, "fvgs": fvgs, "bos": bos, "trend": trend, "mtf": mtf,
        "eq_levels": eq_levels, "liquidity_sweep": liquidity_sweep, "score": score, "reasons": reasons, "digits": digits,
        "symbol": symbol, "tf": interval, "strategy": strategy, "atr": atr,
        "current_price": float(price),
        "pd_zone": pd_zone, "dealing_high": dealing_high, "dealing_low": dealing_low,
        "direction": direction,
        "direction_confirmed": bool(direction_confirmed),
        "momentum_confirmed": bool(momentum_confirmed),
        "zone_confirmation": bool(zone_confirmation),
        "mtf_acceptable": bool(mtf_acceptable),
        "late_entry_ok": bool(late_entry_ok),
        "score_floor_pass": bool(score >= score_floor),
        "asof": str(work.index[-1])
    }


def fetch_dxy_context(signal=None):
    """Fetch DXY trend for display-only risk context; never changes the trading signal."""
    try:
        url = "https://query1.finance.yahoo.com/v8/finance/chart/DX-Y.NYB"
        response = requests.get(
            url,
            params={"range": "5d", "interval": "60m", "includePrePost": "false"},
            headers={"User-Agent": "Mozilla/5.0"}, timeout=8,
        )
        response.raise_for_status()
        payload = response.json()
        result = (payload.get("chart", {}).get("result") or [None])[0]
        if not result:
            raise ValueError("پاسخ منبع DXY خالی است")
        quotes = result.get("indicators", {}).get("quote", [{}])[0]
        closes = [float(x) for x in (quotes.get("close") or []) if x is not None and np.isfinite(float(x))]
        if len(closes) < 12:
            raise ValueError("تعداد داده‌های معتبر DXY کافی نیست")
        series = pd.Series(closes, dtype="float64")
        ema_fast = float(series.ewm(span=9, adjust=False).mean().iloc[-1])
        ema_slow = float(series.ewm(span=21, adjust=False).mean().iloc[-1])
        last = float(series.iloc[-1])
        prior = float(series.iloc[-7])
        change_pct = ((last / prior) - 1.0) * 100.0 if prior else 0.0
        if ema_fast > ema_slow and last >= ema_fast:
            trend = "BULLISH"
            trend_fa = "صعودی؛ دلار در حال تقویت است"
        elif ema_fast < ema_slow and last <= ema_fast:
            trend = "BEARISH"
            trend_fa = "نزولی؛ دلار در حال تضعیف است"
        else:
            trend = "NEUTRAL"
            trend_fa = "خنثی یا بدون جهت روشن"

        risk = "نامشخص"
        risk_fa = "برای این وضعیت سیگنال، هشدار جهت‌دار صادر نمی‌شود"
        if signal in ("BUY", "SELL") and trend in ("BULLISH", "BEARISH"):
            # نمادهای این ربات (جفت‌ارزهای XXXUSD و طلا) معمولاً با DXY رابطه معکوس دارند؛
            # این فقط هشدار زمینه‌ای است و هیچ‌گاه سیگنال یا امتیاز را تغییر نمی‌دهد.
            opposing = (signal == "BUY" and trend == "BULLISH") or (signal == "SELL" and trend == "BEARISH")
            risk = "HIGH" if opposing else "LOW"
            if opposing:
                risk_fa = f"هشدار: حرکت فعلی DXY می‌تواند برخلاف معامله {signal} فشار ایجاد کند؛ ورود ریسک بیشتری دارد"
            else:
                risk_fa = f"حرکت فعلی DXY با جهت {signal} هم‌راستاست؛ این فقط تأیید نسبی است، نه تضمین"
        return {
            "available": True, "trend": trend, "trend_fa": trend_fa,
            "value": last, "change_pct": change_pct,
            "risk": risk, "risk_fa": risk_fa,
            "source": "Yahoo Finance chart data", "asof": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as exc:
        log.warning("DXY data unavailable: %s", exc)
        return {"available": False, "trend": "UNAVAILABLE", "trend_fa": "داده معتبر DXY در دسترس نیست",
                "risk": "UNKNOWN", "risk_fa": "وضعیت DXY قابل ارزیابی نیست؛ تحلیل اصلی بدون آن ادامه یافت"}


def analyze_market(symbol="AUDUSD", interval="15m", strategy="COMBINED", user_id=0):
    try:
        if interval not in TIMEFRAMES:
            raise ValueError("تایم‌فریم تحلیل باید یکی از 1m، 5m، 15m، 30m، 1h، 4h یا 1d باشد")
        settings = get_user_settings(user_id) if user_id else {"atr_mult": 1.5, "rr_ratio": 2.0, "dxy_filter": 0}
        # ساختار و زون‌ها از آرشیو Dukascopy؛ قیمت تازه از Biquote.
        df = fetch_historical_ohlc(symbol, interval, HISTORY_CANDLES)
        live_df = drop_incomplete_last_candle(fetch_ohlc(symbol, interval, MAX_DATA_LIMIT), interval)
        live_price = float(live_df["Close"].iloc[-1])
        df = drop_incomplete_last_candle(df, interval)
        mtf = get_mtf_context(symbol)
        sd = analyze_dataframe(df, symbol, interval, strategy, settings, mtf, drop_last=False, price_override=live_price)
        # DXY فقط در تحلیل زنده و فقط در صورت فعال بودن تنظیم کاربر خوانده می‌شود.
        if int(settings.get("dxy_filter", 0) or 0) == 1:
            sd["dxy"] = fetch_dxy_context(sd.get("signal"))
        sd["data_source"] = "Dukascopy history + Biquote live price"
        return df, sd, None
    except Exception as exc:
        log.exception("Analysis failed")
        return None, None, str(exc)


# ============================================================
# Chart: 150 candles + accurate zone coordinates
# ============================================================
def generate_chart(df, sd):
    fig = None
    try:
        plot_data = df.tail(CHART_CANDLES).copy()
        if len(plot_data) < 20:
            return None
        mc = mpf.make_marketcolors(up="#2563eb", down="#9ca3af", edge="inherit", wick="inherit")
        style = mpf.make_mpf_style(marketcolors=mc, gridstyle="-", y_on_right=True,
            facecolor="white", edgecolor="white", figcolor="white", gridcolor="#eeeeee",
            rc={"axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black", "font.size": 8})
        fig, axes = mpf.plot(plot_data, type="candle", style=style, volume=False, returnfig=True,
            figsize=(14, 8), xrotation=0, tight_layout=True,
            scale_padding={"left": 0.25, "right": 0.25, "top": 0.7, "bottom": 0.7})
        ax = axes[0]
        ax.set_xticklabels([])
        # ناحیه قیمت سمت راست باریک‌تر: فونت و فاصله برچسب‌ها کاهش می‌یابد، نه عرض کندل‌ها.
        ax.tick_params(axis="y", labelsize=6, pad=1, length=2)
        ax.yaxis.set_label_position("right")
        ax.yaxis.tick_right()
        start_global = len(df) - len(plot_data)
        last_x = len(plot_data) - 1
        right_x = last_x + 5
        ax.set_xlim(-1, right_x)

        for ob in sd.get("obs", []):
            # اگر کندل مبدأ OB قدیمی‌تر از پنجره نمودار باشد، زون معتبر را
            # از لبه چپ نمودار رسم می‌کنیم؛ در غیر این صورت اصلاً دیده نمی‌شد.
            x0 = max(0, int(ob["idx"]) - start_global)
            if x0 < len(plot_data):
                low, high = ob["zone"]
                color = "#2563eb" if ob["type"] == "Bullish" else "#6b7280"
                ax.add_patch(patches.Rectangle((x0, low), right_x-x0, high-low,
                    linewidth=0.9, edgecolor=color, facecolor=color, alpha=0.10, zorder=1))
                ax.text(x0 + 1, (low+high)/2, f"{ob['type']} OB · {ob['status']}", fontsize=6,
                    color=color, va="center", ha="left", zorder=4)
        if not sd.get("obs"):
            ax.text(0.01, 0.98, "No valid OB in lookback", transform=ax.transAxes,
                    fontsize=7, color="#6b7280", ha="left", va="top",
                    bbox={"facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.85})
        for fvg in sd.get("fvgs", []):
            x0 = max(0, int(fvg["idx"]) - start_global)
            if x0 < len(plot_data):
                low, high = fvg["zone"]
                color = "#2563eb" if fvg["type"] == "Bullish" else "#6b7280"
                ax.add_patch(patches.Rectangle((x0, low), right_x-x0, high-low,
                    linewidth=0.7, linestyle="--", edgecolor=color, facecolor=color, alpha=0.08, zorder=1))
                ax.text(x0 + 1, (low+high)/2, f"{fvg['type']} FVG · {fvg['status']}", fontsize=6,
                    color=color, va="center", ha="left", zorder=4)
        for eq in sd["eq_levels"]:
            x0 = eq["start_idx"] + max(0, len(df) - 90 - start_global)
            ax.plot([x0, right_x], [eq["level"], eq["level"]], color="#9333ea", linewidth=0.8, zorder=2)
            ax.text(right_x-0.2, eq["level"], f"{eq['type']}", fontsize=6, color="white",
                    bbox={"facecolor": "#9333ea", "edgecolor": "none"}, ha="right", va="bottom")
        if sd.get("bos"):
            b = sd["bos"]
            ax.axhline(b["level"], color=b["color"], linewidth=1.0, linestyle=":", zorder=2)
            ax.text(right_x-0.2, b["level"], f" {b['type']} ", fontsize=7, color="white",
                    bbox={"facecolor": b["color"], "edgecolor": "none"}, ha="right", va="bottom")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor="white")
        buf.seek(0)
        return buf
    except Exception:
        log.exception("Chart generation failed")
        return None
    finally:
        if fig is not None:
            plt.close(fig)


# ============================================================
# Backtest using the same closed-candle signal engine
# ============================================================
def timeframe_delta(tf):
    return {
        "1m": timedelta(minutes=1), "5m": timedelta(minutes=5),
        "15m": timedelta(minutes=15), "30m": timedelta(minutes=30),
        "1h": timedelta(hours=1), "4h": timedelta(hours=4),
        "1d": timedelta(days=1),
    }[tf]


def generate_backtest_trade_chart(df, trade, tf):
    """Render a compact trade chart; every horizontal annotation starts at its event candle."""
    fig = None
    try:
        entry_idx = int(trade["entry_idx"])
        exit_idx = int(trade["exit_idx"])
        left = max(0, entry_idx - 55)
        right = min(len(df), max(exit_idx + 8, entry_idx + 12))
        plot_data = df.iloc[left:right].copy()
        if len(plot_data) < 5:
            return None
        mc = mpf.make_marketcolors(up="#2563eb", down="#9ca3af", edge="inherit", wick="inherit")
        style = mpf.make_mpf_style(marketcolors=mc, gridstyle="-", y_on_right=True,
            facecolor="white", edgecolor="white", figcolor="white", gridcolor="#eeeeee",
            rc={"axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black", "font.size": 8})
        fig, axes = mpf.plot(plot_data, type="candle", style=style, volume=False, returnfig=True,
            figsize=(12, 7), xrotation=0, tight_layout=True)
        ax = axes[0]
        ax.yaxis.tick_right()
        ax.tick_params(axis="y", labelsize=7)
        local_entry = entry_idx - left
        local_exit = exit_idx - left
        right_x = len(plot_data) - 1

        def segment(price, label, color, x0, x1=right_x, alpha=0.9, linestyle="--", width=1.0):
            x0 = max(0, min(int(x0), right_x))
            x1 = max(x0, min(int(x1), right_x))
            ax.plot([x0, x1], [price, price], color=color, linewidth=width,
                    linestyle=linestyle, alpha=alpha, zorder=3)
            ax.text(x1, price, f" {label} {price:.{trade['digits']}f} ", fontsize=5.5,
                    color="white", ha="right", va="bottom",
                    bbox={"facecolor": color, "edgecolor": "none", "alpha": 0.88}, zorder=5)

        segment(float(trade["entry"]), "ENTRY", "#2563eb", local_entry, width=1.2)
        segment(float(trade["sl"]), "SL", "#dc2626", local_entry, width=1.1)

        # Show TP levels only from entry until their touch/exit area, not across the whole chart.
        target_touch_indices = trade.get("target_touch_indices", {})
        visible_targets = set(trade.get("targets_hit", [])) | {int(trade.get("max_tp_reached", 0))}
        for target_no, target_price in enumerate(trade.get("tps", []), start=1):
            if target_no in visible_targets:
                touch_idx = target_touch_indices.get(target_no, exit_idx)
                segment(float(target_price), f"TP{target_no}", "#16a34a", local_entry,
                        max(local_entry, int(touch_idx) - left), alpha=0.65,
                        linestyle=":", width=0.85)

        # Break-even is drawn from the candle where TP2 was actually reached.
        be_idx = trade.get("break_even_idx")
        if be_idx is not None and int(trade.get("max_tp_reached", 0)) >= 2:
            segment(float(trade["entry"]), "BE", "#d97706", int(be_idx) - left,
                    max(int(be_idx) - left, local_exit), width=1.0)

        # Structure and liquidity lines begin at their own source event/pivot.
        for ann in trade.get("chart_annotations", []):
            x0 = int(ann.get("idx", entry_idx)) - left
            if x0 <= right_x:
                segment(float(ann["level"]), ann["label"], ann["color"], x0,
                        max(x0, local_exit), alpha=0.82, linestyle=ann.get("linestyle", "-"), width=0.9)

        ax.scatter([local_entry], [trade["entry"]], marker="^" if trade["direction"] == "BUY" else "v",
                   s=65, color="#2563eb", zorder=6)
        exit_price = float(trade.get("exit_price", df["Close"].iloc[exit_idx]))
        ax.scatter([local_exit], [exit_price], marker="o", s=45,
                   color="#16a34a" if trade["outcome"] == "WIN" else ("#dc2626" if trade["outcome"] == "LOSS" else "#d97706"), zorder=6)
        result_fa = "برد" if trade["outcome"] == "WIN" else ("باخت" if trade["outcome"] == "LOSS" else "بدون نتیجه")
        ax.set_title(f"{trade['symbol']} | {tf} | {trade['direction']} | {result_fa}", fontsize=11)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=145, bbox_inches="tight", facecolor="white")
        buf.seek(0)
        return buf
    except Exception:
        log.exception("Backtest trade chart generation failed")
        return None
    finally:
        if fig is not None:
            plt.close(fig)


def simulate_multitarget_trade(df, start_idx, direction, entry, sl, targets, horizon=20):
    """Keep the full position open: targets are milestones, not partial exits.

    At TP2 the stop moves to breakeven and remains fixed there. After TP2,
    a confirmed opposite BOS/CHoCH closes the full position. If neither event
    occurs, the breakeven stop or the time horizon closes the full position.
    """
    risk = abs(float(entry) - float(sl))
    if risk <= 0:
        raise ValueError("فاصله استاپ معتبر نیست")
    if direction not in ("BUY", "SELL"):
        raise ValueError("جهت معامله نامعتبر است")

    hit_targets = []
    target_touch_indices = {}
    stop_moves = []
    active_stop = float(sl)
    break_even_idx = None
    exit_idx = min(start_idx + horizon - 1, len(df) - 1)
    exit_price = float(df["Close"].iloc[exit_idx])
    exit_reason = "TIME_LIMIT"
    direction_sign = 1.0 if direction == "BUY" else -1.0

    for j in range(start_idx, min(start_idx + horizon, len(df))):
        candle = df.iloc[j]
        candle_open = float(candle["Open"])
        candle_high = float(candle["High"])
        candle_low = float(candle["Low"])

        # Stop active before this candle is checked first (conservative gap handling).
        if direction == "BUY":
            stop_hit = candle_low <= active_stop
            stop_fill = min(active_stop, candle_open) if stop_hit else active_stop
        else:
            stop_hit = candle_high >= active_stop
            stop_fill = max(active_stop, candle_open) if stop_hit else active_stop
        if stop_hit:
            exit_idx, exit_price = j, float(stop_fill)
            exit_reason = "BREAK_EVEN_AFTER_TP2" if break_even_idx is not None else "SL"
            break

        # Record milestone touches only; no volume is closed at TP1..TP10.
        if direction == "BUY":
            touched = [k for k, target in enumerate(targets, 1)
                       if k not in hit_targets and candle_high >= float(target)]
        else:
            touched = [k for k, target in enumerate(targets, 1)
                       if k not in hit_targets and candle_low <= float(target)]
        for target_no in touched:
            hit_targets.append(target_no)
            target_touch_indices[target_no] = j
            if target_no == 2 and break_even_idx is None:
                active_stop = float(entry)
                break_even_idx = j
                stop_moves.append({"after_tp": 2, "stop": active_stop, "type": "BREAK_EVEN"})

        # After TP2, close the entire position only on a confirmed opposite structure event.
        if break_even_idx is not None and j >= break_even_idx + 1 and j >= 12:
            try:
                events, _, _ = _structure_events(df.iloc[:j + 1])
                latest_event = events[-1] if events and int(events[-1]["idx"]) == j else None
            except Exception:
                latest_event = None
            reversal_direction = "BEARISH" if direction == "BUY" else "BULLISH"
            if latest_event and latest_event.get("direction") == reversal_direction:
                exit_price = float(candle["Close"])
                exit_idx = j
                exit_reason = f"REVERSAL_{latest_event.get('type', 'BOS_CHOCH')}"
                break

    # The complete position is closed at the stop, confirmed reversal, or horizon.
    final_close = float(exit_price)
    realized_r = direction_sign * (final_close - float(entry)) / risk
    return {
        "outcome": "WIN" if realized_r > 1e-9 else ("LOSS" if realized_r < -1e-9 else "UNRESOLVED"),
        "exit_idx": exit_idx, "exit_price": final_close,
        "r_multiple": float(realized_r), "targets_hit": hit_targets,
        "target_touch_indices": target_touch_indices,
        "max_tp_reached": max(hit_targets, default=0), "exit_reason": exit_reason,
        "active_stop": float(active_stop), "stop_moves": stop_moves,
        "break_even_idx": break_even_idx,
        "remaining_fraction": 0.0,
    }


def run_backtest(symbol, tf, months, strategy, user_id, initial_balance=10000.0, risk_pct=1.0):
    try:
        initial_balance = float(initial_balance)
        risk_pct = float(risk_pct)
        if not np.isfinite(initial_balance) or initial_balance <= 0:
            return "⚠️ سرمایه اولیه باید عددی بزرگ‌تر از صفر باشد."
        if not np.isfinite(risk_pct) or not 0 < risk_pct <= 5:
            return "⚠️ ریسک هر معامله باید بیشتر از صفر و حداکثر ۵ درصد باشد."
        if int(months) not in (1, 3):
            return "⚠️ فقط بازه‌های ۱ و ۳ ماه برای بک‌تست فعال هستند."
        if tf not in BACKTEST_TIMEFRAMES:
            return "⚠️ تایم‌فریم بک‌تست فقط می‌تواند 15m، 1h یا 4h باشد."
        # برای بازه 3ماهه M15، کندل‌های پیش‌نیاز EMA/ساختار نیز جداگانه لحاظ می‌شوند.
        minutes_per_bar = {"15m": 15, "1h": 60, "4h": 240}[tf]
        required_bars = int(np.ceil(months * 31 * 24 * 60 / minutes_per_bar)) + 300
        history_limit = max(HISTORY_CANDLES, required_bars)
        df = fetch_historical_ohlc(symbol, tf, history_limit)
        if len(df) < 250:
            return f"⚠️ داده کافی نیست؛ فقط {len(df)} کندل دریافت شد. نتیجه‌ای محاسبه نشد."
        if not isinstance(df.index, pd.DatetimeIndex):
            return "⚠️ منبع داده timestamp معتبر ندارد؛ بک‌تست تقویمی قابل تأیید نیست."
        df = drop_incomplete_last_candle(df, tf)
        end_time = df.index[-1]
        start_required = end_time - pd.DateOffset(months=months)
        actual_start = df.index[0]
        if actual_start > start_required:
            covered_days = max(0, (end_time - actual_start).total_seconds() / 86400)
            return (f"⚠️ داده تاریخی کافی نیست.\n\nدرخواست: {months} ماه برای {symbol} ({tf})\n"
                    f"پوشش واقعی داده Dukascopy: حدود {covered_days:.1f} روز\n"
                    f"تعداد کندل دریافتی: {len(df)}\n\n"
                    "آرشیو دریافتی برای این بازه کافی نیست؛ آمار ناقص یا ساختگی نمایش داده نمی‌شود.")
        test_start_idx = int(df.index.searchsorted(start_required))
        if test_start_idx < 220:
            return (f"⚠️ تاریخچه پیش‌نیاز کافی نیست. برای گرم‌شدن EMA100 و ساختار بازار حدود ۲۲۰ کندل قبل از شروع بازه لازم است؛ "
                    f"فقط {test_start_idx} کندل پیش‌نیاز در دسترس است.")
        settings = get_user_settings(user_id)
        # دریافت تاریخچه مستقل 4H و 1H برای بازسازی MTF در هر نقطه بک‌تست؛
        # استفاده از وضعیت فعلی بازار در گذشته باعث look-ahead می‌شد.
        try:
            mtf_4h = fetch_historical_ohlc(symbol, "4h", HISTORY_CANDLES)
            mtf_1h = fetch_historical_ohlc(symbol, "1h", HISTORY_CANDLES)
        except Exception as exc:
            return f"⚠️ تاریخچه 4H/1H برای بک‌تست در دسترس نیست؛ نتیجه قابل اتکا تولید نمی‌شود: {exc}"
        if not isinstance(mtf_4h.index, pd.DatetimeIndex) or not isinstance(mtf_1h.index, pd.DatetimeIndex):
            return "⚠️ timestamp تاریخچه 4H/1H معتبر نیست؛ بک‌تست چندتایم‌فریمی متوقف شد."
        for mtf_frame in (mtf_4h, mtf_1h):
            mtf_frame["EMA50"] = mtf_frame["Close"].ewm(span=50, adjust=False).mean()
            mtf_frame["EMA100"] = mtf_frame["Close"].ewm(span=100, adjust=False).mean()
        # برای محاسبه EMA100 در اولین کندل دوره نیز باید حداقل 100 کندل بسته‌شده MTF موجود باشد.
        earliest_4h = mtf_4h.index[0] + 100 * timeframe_delta("4h")
        earliest_1h = mtf_1h.index[0] + 100 * timeframe_delta("1h")
        if earliest_4h > start_required or earliest_1h > start_required:
            return ("⚠️ تاریخچه 4H/1H برای پوشش کامل ابتدای بازه بک‌تست کافی نیست.\n"
                    f"شروع درخواستی: {start_required}\n"
                    f"اولین زمان قابل محاسبه MTF: {max(earliest_4h, earliest_1h)}\n"
                    "برای جلوگیری از حذف پنهانی معاملات ابتدای بازه، نتیجه ناقص محاسبه نشد.")
        wins = losses = unresolved = ambiguous = 0
        total_r = 0.0
        trades = []
        side_stats = {
            "BUY": {"wins": 0, "losses": 0, "r": 0.0},
            "SELL": {"wins": 0, "losses": 0, "r": 0.0},
        }
        # فیلتر مومنتوم با آستانه هر استراتژی هماهنگ است؛ PROP از 0.6 ATR استفاده می‌کند.
        precomputed = add_indicators(df)
        candidate_bars = 0
        skipped_momentum_prefilter = 0
        skipped_mtf_unavailable = 0
        skipped_mtf_mixed = 0
        skipped_mtf_conflict = 0
        allowed_mtf_mixed = 0
        rejected_wait = 0
        skipped_entry_gap = 0
        score_samples = []
        direction_candidates = {"BUY": 0, "SELL": 0}
        rejection_diagnostics = {
            side: {key: 0 for key in ("trend", "momentum", "zone", "mtf", "distance", "score")}
            for side in ("BUY", "SELL")
        }
        no_structure_direction = 0
        # هر سیگنال با پنجره آینده حداکثر 20 کندل ارزیابی می‌شود.
        i = max(220, test_start_idx)
        last_exit = -1
        while i < len(df) - 1:
            if i <= last_exit:
                i += 1
                continue
            pre = precomputed.iloc[i]
            pre_atr = float(pre["ATR"]) if np.isfinite(pre["ATR"]) else 0.0
            momentum_floor = 0.35 if strategy == "PROP" else 0.5
            if pre_atr <= 0 or abs(float(pre["Close"] - pre["Open"])) < momentum_floor * pre_atr:
                skipped_momentum_prefilter += 1
                i += 1
                continue
            candidate_bars += 1
            # پنجره علّی 400 کندلی برای warm-up EMA100 و تشخیص ساختار؛ داده آینده وارد نمی‌شود.
            hist = df.iloc[max(0, i - 400):i+1]
            try:
                signal_close_time = hist.index[-1] + timeframe_delta(tf)
                mtf_at_signal = historical_mtf_context(mtf_4h, mtf_1h, signal_close_time)
                sd = analyze_dataframe(hist, symbol, tf, strategy, settings, mtf=mtf_at_signal, drop_last=False)
            except Exception:
                i += 1
                continue
            score_samples.append(float(sd.get("score", 0)))
            candidate_direction = sd.get("direction")
            candidate_side = "BUY" if candidate_direction == "BULLISH" else ("SELL" if candidate_direction == "BEARISH" else None)
            if candidate_side:
                direction_candidates[candidate_side] += 1
                checks = {
                    "trend": sd.get("direction_confirmed", False),
                    "momentum": sd.get("momentum_confirmed", False),
                    "zone": sd.get("zone_confirmation", False),
                    "mtf": sd.get("mtf_acceptable", False),
                    "distance": sd.get("late_entry_ok", False),
                    "score": sd.get("score_floor_pass", False),
                }
                for key, passed in checks.items():
                    if not passed:
                        rejection_diagnostics[candidate_side][key] += 1
            else:
                no_structure_direction += 1

            # Count MTF exclusions only after measuring the underlying structural direction.
            if mtf_at_signal == "UNAVAILABLE":
                skipped_mtf_unavailable += 1
                i += 1
                continue
            if mtf_at_signal == "CONFLICT":
                skipped_mtf_conflict += 1
                i += 1
                continue
            if mtf_at_signal == "MIXED" and strategy != "PROP":
                skipped_mtf_mixed += 1
                i += 1
                continue
            if mtf_at_signal == "MIXED" and strategy == "PROP":
                allowed_mtf_mixed += 1
            if sd["signal"] not in ("BUY", "SELL"):
                rejected_wait += 1
                i += 1
                continue
            # ورود در Open کندل بعدی؛ از استفاده خوش‌بینانه از Close سیگنال جلوگیری می‌شود.
            entry = float(df["Open"].iloc[i+1])
            signal_reference = float(sd.get("current_price", hist["Close"].iloc[-1]))
            signal_atr = float(sd["atr"])
            # اگر بازار بین بسته‌شدن کندل سیگنال و اجرای واقعی بیش از 0.25 ATR
            # گپ بزند، ورود دیرهنگام/بدقیمت حذف می‌شود.
            entry_gap_atr = abs(entry - signal_reference) / signal_atr if signal_atr > 0 else float("inf")
            if entry_gap_atr > 0.25:
                skipped_entry_gap += 1
                i += 1
                continue
            risk = float(settings.get("atr_mult", 1.5)) * signal_atr
            if entry is None or risk <= 0:
                i += 1
                continue
            direction = sd["signal"]
            if direction == "BUY":
                sl = entry - risk
                tps = [entry + risk * multiple for multiple in range(1, 11)]
            else:
                sl = entry + risk
                tps = [entry - risk * multiple for multiple in range(1, 11)]
            simulation = simulate_multitarget_trade(
                df, i + 1, direction, entry, sl, tps, horizon=20
            )
            outcome = simulation["outcome"]
            actual_exit_idx = simulation["exit_idx"]
            digits = int(sd.get("digits", 5))
            trade_reasons = list(sd.get("reasons", []))
            if sd.get("bos"):
                trade_reasons.insert(0, f"ساختار بازار: {sd['bos'].get('type', 'BOS/CHoCH')}")
            if sd.get("liquidity_sweep"):
                trade_reasons.append(f"Sweep نقدینگی: {sd['liquidity_sweep'].get('type', 'تأییدشده')}")
            chart_annotations = []
            hist_global_start = i - len(hist) + 1
            if sd.get("bos"):
                b = sd["bos"]
                chart_annotations.append({"idx": hist_global_start + int(b.get("idx", len(hist)-1)),
                    "level": float(b["level"]), "label": b.get("type", "BOS/CHoCH"),
                    "color": b.get("color", "#9333ea"), "linestyle": ":"})
            for eq in sd.get("eq_levels", []):
                chart_annotations.append({"idx": hist_global_start + max(0, len(hist) - 90) + int(eq.get("start_idx", 0)),
                    "level": float(eq["level"]), "label": eq.get("type", "Liquidity"),
                    "color": "#9333ea", "linestyle": "-"})
            if sd.get("liquidity_sweep"):
                sweep = sd["liquidity_sweep"]
                chart_annotations.append({"idx": i, "level": float(sweep["level"]),
                    "label": sweep.get("type", "Sweep"), "color": "#d97706", "linestyle": "--"})
            trades.append({
                "stamp": sd["asof"], "outcome": outcome, "score": sd["score"],
                "direction": direction, "entry": entry, "sl": sl, "tp": tps[0], "tps": tps,
                "entry_idx": i + 1, "exit_idx": actual_exit_idx,
                "exit_price": simulation["exit_price"], "r_multiple": simulation["r_multiple"],
                "targets_hit": simulation["targets_hit"], "target_touch_indices": simulation["target_touch_indices"],
                "max_tp_reached": simulation["max_tp_reached"],
                "exit_reason": simulation["exit_reason"],
                "active_stop": simulation["active_stop"], "break_even_idx": simulation["break_even_idx"],
                "stop_moves": simulation["stop_moves"],
                "remaining_fraction": simulation["remaining_fraction"],
                "chart_annotations": chart_annotations,
                "reasons": trade_reasons, "symbol": symbol, "digits": digits,
                "trend": sd.get("trend", "نامشخص"), "mtf": sd.get("mtf", "نامشخص"),
                "pd_zone": sd.get("pd_zone", "نامشخص"),
            })
            last_exit = actual_exit_idx
            i = last_exit + 1
        # PROP: ریسک ثابت 0.5٪، توقف روزانه در زیان 3٪ و توقف کلی در افت 6٪.
        if strategy == "PROP":
            risk_pct = PROP_RISK_PCT
        equity = float(initial_balance)
        peak_equity = equity
        max_dd_cash = 0.0
        max_dd_pct = 0.0
        wins = losses = unresolved = ambiguous = 0
        total_r = 0.0
        prop_halted = False
        daily_halted = set()
        current_day = None
        day_start_equity = equity
        executed_trades = []
        prop_skipped_trades = 0
        for trade in trades:
            stamp, outcome, score, direction = trade["stamp"], trade["outcome"], trade["score"], trade["direction"]
            trade_day = pd.to_datetime(stamp, utc=True, errors="coerce")
            trade_day = trade_day.date() if not pd.isna(trade_day) else None
            if strategy == "PROP":
                if equity <= peak_equity * (1.0 - PROP_MAX_DRAWDOWN_PCT / 100.0):
                    prop_halted = True
                    prop_skipped_trades += max(0, len(trades) - len(executed_trades))
                    break
                if trade_day != current_day:
                    current_day = trade_day
                    day_start_equity = equity
                if trade_day in daily_halted:
                    prop_skipped_trades += 1
                    continue
                if day_start_equity > 0 and equity <= day_start_equity * (1.0 - PROP_DAILY_LOSS_LIMIT_PCT / 100.0):
                    daily_halted.add(trade_day)
                    prop_skipped_trades += 1
                    continue
            executed_trades.append(trade)
            trade_r = float(trade.get("r_multiple", 0.0))
            total_r += trade_r
            side_stats[direction]["r"] += trade_r
            if outcome == "WIN":
                wins += 1
                side_stats[direction]["wins"] += 1
            elif outcome == "LOSS":
                losses += 1
                side_stats[direction]["losses"] += 1
            else:
                unresolved += 1
            risk_cash = equity * float(risk_pct) / 100.0
            trade_pnl = risk_cash * trade_r
            trade["risk_cash"] = risk_cash
            trade["pnl_usd"] = trade_pnl
            equity += trade_pnl
            peak_equity = max(peak_equity, equity)
            dd_cash = peak_equity - equity
            dd_pct = (dd_cash / peak_equity * 100.0) if peak_equity > 0 else 0.0
            max_dd_cash = max(max_dd_cash, dd_cash)
            max_dd_pct = max(max_dd_pct, dd_pct)
            if strategy == "PROP":
                if trade_day is not None and day_start_equity > 0 and equity <= day_start_equity * (1.0 - PROP_DAILY_LOSS_LIMIT_PCT / 100.0):
                    daily_halted.add(trade_day)
                if equity <= peak_equity * (1.0 - PROP_MAX_DRAWDOWN_PCT / 100.0):
                    prop_halted = True
                    prop_skipped_trades += max(0, len(trades) - len(executed_trades))
                    break
        closed = wins + losses
        win_rate = wins / closed * 100 if closed else 0.0
        risk_guard_note = ""
        if strategy == "PROP":
            average_score = (sum(score_samples) / len(score_samples)) if score_samples else 0.0
            risk_guard_note = (
                f"\n\n🛡️ قوانین PROP اعمال شد: ریسک {PROP_RISK_PCT:g}٪، توقف روزانه در افت {PROP_DAILY_LOSS_LIMIT_PCT:g}٪ و توقف کل در افت {PROP_MAX_DRAWDOWN_PCT:g}٪."
                + (" حد افت کل فعال شد و معاملات بعدی متوقف شدند." if prop_halted else "")
                + f"\nمعاملات کنارگذاشته‌شده به‌علت محدودیت PROP: {prop_skipped_trades}"
                + f"\nکندل‌های دارای مومنتوم کافی: {candidate_bars}"
                + f"\nمیانگین امتیاز کندل‌های ارزیابی‌شده: {average_score:.1f}/100"
                + f"\nرد به‌علت نبود تاریخچه MTF: {skipped_mtf_unavailable}"
                + f"\nرد به‌علت تضاد واقعی 4H و 1H: {skipped_mtf_conflict}"
                + f"\nوضعیت MTF مختلط پذیرفته‌شده در PROP: {allowed_mtf_mixed}"
                + f"\nکندل‌های ارزیابی‌شده بدون سیگنال: {rejected_wait}"
            )
        def side_line(label, stats):
            n = stats["wins"] + stats["losses"]
            wr = stats["wins"] / n * 100.0 if n else 0.0
            return f"{label}: {n} معامله | {stats['wins']} برد / {stats['losses']} باخت | {wr:.1f}% | {stats['r']:+.2f}R"

        tp_distribution = "   ".join(
            f"TP{k}: {sum(1 for t in executed_trades if t.get('max_tp_reached', 0) >= k)}"
            for k in range(1, 11)
        )
        pnl_total = equity - initial_balance
        pnl_sign = "+" if pnl_total >= 0 else ""
        trade_lines = []
        report_trades = executed_trades[-20:]
        for number, trade in enumerate(report_trades, max(1, len(executed_trades) - len(report_trades) + 1)):
            pnl = float(trade.get("pnl_usd", 0.0))
            sign = "+" if pnl >= 0 else ""
            result_label = "برد" if trade["outcome"] == "WIN" else ("باخت" if trade["outcome"] == "LOSS" else "سر به سر")
            trade_lines.append(f"{number:02d}) {trade['direction']} | {result_label} | {trade.get('r_multiple', 0):+.2f}R | {sign}${pnl:,.2f} | TP{trade.get('max_tp_reached', 0)}")
        trade_detail = "\n".join(trade_lines) if trade_lines else "هنوز معامله‌ای اجرا نشده است."
        if len(executed_trades) > len(report_trades):
            trade_detail = f"... {len(executed_trades) - len(report_trades)} معامله قدیمی‌تر در فهرست کامل نمودارها موجود است.\n" + trade_detail

        tp_rows = []
        for row_start in (1, 5, 9):
            row_end = min(row_start + 3, 10)
            tp_rows.append("  |  ".join(
                f"TP{k}: {sum(1 for t in executed_trades if t.get('max_tp_reached', 0) >= k)}"
                for k in range(row_start, row_end + 1)
            ))
        report = (
            f"📊 گزارش بک‌تست | {symbol} | {tf} | {months} ماه\n"
            "━━━━━━━━━━━━━━━━━━━━\n"
            "🏁 ۱) نتیجه کلی\n"
            f"وضعیت: {'سودده' if pnl_total > 0 else ('زیان‌ده' if pnl_total < 0 else 'بدون تغییر')}\n"
            f"سود/زیان خالص: {pnl_sign}${pnl_total:,.2f}  ({(equity/initial_balance-1)*100:+.2f}٪)\n"
            f"بازده خالص: {total_r:+.2f}R\n"
            f"Win Rate: {win_rate:.1f}٪\n"
            f"معاملات: {len(executed_trades)}  |  برد: {wins}  |  باخت: {losses}  |  بدون نتیجه: {unresolved}\n"
            f"حداکثر افت سرمایه: {max_dd_pct:.2f}٪  (${max_dd_cash:,.2f})\n"
            "━━━━━━━━━━━━━━━━━━━━\n"
            "💼 ۲) سرمایه و مدیریت ریسک\n"
            f"سرمایه اولیه: ${initial_balance:,.2f}\n"
            f"سرمایه نهایی: ${equity:,.2f}\n"
            f"ریسک هر معامله: {risk_pct:g}٪\n"
            "━━━━━━━━━━━━━━━━━━━━\n"
            "🎯 ۳) عملکرد تارگت‌ها\n"
            "تعداد معاملات رسیده به هر سطح (تجمعی):\n"
            + "\n".join(tp_rows) + "\n"
            "━━━━━━━━━━━━━━━━━━━━\n"
            "📈 ۴) تفکیک معاملات بر اساس جهت\n"
            f"{side_line('BUY', side_stats['BUY'])}\n"
            f"{side_line('SELL', side_stats['SELL'])}\n"
            "━━━━━━━━━━━━━━━━━━━━\n"
            "💵 ۵) سود و زیان معاملات اخیر (حداکثر ۲۰ مورد)\n"
            f"{trade_detail}\n"
            "━━━━━━━━━━━━━━━━━━━━\n"
            "🧭 ۶) کیفیت داده و ارزیابی سیگنال‌ها\n"
            f"کندل‌های بررسی‌شده: {len(df)}\n"
            f"سیگنال‌های معتبر: {len(trades)}  |  رد به‌علت گپ ورود: {skipped_entry_gap}\n"
            f"کندل‌های عبورکرده از فیلتر اولیه مومنتوم: {candidate_bars}  |  ردشده در فیلتر اولیه: {skipped_momentum_prefilter}  |  بدون سیگنال: {rejected_wait}\n"
            f"نبود تاریخچه MTF: {skipped_mtf_unavailable}  |  MTF مختلط ردشده: {skipped_mtf_mixed}\n"
            f"تضاد 4H/1H: {skipped_mtf_conflict}  |  MTF مختلط پذیرفته‌شده: {allowed_mtf_mixed}\n"
            f"نامزدهای ساختاری BUY: {direction_candidates['BUY']}  |  SELL: {direction_candidates['SELL']}  |  بدون جهت ساختاری: {no_structure_direction}\n"
            f"موانع BUY (تعداد رد هر شرط؛ ممکن است هم‌پوشانی داشته باشند): روند {rejection_diagnostics['BUY']['trend']}، مومنتوم {rejection_diagnostics['BUY']['momentum']}، زون {rejection_diagnostics['BUY']['zone']}، MTF {rejection_diagnostics['BUY']['mtf']}، فاصله {rejection_diagnostics['BUY']['distance']}، امتیاز {rejection_diagnostics['BUY']['score']}\n"
            f"موانع SELL (تعداد رد هر شرط؛ ممکن است هم‌پوشانی داشته باشند): روند {rejection_diagnostics['SELL']['trend']}، مومنتوم {rejection_diagnostics['SELL']['momentum']}، زون {rejection_diagnostics['SELL']['zone']}، MTF {rejection_diagnostics['SELL']['mtf']}، فاصله {rejection_diagnostics['SELL']['distance']}، امتیاز {rejection_diagnostics['SELL']['score']}\n"
            "━━━━━━━━━━━━━━━━━━━━\n"
            "⚙️ ۷) قوانین مدیریت معامله\n"
            "در TP1 تا TP10 هیچ بخشی از حجم بسته نمی‌شود؛ تارگت‌ها فقط برای ثبت بیشترین پیشروی قیمت هستند. با لمس TP2 استاپ به نقطه ورود منتقل می‌شود و تا خروج ثابت می‌ماند. پس از TP2، اولین BOS/CHoCH مخالفِ تأییدشده کل حجم را می‌بندد؛ در غیر این صورت استاپ BE یا محدودیت ۲۰ کندل اعمال می‌شود.\n"
            "هزینه اسپرد، کمیسیون، سوآپ و لغزش قیمت لحاظ نشده‌اند؛ نتایج تخمینی‌اند."
            + risk_guard_note
        )
        # حداکثر ۲۰ معامله آخر در دو صفحه ۱۰تایی؛ عکس‌ها هنگام درخواست صفحه ساخته می‌شوند.
        chartable = list(reversed([t for t in executed_trades if t.get("exit_idx") is not None][-20:]))
        if chartable:
            report += (f"\n\n🖼️ نمودار {len(chartable)} معامله آخر آماده است؛ "
                       "هر صفحه حداکثر ۱۰ معامله را نشان می‌دهد.")
        return report, df, chartable, tf
    except Exception as exc:
        log.exception("Backtest failed")
        return f"❌ خطا در بک‌تست: {exc}"


# ============================================================
# Telegram message / menus
# ============================================================
def format_telegram_rtl(text):
    """Keep every Persian Telegram report line RTL and isolate embedded LTR tokens."""
    rlm = "\u200f"
    lri, pdi = "\u2066", "\u2069"
    token_pattern = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z0-9]+(?:[._:/+-][A-Za-z0-9]+)*%?(?![A-Za-z0-9_])")
    formatted = []
    for line in str(text).splitlines():
        # Isolate Latin identifiers, symbols, and numeric values so they cannot
        # reverse the direction of the surrounding Persian sentence.
        line = token_pattern.sub(lambda m: lri + m.group(0) + pdi, line)
        formatted.append(rlm + line if line else rlm)
    return "\n".join(formatted)


def generate_message(sd):
    """Professional, summary-first Telegram market report; preserves analysis data."""
    digits = int(sd.get("digits", 5))
    def fmt(value):
        return f"{float(value):.{digits}f}" if value is not None else "---"

    entry, sl = sd.get("entry"), sd.get("sl")
    score = float(sd.get("score", 0))
    score10 = min(10.0, max(0.0, score / 10.0))
    signal = sd.get("signal", "WAIT")
    direction = signal if signal in ("BUY", "SELL") else None
    tps = [sd.get(f"tp{i}") for i in range(1, 11)]
    if entry is not None and sl is not None and direction:
        risk = abs(float(entry) - float(sl))
        for idx, multiple in enumerate(range(1, 11)):
            if tps[idx] is None:
                tps[idx] = float(entry) + risk * multiple if direction == "BUY" else float(entry) - risk * multiple
    else:
        tps = [None] * 10

    signal_fa = {"BUY": "خرید", "SELL": "فروش", "WAIT": "انتظار"}.get(signal, str(signal))
    trend_fa = {"BULLISH": "صعودی", "BEARISH": "نزولی", "MIXED": "ترکیبی"}.get(sd.get("trend"), str(sd.get("trend", "نامشخص")))
    mtf = sd.get("mtf", "UNAVAILABLE")
    mtf_fa = {"BULLISH": "صعودی", "BEARISH": "نزولی", "MIXED": "مختلط", "CONFLICT": "تضاد 4H/1H", "UNAVAILABLE": "نامشخص"}.get(mtf, str(mtf))
    structure = sd.get("bos")
    structure_text = structure.get("type", "بدون شکست معتبر") if isinstance(structure, dict) else "بدون شکست معتبر"
    pd_zone = {"DISCOUNT": "Discount", "PREMIUM": "Premium"}.get(sd.get("pd_zone"), str(sd.get("pd_zone", "نامشخص")))
    price = sd.get("current_price")

    lines = [
        f"📊 تحلیل بازار | {sd.get('symbol', '?')} | {sd.get('tf', '?')}",
        "━━━━━━━━━━━━━━━━━━━━━━",
        "🏁 ۱) خلاصه تصمیم",
        f"نتیجه: {signal_fa} ({signal})",
        f"کیفیت ستاپ: {score10:.1f}/10  |  {score:.0f}/100",
        f"روند: {trend_fa}  |  ساختار: {structure_text}",
        f"MTF (4H/1H): {mtf_fa}  |  ناحیه: {pd_zone}",
    ]
    if price is not None:
        lines.append(f"قیمت فعلی: {fmt(price)}")
    if direction and entry is not None and sl is not None:
        lines += [f"ورود: {fmt(entry)}  |  حد ضرر: {fmt(sl)}",
                  f"تارگت‌های نزدیک: TP1 {fmt(tps[0])}  |  TP2 {fmt(tps[1])}  |  TP3 {fmt(tps[2])}"]
    else:
        lines.append("وضعیت ورود: شرایط کامل ورود فراهم نشده است؛ فعلاً معامله‌ای پیشنهاد نمی‌شود.")

    lines += ["━━━━━━━━━━━━━━━━━━━━━━", "🧭 ۲) شرایط کلی بازار",
              f"در تایم‌فریم انتخابی، روند {trend_fa} و ساختار {structure_text} است.",
              f"وضعیت چندتایم‌فریمی {mtf_fa} و موقعیت قیمت در ناحیه {pd_zone} قرار دارد."]

    dxy = sd.get("dxy")
    if dxy:
        lines += ["━━━━━━━━━━━━━━━━━━━━━━", "💵 ۳) شاخص دلار DXY"]
        if dxy.get("available"):
            change = float(dxy.get("change_pct", 0.0))
            lines.append(f"جهت: {dxy.get('trend_fa', 'نامشخص')}  |  مقدار: {float(dxy.get('value', 0)):.3f}  |  تغییر: {change:+.2f}%")
            risk = dxy.get("risk")
            if risk == "HIGH":
                lines.append("⚠️ هشدار ریسک: " + dxy.get("risk_fa", ""))
            elif risk == "LOW":
                lines.append("ℹ️ تأیید نسبی: " + dxy.get("risk_fa", ""))
            else:
                lines.append("ارزیابی: " + dxy.get("risk_fa", "نامشخص"))
        else:
            lines.append("⚠️ داده DXY در دسترس نیست؛ تحلیل اصلی بدون آن ادامه یافته است.")
        lines.append("DXY فقط هشدار زمینه‌ای است و سیگنال را به‌تنهایی تغییر نمی‌دهد.")

    lines += ["━━━━━━━━━━━━━━━━━━━━━━", "🔎 ۴) شواهد و جزئیات تحلیل"]
    lines.append(f"استراتژی: {sd.get('strategy', '?')}  |  زمان کندل: {sd.get('asof', 'نامشخص')}")
    lines.append(f"روند تایم‌فریم: {trend_fa}  |  روند چندتایم‌فریمی: {mtf_fa}")
    lines.append(f"ساختار بازار: {structure_text}  |  Premium/Discount: {pd_zone}")
    reasons = list(sd.get("reasons", []))
    if reasons:
        positive = [r for r in reasons if not any(k in r for k in ("مسدود", "منتفی", "کافی نیست", "نرسید", "نداده", "ندارد", "نیست", "خلاف", "وجود ندارد", "فاصله گرفته", "تضاد", "اما"))]
        negative = [r for r in reasons if r not in positive]
        if positive:
            lines.append("شواهد مثبت:")
            lines.extend(f"  • {r}" for r in positive)
        if negative:
            lines.append("محدودیت‌ها و دلایل عدم ورود:")
            lines.extend(f"  • {r}" for r in negative)
    else:
        lines.append("شواهد امتیازدهی: اطلاعاتی ثبت نشده است.")

    # Plain-language reading of the current decision, based only on recorded blockers.
    if signal == "WAIT":
        blocker_text = negative[0] if reasons and negative else "هنوز همه شروط ورود هم‌زمان تأیید نشده‌اند."
        lines += ["", "🧠 جمع‌بندی روان تحلیل:",
                  f"با وجود برخی نشانه‌های مثبت، فعلاً ورود تأیید نمی‌شود. مانع اصلی: {blocker_text}",
                  "تا برطرف شدن محدودیت‌های ورود، تصمیم محتاطانه ربات انتظار است."]
    elif signal in ("BUY", "SELL"):
        lines += ["", "🧠 جمع‌بندی روان تحلیل:",
                  f"شرایط فعلی به نفع موقعیت {signal_fa} ارزیابی شده است؛ با این حال، پیش از اقدام باید حد ضرر و ریسک معامله بررسی شود."]

    sweep = sd.get("liquidity_sweep")
    if sweep:
        lines.append(f"Sweep نقدینگی: {sweep.get('type', 'تأییدشده')}")
    ob_fresh = sum(1 for z in sd.get("obs", []) if z.get("status") == "Fresh")
    ob_touched = sum(1 for z in sd.get("obs", []) if z.get("status") == "Touched")
    fvg_fresh = sum(1 for z in sd.get("fvgs", []) if z.get("status") == "Fresh")
    lines += ["━━━━━━━━━━━━━━━━━━━━━━", "📦 ۵) وضعیت نواحی معاملاتی",
                  f"OB تازه: {ob_fresh}  |  OB برخوردکرده: {ob_touched}  |  FVG تازه: {fvg_fresh}"]

    if direction and entry is not None and sl is not None:
        lines += ["━━━━━━━━━━━━━━━━━━━━━━", "🎯 ۶) سطوح کامل مدیریت معامله"]
        for i in range(0, 10, 2):
            lines.append(f"TP{i+1}: {fmt(tps[i])}  |  TP{i+2}: {fmt(tps[i+1])}")
    lines += ["━━━━━━━━━━━━━━━━━━━━━━", "این گزارش احتمالاتی است؛ پیش از هر تصمیم معاملاتی، شرایط بازار و ریسک را بررسی کنید."]
    return format_telegram_rtl("\n".join(lines))


def split_telegram_text(text, limit=3800):
    """Split long reports on line boundaries below Telegram's message limit."""
    chunks, current = [], ""
    for line in str(text).splitlines():
        candidate = line if not current else current + "\n" + line
        if len(candidate) > limit and current:
            chunks.append(current)
            current = line
        else:
            current = candidate
        while len(current) > limit:
            chunks.append(current[:limit])
            current = current[limit:]
    if current:
        chunks.append(current)
    return chunks or [""]


async def send_backtest_trade_page(message, context, page):
    """Send one 10-trade page from the latest cached backtest result."""
    result = context.user_data.get("bt_result")
    if not result:
        await message.reply_text("نتیجه بک‌تست قبلی در دسترس نیست؛ لطفاً بک‌تست را دوباره اجرا کنید.")
        return
    df, trades, tf = result
    start = page * 10
    selected = trades[start:start + 10]
    if not selected:
        await message.reply_text("معامله دیگری در این صفحه وجود ندارد.")
        return
    await message.reply_text(format_telegram_rtl(f"📄 صفحه {page + 1} بک‌تست | معاملات {start + 1} تا {start + len(selected)}"))
    for trade_number, trade in enumerate(selected, start=start + 1):
        chart = await asyncio.to_thread(generate_backtest_trade_chart, df, trade, tf)
        if chart is None:
            continue
        result_fa = "برد" if trade["outcome"] == "WIN" else ("باخت" if trade["outcome"] == "LOSS" else "بدون نتیجه")
        reached = f"TP{trade['max_tp_reached']}" if trade.get("max_tp_reached", 0) else "هیچ تارگتی لمس نشد"
        targets_text = " | ".join(
            f"TP{k}:{price:.{trade['digits']}f}" for k, price in enumerate(trade.get("tps", []), 1)
        )
        reasons_text = "\n".join(f"• {r}" for r in trade["reasons"][:4]) or "• دلیل ثبت‌شده‌ای موجود نیست"
        pnl_usd = float(trade.get("pnl_usd", 0.0))
        pnl_sign = "+" if pnl_usd >= 0 else ""
        caption = (f"📊 معامله شماره {trade_number} | {trade['symbol']} | {tf}\n"
                   f"جهت: {trade['direction']} | نتیجه: {result_fa} | بازده: {trade.get('r_multiple', 0):+.2f}R\n"
                   f"سود/زیان: {pnl_sign}${pnl_usd:,.2f}\n"
                   f"ورود: {trade['entry']:.{trade['digits']}f} | SL: {trade['sl']:.{trade['digits']}f}\n"
                   f"بالاترین تارگت لمس‌شده: {reached}\n{targets_text}\n"
                   f"خروج: {trade.get('exit_reason', 'نامشخص')} | استاپ نهایی: {trade.get('active_stop', trade['sl']):.{trade['digits']}f}\n"
                   f"امتیاز: {trade['score']}/100 | روند: {trade['trend']} | MTF: {trade['mtf']}\n"
                   f"دلایل ورود:\n{reasons_text}")
        await message.reply_photo(photo=chart, caption=format_telegram_rtl(caption)[:1024])
        chart.close()


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = "📈 سیستم تحلیل بازار و مدیریت معاملات\n\nتحلیل تکنیکال، سیگنال، بک‌تست و ژورنال"
    keyboard = [[InlineKeyboardButton("📊 تحلیل بازار", callback_data="menu_analyze")],
                [InlineKeyboardButton("📂 ژورنال", callback_data="menu_journal"), InlineKeyboardButton("⚙️ تنظیمات", callback_data="menu_settings")],
                [InlineKeyboardButton("🧪 بک‌تست", callback_data="menu_backtest"), InlineKeyboardButton("📅 تقویم اقتصادی", callback_data="menu_calendar")],
                [InlineKeyboardButton("💼 ماشین‌حساب ریسک", callback_data="calc_risk")],
                [InlineKeyboardButton("📚 راهنما", callback_data="menu_help")]]
    if update.message:
        await update.message.reply_text(text, reply_markup=InlineKeyboardMarkup(keyboard))
    else:
        await update.callback_query.message.edit_text(text, reply_markup=InlineKeyboardMarkup(keyboard))


async def show_settings(query, user_id):
    st = get_user_settings(user_id)
    text = (f"⚙️ تنظیمات کاربر\n\nاسکنر: {'روشن' if st['auto_scan'] else 'خاموش'}\n"
            f"بازه اسکن: {st['scan_interval']} دقیقه\nتایم‌فریم اسکن: {st['scan_tf']}\n"
            f"ضریب ATR حد ضرر: {st['atr_mult']}\n"
            f"هشدار شاخص دلار DXY: {'روشن' if st['dxy_filter'] else 'خاموش'}\n"
            "DXY فقط هشدار زمینه‌ای در تحلیل بازار است و منطق ورود/بک‌تست را تغییر نمی‌دهد.")
    kb = [[InlineKeyboardButton(f"اسکنر {'خاموش' if st['auto_scan'] else 'روشن'}", callback_data="tog_scan")],
          [InlineKeyboardButton("بازه اسکن", callback_data="set_int"), InlineKeyboardButton("تایم‌فریم اسکن", callback_data="set_tf")],
          [InlineKeyboardButton("ضریب ATR", callback_data="set_atr")],
          [InlineKeyboardButton(f"DXY {'خاموش' if st['dxy_filter'] else 'روشن'}", callback_data="tog_dxy")],
          [InlineKeyboardButton("بازگشت", callback_data="menu_main")]]
    await query.edit_message_text(text, reply_markup=InlineKeyboardMarkup(kb))


async def show_symbol_menu(query, prefix):
    buttons = []
    for i in range(0, len(SYMBOLS), 2):
        buttons.append([InlineKeyboardButton(SYMBOLS[j], callback_data=f"{prefix}_{SYMBOLS[j]}") for j in range(i, min(i+2, len(SYMBOLS)))])
    buttons.append([InlineKeyboardButton("بازگشت", callback_data="menu_main")])
    await query.edit_message_text("نماد را انتخاب کنید:", reply_markup=InlineKeyboardMarkup(buttons))


async def show_timeframe_menu(query, symbol):
    kb = []
    for i in range(0, len(TIMEFRAMES), 3):
        kb.append([InlineKeyboardButton(tf, callback_data=f"tf_{symbol}_{tf}") for tf in TIMEFRAMES[i:i+3]])
    kb.append([InlineKeyboardButton("بازگشت", callback_data="menu_analyze")])
    await query.edit_message_text(f"تایم‌فریم {symbol}:", reply_markup=InlineKeyboardMarkup(kb))


async def show_strategy_menu(query, symbol, tf):
    kb = [[InlineKeyboardButton("ICT", callback_data=f"strat_{symbol}_{tf}_ICT"), InlineKeyboardButton("SMC", callback_data=f"strat_{symbol}_{tf}_SMC")],
          [InlineKeyboardButton("ترکیبی", callback_data=f"strat_{symbol}_{tf}_COMBINED"), InlineKeyboardButton("PROP", callback_data=f"strat_{symbol}_{tf}_PROP")],
          [InlineKeyboardButton("بازگشت", callback_data=f"back_tf_{symbol}")]]
    await query.edit_message_text(f"استراتژی {symbol} ({tf}):", reply_markup=InlineKeyboardMarkup(kb))


async def show_backtest_timeframes(query, symbol):
    kb = []
    for i in range(0, len(BACKTEST_TIMEFRAMES), 3):
        kb.append([InlineKeyboardButton(tf, callback_data=f"btm_{symbol}_{tf}") for tf in BACKTEST_TIMEFRAMES[i:i+3]])
    kb.append([InlineKeyboardButton("بازگشت", callback_data="menu_backtest")])
    await query.edit_message_text(f"تایم‌فریم بک‌تست {symbol}:", reply_markup=InlineKeyboardMarkup(kb))


async def menu_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    data = q.data
    uid = update.effective_user.id

    if data == "menu_main":
        context.user_data.pop("bt_input_state", None)
        context.user_data.pop("bt_params", None)
        context.user_data.pop("bt_balance", None)
        context.user_data.pop("calc_state", None)
        context.user_data.pop("calc_balance", None)
        context.user_data.pop("calc_risk_pct", None)
        context.user_data.pop("calc_sl_pips", None)
        await start(update, context)
    elif data == "menu_analyze":
        await show_symbol_menu(q, "sym")
    elif data == "menu_backtest":
        context.user_data.pop("bt_input_state", None)
        context.user_data.pop("bt_params", None)
        context.user_data.pop("bt_balance", None)
        await show_symbol_menu(q, "bt")
    elif data.startswith("sym_"):
        await show_timeframe_menu(q, data[4:])
    elif data.startswith("tf_"):
        _, symbol, tf = data.split("_", 2)
        await show_strategy_menu(q, symbol, tf)
    elif data.startswith("strat_"):
        _, symbol, tf, strategy = data.split("_", 3)
        await q.edit_message_text(f"در حال تحلیل {symbol} ({tf})...")
        df, sd, err = await asyncio.to_thread(analyze_market, symbol, tf, strategy, uid)
        if err:
            await q.message.reply_text(f"خطا در تحلیل: {err}")
            return
        await q.message.reply_text(generate_message(sd))
        chart = await asyncio.to_thread(generate_chart, df, sd)
        if chart:
            await q.message.reply_photo(photo=chart)
        context.user_data["last_signal"] = sd
        kb = [[InlineKeyboardButton("ثبت در ژورنال", callback_data="save_jrnl")],
              [InlineKeyboardButton("تغییر تایم‌فریم", callback_data=f"back_tf_{symbol}"), InlineKeyboardButton("تغییر نماد", callback_data="menu_analyze")],
              [InlineKeyboardButton("منوی اصلی", callback_data="menu_main")]]
        await q.message.reply_text("عملیات بعدی:", reply_markup=InlineKeyboardMarkup(kb))
    elif data.startswith("back_tf_"):
        await show_timeframe_menu(q, data[8:])
    elif data == "save_jrnl":
        sd = context.user_data.get("last_signal")
        if not sd:
            await q.answer("تحلیلی برای ثبت وجود ندارد", show_alert=True); return
        with db_connect() as conn:
            conn.execute("INSERT INTO journal(user_id,date,symbol,tf,strategy,signal,entry,sl,tp1,tp2,tp3,status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (uid, datetime.now(timezone.utc).isoformat(), sd["symbol"], sd["tf"], sd["strategy"], sd["signal"], sd["entry"], sd["sl"], sd["tp1"], sd["tp2"], sd["tp3"], "Pending" if sd["signal"] in ("BUY", "SELL") else "WAIT"))
        await q.answer("در ژورنال ثبت شد")
    elif data.startswith("btpage_"):
        try:
            page = int(data.split("_", 1)[1])
        except (ValueError, IndexError):
            await q.message.reply_text("شماره صفحه معتبر نیست.")
            return
        page_buttons = []
        total_trades = len(context.user_data.get("bt_result", (None, [], None))[1])
        if page > 0:
            page_buttons.append([InlineKeyboardButton("صفحه قبل: معاملات ۱ تا ۱۰", callback_data="btpage_0")])
        elif total_trades > 10:
            page_buttons.append([InlineKeyboardButton("صفحه بعدی: معاملات ۱۱ تا ۲۰", callback_data="btpage_1")])
        page_buttons.append([InlineKeyboardButton("بازگشت به بک‌تست", callback_data="menu_backtest")])
        try:
            await q.message.edit_reply_markup(reply_markup=InlineKeyboardMarkup(page_buttons))
        except Exception:
            log.debug("Backtest page navigation markup update skipped")
        await send_backtest_trade_page(q.message, context, page)
    elif data.startswith("bt_"):
        await show_backtest_timeframes(q, data[3:])
    elif data.startswith("btm_"):
        _, symbol, tf = data.split("_", 2)
        kb = [[InlineKeyboardButton("ICT", callback_data=f"bts_{symbol}_{tf}_ICT"), InlineKeyboardButton("SMC", callback_data=f"bts_{symbol}_{tf}_SMC")],
              [InlineKeyboardButton("ترکیبی", callback_data=f"bts_{symbol}_{tf}_COMBINED"), InlineKeyboardButton("PROP", callback_data=f"bts_{symbol}_{tf}_PROP")],
              [InlineKeyboardButton("بازگشت", callback_data=f"bt_{symbol}")]]
        await q.edit_message_text(f"استراتژی بک‌تست {symbol} ({tf}):", reply_markup=InlineKeyboardMarkup(kb))
    elif data.startswith("bts_"):
        _, symbol, tf, strategy = data.split("_", 3)
        kb = [[InlineKeyboardButton("۱ ماه", callback_data=f"btp_{symbol}_{tf}_{strategy}_1"),
               InlineKeyboardButton("۳ ماه", callback_data=f"btp_{symbol}_{tf}_{strategy}_3")],
              [InlineKeyboardButton("بازگشت", callback_data=f"btm_{symbol}_{tf}")]]
        await q.edit_message_text(f"بازه بک‌تست {symbol} | {tf} | {strategy}:", reply_markup=InlineKeyboardMarkup(kb))
    elif data.startswith("btp_"):
        parts = data.split("_")
        if len(parts) == 5:
            _, symbol, tf, strategy, months = parts
        else:  # سازگاری با دکمه‌های قدیمی احتمالی
            _, symbol, tf, months = parts
            strategy = "COMBINED"
        context.user_data["bt_params"] = {"symbol": symbol, "tf": tf, "strategy": strategy, "months": int(months)}
        context.user_data["bt_input_state"] = "balance"
        await q.edit_message_text(
            f"🧪 تنظیمات مالی بک‌تست {symbol} | {tf} | {months} ماه\n\n"
            "سرمایه اولیه را به دلار وارد کنید (مثلاً 10000):",
            reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("لغو", callback_data="menu_backtest")]])
        )
    elif data == "calc_risk":
        context.user_data["calc_state"] = "balance"
        await q.edit_message_text("💼 ماشین‌حساب مدیریت ریسک\n\nموجودی حساب را به دلار وارد کنید (مثلاً 1000):", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("لغو", callback_data="menu_main")]]))
    elif data == "menu_settings":
        await show_settings(q, uid)
    elif data == "tog_scan":
        st = get_user_settings(uid); update_user_setting(uid, "auto_scan", 0 if st["auto_scan"] else 1); await show_settings(q, uid)
    elif data == "tog_dxy":
        st = get_user_settings(uid); update_user_setting(uid, "dxy_filter", 0 if st["dxy_filter"] else 1); await show_settings(q, uid)
    elif data == "set_int":
        kb = [[InlineKeyboardButton("15 دقیقه", callback_data="int_15"), InlineKeyboardButton("30 دقیقه", callback_data="int_30"), InlineKeyboardButton("60 دقیقه", callback_data="int_60")], [InlineKeyboardButton("بازگشت", callback_data="menu_settings")]]
        await q.edit_message_text("بازه اسکن:", reply_markup=InlineKeyboardMarkup(kb))
    elif data.startswith("int_"):
        update_user_setting(uid, "scan_interval", int(data.split("_")[1])); await show_settings(q, uid)
    elif data == "set_tf":
        kb = [[InlineKeyboardButton(tf, callback_data=f"stf_{tf}") for tf in TIMEFRAMES[i:i+3]] for i in range(0, len(TIMEFRAMES), 3)]
        kb.append([InlineKeyboardButton("بازگشت", callback_data="menu_settings")])
        await q.edit_message_text("تایم‌فریم اسکن:", reply_markup=InlineKeyboardMarkup(kb))
    elif data.startswith("stf_"):
        update_user_setting(uid, "scan_tf", data[4:]); await show_settings(q, uid)
    elif data == "set_atr":
        kb = [[InlineKeyboardButton("1.0", callback_data="atr_1.0"), InlineKeyboardButton("1.5", callback_data="atr_1.5"), InlineKeyboardButton("2.0", callback_data="atr_2.0")], [InlineKeyboardButton("بازگشت", callback_data="menu_settings")]]
        await q.edit_message_text("ضریب ATR حد ضرر:", reply_markup=InlineKeyboardMarkup(kb))
    elif data.startswith("atr_"):
        update_user_setting(uid, "atr_mult", float(data[4:])); await show_settings(q, uid)
    elif data == "menu_journal":
        with db_connect() as conn:
            wins = conn.execute("SELECT COUNT(*) FROM journal WHERE user_id=? AND status LIKE 'Win%'", (uid,)).fetchone()[0]
            losses = conn.execute("SELECT COUNT(*) FROM journal WHERE user_id=? AND status='Loss'", (uid,)).fetchone()[0]
            rows = conn.execute("SELECT id,date,symbol,tf,signal,status FROM journal WHERE user_id=? ORDER BY id DESC LIMIT 10", (uid,)).fetchall()
        closed = wins + losses; wr = wins/closed*100 if closed else 0
        kb = [[InlineKeyboardButton(f"{r[1][:16]} | {r[2]} {r[3]} | {r[4]} [{r[5]}]", callback_data=f"jrnl_{r[0]}")] for r in rows]
        kb.append([InlineKeyboardButton("بازگشت", callback_data="menu_main")])
        await q.edit_message_text(f"ژورنال\nبرد: {wins} | باخت: {losses}\nWin Rate معاملات بسته‌شده: {wr:.1f}%", reply_markup=InlineKeyboardMarkup(kb))
    elif data.startswith("jrnl_"):
        jid = int(data.split("_")[1])
        with db_connect() as conn:
            item = conn.execute("SELECT * FROM journal WHERE id=? AND user_id=?", (jid, uid)).fetchone()
        if not item:
            await q.answer("معامله پیدا نشد", show_alert=True); return
        kb = [[InlineKeyboardButton("Win", callback_data=f"jstat_{jid}_Win"), InlineKeyboardButton("Loss", callback_data=f"jstat_{jid}_Loss"), InlineKeyboardButton("BE", callback_data=f"jstat_{jid}_BE")],
              [InlineKeyboardButton("یادداشت", callback_data=f"jnote_{jid}"), InlineKeyboardButton("ثبت عکس", callback_data=f"jphoto_{jid}")],
              [InlineKeyboardButton("حذف", callback_data=f"jdel_{jid}"), InlineKeyboardButton("بازگشت", callback_data="menu_journal")]]
        await q.edit_message_text(f"معامله #{jid}\n{item[3]} {item[4]}\nسیگنال: {item[6]}\nEntry: {item[7]} | SL: {item[8]}\nوضعیت: {item[12]}", reply_markup=InlineKeyboardMarkup(kb))
    elif data.startswith("jnote_"):
        context.user_data["note_j_id"] = int(data.split("_")[1])
        await q.edit_message_text("یادداشت معامله را در پیام بعدی بفرستید.", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("لغو", callback_data="menu_journal")]]))
    elif data.startswith("jphoto_"):
        context.user_data["photo_j_id"] = int(data.split("_")[1])
        await q.edit_message_text("عکس نمودار را در پیام بعدی بفرستید.", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("لغو", callback_data="menu_journal")]]))
    elif data.startswith("jstat_"):
        _, jid, status = data.split("_")
        with db_connect() as conn:
            conn.execute("UPDATE journal SET status=? WHERE id=? AND user_id=?", (status, int(jid), uid))
        await q.edit_message_text("وضعیت معامله به‌روزرسانی شد", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("بازگشت به ژورنال", callback_data="menu_journal")]]))
    elif data.startswith("jdel_"):
        jid = int(data.split("_")[1])
        with db_connect() as conn:
            conn.execute("DELETE FROM journal WHERE id=? AND user_id=?", (jid, uid))
        await q.edit_message_text("معامله حذف شد", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("بازگشت به ژورنال", callback_data="menu_journal")]]))
    elif data == "menu_calendar":
        report = await asyncio.to_thread(get_economic_calendar)
        await q.edit_message_text(report, reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("بازگشت", callback_data="menu_main")]]))
    elif data == "menu_help":
        await q.edit_message_text("راهنما: ابتدا نماد، تایم‌فریم و استراتژی را انتخاب کنید. امتیاز ستاپ احتمال برد نیست. بک‌تست فقط در صورت پوشش واقعی بازه زمانی گزارش می‌شود.", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("بازگشت", callback_data="menu_main")]]))


# ============================================================
# Economic calendar
# ============================================================
def get_economic_calendar():
    try:
        response = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
        response.raise_for_status()
        events = response.json()
        today = datetime.now(timezone.utc).date().isoformat()
        selected = [e for e in events if e.get("impact") == "High" and str(e.get("date", "")).startswith(today)]
        if not selected:
            return "تقویم اقتصادی: رویداد با تأثیر بالا برای امروز در داده دریافتی پیدا نشد."
        lines = ["رویدادهای مهم امروز (زمان منبع، UTC):"]
        for e in selected:
            date_text = str(e.get("date", ""))
            clock = date_text.split("T")[1][:5] if "T" in date_text else "نامشخص"
            lines.append(f"🔴 {clock} | {e.get('country','')} | {e.get('title','')} | {e.get('currency','')}")
        return "\n".join(lines)
    except Exception as exc:
        return f"خطا در دریافت تقویم: {exc}"


# ============================================================
# Automated scanner / trade tracker
# ============================================================
async def auto_scanner_job(context: ContextTypes.DEFAULT_TYPE):
    with db_connect() as conn:
        users = conn.execute("SELECT user_id,scan_tf,scan_interval FROM users WHERE auto_scan=1").fetchall()
    now = datetime.now(timezone.utc)
    for uid, tf, interval in users:
        # job اصلی هر دقیقه اجرا می‌شود؛ تنظیم بازه واقعی هر کاربر اینجا اعمال می‌شود.
        minute = int(now.timestamp() // 60)
        if minute % max(1, int(interval)) != 0:
            continue
        for symbol in SYMBOLS:
            try:
                _, sd, err = await asyncio.to_thread(analyze_market, symbol, tf, "COMBINED", uid)
                if (err or not sd or sd["signal"] not in ("BUY", "SELL")
                        or sd["entry"] is None or float(sd.get("score", 0)) < 80):
                    continue
                key = f"{sd['signal']}|{sd['asof']}|{sd['entry']:.8f}"
                with db_connect() as conn:
                    prev = conn.execute("SELECT signal_key FROM scan_state WHERE user_id=? AND symbol=? AND tf=?", (uid, symbol, tf)).fetchone()
                    if prev and prev[0] == key:
                        continue
                    conn.execute("INSERT INTO scan_state(user_id,symbol,tf,signal_key,created_at) VALUES(?,?,?,?,?) ON CONFLICT(user_id,symbol,tf) DO UPDATE SET signal_key=excluded.signal_key,created_at=excluded.created_at", (uid, symbol, tf, key, now.isoformat()))
                await context.bot.send_message(chat_id=uid, text="🚨 فرصت معاملاتی با امتیاز بالا (حداقل ۸ از ۱۰)\n\n" + generate_message(sd))
            except Exception:
                log.exception("Auto scan error for %s", symbol)


async def live_tracker_job(context: ContextTypes.DEFAULT_TYPE):
    with db_connect() as conn:
        trades = conn.execute("SELECT id,user_id,symbol,signal,entry,sl,tp1,tp2,tp3,date FROM journal WHERE status='Pending' AND signal IN ('BUY','SELL')").fetchall()
    for trade in trades:
        jid, uid, symbol, signal, entry, sl, tp1, tp2, tp3, created_at = trade
        try:
            df = await asyncio.to_thread(fetch_ohlc, symbol, "1m", MAX_DATA_LIMIT)
            df = await asyncio.to_thread(drop_incomplete_last_candle, df, "1m")
            # فقط کندل‌های بسته‌شده بعد از زمان ثبت سیگنال بررسی می‌شوند؛ دو کندل آخر کافی نیست.
            created_ts = pd.to_datetime(created_at, utc=True, errors="coerce")
            if pd.isna(created_ts) or not isinstance(df.index, pd.DatetimeIndex):
                continue
            df = df.loc[df.index > created_ts]
            if df.empty:
                continue
            # برخورد SL و TP در یک کندل مبهم است؛ فرض محافظه‌کارانه SL-first.
            status = None
            for _, candle in df.iterrows():
                if signal == "BUY":
                    sl_hit, tp_hit = candle["Low"] <= sl, candle["High"] >= tp1
                else:
                    sl_hit, tp_hit = candle["High"] >= sl, candle["Low"] <= tp1
                if sl_hit and tp_hit:
                    status = "Loss"
                    break
                if sl_hit:
                    status = "Loss"; break
                if tp_hit:
                    status = "Win (TP1)"; break
            if status:
                with db_connect() as conn:
                    conn.execute("UPDATE journal SET status=? WHERE id=? AND user_id=? AND status='Pending'", (status, jid, uid))
                await context.bot.send_message(chat_id=uid, text=f"{symbol}: وضعیت معامله {status} شد. (بررسی بر اساس کندل‌های یک‌دقیقه‌ای)")
        except Exception:
            log.exception("Live tracker error for journal id %s", jid)


async def daily_report_job(context: ContextTypes.DEFAULT_TYPE):
    today = datetime.now(timezone.utc).date().isoformat()
    with db_connect() as conn:
        users = conn.execute("SELECT user_id FROM users").fetchall()
        for (uid,) in users:
            total, wins, losses = conn.execute("SELECT COUNT(*), SUM(CASE WHEN status LIKE 'Win%' THEN 1 ELSE 0 END), SUM(CASE WHEN status='Loss' THEN 1 ELSE 0 END) FROM journal WHERE user_id=? AND date LIKE ?", (uid, f"{today}%")).fetchone()
            closed = (wins or 0) + (losses or 0)
            if closed:
                await context.bot.send_message(chat_id=uid, text=f"گزارش روزانه UTC\nمعاملات بسته‌شده: {closed}\nبرد: {wins or 0}\nباخت: {losses or 0}\nWin Rate: {(wins or 0)/closed*100:.1f}%")


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip()
    bt_state = context.user_data.get("bt_input_state")
    if bt_state:
        try:
            value = float(text.replace("$", "").replace(",", "").replace("%", ""))
            if not np.isfinite(value) or value <= 0:
                raise ValueError("عدد باید بزرگ‌تر از صفر باشد")
            if bt_state == "balance":
                if value < 10:
                    await update.message.reply_text("سرمایه اولیه باید حداقل 10 دلار باشد. دوباره وارد کنید:")
                    return
                context.user_data["bt_balance"] = value
                context.user_data["bt_input_state"] = "risk"
                await update.message.reply_text("درصد ریسک هر معامله را وارد کنید (برای استراتژی PROP مقدار 0.5٪ به‌صورت خودکار اعمال می‌شود):")
                return
            if bt_state == "risk":
                if value > 5:
                    await update.message.reply_text("برای این گزارش، ریسک هر معامله باید بین 0 تا 5 درصد باشد. دوباره وارد کنید:")
                    return
                params = context.user_data.get("bt_params")
                if not params:
                    context.user_data.pop("bt_input_state", None)
                    await update.message.reply_text("تنظیمات بک‌تست پیدا نشد؛ از منوی بک‌تست دوباره شروع کنید.")
                    return
                balance = context.user_data["bt_balance"]
                context.user_data.pop("bt_input_state", None)
                context.user_data.pop("bt_balance", None)
                context.user_data.pop("bt_params", None)
                await update.message.reply_text("در حال اجرای بک‌تست و محاسبه گزارش مالی؛ لطفاً صبر کنید...")
                report = await asyncio.to_thread(
                    run_backtest, params["symbol"], params["tf"], params["months"],
                    params.get("strategy", "COMBINED"), update.effective_user.id, balance, value
                )
                if isinstance(report, tuple) and len(report) == 4:
                    report_text, bt_df, bt_trades, bt_tf = report
                    context.user_data["bt_result"] = (bt_df, bt_trades, bt_tf)
                    buttons = []
                    if len(bt_trades) > 10:
                        buttons.append([InlineKeyboardButton("صفحه بعدی: معاملات ۱۱ تا ۲۰", callback_data="btpage_1")])
                    buttons.append([InlineKeyboardButton("بازگشت به بک‌تست", callback_data="menu_backtest")])
                    report_chunks = split_telegram_text(report_text)
                    for chunk_index, chunk in enumerate(report_chunks):
                        markup = InlineKeyboardMarkup(buttons) if chunk_index == len(report_chunks) - 1 else None
                        await update.message.reply_text(format_telegram_rtl(chunk), reply_markup=markup)
                    if bt_trades:
                        await send_backtest_trade_page(update.message, context, 0)
                else:
                    report_text = report if isinstance(report, str) else str(report)
                    await update.message.reply_text(format_telegram_rtl(report_text), reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("بازگشت به بک‌تست", callback_data="menu_backtest")]]))
                return
        except (ValueError, TypeError):
            await update.message.reply_text("لطفاً عدد معتبر و بزرگ‌تر از صفر وارد کنید.")
            return
    calc_state = context.user_data.get("calc_state")
    if calc_state:
        try:
            value = float(text.replace("$", "").replace(",", "").replace("%", ""))
            if not np.isfinite(value) or value <= 0:
                raise ValueError("عدد باید بزرگ‌تر از صفر باشد")
            if calc_state == "balance":
                context.user_data["calc_balance"] = value
                context.user_data["calc_state"] = "risk"
                await update.message.reply_text("درصد ریسک هر معامله را وارد کنید (مثلاً 1 برای ۱٪):")
                return
            if calc_state == "risk":
                if value > 10:
                    await update.message.reply_text("برای کنترل ریسک، درصد را بین 0 تا 10 وارد کنید.")
                    return
                context.user_data["calc_risk_pct"] = value
                context.user_data["calc_state"] = "sl"
                await update.message.reply_text("حد ضرر را به پیپ وارد کنید (مثلاً 20):")
                return
            if calc_state == "sl":
                context.user_data["calc_sl_pips"] = value
                context.user_data["calc_state"] = "rr"
                await update.message.reply_text("نسبت ریسک به بازده (RR) را وارد کنید؛ مثلاً 2 برای نسبت 1:2:")
                return
            if calc_state == "rr":
                if value > 20:
                    await update.message.reply_text("RR باید بیشتر از صفر و حداکثر 20 باشد. دوباره وارد کنید:")
                    return
                balance = context.user_data["calc_balance"]
                risk_pct = context.user_data["calc_risk_pct"]
                sl_pips = context.user_data["calc_sl_pips"]
                risk_cash = balance * risk_pct / 100.0
                # Approximation for standard major FX pairs only; broker contract specs are required for other symbols.
                pip_value_per_lot = 10.0
                lot = risk_cash / (sl_pips * pip_value_per_lot)
                potential_profit = risk_cash * value
                for key in ("calc_state", "calc_balance", "calc_risk_pct", "calc_sl_pips"):
                    context.user_data.pop(key, None)
                msg = ("🧮 نتیجه ماشین‌حساب ریسک\n\n"
                       f"💵 سرمایه: ${balance:,.2f}\n⚠️ ریسک: {risk_pct:g}% (${risk_cash:,.2f})\n"
                       f"🛑 حد ضرر: {sl_pips:g} پیپ\n🎯 نسبت RR: 1:{value:g}\n"
                       f"📊 حجم تقریبی: {lot:.2f} لات\n"
                       f"❌ زیان احتمالی در SL: ${risk_cash:,.2f}\n"
                       f"✅ سود احتمالی در TP: ${potential_profit:,.2f}\n\n"
                       "⚠️ حجم بر اساس ارزش تقریبی ۱۰ دلار برای هر پیپ در یک لات استاندارد جفت‌ارزهای اصلی است. برای XAUUSD و نمادهای دیگر، ارزش پیپ و اندازه قرارداد بروکر باید جداگانه تنظیم شود. اسپرد و کمیسیون نیز لحاظ نشده‌اند.")
                await update.message.reply_text(msg, reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("بازگشت به منو", callback_data="menu_main")]]))
                return
        except (ValueError, TypeError):
            await update.message.reply_text("لطفاً یک عدد معتبر و بزرگ‌تر از صفر وارد کنید.")
            return
    if text == "🏠 منوی اصلی":
        await start(update, context)
        return
    jid = context.user_data.get("note_j_id")
    if jid:
        with db_connect() as conn:
            conn.execute("UPDATE journal SET note=? WHERE id=? AND user_id=?", (text, jid, update.effective_user.id))
        context.user_data.pop("note_j_id", None)
        await update.message.reply_text("یادداشت ذخیره شد.")


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    jid = context.user_data.get("photo_j_id")
    if not jid:
        return
    with db_connect() as conn:
        conn.execute("UPDATE journal SET image_id=? WHERE id=? AND user_id=?", (update.message.photo[-1].file_id, jid, update.effective_user.id))
    context.user_data.pop("photo_j_id", None)
    await update.message.reply_text("عکس معامله ذخیره شد.")


def main():
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("متغیر محیطی TELEGRAM_BOT_TOKEN تنظیم نشده است")
    init_db()
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CallbackQueryHandler(menu_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    jq = app.job_queue
    if jq is None:
        raise RuntimeError("JobQueue در دسترس نیست. در Railway مطمئن شوید فایل requirements.txt نصب شده و شامل python-telegram-bot[job-queue] و APScheduler است؛ سپس Deploy را با پاک‌سازی کش بیلد انجام دهید. نسخه python-telegram-bot را جداگانه با نام telegram نصب نکنید.")
    jq.run_repeating(auto_scanner_job, interval=60, first=15)
    jq.run_repeating(live_tracker_job, interval=60, first=20)
    jq.run_daily(daily_report_job, time=time(hour=23, minute=0, tzinfo=timezone.utc))
    log.info("Trading analysis bot started")
    app.run_polling()


if __name__ == "__main__":
    main()
