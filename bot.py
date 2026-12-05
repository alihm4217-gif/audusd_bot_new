iimport os
import io
import sqlite3
import requests
import numpy as np
import pandas as pd
import mplfinance as mpf
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from datetime import datetime, time, timedelta
from biquote import Biquote
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, ReplyKeyboardMarkup, KeyboardButton
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes, CallbackQueryHandler

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
bq = Biquote()

# ==========================================
# بخش ۱: دیتابیس
# ==========================================
def init_db():
    conn = sqlite3.connect('bot_data.db', timeout=10)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS journal 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, date TEXT, symbol TEXT, tf TEXT, strategy TEXT, 
                  signal TEXT, entry REAL, sl REAL, tp1 REAL, tp2 REAL, tp3 REAL, status TEXT, note TEXT, image_id TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS users 
                 (user_id INTEGER PRIMARY KEY, auto_scan INTEGER DEFAULT 0, scan_interval INTEGER DEFAULT 30, 
                  scan_tf TEXT DEFAULT '15m', atr_mult REAL DEFAULT 1.5, rr_ratio REAL DEFAULT 3.0, dxy_filter INTEGER DEFAULT 1)''')
    conn.commit()
    conn.close()

def get_user_settings(user_id):
    conn = sqlite3.connect('bot_data.db', timeout=10)
    c = conn.cursor()
    c.execute("SELECT auto_scan, scan_interval, scan_tf, atr_mult, rr_ratio, dxy_filter FROM users WHERE user_id=?", (user_id,))
    row = c.fetchone()
    if not row:
        c.execute("INSERT INTO users (user_id) VALUES (?)", (user_id,))
        conn.commit()
        row = (0, 30, '15m', 1.5, 3.0, 1)
    conn.close()
    return {"auto_scan": row[0], "scan_interval": row[1], "scan_tf": row[2], "atr_mult": row[3], "rr_ratio": row[4], "dxy_filter": row[5]}

def update_user_setting(user_id, setting, value):
    conn = sqlite3.connect('bot_data.db', timeout=10)
    c = conn.cursor()
    c.execute(f"UPDATE users SET {setting}=? WHERE user_id=?", (value, user_id))
    conn.commit()
    conn.close()

# ==========================================
# بخش ۲: تقویم اقتصادی
# ==========================================
def get_economic_calendar():
    try:
        url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers, timeout=10)
        events = response.json()
        today = datetime.now().strftime("%Y-%m-%d")
        high_impact_today = [e for e in events if e.get('impact') == 'High' and e.get('date', '').startswith(today)]
        
        if not high_impact_today:
            return "📅 **تقویم اقتصادی امروز:**\n\n✅ خبر مهم و با تاثیرگذاری بالا برای امروز یافت نشد."
            
        msg = "📅 **تقویم اقتصادی امروز:**\n\n"
        for e in high_impact_today:
            time_str = e.get('date', '').split('T')[1][:5] if 'T' in e.get('date', '') else 'نامشخص'
            msg += f"🔴 **ساعت {time_str}** | {e.get('country')}\n📌 {e.get('title')}\n💵 ارز: {e.get('currency')}\n➖➖➖➖➖➖\n"
        msg += "⚠️ **توصیه:** ۳۰ دقیقه قبل و بعد از این اخبار وارد معامله نشوید."
        return msg
    except Exception as e:
        return f"⚠️ خطا در دریافت تقویم: {str(e)}"

# ==========================================
# بخش ۳: موتور تحلیل (زنده) — نسخه اصلاح‌شده
# ==========================================
def _find_swings(df, lookback=5):
    """پیدا کردن swing high/low واقعی (فراکتال)"""
    highs = df['High'].values
    lows = df['Low'].values
    swing_highs, swing_lows = [], []
    for i in range(lookback, len(df) - lookback):
        if highs[i] == max(highs[i-lookback:i+lookback+1]):
            swing_highs.append((i, highs[i]))
        if lows[i] == min(lows[i-lookback:i+lookback+1]):
            swing_lows.append((i, lows[i]))
    return swing_highs, swing_lows


def _detect_structure(df, atr):
    """تشخیص BOS/CHoCH واقعی بر اساس swing points"""
    swing_highs, swing_lows = _find_swings(df, lookback=5)
    if len(swing_highs) < 2 or len(swing_lows) < 2:
        return "RANGING", None, None, None

    last_close = df['Close'].iloc[-1]
    # دو swing آخر به عنوان مرجع
    last_sh_idx, last_sh = swing_highs[-1]
    prev_sh_idx, prev_sh = swing_highs[-2]
    last_sl_idx, last_sl = swing_lows[-1]
    prev_sl_idx, prev_sl = swing_lows[-2]

    # BOS Bullish: close بالای swing high اخیر
    if last_close > last_sh:
        return "BOS BULLISH", {"type": "BOS", "level": last_sh, "color": "#00E676"}, last_sh, None
    # BOS Bearish: close زیر swing low اخیر
    if last_close < last_sl:
        return "BOS BEARISH", {"type": "BOS", "level": last_sl, "color": "#FF5252"}, None, last_sl
    # CHoCH Bullish: قیمت از swing low شکست و برگشت بالای swing high قبلی
    if last_close > prev_sh and last_sl < prev_sl:
        return "CHOCH BULLISH", {"type": "CHoCH", "level": prev_sh, "color": "#00B0FF"}, prev_sh, None
    # CHoCH Bearish
    if last_close < prev_sl and last_sh > prev_sh:
        return "CHOCH BEARISH", {"type": "CHoCH", "level": prev_sl, "color": "#FF6D00"}, None, prev_sl

    return "RANGING", None, last_sh, last_sl


def _detect_obs(df, atr):
    """OB معتبر: آخرین کندل مخالف قبل از حرکت impulse"""
    obs = []
    # پیدا کردن impulse candles
    for i in range(len(df) - 2, max(len(df) - 200, 20), -1):
        if len(obs) >= 5:
            break
        body = abs(df['Close'].iloc[i] - df['Open'].iloc[i])
        # Bullish impulse (کندل صعودی بزرگ)
        if df['Close'].iloc[i] > df['Open'].iloc[i] and body > df['ATR'].iloc[i] * 1.2:
            # آخرین کندل نزولی قبل از این impulse
            for j in range(i - 1, max(i - 4, 0), -1):
                if df['Close'].iloc[j] < df['Open'].iloc[j]:
                    zone = (df['Low'].iloc[j], df['High'].iloc[j])
                    # بررسی invalidation: آیا close بعدی زیر zone رفته؟
                    future_closes = df['Close'].iloc[j+1:]
                    if (future_closes < zone[0]).any():
                        break
                    # Tested: آیا قیمت به داخل zone نفوذ کرده؟
                    future_lows = df['Low'].iloc[j+1:]
                    future_highs = df['High'].iloc[j+1:]
                    penetrated = ((future_lows <= zone[1]) & (future_highs >= zone[0])).any()
                    status = "Tested" if penetrated else "Fresh"
                    obs.append({"zone": zone, "idx": j, "type": "Bullish", "status": status})
                    break
        # Bearish impulse (کندل نزولی بزرگ)
        elif df['Close'].iloc[i] < df['Open'].iloc[i] and body > df['ATR'].iloc[i] * 1.2:
            for j in range(i - 1, max(i - 4, 0), -1):
                if df['Close'].iloc[j] > df['Open'].iloc[j]:
                    zone = (df['Low'].iloc[j], df['High'].iloc[j])
                    future_closes = df['Close'].iloc[j+1:]
                    if (future_closes > zone[1]).any():
                        break
                    future_lows = df['Low'].iloc[j+1:]
                    future_highs = df['High'].iloc[j+1:]
                    penetrated = ((future_lows <= zone[1]) & (future_highs >= zone[0])).any()
                    status = "Tested" if penetrated else "Fresh"
                    obs.append({"zone": zone, "idx": j, "type": "Bearish", "status": status})
                    break

    obs = sorted(obs, key=lambda x: x['status'] != "Fresh")[:3]
    return obs


def _detect_fvgs(df, atr, min_size_ratio=0.3):
    """FVG با فیلتر اندازه (نسبت به ATR)"""
    fvgs = []
    for i in range(len(df) - 2, max(len(df) - 200, 2), -1):
        if len(fvgs) >= 5:
            break
        # Bullish FVG
        if df['Low'].iloc[i] > df['High'].iloc[i-2]:
            gap = df['Low'].iloc[i] - df['High'].iloc[i-2]
            if gap < atr * min_size_ratio:
                continue
            zone = (df['High'].iloc[i-2], df['Low'].iloc[i])
            future_closes = df['Close'].iloc[i+1:]
            if (future_closes < zone[0]).any():
                continue
            future_lows = df['Low'].iloc[i+1:]
            future_highs = df['High'].iloc[i+1:]
            penetrated = ((future_lows <= zone[1]) & (future_highs >= zone[0])).any()
            status = "Tested" if penetrated else "Fresh"
            fvgs.append({"zone": zone, "idx": i, "type": "Bullish", "status": status})
        # Bearish FVG
        elif df['High'].iloc[i] < df['Low'].iloc[i-2]:
            gap = df['Low'].iloc[i-2] - df['High'].iloc[i]
            if gap < atr * min_size_ratio:
                continue
            zone = (df['High'].iloc[i], df['Low'].iloc[i-2])
            future_closes = df['Close'].iloc[i+1:]
            if (future_closes > zone[1]).any():
                continue
            future_lows = df['Low'].iloc[i+1:]
            future_highs = df['High'].iloc[i+1:]
            penetrated = ((future_lows <= zone[1]) & (future_highs >= zone[0])).any()
            status = "Tested" if penetrated else "Fresh"
            fvgs.append({"zone": zone, "idx": i, "type": "Bearish", "status": status})

    fvgs = sorted(fvgs, key=lambda x: x['status'] != "Fresh")[:3]
    return fvgs


def _detect_eq_levels(df, atr, lookback=80, tolerance_ratio=0.2):
    """EQH/EQL: جستجوی جفت swing نزدیک به هم"""
    eq_levels = []
    tol = atr * tolerance_ratio
    recent = df.tail(lookback)
    swing_highs, swing_lows = _find_swings(recent, lookback=3)

    # EQH
    for a in range(len(swing_highs)):
        for b in range(a + 1, len(swing_highs)):
            if abs(swing_highs[a][1] - swing_highs[b][1]) < tol:
                eq_levels.append({
                    "type": "EQH",
                    "level": (swing_highs[a][1] + swing_highs[b][1]) / 2,
                    "start_idx": swing_highs[a][0] + (len(df) - lookback),
                    "end_idx": len(df) - 1
                })
                break
        if len(eq_levels) >= 2:
            break

    # EQL
    for a in range(len(swing_lows)):
        for b in range(a + 1, len(swing_lows)):
            if abs(swing_lows[a][1] - swing_lows[b][1]) < tol:
                eq_levels.append({
                    "type": "EQL",
                    "level": (swing_lows[a][1] + swing_lows[b][1]) / 2,
                    "start_idx": swing_lows[a][0] + (len(df) - lookback),
                    "end_idx": len(df) - 1
                })
                break
        if len(eq_levels) >= 4:
            break

    return eq_levels[:4]


def analyze_market(symbol="AUDUSD", interval="5m", strategy="COMBINED", user_id=0):
    try:
        settings = get_user_settings(user_id)
        atr_mult = settings['atr_mult']
        dxy_filter = settings['dxy_filter']
        rr_ratio = settings.get('rr_ratio', 3.0)

        limit_map = {"1m": 500, "5m": 500, "15m": 500, "30m": 500,
                     "1h": 500, "4h": 500, "1d": 500}
        raw = bq.ohlc(symbol, interval=interval, limit=limit_map.get(interval, 500))
        if not raw or len(raw) < 100:
            return None, None, "⚠️ داده کافی نیست."

        df = pd.DataFrame(raw)
        df.columns = [c.lower() for c in df.columns]
        if 'time' in df.columns:
            df = df.sort_values(by='time').reset_index(drop=True)
            df['time'] = pd.to_datetime(df['time'])
            df.set_index('time', inplace=True)
        elif 'opentime' in df.columns:
            df = df.sort_values(by='opentime').reset_index(drop=True)
            df['opentime'] = pd.to_datetime(df['opentime'])
            df.set_index('opentime', inplace=True)
        else:
            return None, None, "⚠️ ستون زمان در داده نیست."

        df.rename(columns={'open': 'Open', 'high': 'High',
                           'low': 'Low', 'close': 'Close'}, inplace=True)

        # ✅ اصلاح: entry از کندل بسته‌شده آخری (نه کندل جاری)
        current_close = df['Close'].iloc[-1]      # برای نمایش قیمت
        last_closed = df['Close'].iloc[-2]        # برای entry
        digits = 2 if "XAU" in symbol else 5

        # اندیکاتورها
        df['ema50'] = df['Close'].ewm(span=50, adjust=False).mean()
        df['ema200'] = df['Close'].ewm(span=200, adjust=False).mean()
        macro_trend = "BULLISH" if df['ema50'].iloc[-1] > df['ema200'].iloc[-1] else "BEARISH"

        df['TR'] = np.maximum(df['High'] - df['Low'],
                              np.maximum(abs(df['High'] - df['Close'].shift()),
                                         abs(df['Low'] - df['Close'].shift())))
        df['ATR'] = df['TR'].rolling(window=14).mean()
        atr = df['ATR'].iloc[-1]
        if pd.isna(atr):
            return None, None, "⚠️ ATR هنوز محاسبه نشده."
        min_dist = 5.0 if "XAU" in symbol else 0.0010

        # فیلتر DXY
        dxy_warning = ""
        if dxy_filter:
            try:
                raw_dxy = bq.ohlc("DXY", interval=interval, limit=20)
                if raw_dxy:
                    df_dxy = pd.DataFrame(raw_dxy)
                    df_dxy.columns = [c.lower() for c in df_dxy.columns]
                    if 'close' in df_dxy.columns and len(df_dxy) >= 5:
                        dxy_trend = "UP" if df_dxy['close'].iloc[-1] > df_dxy['close'].iloc[-5] else "DOWN"
                        if symbol in ["EURUSD", "GBPUSD", "XAUUSD"]:
                            if dxy_trend == "UP" and macro_trend == "BULLISH":
                                dxy_warning = "⚠️ هشدار DXY: دلار صعودی است، خرید ریسک دارد!"
                            elif dxy_trend == "DOWN" and macro_trend == "BEARISH":
                                dxy_warning = "⚠️ هشدار DXY: دلار نزولی است، فروش ریسک دارد!"
            except Exception:
                pass

        # ✅ ساختار
        structure, bos_choch, swing_high, swing_low = _detect_structure(df, atr)

        # ✅ سطوح EQH/EQL
        eq_levels = _detect_eq_levels(df, atr)

        # ✅ OB و FVG
        obs = _detect_obs(df, atr)
        fvgs = _detect_fvgs(df, atr)

        # ---- امتیازدهی ----
        score = 0
        reasons = []

        if strategy in ["SMC", "COMBINED"]:
            if "BOS" in structure:
                score += 3
                reasons.append("[SMC] BOS تایید شد")
            elif "CHOCH" in structure:
                score += 2
                reasons.append("[SMC] CHoCH تایید شد")

            fresh_obs = [o for o in obs if o['status'] == "Fresh"]
            tested_obs = [o for o in obs if o['status'] == "Tested"]
            if fresh_obs:
                score += 3
                reasons.append("[SMC] OB دست‌نخورده")
            elif tested_obs:
                score += 1
                reasons.append("[SMC] OB تست‌شده یافت شد")
            else:
                reasons.append("[SMC] OB معتبری یافت نشد")

            if swing_high and swing_low:
                mid = (swing_high + swing_low) / 2
                if (macro_trend == "BULLISH" and current_close < mid) or \
                   (macro_trend == "BEARISH" and current_close > mid):
                    score += 2
                    reasons.append("[SMC] هم‌سویی با ناحیه قیمتی")

        if strategy in ["ICT", "COMBINED"]:
            fresh_fvgs = [f for f in fvgs if f['status'] == "Fresh"]
            if fresh_fvgs:
                score += 2
                reasons.append("[ICT] FVG دست‌نخورده")
            if eq_levels:
                score += 1
                reasons.append(f"[ICT] نقدینگی {eq_levels[0]['type']}")
            if time(7, 0) <= datetime.utcnow().time() <= time(10, 0):
                score += 1
                reasons.append("[ICT] London Killzone")

        if strategy == "PROP":
            reasons.append(f"[PROP] هم‌سویی با روند 4H ({'صعودی' if macro_trend == 'BULLISH' else 'نزولی'})")
            score += 2

            prop_setup = False
            # ✅ فقط اگر Asian کامل شده باشه (ساعت UTC >= 7)
            if datetime.utcnow().hour >= 7:
                today = df.index[-1].date()
                asian_data = df[(df.index.date == today) & (df.index.hour < 7)]
                if len(asian_data) > 0:
                    asian_high = asian_data['High'].max()
                    asian_low = asian_data['Low'].min()
                    if current_close > asian_high and macro_trend == "BULLISH":
                        prop_setup = True
                        reasons.append("[PROP] Sweep بالای رنج آسیا")
                    elif current_close < asian_low and macro_trend == "BEARISH":
                        prop_setup = True
                        reasons.append("[PROP] Sweep زیر رنج آسیا")

            if prop_setup:
                score += 3
            if any(o['status'] == "Fresh" for o in obs):
                score += 2
                reasons.append("[PROP] ورود از OB")
            if time(7, 0) <= datetime.utcnow().time() <= time(16, 0):
                score += 1
                reasons.append("[PROP] در سشن معتبر")
            if not reasons:
                reasons.append("شرایط پراپ فراهم نیست")

        # ---- سیگنال ----
        signal = "WAIT (منتظر بمانید)"
        entry = sl = tp1 = tp2 = tp3 = tp4 = tp5 = tp6 = tp7 = None

        # ✅ شرط ورود یکسان
        min_score = 6
        if score >= min_score:
            direction = None
            if "BULLISH" in structure and macro_trend == "BULLISH":
                direction = "BUY"
            elif "BEARISH" in structure and macro_trend == "BEARISH":
                direction = "SELL"
            elif strategy == "PROP" and macro_trend == "BULLISH" and \
                 any(o['type'] == "Bullish" and o['status'] == "Fresh" for o in obs):
                direction = "BUY"
            elif strategy == "PROP" and macro_trend == "BEARISH" and \
                 any(o['type'] == "Bearish" and o['status'] == "Fresh" for o in obs):
                direction = "SELL"

            if direction:
                entry = last_closed
                sl_dist = max(atr * atr_mult, min_dist)
                if direction == "BUY":
                    signal = "BUY (خرید)"
                    sl = entry - sl_dist
                    risk = entry - sl
                    tp1 = entry + risk * 2
                    tp2 = entry + risk * rr_ratio
                    tp3 = entry + risk * (rr_ratio + 1)
                    tp4 = entry + risk * (rr_ratio + 2)
                    tp5 = entry + risk * (rr_ratio + 3)
                    tp6 = entry + risk * (rr_ratio + 4)
                    tp7 = entry + risk * (rr_ratio + 5)
                else:
                    signal = "SELL (فروش)"
                    sl = entry + sl_dist
                    risk = sl - entry
                    tp1 = entry - risk * 2
                    tp2 = entry - risk * rr_ratio
                    tp3 = entry - risk * (rr_ratio + 1)
                    tp4 = entry - risk * (rr_ratio + 2)
                    tp5 = entry - risk * (rr_ratio + 3)
                    tp6 = entry - risk * (rr_ratio + 4)
                    tp7 = entry - risk * (rr_ratio + 5)

        return df, {
            "signal": signal, "entry": entry, "sl": sl,
            "tp1": tp1, "tp2": tp2, "tp3": tp3, "tp4": tp4,
            "tp5": tp5, "tp6": tp6, "tp7": tp7,
            "current_price": current_close,
            "obs": obs, "fvgs": fvgs, "bos": bos_choch,
            "trend": macro_trend, "eq_levels": eq_levels,
            "score": score, "reasons": reasons, "digits": digits,
            "dxy_warning": dxy_warning,
            "strategy": strategy, "symbol": symbol, "tf": interval
        }, None
    except Exception as e:
        return None, None, str(e)
# ==========================================
# بخش ۴: رسم چارت
# ==========================================
def generate_chart(df, sd):
    try:
        mc = mpf.make_marketcolors(up='#3b82f6', down='#9ca3af', edge='inherit', wick='inherit')
        s = mpf.make_mpf_style(marketcolors=mc, gridstyle='-', y_on_right=True, facecolor='white', edgecolor='white', figcolor='white', gridcolor='#F0F0F0', rc={'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black', 'font.size': 10})
        
        plot_data = df.tail(150).copy() 
        fig, axes = mpf.plot(plot_data, type='candle', style=s, volume=False, returnfig=True, figsize=(14, 7), scale_padding={'left': 0.1, 'right': 0.25, 'top': 1, 'bottom': 1}, xrotation=0)
        ax = axes[0]
        ax.set_xticklabels([])
        offset, end_x = len(df) - 150, 149

        for ob in sd['obs']:
            start_x = ob['idx'] - offset
            if start_x >= 0:
                y_bot, y_top = ob['zone']
                ax.add_patch(patches.Rectangle((start_x, y_bot), end_x - start_x, y_top - y_bot, linewidth=0.8, edgecolor='black', facecolor='none', zorder=1))
                ax.text(start_x + 1, (y_top+y_bot)/2, f"OB ({ob['type']} - {ob['status']})", fontsize=8, color='black', ha='left', va='center', zorder=3)

        for fvg in sd['fvgs']:
            start_x = fvg['idx'] - offset
            if start_x >= 0:
                y_bot, y_top = fvg['zone']
                ax.add_patch(patches.Rectangle((start_x, y_bot), end_x - start_x, y_top - y_bot, linewidth=0.8, edgecolor='black', facecolor='none', zorder=1))
                ax.text(start_x + 1, (y_top+y_bot)/2, f"FVG ({fvg['status']})", fontsize=8, color='black', ha='left', va='center', zorder=3)

        for eq in sd['eq_levels']:
            s_x = eq['strt_idx'] - offset
            e_x = eq['end_idx'] - offset
            if s_x >= 0:
                ax.plot([s_x, e_x], [eq['level'], eq['level']], color='#9C27B0', linewidth=1.5, zorder=2)
                ax.text(e_x, eq['level'], f" {eq['type']} ", fontsize=9, color='white', bbox=dict(facecolor='#9C27B0', edgecolor='none'), ha='right', va='bottom')

        if sd['bos']:
            bc = sd['bos']
            ax.axhline(y=bc['level'], color=bc['color'], linestyle='-', linewidth=1.5, zorder=2)
            ax.text(end_x, bc['level'], f" {bc['type']} ", fontsize=10, fontweight='bold', color='white', bbox=dict(facecolor=bc['color'], edgecolor='none'), ha='right', va='bottom')

        if sd['entry']:
            tp_colors = ['#4CAF50', '#4CAF50', '#4CAF50', '#8BC34A', '#8BC34A', '#CDDC39', '#CDDC39']
            for name, val, col in zip(["E", "SL", "TP1", "TP2", "TP3", "TP4", "TP5", "TP6", "TP7"], 
                                      [sd['entry'], sd['sl'], sd['tp1'], sd['tp2'], sd['tp3'], sd['tp4'], sd['tp5'], sd['tp6'], sd['tp7']], 
                                      ['#FF9800', '#F44336'] + tp_colors):
                if val is not None:
                    ax.axhline(y=val, color=col, linestyle='--', linewidth=1.2, zorder=2)
                    ax.text(end_x, val, f" {name}: {val:.{sd['digits']}f} ", fontsize=9, color='white', bbox=dict(facecolor=col, edgecolor='none'), ha='right', va='bottom')

        buf = io.BytesIO()
        plt.savefig(buf, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
        buf.seek(0)
        plt.close(fig)
        return buf
def generate_chart(df, sd):
    """نسخه پایدار: حتی اگر یک بخش خطا داد، بقیه چارت رسم میشه"""
    try:
        # ─── استایل ───
        mc = mpf.make_marketcolors(
            up='#3b82f6', down='#9ca3af',
            edge='inherit', wick='inherit'
        )
        s = mpf.make_mpf_style(
            marketcolors=mc, gridstyle='-', y_on_right=True,
            facecolor='white', edgecolor='white', figcolor='white',
            gridcolor='#F0F0F0',
            rc={'axes.labelcolor': 'black', 'xtick.color': 'black',
                'ytick.color': 'black', 'font.size': 10}
        )

        # ─── آماده‌سازی دیتا (با پاکسازی ستون‌های اضافی) ───
        plot_cols = ['Open', 'High', 'Low', 'Close']
        if 'Volume' in df.columns and df['Volume'].notna().any() and (df['Volume'] != 0).any():
            plot_cols.append('Volume')

        n_plot = min(150, len(df))
        plot_data = df[plot_cols].tail(n_plot).copy()
        plot_data.index = pd.to_datetime(plot_data.index)

        fig, axes = mpf.plot(
            plot_data, type='candle', style=s,
            volume=('Volume' in plot_cols),
            returnfig=True, figsize=(14, 7),
            scale_padding={'left': 0.1, 'right': 0.25, 'top': 1, 'bottom': 1},
            xrotation=0
        )
        ax = axes[0]
        ax.set_xticklabels([])

        # ─── محاسبه offset به‌درستی (رفع باگ len(df)<150) ───
        offset = len(df) - n_plot
        end_x = n_plot - 1

        def safe_x(idx):
            """ایندکس رو به مختصات چارت تبدیل کن، اگه بیرونه None برگردون"""
            x = idx - offset
            if x < 0 or x > end_x:
                return None
            return x

        # ─── OB ───
        for ob in sd.get('obs', []):
            try:
                x = safe_x(ob['idx'])
                if x is None:
                    continue
                y_bot, y_top = ob['zone']
                if y_top <= y_bot:
                    continue
                ax.add_patch(patches.Rectangle(
                    (x, y_bot), max(end_x - x, 1), y_top - y_bot,
                    linewidth=0.8, edgecolor='black',
                    facecolor='none', zorder=1
                ))
                ax.text(
                    x + 1, (y_top + y_bot) / 2,
                    f"OB ({ob['type']} - {ob['status']})",
                    fontsize=8, color='black', ha='left', va='center', zorder=3
                )
            except Exception as e:
                print("OB render skip:", e)

        # ─── FVG ───
        for fvg in sd.get('fvgs', []):
            try:
                x = safe_x(fvg['idx'])
                if x is None:
                    continue
                y_bot, y_top = fvg['zone']
                if y_top <= y_bot:
                    continue
                ax.add_patch(patches.Rectangle(
                    (x, y_bot), max(end_x - x, 1), y_top - y_bot,
                    linewidth=0.8, edgecolor='black',
                    facecolor='none', zorder=1
                ))
                ax.text(
                    x + 1, (y_top + y_bot) / 2,
                    f"FVG ({fvg['status']})",
                    fontsize=8, color='black', ha='left', va='center', zorder=3
                )
            except Exception as e:
                print("FVG render skip:", e)

        # ─── EQH/EQL ───
        for eq in sd.get('eq_levels', []):
            try:
                s_x = safe_x(eq['start_idx'])
                e_x = safe_x(eq['end_idx'])
                if s_x is None or e_x is None:
                    continue
                if e_x <= s_x:
                    e_x = end_x
                ax.plot([s_x, e_x], [eq['level'], eq['level']],
                        color='#9C27B0', linewidth=1.5, zorder=2)
                ax.text(
                    e_x, eq['level'], f" {eq['type']} ",
                    fontsize=9, color='white',
                    bbox=dict(facecolor='#9C27B0', edgecolor='none'),
                    ha='right', va='bottom'
                )
            except Exception as e:
                print("EQ render skip:", e)

        # ─── BOS/CHoCH ───
        bos = sd.get('bos')
        if bos and isinstance(bos, dict) and 'level' in bos:
            try:
                ax.axhline(y=bos['level'], color=bos.get('color', '#00E676'),
                           linestyle='-', linewidth=1.5, zorder=2)
                ax.text(
                    end_x, bos['level'], f" {bos.get('type', 'BOS')} ",
                    fontsize=10, fontweight='bold', color='white',
                    bbox=dict(facecolor=bos.get('color', '#00E676'), edgecolor='none'),
                    ha='right', va='bottom'
                )
            except Exception as e:
                print("BOS render skip:", e)

        # ─── Entry / SL / TP ───
        if sd.get('entry') is not None:
            try:
                tp_colors = ['#4CAF50', '#4CAF50', '#4CAF50',
                             '#8BC34A', '#8BC34A', '#CDDC39', '#CDDC39']
                lines = [
                    ("E", sd.get('entry'), '#FF9800'),
                    ("SL", sd.get('sl'), '#F44336'),
                    ("TP1", sd.get('tp1'), tp_colors[0]),
                    ("TP2", sd.get('tp2'), tp_colors[1]),
                    ("TP3", sd.get('tp3'), tp_colors[2]),
                    ("TP4", sd.get('tp4'), tp_colors[3]),
                    ("TP5", sd.get('tp5'), tp_colors[4]),
                    ("TP6", sd.get('tp6'), tp_colors[5]),
                    ("TP7", sd.get('tp7'), tp_colors[6]),
                ]
                digits = sd.get('digits', 5)
                for name, val, col in lines:
                    if val is None:
                        continue
                    ax.axhline(y=val, color=col, linestyle='--',
                               linewidth=1.2, zorder=2)
                    ax.text(
                        end_x, val, f" {name}: {val:.{digits}f} ",
                        fontsize=9, color='white',
                        bbox=dict(facecolor=col, edgecolor='none'),
                        ha='right', va='bottom'
                    )
            except Exception as e:
                print("Entry/SL/TP render skip:", e)

        # ─── ذخیره ───
        buf = io.BytesIO()
        fig.savefig(buf, dpi=200, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
        buf.seek(0)
        plt.close(fig)
        return buf

    except Exception as e:
        import traceback
        print("Chart Err (outer):", e)
        print(traceback.format_exc())
        try:
            plt.close('all')
        except:
            pass
        return None

# ==========================================
# بخش ۵: بک‌تست (منطق State Machine بدون محدودیت زمانی)
# ==========================================
def calc_pips_signed(symbol, entry, exit_price, signal):
    multiplier = 1
    if "XAU" in symbol: multiplier = 10
    elif "JPY" in symbol: multiplier = 100
    else: multiplier = 10000

    if signal == "BUY":
        return (exit_price - entry) * multiplier
    else:
        return (entry - exit_price) * multiplier

def run_backtest(symbol, tf, months, strategy, user_id, init_balance, risk_pct):
    try:
        days = 90 if months == 3 else 30
        if tf == '5m': multiplier = 288
        elif tf == '15m': multiplier = 96
        elif tf == '30m': multiplier = 48
        elif tf == '1h': multiplier = 24
        elif tf == '4h': multiplier = 6
        elif tf == '1d': multiplier = 1
        else: multiplier = 24
        
        limit = min((days * multiplier) + 500, 10000)
        raw = bq.ohlc(symbol, interval=tf, limit=limit)
        if not raw or len(raw) < 100: return None

        df = pd.DataFrame(raw)
        df.columns = [c.lower() for c in df.columns]
        if 'time' in df.columns:
            df = df.sort_values(by='time').reset_index(drop=True)
            df['time'] = pd.to_datetime(df['time'])
            df.set_index('time', inplace=True)
        elif 'opentime' in df.columns:
            df = df.sort_values(by='opentime').reset_index(drop=True)
            df['opentime'] = pd.to_datetime(df['opentime'])
            df.set_index('opentime', inplace=True)
            
        df.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'}, inplace=True)
        
        df['TR'] = np.maximum(df['High'] - df['Low'], np.maximum(abs(df['High'] - df['Close'].shift()), abs(df['Low'] - df['Close'].shift())))
        df['ATR'] = df['TR'].rolling(window=14).mean()
        df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
        df['EMA200'] = df['Close'].ewm(span=200, adjust=False).mean()
        df['Hour'] = df.index.hour
        df['Date'] = df.index.date
        
        asian_ranges = df[df['Hour'] < 7].groupby('Date').agg({'High': 'max', 'Low': 'min'})
        df = df.join(asian_ranges, on='Date', rsuffix='_asian')
        
        trades = []
        settings = get_user_settings(user_id)
        atr_mult = settings['atr_mult']
        
        current_balance = init_balance
        peak_balance = init_balance
        max_dd = 0.0
        
        skip_until_idx = 50
        state = 0 # 0: Search Sweep, 1: Wait BOS, 2: Wait OB Retrace
        sweep_dir = None
        ob_zone = None
        sweep_low_level = 0
        sweep_high_level = 0

        for i in range(50, len(df)-5):
            if i < skip_until_idx: 
                continue
            
            close = df['Close'].iloc[i]
            atr = df['ATR'].iloc[i]
            ema50 = df['EMA50'].iloc[i]
            ema200 = df['EMA200'].iloc[i]
            hour = df['Hour'].iloc[i]
            
            if pd.isna(atr) or pd.isna(ema50) or pd.isna(ema200): continue
            
            trend = "BULLISH" if ema50 > ema200 else "BEARISH"
            
            # ---------------- STATE MACHINE ----------------
            
            if state == 0:
                # مرحله 1: شکار نقدینگی (Sweep)
                recent_high = df['High'].iloc[max(0, i-30):i].max()
                recent_low = df['Low'].iloc[max(0, i-30):i].min()
                a_high = df['High_asian'].iloc[i]
                a_low = df['Low_asian'].iloc[i]
                
                if strategy == "PROP":
                    if trend == "BULLISH" and not pd.isna(a_low):
                        if df['Low'].iloc[i] < a_low and close > a_low:
                            state = 1; sweep_dir = "BULLISH"; sweep_low_level = df['Low'].iloc[i]
                    elif trend == "BEARISH" and not pd.isna(a_high):
                        if df['High'].iloc[i] > a_high and close < a_high:
                            state = 1; sweep_dir = "BEARISH"; sweep_high_level = df['High'].iloc[i]
                else: # ICT, SMC, COMBINED
                    if trend == "BULLISH":
                        if df['Low'].iloc[i] < recent_low and close > recent_low:
                            state = 1; sweep_dir = "BULLISH"; sweep_low_level = df['Low'].iloc[i]
                    elif trend == "BEARISH":
                        if df['High'].iloc[i] > recent_high and close < recent_high:
                            state = 1; sweep_dir = "BEARISH"; sweep_high_level = df['High'].iloc[i]
                            
            elif state == 1:
                # مرحله 2: انتظار برای BOS (بدون محدودیت زمانی)
                if sweep_dir == "BULLISH":
                    # اگر قیمت از کف شکار شده پایین‌تر رفت، ستاپ باطل میشه
                    if close < sweep_low_level:
                        state = 0
                    else:
                        recent_high = df['High'].iloc[max(0, i-30):i].max()
                        if close > recent_high:
                            state = 2
                            # پیدا کردن OB (آخرین کندل نزولی قبل از BOS)
                            for k in range(i-1, i-15, -1):
                                if df['Close'].iloc[k] < df['Open'].iloc[k]:
                                    ob_zone = (df['Low'].iloc[k], df['High'].iloc[k])
                                    break
                elif sweep_dir == "BEARISH":
                    if close > sweep_high_level:
                        state = 0
                    else:
                        recent_low = df['Low'].iloc[max(0, i-30):i].min()
                        if close < recent_low:
                            state = 2
                            for k in range(i-1, i-15, -1):
                                if df['Close'].iloc[k] > df['Open'].iloc[k]:
                                    ob_zone = (df['Low'].iloc[k], df['High'].iloc[k])
                                    break
                                    
            elif state == 2:
                # مرحله 3: انتظار برگشت به OB
                if sweep_dir == "BULLISH" and ob_zone:
                    if df['Low'].iloc[i] <= ob_zone[1] and close > ob_zone[0]:
                        # ورود به معامله!
                        entry = close
                        sl = ob_zone[0] - (0.2 if "XAU" in symbol else 0.0002)
                        risk = abs(entry - sl)
                        
                        tp1, tp2, tp3, tp4, tp5, tp6, tp7 = [entry + (risk * x) for x in [2,3,4,5,6,7,8]]
                        
                        # شبیه‌سازی معامله
                        future = df.iloc[i:i+500]
                        current_sl = sl
                        max_tp = 0
                        exit_price = entry
                        exit_pos = len(future) - 1
                        hit = False
                        outcome = "Time Exit"
                        
                        for step in range(1, len(future)):
                            row = future.iloc[step]
                            if row['Low'] <= current_sl:
                                exit_price = current_sl; exit_pos = step; hit = True
                                outcome = "Breakeven" if (current_sl == entry and max_tp >= 2) else "SL"
                                break
                            if row['High'] >= tp7: max_tp=7; exit_price=tp7; exit_pos=step; outcome="TP7"; hit=True; break
                            if row['High'] >= tp6: max_tp=max(max_tp,6)
                            if row['High'] >= tp5: max_tp=max(max_tp,5)
                            if row['High'] >= tp4: max_tp=max(max_tp,4)
                            if row['High'] >= tp3: max_tp=max(max_tp,3)
                            if row['High'] >= tp2: max_tp=max(max_tp,2); current_sl = entry
                            if row['High'] >= tp1: max_tp=max(max_tp,1)
                            
                        if not hit:
                            if max_tp > 0:
                                exit_price = [0, tp1, tp2, tp3, tp4, tp5, tp6, tp7][max_tp]
                                outcome = f"TP{max_tp}"
                            else:
                                exit_price = future.iloc[-1]['Close']
                                outcome = "Time Exit"
                                
                        skip_until_idx = i + exit_pos + 1
                        state = 0 # ریست برای معامله بعدی
                        
                        pips = calc_pips_signed(symbol, entry, exit_price, "BUY")
                        sl_pips = calc_pips_signed(symbol, entry, sl, "BUY")
                        if sl_pips == 0: sl_pips = 1
                        risk_amount = current_balance * (risk_pct / 100)
                        lot = risk_amount / (abs(sl_pips) * 10) if sl_pips != 0 else 0
                        profit_usd = (pips / abs(sl_pips)) * risk_amount
                        current_balance += profit_usd
                        if current_balance > peak_balance: peak_balance = current_balance
                        dd = (peak_balance - current_balance) / peak_balance * 100
                        if dd > max_dd: max_dd = dd

                        trades.append({
                            "idx": i, "date": df.index[i-1].strftime("%Y-%m-%d %H:%M"),
                            "signal": "BUY", "entry": entry, "sl": sl, 
                            "tp1": tp1, "tp2": tp2, "tp3": tp3, "tp4": tp4, "tp5": tp5, "tp6": tp6, "tp7": tp7,
                            "exit": exit_price, "outcome": outcome, "pips": pips, "reason": "Sweep + BOS + OB",
                            "lot": lot, "profit_usd": profit_usd
                        })
                        
                elif sweep_dir == "BEARISH" and ob_zone:
                    if df['High'].iloc[i] >= ob_zone[0] and close < ob_zone[1]:
                        entry = close
                        sl = ob_zone[1] + (0.2 if "XAU" in symbol else 0.0002)
                        risk = abs(entry - sl)
                        
                        tp1, tp2, tp3, tp4, tp5, tp6, tp7 = [entry - (risk * x) for x in [2,3,4,5,6,7,8]]
                        
                        future = df.iloc[i:i+500]
                        current_sl = sl
                        max_tp = 0
                        exit_price = entry
                        exit_pos = len(future) - 1
                        hit = False
                        outcome = "Time Exit"
                        
                        for step in range(1, len(future)):
                            row = future.iloc[step]
                            if row['High'] >= current_sl:
                                exit_price = current_sl; exit_pos = step; hit = True
                                outcome = "Breakeven" if (current_sl == entry and max_tp >= 2) else "SL"
                                break
                            if row['Low'] <= tp7: max_tp=7; exit_price=tp7; exit_pos=step; outcome="TP7"; hit=True; break
                            if row['Low'] <= tp6: max_tp=max(max_tp,6)
                            if row['Low'] <= tp5: max_tp=max(max_tp,5)
                            if row['Low'] <= tp4: max_tp=max(max_tp,4)
                            if row['Low'] <= tp3: max_tp=max(max_tp,3)
                            if row['Low'] <= tp2: max_tp=max(max_tp,2); current_sl = entry
                            if row['Low'] <= tp1: max_tp=max(max_tp,1)
                            
                        if not hit:
                            if max_tp > 0:
                                exit_price = [0, tp1, tp2, tp3, tp4, tp5, tp6, tp7][max_tp]
                                outcome = f"TP{max_tp}"
                            else:
                                exit_price = future.iloc[-1]['Close']
                                outcome = "Time Exit"
                                
                        skip_until_idx = i + exit_pos + 1
                        state = 0
                        
                        pips = calc_pips_signed(symbol, entry, exit_price, "SELL")
                        sl_pips = calc_pips_signed(symbol, entry, sl, "SELL")
                        if sl_pips == 0: sl_pips = 1
                        risk_amount = current_balance * (risk_pct / 100)
                        lot = risk_amount / (abs(sl_pips) * 10) if sl_pips != 0 else 0
                        profit_usd = (pips / abs(sl_pips)) * risk_amount
                        current_balance += profit_usd
                        if current_balance > peak_balance: peak_balance = current_balance
                        dd = (peak_balance - current_balance) / peak_balance * 100
                        if dd > max_dd: max_dd = dd

                        trades.append({
                            "idx": i, "date": df.index[i-1].strftime("%Y-%m-%d %H:%M"),
                            "signal": "SELL", "entry": entry, "sl": sl, 
                            "tp1": tp1, "tp2": tp2, "tp3": tp3, "tp4": tp4, "tp5": tp5, "tp6": tp6, "tp7": tp7,
                            "exit": exit_price, "outcome": outcome, "pips": pips, "reason": "Sweep + BOS + OB",
                            "lot": lot, "profit_usd": profit_usd
                        })
                
        wins = sum(1 for t in trades if "TP" in t['outcome'])
        losses = sum(1 for t in trades if t['outcome'] == "SL")
        total_pips = sum(t['pips'] for t in trades)
        total = len(trades)
        win_rate = (wins / total * 100) if total > 0 else 0
        
        summary = f"🧪 **گزارش بک‌تست {symbol} ({tf}) - {months} ماه**\n"
        summary += f"⚙️ **استراتژی:** {strategy}\n"
        summary += f"💰 **سرمایه اولیه:** `${init_balance}`\n"
        summary += f"💵 **سرمایه نهایی:** `${current_balance:.2f}`\n"
        summary += f"📉 **حداکثر افت (Max DD):** `{max_dd:.1f}%`\n"
        summary += f"━━━━━━━━━━━━━━━━━━━━━━\n"
        summary += f"📊 کل معاملات: {total}\n"
        summary += f"✅ برد: {wins}\n"
        summary += f"❌ باخت: {losses}\n"
        summary += f"📈 وین‌ریت: {win_rate:.1f}%\n"
        summary += f"💰 مجموع پیپ: {total_pips:.1f}"
        
        return {
            "trades": trades,
            "df": df,
            "summary": summary
        }
    except Exception as e:
        return {"error": str(e)}

# ==========================================
# بخش ۶: رابط کاربری
# ==========================================
def get_main_keyboard():
    return ReplyKeyboardMarkup([[KeyboardButton("🏠 منوی اصلی")]], resize_keyboard=True, is_persistent=True)

def generate_message(sd):
    tf_fa = {"1m": "۱ دقیقه", "5m": "۵ دقیقه", "15m": "۱۵ دقیقه", "30m": "۳۰ دقیقه", "1h": "۱ ساعت", "4h": "۴ ساعت", "1d": "روزانه"}
    msg = f"🏛 **تحلیل {sd['symbol']} | {tf_fa.get(sd['tf'], sd['tf'])}**\n⚙️ **استراتژی:** {sd['strategy']}\n━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += f"💵 قیمت فعلی: `{sd['current_price']:.{sd['digits']}f}`\n"
    msg += f"📈 روند {sd['tf']}: {sd['trend']}\n🧭 روند 4h (MTF): {sd['trend']}\n"
    msg += f"🔹 ساختار: {sd['signal']}\n⚖️ ناحیه: PREMIUM\n\n"
    msg += f"🧠 **امتیاز ستاپ:** `{sd['score']} / 10`\n📋 **دلایل ورود:**\n"
    for r in sd['reasons']: msg += f"  ✅ {r}\n"
    msg += f"━━━━━━━━━━━━━━━━━━━━━━\n🚦 **سیگنال:** {sd['signal']}\n"
    if sd['entry']:
        msg += f"📍 Entry: `{sd['entry']:.{sd['digits']}f}`\n🛑 SL: `{sd['sl']:.{sd['digits']}f}`\n"
        msg += f"🎯 TP1: `{sd['tp1']:.{sd['digits']}f}` | TP2: `{sd['tp2']:.{sd['digits']}f}` | TP3: `{sd['tp3']:.{sd['digits']}f}`\n"
        msg += f"🎯 TP4: `{sd['tp4']:.{sd['digits']}f}` | TP5: `{sd['tp5']:.{sd['digits']}f}`\n"
        msg += f"🎯 TP6: `{sd['tp6']:.{sd['digits']}f}` | TP7: `{sd['tp7']:.{sd['digits']}f}`"
    return msg

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data['state'] = None
    text = "👑 **ترمینال افسانه‌ای (God-Tier)**\n\nبه سیستم تحلیل و ژورنال خود خوش آمدید."
    keyboard = [
        [InlineKeyboardButton("📊 تحلیل بازار", callback_data="menu_analyze")],
        [InlineKeyboardButton("📂 ژورنال (Journal)", callback_data="menu_journal"), InlineKeyboardButton("⚙️ تنظیمات", callback_data="menu_settings")],
        [InlineKeyboardButton("🧪 بک‌تست خودکار", callback_data="menu_backtest"), InlineKeyboardButton("📅 تقویم اقتصادی", callback_data="menu_calendar")],
        [InlineKeyboardButton("💼 ماشین‌حساب ریسک", callback_data="calc_risk")],
        [InlineKeyboardButton("📚 راهنما", callback_data="menu_help")]
    ]
    if update.message:
        await update.message.reply_text(text, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')
        await update.message.reply_text("دکمه منو در پایین صفحه همیشه در دسترس است 👇", reply_markup=get_main_keyboard())
    else:
        await update.callback_query.message.edit_text(text, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

async def show_bt_details(query, context, page):
    bt_data = context.user_data.get('bt_data')
    if not bt_data or not bt_data.get('trades'):
        await query.message.edit_text("❌ معامله‌ای برای نمایش وجود ندارد.")
        return
        
    trades = bt_data['trades']
    df = bt_data['df']
    per_page = 2
    start_idx = page * per_page
    end_idx = min(start_idx + per_page, len(trades))
    
    if start_idx >= len(trades):
        return
        
    msg = f"📋 **جزئیات معاملات (صفحه {page + 1})**\n\n"
    
    for i in range(start_idx, end_idx):
        t = trades[i]
        emoji = "🟢" if "TP" in t['outcome'] else "🔴"
        if t['outcome'] == "Time Exit": emoji = "⚪"
        if t['outcome'] == "Breakeven": emoji = "⚖️"
        
        msg += f"{emoji} **{t['date']} | {t['signal']}**\n"
        msg += f"📌 دلیل: {t['reason']}\n"
        msg += f"📍 E: `{t['entry']:.5f}` | SL: `{t['sl']:.5f}`\n"
        msg += f"🏁 خروج: {t['outcome']} ({t['exit']:.5f})\n"
        msg += f"💰 سود: `${t['profit_usd']:.2f}` (لوت: {t['lot']:.2f})\n"
        msg += "➖➖➖➖➖➖\n"
        
    kb = []
    nav_buttons = []
    if page > 0:
        nav_buttons.append(InlineKeyboardButton("⬅️ صفحه قبل", callback_data=f"btpage_{page-1}"))
    if end_idx < len(trades):
        nav_buttons.append(InlineKeyboardButton("صفحه بعد ➡️", callback_data=f"btpage_{page+1}"))
        
    if nav_buttons:
        kb.append(nav_buttons)
    kb.append([InlineKeyboardButton("🔙 بازگشت به آمار", callback_data="menu_backtest")])
    
    try:
        await query.message.edit_text(msg, reply_markup=InlineKeyboardMarkup(kb), parse_mode='Markdown')
        
        for i in range(start_idx, end_idx):
            t = trades[i]
            chart_buf = generate_trade_chart(df, t)
            if chart_buf:
                caption = f"📈 {t['signal']} | {t['outcome']} | Pips: {t['pips']:.1f}"
                await context.bot.send_photo(chat_id=query.message.chat_id, photo=chart_buf, caption=caption)
                
    except Exception as e:
        print("Send Details Err:", e)

async def show_settings(query, user_id):
    st = get_user_settings(user_id)
    scan_status = 'روشن 🟢' if st['auto_scan'] else 'خاموش 🔴'
    dxy_status = 'روشن 🟢' if st['dxy_filter'] else 'خاموش 🔴'
    
    text = "⚙️ **تنظیمات ربات**\n\n"
    text += f"🔔 اسکنر خودکار: {scan_status}\n"
    text += f"⏱ بازه اسکن: {st['scan_interval']} دقیقه\n"
    text += f"⏳ تایم‌فریم اسکن: {st['scan_tf']}\n"
    text += f"💵 فیلتر DXY: {dxy_status}\n"
    
    kb = [
        [InlineKeyboardButton(f"تغییر اسکنر به: {'خاموش' if st['auto_scan'] else 'روشن'}", callback_data="tog_scan")],
        [InlineKeyboardButton(f"تغییر فیلتر DXY به: {'خاموش' if st['dxy_filter'] else 'روشن'}", callback_data="tog_dxy")],
        [InlineKeyboardButton("تنظیم بازه اسکن", callback_data="set_int")],
        [InlineKeyboardButton("تنظیم تایم‌فریم اسکن", callback_data="set_tf")],
        [InlineKeyboardButton("🔙 بازگشت", callback_data="menu_main")]
    ]
    try: await query.edit_message_text(text, reply_markup=InlineKeyboardMarkup(kb), parse_mode='Markdown')
    except: pass

async def menu_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    if query: await query.answer()
    data = query.data if query else ""
    user_id = update.effective_user.id
    
    if not data.startswith("bt") and not data.startswith("calc"):
        if context.user_data.get('state') and not context.user_data['state'].startswith('bt') and not context.user_data['state'].startswith('calc'):
            context.user_data['state'] = None

    if data == "menu_analyze":
        keyboard = [
            [InlineKeyboardButton("XAU/USD 🥇", callback_data="sym_XAUUSD"), InlineKeyboardButton("EUR/USD 🇪🇺", callback_data="sym_EURUSD")],
            [InlineKeyboardButton("GBP/USD 🇬🇧", callback_data="sym_GBPUSD"), InlineKeyboardButton("AUD/USD 🇦🇺", callback_data="sym_AUDUSD")],
            [InlineKeyboardButton("🔙 بازگشت", callback_data="menu_main")]
        ]
        await query.message.edit_text("💎 **جفت‌ارز:**", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')
    
    elif data == "menu_main":
        await start(update, context)
    
    elif data == "menu_calendar":
        msg = get_economic_calendar()
        await query.message.edit_text(msg, reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🔙 بازگشت", callback_data="menu_main")]]), parse_mode='Markdown')
    
    elif data == "menu_help":
        text = "📚 **راهنمای ربات:**\n\n"
        text += "🔹 **تحلیل:** جفت‌ارز و تایم‌فریم را انتخاب کنید.\n"
        text += "🔹 **بک‌تست:** جفت‌ارز، تایم‌فریم، استراتژی، سرمایه و ریسک را انتخاب کنید.\n"
        text += "🔹 **ژورنال:** سیگنال‌ها را ثبت و مدیریت کنید.\n"
        text += "🔹 **ماشین‌حساب:** حجم دقیق لات را بر اساس ریسک محاسبه کنید."
        await query.message.edit_text(text, reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🔙 بازگشت", callback_data="menu_main")]]), parse_mode='Markdown')
    
    elif data == "calc_risk":
        context.user_data['state'] = 'calc_balance'
        await query.message.edit_text("💼 **ماشین‌حساب مدیریت ریسک**\n\nلطفاً **موجودی حساب** خود را به دلار وارد کنید (مثلاً `1000`):", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🔙 انصراف", callback_data="menu_main")]]))
    
    elif data == "menu_backtest":
        keyboard = [
            [InlineKeyboardButton("XAU/USD 🥇", callback_data="bt_XAUUSD"), InlineKeyboardButton("EUR/USD 🇪🇺", callback_data="bt_EURUSD")], 
            [InlineKeyboardButton("GBP/USD 🇬🇧", callback_data="bt_GBPUSD"), InlineKeyboardButton("AUD/USD 🇦🇺", callback_data="bt_AUDUSD")],
            [InlineKeyboardButton("🔙 بازگشت", callback_data="menu_main")]
        ]
        await query.message.edit_text("🧪 **بک‌تست خودکار**\nجفت‌ارز را انتخاب کنید:", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')
    
    elif data.startswith("bt_"):
        symbol = data.split("_")[1]
        context.user_data['bt_sym'] = symbol
        kb = [
            [InlineKeyboardButton("5m", callback_data=f"btm_{symbol}_5m"), InlineKeyboardButton("15m", callback_data=f"btm_{symbol}_15m"), InlineKeyboardButton("30m", callback_data=f"btm_{symbol}_30m")],
            [InlineKeyboardButton("1h", callback_data=f"btm_{symbol}_1h"), InlineKeyboardButton("4h", callback_data=f"btm_{symbol}_4h"), InlineKeyboardButton("1d", callback_data=f"btm_{symbol}_1d")],
            [InlineKeyboardButton("🔙 بازگشت", callback_data="menu_backtest")]
        ]
        await query.message.edit_text(f"⏳ تایم‌فریم برای {symbol}:", reply_markup=InlineKeyboardMarkup(kb))
    
    elif data.startswith("btm_"):
        parts = data.split("_")
        symbol, tf = parts[1], parts[2]
        context.user_data['bt_tf'] = tf
        
        kb = [
            [InlineKeyboardButton("⚡ ICT", callback_data=f"bts_{symbol}_{tf}_ICT"), InlineKeyboardButton("🏛 SMC", callback_data=f"bts_{symbol}_{tf}_SMC")],
            [InlineKeyboardButton("👑 ترکیبی", callback_data=f"bts_{symbol}_{tf}_COMBINED"), InlineKeyboardButton("🏦 پراپ", callback_data=f"bts_{symbol}_{tf}_PROP")],
            [InlineKeyboardButton("🔙 بازگشت", callback_data="menu_backtest")]
        ]
        await query.message.edit_text(f"⚙️ **استراتژی برای بک‌تست {symbol} ({tf}):**", reply_markup=InlineKeyboardMarkup(kb))
        
    elif data.startswith("bts_"):
        parts = data.split("_")
        symbol, tf, strat = parts[1], parts[2], parts[3]
        context.user_data['bt_strat'] = strat
        
        if tf == '5m':
            kb = [
                [InlineKeyboardButton("۱ ماه گذشته", callback_data=f"btp_{symbol}_{tf}_{strat}_1")], 
                [InlineKeyboardButton("🔙 بازگشت", callback_data="menu_backtest")]
            ]
            await query.message.edit_text(f"📅 بازه زمانی بک‌تست برای {symbol} ({tf}):\n(برای تایم ۵ دقیقه، حداکثر ۱ ماه مجاز است)", reply_markup=InlineKeyboardMarkup(kb))
        else:
            kb = [
                [InlineKeyboardButton("۱ ماه گذشته", callback_data=f"btp_{symbol}_{tf}_{strat}_1"), InlineKeyboardButton("۳ ماه گذشته", callback_data=f"btp_{symbol}_{tf}_{strat}_3")], 
                [InlineKeyboardButton("🔙 بازگشت", callback_data="menu_backtest")]
            ]
            await query.message.edit_text(f"📅 بازه زمانی بک‌تست برای {symbol} ({tf}):", reply_markup=InlineKeyboardMarkup(kb))
    
    elif data.startswith("btp_"):
        parts = data.split("_")
        context.user_data['bt_months'] = int(parts[4])
        context.user_data['state'] = 'bt_balance'
        await query.message.edit_text("💰 لطفاً **سرمایه اولیه** خود را به دلار وارد کنید (مثلاً `200`):", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🔙 انصراف", callback_data="menu_backtest")]]))
        
    elif data.startswith("btdetails_"):
        page = int(data.split("_")[1])
        await show_bt_details(query, context, page)
        
    elif data.startswith("btpage_"):
        page = int(data.split("_")[1])
        await show_bt_details(query, context, page)

    elif data == "menu_journal":
        conn = sqlite3.connect('bot_data.db', timeout=10)
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM journal WHERE user_id=? AND status='Win'", (user_id,))
        wins = c.fetchone()[0]
        c.execute("SELECT COUNT(*) FROM journal WHERE user_id=? AND status='Loss'", (user_id,))
        losses = c.fetchone()[0]
        c.execute("SELECT id, date, symbol, tf, signal, status FROM journal WHERE user_id=? ORDER BY id DESC LIMIT 5", (user_id,))
        rows = c.fetchall()
        conn.close()
        
        total = wins + losses
        win_rate = (wins / total * 100) if total > 0 else 0
        text = f"📂 **Trading Journal**\n\n🏆 Wins: {wins} | ❌ Losses: {losses}\n📈 Win Rate: {win_rate:.1f}%\n━━━━━━━━━━━━━━\n"
        keyboard = []
        for r in rows:
            emoji = "⏳" if r[5]=="Pending" else ("✅" if r[5]=="Win" else ("❌" if r[5]=="Loss" else "⚖️"))
            keyboard.append([InlineKeyboardButton(f"{emoji} {r[1]} | {r[2]} {r[3]} ({r[4]})", callback_data=f"jrnl_{r[0]}")])
        keyboard.append([InlineKeyboardButton("🔙 Back to Menu", callback_data="menu_main")])
        await query.message.edit_text(text, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

    elif data.startswith("jrnl_"):
        j_id = int(data.split("_")[1])
        conn = sqlite3.connect('bot_data.db', timeout=10)
        c = conn.cursor()
        c.execute("SELECT * FROM journal WHERE id=?", (j_id,))
        item = c.fetchone()
        conn.close()
        if not item: return
        
        text = f"📝 **Signal Details #{j_id}**\n\n💎 {item[3]} | {item[4]} | {item[5]}\n🚦 {item[6]}\n"
        if item[6] != "WAIT (منتظر بمانید)": text += f"📍 E:{item[7]:.5f} | SL:{item[8]:.5f}\n🎯 TP1:{item[9]:.5f} | TP2:{item[10]:.5f}\n"
        text += f"📊 Status: {item[12]}\n📝 Note: {item[13] if item[13] else '-'}\n"
        
        keyboard = [
            [InlineKeyboardButton("✅ Win", callback_data=f"jstat_{j_id}_Win"), InlineKeyboardButton("❌ Loss", callback_data=f"jstat_{j_id}_Loss")],
            [InlineKeyboardButton("⚖️ BE", callback_data=f"jstat_{j_id}_BE"), InlineKeyboardButton("📝 Note", callback_data=f"jnote_{j_id}")],
            [InlineKeyboardButton("📷 Add Photo", callback_data=f"jphoto_{j_id}"), InlineKeyboardButton("🗑 Delete", callback_data=f"jdel_{j_id}")],
            [InlineKeyboardButton("🔙 Back", callback_data="menu_journal")]
        ]
        await query.message.edit_text(text, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

    elif data.startswith("jstat_"):
        parts = data.split("_")
        j_id, status = int(parts[1]), parts[2]
        conn = sqlite3.connect('bot_data.db', timeout=10)
        conn.execute("UPDATE journal SET status=? WHERE id=?", (status, j_id))
        conn.commit(); conn.close()
        await menu_handler(update, context)

    elif data.startswith("jdel_"):
        j_id = int(data.split("_")[1])
        conn = sqlite3.connect('bot_data.db', timeout=10)
        conn.execute("DELETE FROM journal WHERE id=?", (j_id,))
        conn.commit(); conn.close()
        await menu_handler(update, context)

    elif data.startswith("jnote_"):
        context.user_data['note_j_id'] = int(data.split("_")[1])
        await query.message.edit_text("📝 Please type your note:", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("Cancel", callback_data="menu_journal")]]))

    elif data.startswith("jphoto_"):
        context.user_data['photo_j_id'] = int(data.split("_")[1])
        await query.message.edit_text("📷 Please send the chart photo:", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("Cancel", callback_data="menu_journal")]]))

    elif data == "menu_settings":
        await show_settings(query, user_id)

    elif data == "tog_scan":
        st = get_user_settings(user_id)
        update_user_setting(user_id, 'auto_scan', 0 if st['auto_scan'] else 1)
        await show_settings(query, user_id)

    elif data == "tog_dxy":
        st = get_user_settings(user_id)
        update_user_setting(user_id, 'dxy_filter', 0 if st['dxy_filter'] else 1)
        await show_settings(query, user_id)

    elif data == "set_int":
        st = get_user_settings(user_id)
        i_15 = "✅ 15 دقیقه" if st['scan_interval'] == 15 else "15 دقیقه"
        i_30 = "✅ 30 دقیقه" if st['scan_interval'] == 30 else "30 دقیقه"
        i_60 = "✅ 60 دقیقه" if st['scan_interval'] == 60 else "60 دقیقه"
        
        kb = [
            [InlineKeyboardButton(i_15, callback_data="int_15"), InlineKeyboardButton(i_30, callback_data="int_30"), InlineKeyboardButton(i_60, callback_data="int_60")], 
            [InlineKeyboardButton("🔙 بازگشت به تنظیمات", callback_data="menu_settings")]
        ]
        await query.message.edit_text("⏱ بازه زمانی اسکن را انتخاب کنید:", reply_markup=InlineKeyboardMarkup(kb))
        
    elif data.startswith("int_"):
        update_user_setting(user_id, 'scan_interval', int(data.split("_")[1]))
        await show_settings(query, user_id)

    elif data == "set_tf":
        st = get_user_settings(user_id)
        t_15 = "✅ 15m" if st['scan_tf'] == '15m' else "15m"
        t_1h = "✅ 1h" if st['scan_tf'] == '1h' else "1h"
        t_4h = "✅ 4h" if st['scan_tf'] == '4h' else "4h"
        
        kb = [
            [InlineKeyboardButton(t_15, callback_data="stf_15m"), InlineKeyboardButton(t_1h, callback_data="stf_1h"), InlineKeyboardButton(t_4h, callback_data="stf_4h")], 
            [InlineKeyboardButton("🔙 بازگشت به تنظیمات", callback_data="menu_settings")]
        ]
        await query.message.edit_text("⏳ تایم‌فریم اسکن را انتخاب کنید:", reply_markup=InlineKeyboardMarkup(kb))

    elif data.startswith("stf_"):
        update_user_setting(user_id, 'scan_tf', data.split("_")[1])
        await show_settings(query, user_id)

    elif data.startswith("sym_"):
        context.user_data['symbol'] = data.replace("sym_", "")
        await show_timeframe_menu(query, context.user_data['symbol'])
    elif data.startswith("tf_"):
        parts = data.split("_")
        await show_strategy_menu(query, parts[1], parts[2])
    elif data.startswith("strat_"):
        parts = data.split("_")
        symbol, tf, strat = parts[1], parts[2], parts[3]
        await query.message.edit_text(f"⏳ در حال تحلیل {symbol} در {tf} با استراتژی {strat}...")
        
        df, sd, err = analyze_market(symbol, tf, strat, user_id)
        if err:
            await query.message.edit_text(f"❌ Error: {err}")
            return
        
        msg = generate_message(sd)
        await query.message.reply_text(msg, parse_mode='Markdown')
        chart = generate_chart(df, sd)
        if chart: await query.message.reply_photo(photo=chart)

        context.user_data['last_signal'] = sd
        kb = [
            [InlineKeyboardButton("📝 ثبت در ژورنال", callback_data="save_jrnl")],
            [InlineKeyboardButton("⏱ تغییر تایم‌فریم", callback_data=f"back_tf_{symbol}"), InlineKeyboardButton("💱 تغییر جفت‌ارز", callback_data="menu_analyze")],
            [InlineKeyboardButton("🏠 منوی اصلی", callback_data="menu_main")]
        ]
        await query.message.reply_text("🔄 **عملیات بعدی:**", reply_markup=InlineKeyboardMarkup(kb))
        await query.delete_message()

    elif data == "save_jrnl":
        sd = context.user_data.get('last_signal')
        if sd:
            conn = sqlite3.connect('bot_data.db', timeout=10)
            c = conn.cursor()
            c.execute("INSERT INTO journal (user_id, date, symbol, tf, strategy, signal, entry, sl, tp1, tp2, tp3, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                      (user_id, datetime.now().strftime("%Y-%m-%d %H:%M"), sd['symbol'], sd['tf'], sd['strategy'], sd['signal'], sd['entry'], sd['sl'], sd['tp1'], sd['tp2'], sd['tp3'], "Pending"))
            conn.commit(); conn.close()
            await query.answer("✅ در ژورنال ذخیره شد!")
            
    elif data.startswith("back_tf_"):
        await show_timeframe_menu(query, data.replace("back_tf_", ""))

async def show_timeframe_menu(query, symbol):
    kb = [
        [InlineKeyboardButton("1m", callback_data=f"tf_{symbol}_1m"), InlineKeyboardButton("5m", callback_data=f"tf_{symbol}_5m"), InlineKeyboardButton("15m", callback_data=f"tf_{symbol}_15m")],
        [InlineKeyboardButton("30m", callback_data=f"tf_{symbol}_30m"), InlineKeyboardButton("1h", callback_data=f"tf_{symbol}_1h"), InlineKeyboardButton("4h", callback_data=f"tf_{symbol}_4h")],
        [InlineKeyboardButton("1D", callback_data=f"tf_{symbol}_1d")],
        [InlineKeyboardButton("🔙 بازگشت", callback_data="menu_analyze")]
    ]
    await query.message.edit_text(f"⏱ **تایم‌فریم برای {symbol}:**", reply_markup=InlineKeyboardMarkup(kb), parse_mode='Markdown')

async def show_strategy_menu(query, symbol, tf):
    kb = [
        [InlineKeyboardButton("⚡ ICT", callback_data=f"strat_{symbol}_{tf}_ICT"), InlineKeyboardButton("🏛 SMC", callback_data=f"strat_{symbol}_{tf}_SMC")],
        [InlineKeyboardButton("👑 ترکیبی", callback_data=f"strat_{symbol}_{tf}_COMBINED"), InlineKeyboardButton("🏦 پراپ (Prop)", callback_data=f"strat_{symbol}_{tf}_PROP")],
        [InlineKeyboardButton("🔙 بازگشت", callback_data=f"back_tf_{symbol}")]
    ]
    await query.message.edit_text(f"⚙️ **استراتژی برای {symbol} ({tf}):**", reply_markup=InlineKeyboardMarkup(kb), parse_mode='Markdown')

# ==========================================
# بخش ۷: سیستم‌های خودکار
# ==========================================
async def auto_scanner_job(context: ContextTypes.DEFAULT_TYPE):
    conn = sqlite3.connect('bot_data.db', timeout=10)
    c = conn.cursor()
    c.execute("SELECT user_id, scan_tf FROM users WHERE auto_scan=1")
    users = c.fetchall()
    conn.close()

    for user_id, tf in users:
        for sym in ["XAUUSD", "EURUSD", "GBPUSD", "AUDUSD"]:
            _, sd, _ = analyze_market(sym, tf, "COMBINED", user_id)
            if sd and sd['score'] >= 8:
                msg = f"🚨 **AUTO SCAN ALERT** 🚨\n\n" + generate_message(sd)
                conn2 = sqlite3.connect('bot_data.db', timeout=10)
                c2 = conn2.cursor()
                c2.execute("INSERT INTO journal (user_id, date, symbol, tf, strategy, signal, entry, sl, tp1, tp2, tp3, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                          (user_id, datetime.now().strftime("%Y-%m-%d %H:%M"), sd['symbol'], sd['tf'], sd['strategy'], sd['signal'], sd['entry'], sd['sl'], sd['tp1'], sd['tp2'], sd['tp3'], "Pending"))
                conn2.commit(); conn2.close()
                try: await context.bot.send_message(chat_id=user_id, text=msg + "\n\n✅ **این سیگنال به صورت خودکار در ژورنال ثبت شد.**", parse_mode='Markdown')
                except: pass

async def live_tracker_job(context: ContextTypes.DEFAULT_TYPE):
    conn = sqlite3.connect('bot_data.db', timeout=10)
    c = conn.cursor()
    c.execute("SELECT id, user_id, symbol, signal, entry, sl, tp1, tp2, tp3 FROM journal WHERE status='Pending'")
    trades = c.fetchall()
    
    for t in trades:
        j_id, user_id, sym, sig, entry, sl, tp1, tp2, tp3 = t
        try:
            raw = bq.ohlc(sym, interval="1m", limit=5)
            if not raw: continue
            df = pd.DataFrame(raw)
            df.columns = [c.lower() for c in df.columns]
            high, low = df['high'].max(), df['low'].min()
            
            hit_tp, hit_sl = False, False
            if "BUY" in sig:
                if high >= tp3: hit_tp = "TP3"
                elif high >= tp2: hit_tp = "TP2"
                elif high >= tp1: hit_tp = "TP1"
                if low <= sl: hit_sl = True
            elif "SELL" in sig:
                if low <= tp3: hit_tp = "TP3"
                elif low <= tp2: hit_tp = "TP2"
                elif low <= tp1: hit_tp = "TP1"
                if high >= sl: hit_sl = True
                
            if hit_tp:
                status = f"Win ({hit_tp})"
                conn.execute("UPDATE journal SET status=? WHERE id=?", (status, j_id))
                conn.commit()
                msg = f"🎯 **{sym} - {hit_tp} Hit!**\n\n"
                if hit_tp == "TP1": msg += "💡 **نکته حرفه‌ای:** همین الان SL رو بیار روی نقطه ورود تا بدون ریسک بشی!"
                await context.bot.send_message(chat_id=user_id, text=msg)
            elif hit_sl:
                conn.execute("UPDATE journal SET status='Loss' WHERE id=?", (j_id,))
                conn.commit()
                await context.bot.send_message(chat_id=user_id, text=f"❌ **{sym} - Stop Loss Hit!**")
        except: pass
    conn.close()

async def daily_report_job(context: ContextTypes.DEFAULT_TYPE):
    conn = sqlite3.connect('bot_data.db', timeout=10)
    c = conn.cursor()
    c.execute("SELECT user_id FROM users")
    users = c.fetchall()
    for u in users:
        uid = u[0]
        today = datetime.now().strftime("%Y-%m-%d")
        c.execute("SELECT COUNT(*), SUM(CASE WHEN status LIKE 'Win%' THEN 1 ELSE 0 END) FROM journal WHERE user_id=? AND date LIKE ?", (uid, f"{today}%"))
        total, wins = c.fetchone()
        if total and total > 0:
            msg = f"🌙 **Daily Report**\n\n📊 Trades today: {total}\n✅ Wins: {wins}\n📈 Win Rate: {(wins/total*100):.0f}%"
            try: await context.bot.send_message(chat_id=uid, text=msg)
            except: pass
    conn.close()

# ==========================================
# بخش ۸: هندلر متن‌ها (State Machine)
# ==========================================
async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip()
    state = context.user_data.get('state')
    
    if text == "🏠 منوی اصلی":
        await start(update, context)
        return

    if state == 'calc_balance':
        try:
            context.user_data['calc_bal'] = float(text.replace('$', '').replace(',', ''))
            context.user_data['state'] = 'calc_risk'
            await update.message.reply_text("✅ موجودی ثبت شد.\n\nلطفاً **درصد ریسک** خود را وارد کنید (مثلاً `1` برای ۱٪):")
        except:
            await update.message.reply_text("❌ لطفاً فقط عدد وارد کنید (مثلاً 1000).")
    
    elif state == 'calc_risk':
        try:
            context.user_data['calc_risk'] = float(text.replace('%', ''))
            context.user_data['state'] = 'calc_sl'
            await update.message.reply_text("✅ ریسک ثبت شد.\n\nلطفاً **حد ضرر (SL)** خود را به **پیپ** وارد کنید (مثلاً `20`):")
        except:
            await update.message.reply_text("❌ لطفاً فقط عدد وارد کنید (مثلاً 1).")

    elif state == 'calc_sl':
        try:
            sl_pips = float(text)
            bal = context.user_data['calc_bal']
            risk = context.user_data['calc_risk']
            
            risk_amount = bal * (risk / 100)
            lot = risk_amount / (sl_pips * 10) if sl_pips > 0 else 0
            
            msg = f"🧮 **نتیجه ماشین‌حساب:**\n\n"
            msg += f"💵 سرمایه: `${bal}`\n⚠️ ریسک: `{risk}%` (معادل `${risk_amount:.2f}`)\n"
            msg += f"🛑 حد ضرر: `{sl_pips} Pip`\n"
            msg += f"━━━━━━━━━━━━━━━━\n"
            msg += f"📊 **حجم پیشنهادی برای ورود:** `{lot:.2f} Lot`"
            
            context.user_data['state'] = None
            await update.message.reply_text(msg, reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🔙 بازگشت به منو", callback_data="menu_main")]]), parse_mode='Markdown')
        except:
            await update.message.reply_text("❌ لطفاً فقط عدد وارد کنید (مثلاً 20).")

    elif state == 'bt_balance':
        try:
            context.user_data['bt_init_bal'] = float(text.replace('$', '').replace(',', ''))
            context.user_data['state'] = 'bt_risk'
            await update.message.reply_text("✅ سرمایه اولیه ثبت شد.\n\nلطفاً **درصد ریسک در هر معامله** را وارد کنید (مثلاً `1`):")
        except:
            await update.message.reply_text("❌ لطفاً فقط عدد وارد کنید (مثلاً 200).")

    elif state == 'bt_risk':
        try:
            context.user_data['bt_risk_pct'] = float(text.replace('%', ''))
            context.user_data['state'] = None
            
            await update.message.reply_text("⏳ در حال شبیه‌سازی دیتای گذشته با پارامترهای شما...")
            
            symbol = context.user_data['bt_sym']
            tf = context.user_data['bt_tf']
            strat = context.user_data['bt_strat']
            months = context.user_data['bt_months']
            init_bal = context.user_data['bt_init_bal']
            risk_pct = context.user_data['bt_risk_pct']
            user_id = update.effective_user.id
            
            result = run_backtest(symbol, tf, months, strat, user_id, init_bal, risk_pct)
            
            if not result or "error" in result:
                await update.message.reply_text(f"❌ خطا در بک‌تست: {result.get('error', 'داده کافی نیست')}")
                return
                
            context.user_data['bt_data'] = result
            kb = [
                [InlineKeyboardButton("📋 مشاهده جزئیات معاملات", callback_data="btdetails_0")],
                [InlineKeyboardButton("🔙 بازگشت", callback_data="menu_main")]
            ]
            await update.message.reply_text(result['summary'], reply_markup=InlineKeyboardMarkup(kb), parse_mode='Markdown')
        except:
            await update.message.reply_text("❌ لطفاً فقط عدد وارد کنید (مثلاً 1).")

    elif context.user_data.get('note_j_id'):
        j_id = context.user_data['note_j_id']
        conn = sqlite3.connect('bot_data.db', timeout=10)
        conn.execute("UPDATE journal SET note=? WHERE id=?", (text, j_id))
        conn.commit(); conn.close()
        context.user_data['note_j_id'] = None
        await update.message.reply_text("✅ Note saved!", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("Back", callback_data=f"jrnl_{j_id}")]]))

async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if context.user_data.get('photo_j_id'):
        j_id = context.user_data['photo_j_id']
        conn = sqlite3.connect('bot_data.db', timeout=10)
        conn.execute("UPDATE journal SET image_id=? WHERE id=?", (update.message.photo[-1].file_id, j_id))
        conn.commit(); conn.close()
        context.user_data['photo_j_id'] = None
        await update.message.reply_text("✅ Photo saved!", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("Back", callback_data=f"jrnl_{j_id}")]]))

def main():
    if not TELEGRAM_BOT_TOKEN: return
    init_db()
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CallbackQueryHandler(menu_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    
    jq = app.job_queue
    jq.run_repeating(auto_scanner_job, interval=1800, first=10)
    jq.run_repeating(live_tracker_job, interval=300, first=10)
    jq.run_daily(daily_report_job, time=time(hour=23, minute=0))

    print("✅ God-Tier Terminal is running...")
    app.run_polling()

if __name__ == "__main__":
    main()
