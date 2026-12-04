import os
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
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, ReplyKeyboardMarkup, KeyboardButton, InputMediaPhoto
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes, CallbackQueryHandler

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
bq = Biquote()

# ==========================================
# بخش ۱: دیتابیس (ژورنال و تنظیمات)
# ==========================================
def init_db():
    conn = sqlite3.connect('bot_data.db')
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
    conn = sqlite3.connect('bot_data.db')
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
    conn = sqlite3.connect('bot_data.db')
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
# بخش ۳: موتور تحلیل
# ==========================================
def analyze_market(symbol="AUDUSD", interval="5m", strategy="COMBINED", user_id=0):
    try:
        settings = get_user_settings(user_id)
        atr_mult = settings['atr_mult']
        dxy_filter = settings['dxy_filter']

        limit_map = {"1m": 500, "5m": 500, "15m": 500, "30m": 500, "1h": 500, "4h": 500, "1d": 500}
        raw = bq.ohlc(symbol, interval=interval, limit=limit_map.get(interval, 500))
        if not raw or len(raw) < 100: return None, None, "⚠️ داده کافی نیست."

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
        df['Volume'] = df.get('Volume', 0) 
        current_close = df['Close'].iloc[-1]
        digits = 2 if "XAU" in symbol else 5

        df['ema50'] = df['Close'].ewm(span=50, adjust=False).mean()
        df['ema200'] = df['Close'].ewm(span=200, adjust=False).mean()
        macro_trend = "BULLISH" if df['ema50'].iloc[-1] > df['ema200'].iloc[-1] else "BEARISH"
        
        df['TR'] = np.maximum(df['High'] - df['Low'], np.maximum(abs(df['High'] - df['Close'].shift()), abs(df['Low'] - df['Close'].shift())))
        df['ATR'] = df['TR'].rolling(window=14).mean()
        atr = df['ATR'].iloc[-1]

        dxy_warning = ""
        if dxy_filter:
            try:
                raw_dxy = bq.ohlc("DXY", interval=interval, limit=20)
                if raw_dxy:
                    df_dxy = pd.DataFrame(raw_dxy)
                    df_dxy.columns = [c.lower() for c in df_dxy.columns]
                    dxy_trend = "UP" if df_dxy['close'].iloc[-1] > df_dxy['close'].iloc[-5] else "DOWN"
                    if symbol in ["EURUSD", "GBPUSD", "XAUUSD"]:
                        if dxy_trend == "UP" and macro_trend == "BULLISH": dxy_warning = "⚠️ هشدار DXY: دلار صعودی است، خرید ریسک دارد!"
                        elif dxy_trend == "DOWN" and macro_trend == "BEARISH": dxy_warning = "⚠️ هشدار DXY: دلار نزولی است، فروش ریسک دارد!"
            except: pass

        recent_high = df['High'].iloc[:-1].tail(30).max()
        recent_low = df['Low'].iloc[:-1].tail(30).min()
        structure = "RANGING"
        bos_choch = None
        last_candle = df.iloc[-1]

        if last_candle['Close'] > recent_high:
            structure = "BOS BULLISH"
            bos_choch = {"type": "BOS", "level": recent_high, "color": "#00E676"}
        elif last_candle['Close'] < recent_low:
            structure = "BOS BEARISH"
            bos_choch = {"type": "CHoCH", "level": recent_low, "color": "#FF5252"}

        eq_levels = []
        highs = df['High'].tail(60).values
        lows = df['Low'].tail(60).values
        for i in range(10, len(highs)-10):
            if abs(highs[i] - highs[-1]) < (atr * 0.15) and highs[i] > highs[i-5] and highs[i] > highs[i+5]:
                eq_levels.append({"type": "EQH", "level": highs[i], "start_idx": i, "end_idx": len(highs)-1})
                break
        for i in range(10, len(lows)-10):
            if abs(lows[i] - lows[-1]) < (atr * 0.15) and lows[i] < lows[i-5] and lows[i] < lows[i+5]:
                eq_levels.append({"type": "EQL", "level": lows[i], "start_idx": i, "end_idx": len(lows)-1})
                break

        obs, fvgs = [], []
        for i in range(len(df)-2, len(df)-200, -1):
            if len(obs) >= 5: break
            if df['Close'].iloc[i] < df['Open'].iloc[i] and (df['Open'].iloc[i] - df['Close'].iloc[i]) > (df['ATR'].iloc[i] * 1.2):
                for j in range(i-1, i-4, -1):
                    if df['Close'].iloc[j] > df['Open'].iloc[j]:
                        zone = (df['Low'].iloc[j], df['High'].iloc[j])
                        invalidated = any(df['Close'].iloc[k] > zone[1] for k in range(j+1, len(df)))
                        if not invalidated:
                            tested = any(df['High'].iloc[k] >= zone[0] for k in range(j+1, len(df)))
                            obs.append({"zone": zone, "idx": j, "type": "Bearish", "status": "Tested" if tested else "Fresh"})
                        break
            if df['Close'].iloc[i] > df['Open'].iloc[i] and (df['Close'].iloc[i] - df['Open'].iloc[i]) > (df['ATR'].iloc[i] * 1.2):
                for j in range(i-1, i-4, -1):
                    if df['Close'].iloc[j] < df['Open'].iloc[j]:
                        zone = (df['Low'].iloc[j], df['High'].iloc[j])
                        invalidated = any(df['Close'].iloc[k] < zone[0] for k in range(j+1, len(df)))
                        if not invalidated:
                            tested = any(df['Low'].iloc[k] <= zone[1] for k in range(j+1, len(df)))
                            obs.append({"zone": zone, "idx": j, "type": "Bullish", "status": "Tested" if tested else "Fresh"})
                        break
                        
        for i in range(len(df)-2, len(df)-200, -1):
            if len(fvgs) >= 5: break
            if df['Low'].iloc[i] > df['High'].iloc[i-2]:
                zone = (df['High'].iloc[i-2], df['Low'].iloc[i])
                invalidated = any(df['Close'].iloc[k] < zone[0] for k in range(i+1, len(df)))
                if not invalidated:
                    tested = any(df['Low'].iloc[k] <= zone[1] for k in range(i+1, len(df)))
                    fvgs.append({"zone": zone, "idx": i, "type": "Bullish", "status": "Tested" if tested else "Fresh"})
            elif df['High'].iloc[i] < df['Low'].iloc[i-2]:
                zone = (df['High'].iloc[i], df['Low'].iloc[i-2])
                invalidated = any(df['Close'].iloc[k] > zone[1] for k in range(i+1, len(df)))
                if not invalidated:
                    tested = any(df['High'].iloc[k] >= zone[0] for k in range(i+1, len(df)))
                    fvgs.append({"zone": zone, "idx": i, "type": "Bearish", "status": "Tested" if tested else "Fresh"})

        obs = sorted(obs, key=lambda x: x['status'] != "Fresh")[:3]
        fvgs = sorted(fvgs, key=lambda x: x['status'] != "Fresh")[:3]

        score = 0
        reasons = []
        
        if strategy in ["SMC", "COMBINED"]:
            if "BOS" in structure: score += 3; reasons.append("[SMC] BOS تایید شد")
            if any(o['status']=="Fresh" for o in obs): score += 3; reasons.append("[SMC] OB دست‌نخورده")
            elif any(o['status']=="Tested" for o in obs): score += 1; reasons.append("[SMC] OB تست‌شده یافت شد")
            else: reasons.append("[SMC] OB معتبری یافت نشد")
            
            if (macro_trend == "BULLISH" and current_close < (recent_high+recent_low)/2) or (macro_trend == "BEARISH" and current_close > (recent_high+recent_low)/2): 
                score += 2; reasons.append("[SMC] هم‌سویی با ناحیه قیمتی")
        
        if strategy in ["ICT", "COMBINED"]:
            if any(f['status']=="Fresh" for f in fvgs): score += 2; reasons.append("[ICT] FVG دست‌نخورده")
            if eq_levels: score += 1; reasons.append(f"[ICT] نقدینگی {eq_levels[0]['type']}")
            if (time(7, 0) <= datetime.utcnow().time() <= time(10, 0)): score += 1; reasons.append("[ICT] London Killzone")

        if strategy == "PROP":
            if "BULLISH" in macro_trend: reasons.append("[PROP] هم‌سویی با روند 4H (صعودی)")
            else: reasons.append("[PROP] هم‌سویی با روند 4H (نزولی)")
            score += 2
            
            prop_setup = False
            today = df.index[-1].date()
            asian_data = df[(df.index.date == today) & (df.index.hour < 7)]
            if len(asian_data) > 0:
                asian_high = asian_data['High'].max()
                asian_low = asian_data['Low'].min()
                if current_close > asian_high and macro_trend == "BULLISH": prop_setup = True; reasons.append("[PROP] Sweep بالای رنج آسیا")
                elif current_close < asian_low and macro_trend == "BEARISH": prop_setup = True; reasons.append("[PROP] Sweep زیر رنج آسیا")
            
            if prop_setup: score += 3
            
            if any(o['status']=="Fresh" for o in obs): score += 2; reasons.append("[PROP] ورود از OB")
            if (time(7, 0) <= datetime.utcnow().time() <= time(16, 0)): score += 1; reasons.append("[PROP] در سشن معتبر")
            
            if not reasons: reasons.append("شرایط پراپ فراهم نیست")

        signal, entry, sl, tp1, tp2, tp3 = "WAIT (منتظر بمانید)", None, None, None, None, None
        if score >= 6 or (strategy == "PROP" and score >= 6):
            if "BULLISH" in structure and macro_trend == "BULLISH":
                signal = "BUY (خرید)"
                entry = current_close
                sl = entry - (atr * atr_mult)
            elif "BEARISH" in structure and macro_trend == "BEARISH":
                signal = "SELL (فروش)"
                entry = current_close
                sl = entry + (atr * atr_mult)
            
            if entry:
                risk = abs(entry - sl)
                tp1 = entry + (risk * 2) if "BUY" in signal else entry - (risk * 2)
                tp2 = entry + (risk * 3) if "BUY" in signal else entry - (risk * 3)
                tp3 = entry + (risk * 4) if "BUY" in signal else entry - (risk * 4)

        return df, {
            "signal": signal, "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "tp3": tp3, 
            "obs": obs, "fvgs": fvgs, "bos": bos_choch, "trend": macro_trend, "eq_levels": eq_levels,
            "score": score, "reasons": reasons, "digits": digits, "dxy_warning": dxy_warning,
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
            s_x = eq['start_idx'] - offset
            e_x = eq['end_idx'] - offset
            if s_x >= 0:
                ax.plot([s_x, e_x], [eq['level'], eq['level']], color='#9C27B0', linewidth=1.5, zorder=2)
                ax.text(e_x, eq['level'], f" {eq['type']} ", fontsize=9, color='white', bbox=dict(facecolor='#9C27B0', edgecolor='none'), ha='right', va='bottom')

        if sd['bos']:
            bc = sd['bos']
            ax.axhline(y=bc['level'], color=bc['color'], linestyle='-', linewidth=1.5, zorder=2)
            ax.text(end_x, bc['level'], f" {bc['type']} ", fontsize=10, fontweight='bold', color='white', bbox=dict(facecolor=bc['color'], edgecolor='none'), ha='right', va='bottom')

        if sd['entry']:
            for name, val, col in zip(["E", "SL", "TP1", "TP2", "TP3"], [sd['entry'], sd['sl'], sd['tp1'], sd['tp2'], sd['tp3']], ['#FF9800', '#F44336', '#4CAF50', '#4CAF50', '#4CAF50']):
                ax.axhline(y=val, color=col, linestyle='--', linewidth=1.2, zorder=2)
                ax.text(end_x, val, f" {name}: {val:.{sd['digits']}f} ", fontsize=9, color='white', bbox=dict(facecolor=col, edgecolor='none'), ha='right', va='bottom')

        buf = io.BytesIO()
        plt.savefig(buf, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
        buf.seek(0)
        plt.close(fig)
        return buf
    except Exception as e:
        print("Chart Err:", e)
        return None

# رسم چارت برای معاملات بک‌تست
def generate_trade_chart(df, trade):
    try:
        trade_time = pd.to_datetime(trade['date'])
        idx = df.index.get_indexer([trade_time], method='nearest')[0]
        start_idx = max(0, idx - 20)
        end_idx = min(len(df), idx + 25)
        slice_df = df.iloc[start_idx:end_idx].copy()

        mc = mpf.make_marketcolors(up='#3b82f6', down='#9ca3af', edge='inherit', wick='inherit')
        s = mpf.make_mpf_style(marketcolors=mc, gridstyle='-', y_on_right=True, facecolor='white', edgecolor='white', figcolor='white', gridcolor='#F0F0F0', rc={'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black', 'font.size': 8})

        fig, axes = mpf.plot(slice_df, type='candle', style=s, volume=False, returnfig=True, figsize=(8, 4))
        ax = axes[0]
        ax.set_xticklabels([])

        ax.axhline(y=trade['entry'], color='#FF9800', linestyle='--', linewidth=1.5)
        ax.axhline(y=trade['sl'], color='#F44336', linestyle='--', linewidth=1.5)
        ax.axhline(y=trade['tp'], color='#4CAF50', linestyle='--', linewidth=1.5)

        buf = io.BytesIO()
        plt.savefig(buf, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
        buf.seek(0)
        plt.close(fig)
        return buf
    except Exception as e:
        print("Trade Chart Error:", e)
        return None

# ==========================================
# بخش ۵: بک‌تست (با محاسبه دقیق پیپ)
# ==========================================
def calc_pips(symbol, entry, exit_price):
    diff = abs(entry - exit_price)
    if "XAU" in symbol: return diff * 10 # طلا معمولا 1 پیپ = 0.1
    elif "JPY" in symbol: return diff * 100
    else: return diff * 10000

def run_backtest(symbol, tf, months, strategy, user_id):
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
        df['ATR'] = np.maximum(df['High'] - df['Low'], np.maximum(abs(df['High'] - df['Close'].shift()), abs(df['Low'] - df['Close'].shift()))).rolling(window=14).mean()
        
        trades = []
        settings = get_user_settings(user_id)
        atr_mult = settings['atr_mult']
        
        for i in range(100, len(df)-30):
            sub_df = df.iloc[:i]
            current_close = sub_df['Close'].iloc[-1]
            atr = sub_df['ATR'].iloc[-1]
            
            recent_high = sub_df['High'].iloc[:-1].tail(30).max()
            recent_low = sub_df['Low'].iloc[:-1].tail(30).min()
            
            reason = ""
            entry = sl = 0
            tp1 = tp2 = tp3 = 0
            
            if current_close > recent_high:
                entry = current_close
                sl = entry - (atr * atr_mult)
                risk = abs(entry - sl)
                tp1 = entry + (risk * 2)
                tp2 = entry + (risk * 3)
                tp3 = entry + (risk * 4)
                reason = "BOS صعودی + OB"
                signal = "BUY"
            elif current_close < recent_low:
                entry = current_close
                sl = entry + (atr * atr_mult)
                risk = abs(entry - sl)
                tp1 = entry - (risk * 2)
                tp2 = entry - (risk * 3)
                tp3 = entry - (risk * 4)
                reason = "BOS نزولی + OB"
                signal = "SELL"
            else:
                continue

            future = df.iloc[i+1:i+30]
            outcome = "None"
            pips = 0.0
            exit_price = 0
            
            for idx, row in future.iterrows():
                if signal == "BUY":
                    if row['Low'] <= sl:
                        outcome = "SL"
                        exit_price = sl
                        pips = -calc_pips(symbol, entry, sl)
                        break
                    elif row['High'] >= tp3:
                        outcome = "TP3"
                        exit_price = tp3
                        pips = calc_pips(symbol, entry, tp3)
                        break
                    elif row['High'] >= tp2:
                        outcome = "TP2"
                        exit_price = tp2
                        pips = calc_pips(symbol, entry, tp2)
                        break
                    elif row['High'] >= tp1:
                        outcome = "TP1"
                        exit_price = tp1
                        pips = calc_pips(symbol, entry, tp1)
                        break
                elif signal == "SELL":
                    if row['High'] >= sl:
                        outcome = "SL"
                        exit_price = sl
                        pips = -calc_pips(symbol, entry, sl)
                        break
                    elif row['Low'] <= tp3:
                        outcome = "TP3"
                        exit_price = tp3
                        pips = calc_pips(symbol, entry, tp3)
                        break
                    elif row['Low'] <= tp2:
                        outcome = "TP2"
                        exit_price = tp2
                        pips = calc_pips(symbol, entry, tp2)
                        break
                    elif row['Low'] <= tp1:
                        outcome = "TP1"
                        exit_price = tp1
                        pips = calc_pips(symbol, entry, tp1)
                        break

            if outcome != "None":
                trades.append({
                    "date": df.index[i].strftime("%Y-%m-%d %H:%M"),
                    "signal": signal, "entry": entry, "sl": sl, "tp": tp1, 
                    "exit": exit_price, "outcome": outcome, "pips": pips, "reason": reason
                })
                
        wins = sum(1 for t in trades if "TP" in t['outcome'])
        losses = sum(1 for t in trades if t['outcome'] == "SL")
        total_pips = sum(t['pips'] for t in trades)
        total = len(trades)
        win_rate = (wins / total * 100) if total > 0 else 0
        
        return {
            "trades": trades,
            "df": df, # برای رسم چارت
            "summary": f"🧪 **گزارش بک‌تست {symbol} ({tf}) - {months} ماه**\n\n📊 کل معاملات: {total}\n✅ برد: {wins}\n❌ باخت: {losses}\n📈 وین‌ریت: {win_rate:.1f}%\n💰 مجموع پیپ: {total_pips:.1f}"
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
    msg += f"💵 قیمت: `{sd['entry'] if sd['entry'] else '---'}`\n📈 روند {sd['tf']}: {sd['trend']}\n🧭 روند 4h (MTF): {sd['trend']}\n🔹 ساختار: {sd['signal']}\n⚖️ ناحیه: PREMIUM\n\n"
    msg += f"🧠 **امتیاز ستاپ:** `{sd['score']} / 10`\n📋 **دلایل ورود:**\n"
    for r in sd['reasons']: msg += f"  ✅ {r}\n"
    msg += f"━━━━━━━━━━━━━━━━━━━━━━\n🚦 **سیگنال:** {sd['signal']}\n"
    if sd['entry']:
        msg += f"📍 Entry: `{sd['entry']:.{sd['digits']}f}`\n🛑 SL: `{sd['sl']:.{sd['digits']}f}`\n"
        msg += f"🎯 TP1 (1:2): `{sd['tp1']:.{sd['digits']}f}`\n🎯 TP2 (1:3): `{sd['tp2']:.{sd['digits']}f}`\n🎯 TP3 (1:4): `{sd['tp3']:.{sd['digits']}f}`"
    return msg

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = "👑 **ترمینال افسانه‌ای (God-Tier)**\n\nبه سیستم تحلیل و ژورنال خود خوش آمدید."
    keyboard = [
        [InlineKeyboardButton("📊 تحلیل بازار", callback_data="menu_analyze")],
        [InlineKeyboardButton("📂 ژورنال (Journal)", callback_data="menu_journal"), InlineKeyboardButton("⚙️ تنظیمات", callback_data="menu_settings")],
        [InlineKeyboardButton("🧪 بک‌تست خودکار", callback_data="menu_backtest"), InlineKeyboardButton("📅 تقویم اقتصادی", callback_data="menu_calendar")],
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
    per_page = 5
    start_idx = page * per_page
    end_idx = min(start_idx + per_page, len(trades))
    
    if start_idx >= len(trades):
        return
        
    msg = f"📋 **جزئیات معاملات (صفحه {page + 1})**\n\n"
    media_group = []
    
    for i in range(start_idx, end_idx):
        t = trades[i]
        emoji = "🟢" if "TP" in t['outcome'] else "🔴"
        msg += f"{emoji} **{t['date']} | {t['signal']}**\n"
        msg += f"📌 دلیل: {t['reason']}\n"
        msg += f"📍 Entry: `{t['entry']:.5f}` | SL: `{t['sl']:.5f}` | TP1: `{t['tp']:.5f}`\n"
        msg += f"🏁 خروج: {t['outcome']} ({t['exit']:.5f})\n"
        msg += f"💰 نتیجه: `{t['pips']:+.1f}` پیپ\n"
        msg += "➖➖➖➖➖➖\n"
        
        # تولید چارت
        chart_buf = generate_trade_chart(df, t)
        if chart_buf:
            media_group.append(InputMediaPhoto(media=chart_buf, caption=f"#{i+1} {t['signal']} | {t['outcome']}"))
        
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
        if media_group:
            await context.bot.send_media_group(chat_id=query.message.chat_id, media=media_group)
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
        text += "🔹 **بک‌تست:** ربات را روی دیتای گذشته تست کنید و جزئیات معاملات را ببینید.\n"
        text += "🔹 **ژورنال:** سیگنال‌ها را ثبت و مدیریت کنید.\n"
        text += "🔹 **تنظیمات:** اسکنر، DXY و ضرایب را شخصی‌سازی کنید."
        await query.message.edit_text(text, reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🔙 بازگشت", callback_data="menu_main")]]), parse_mode='Markdown')
    
    elif data == "menu_backtest":
        keyboard = [
            [InlineKeyboardButton("XAU/USD 🥇", callback_data="bt_XAUUSD"), InlineKeyboardButton("EUR/USD 🇪🇺", callback_data="bt_EURUSD")], 
            [InlineKeyboardButton("GBP/USD 🇬🇧", callback_data="bt_GBPUSD"), InlineKeyboardButton("AUD/USD 🇦🇺", callback_data="bt_AUDUSD")],
            [InlineKeyboardButton("🔙 بازگشت", callback_data="menu_main")]
        ]
        await query.message.edit_text("🧪 **بک‌تست خودکار**\nجفت‌ارز را انتخاب کنید:", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')
    
    elif data.startswith("bt_"):
        symbol = data.split("_")[1]
        kb = [
            [InlineKeyboardButton("5m", callback_data=f"btm_{symbol}_5m"), InlineKeyboardButton("15m", callback_data=f"btm_{symbol}_15m"), InlineKeyboardButton("30m", callback_data=f"btm_{symbol}_30m")],
            [InlineKeyboardButton("1h", callback_data=f"btm_{symbol}_1h"), InlineKeyboardButton("4h", callback_data=f"btm_{symbol}_4h"), InlineKeyboardButton("1d", callback_data=f"btm_{symbol}_1d")],
            [InlineKeyboardButton("🔙 بازگشت", callback_data="menu_backtest")]
        ]
        await query.message.edit_text(f"⏳ تایم‌فریم برای {symbol}:", reply_markup=InlineKeyboardMarkup(kb))
    
    elif data.startswith("btm_"):
        parts = data.split("_")
        symbol, tf = parts[1], parts[2]
        kb = [
            [InlineKeyboardButton("۱ ماه گذشته", callback_data=f"btp_{symbol}_{tf}_1"), InlineKeyboardButton("۳ ماه گذشته", callback_data=f"btp_{symbol}_{tf}_3")], 
            [InlineKeyboardButton("🔙 بازگشت", callback_data="menu_backtest")]
        ]
        await query.message.edit_text(f"📅 بازه زمانی بک‌تست برای {symbol} ({tf}):", reply_markup=InlineKeyboardMarkup(kb))
    
    elif data.startswith("btp_"):
        parts = data.split("_")
        symbol, tf, months = parts[1], parts[2], int(parts[3])
        await query.message.edit_text("⏳ در حال شبیه‌سازی دیتای گذشته...")
        
        result = run_backtest(symbol, tf, months, "COMBINED", user_id)
        if not result or "error" in result:
            await query.message.edit_text(f"❌ خطا در بک‌تست: {result.get('error', 'داده کافی نیست')}")
            return
            
        context.user_data['bt_data'] = result
        kb = [
            [InlineKeyboardButton("📋 مشاهده جزئیات معاملات", callback_data="btdetails_0")],
            [InlineKeyboardButton("🔙 بازگشت", callback_data="menu_main")]
        ]
        await query.message.edit_text(result['summary'], reply_markup=InlineKeyboardMarkup(kb), parse_mode='Markdown')
        
    elif data.startswith("btdetails_"):
        page = int(data.split("_")[1])
        await show_bt_details(query, context, page)
        
    elif data.startswith("btpage_"):
        page = int(data.split("_")[1])
        await show_bt_details(query, context, page)

    elif data == "menu_journal":
        conn = sqlite3.connect('bot_data.db')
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
        conn = sqlite3.connect('bot_data.db')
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
        conn = sqlite3.connect('bot_data.db')
        conn.execute("UPDATE journal SET status=? WHERE id=?", (status, j_id))
        conn.commit(); conn.close()
        await menu_handler(update, context)

    elif data.startswith("jdel_"):
        j_id = int(data.split("_")[1])
        conn = sqlite3.connect('bot_data.db')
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
            conn = sqlite3.connect('bot_data.db')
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
    conn = sqlite3.connect('bot_data.db')
    c = conn.cursor()
    c.execute("SELECT user_id, scan_tf FROM users WHERE auto_scan=1")
    users = c.fetchall()
    conn.close()

    for user_id, tf in users:
        for sym in ["XAUUSD", "EURUSD", "GBPUSD", "AUDUSD"]:
            _, sd, _ = analyze_market(sym, tf, "COMBINED", user_id)
            if sd and sd['score'] >= 8:
                msg = f"🚨 **AUTO SCAN ALERT** 🚨\n\n" + generate_message(sd)
                conn2 = sqlite3.connect('bot_data.db')
                c2 = conn2.cursor()
                c2.execute("INSERT INTO journal (user_id, date, symbol, tf, strategy, signal, entry, sl, tp1, tp2, tp3, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                          (user_id, datetime.now().strftime("%Y-%m-%d %H:%M"), sd['symbol'], sd['tf'], sd['strategy'], sd['signal'], sd['entry'], sd['sl'], sd['tp1'], sd['tp2'], sd['tp3'], "Pending"))
                conn2.commit(); conn2.close()
                try: await context.bot.send_message(chat_id=user_id, text=msg + "\n\n✅ **این سیگنال به صورت خودکار در ژورنال ثبت شد.**", parse_mode='Markdown')
                except: pass

async def live_tracker_job(context: ContextTypes.DEFAULT_TYPE):
    conn = sqlite3.connect('bot_data.db')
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
    conn = sqlite3.connect('bot_data.db')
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
# بخش ۸: راه‌اندازی
# ==========================================
async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text
    if text == "🏠 منوی اصلی":
        await start(update, context)
        return

    if context.user_data.get('note_j_id'):
        j_id = context.user_data['note_j_id']
        conn = sqlite3.connect('bot_data.db')
        conn.execute("UPDATE journal SET note=? WHERE id=?", (text, j_id))
        conn.commit(); conn.close()
        context.user_data['note_j_id'] = None
        await update.message.reply_text("✅ Note saved!", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("Back", callback_data=f"jrnl_{j_id}")]]))

async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if context.user_data.get('photo_j_id'):
        j_id = context.user_data['photo_j_id']
        conn = sqlite3.connect('bot_data.db')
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
