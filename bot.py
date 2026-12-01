import os
import io
import sqlite3
import numpy as np
import pandas as pd
import mplfinance as mpf
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from datetime import datetime, time, timedelta
from biquote import Biquote
from gtts import gTTS
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes, CallbackQueryHandler

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
bq = Biquote()

# ==========================================
# بخش ۱: دیتابیس (ژورنال و تنظیمات کاربر)
# ==========================================
def init_db():
    conn = sqlite3.connect('bot_data.db')
    c = conn.cursor()
    
    # جدول ژورنال
    c.execute('''CREATE TABLE IF NOT EXISTS journal 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, date TEXT, symbol TEXT, tf TEXT, strategy TEXT, 
                  signal TEXT, entry REAL, sl REAL, tp1 REAL, tp2 REAL, tp3 REAL, status TEXT, note TEXT, image_id TEXT)''')
    
    # جدول تنظیمات کاربر
    c.execute('''CREATE TABLE IF NOT EXISTS users 
                 (user_id INTEGER PRIMARY KEY, auto_scan INTEGER DEFAULT 0, scan_interval INTEGER DEFAULT 30, 
                  scan_tf TEXT DEFAULT '15m', atr_mult REAL DEFAULT 1.5, rr_ratio REAL DEFAULT 3.0)''')
    conn.commit()
    conn.close()

def get_user_settings(user_id):
    conn = sqlite3.connect('bot_data.db')
    c = conn.cursor()
    c.execute("SELECT auto_scan, scan_interval, scan_tf, atr_mult, rr_ratio FROM users WHERE user_id=?", (user_id,))
    row = c.fetchone()
    if not row:
        c.execute("INSERT INTO users (user_id) VALUES (?)", (user_id,))
        conn.commit()
        row = (0, 30, '15m', 1.5, 3.0)
    conn.close()
    return {"auto_scan": row[0], "scan_interval": row[1], "scan_tf": row[2], "atr_mult": row[3], "rr_ratio": row[4]}

def update_user_setting(user_id, setting, value):
    conn = sqlite3.connect('bot_data.db')
    c = conn.cursor()
    c.execute(f"UPDATE users SET {setting}=? WHERE user_id=?", (value, user_id))
    conn.commit()
    conn.close()

# ==========================================
# بخش ۲: موتور تحلیل (God-Tier)
# ==========================================
def analyze_market(symbol="AUDUSD", interval="5m", strategy="COMBINED", user_id=0):
    try:
        settings = get_user_settings(user_id)
        atr_mult = settings['atr_mult']
        rr_ratio = settings['rr_ratio']

        raw = bq.ohlc(symbol, interval=interval, limit=300)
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
        df['Volume'] = 0 
        current_close = df['Close'].iloc[-1]
        digits = 2 if "XAU" in symbol else 5

        # --- MTF & DXY ---
        htf_map = {"1m": "15m", "5m": "1h", "15m": "4h", "30m": "4h", "1h": "4h", "4h": "4h"}
        htf_interval = htf_map.get(interval, "1h")
        htf_trend = "UNKNOWN"
        
        if htf_interval != interval:
            raw_htf = bq.ohlc(symbol, interval=htf_interval, limit=100)
            if raw_htf:
                df_htf = pd.DataFrame(raw_htf)
                df_htf.columns = [c.lower() for c in df_htf.columns]
                ema50_htf = df_htf['close'].ewm(span=50, adjust=False).mean().iloc[-1]
                ema200_htf = df_htf['close'].ewm(span=200, adjust=False).mean().iloc[-1]
                htf_trend = "BULLISH" if ema50_htf > ema200_htf else "BEARISH"

        # فیلتر DXY (شاخص دلار)
        dxy_warning = ""
        try:
            raw_dxy = bq.ohlc("DXY", interval=interval, limit=20)
            if raw_dxy:
                df_dxy = pd.DataFrame(raw_dxy)
                df_dxy.columns = [c.lower() for c in df_dxy.columns]
                dxy_trend = "UP" if df_dxy['close'].iloc[-1] > df_dxy['close'].iloc[-5] else "DOWN"
                if symbol in ["EURUSD", "GBPUSD", "XAUUSD"]:
                    if dxy_trend == "UP" and "BULLISH" in htf_trend:
                        dxy_warning = "⚠️ DXY در حال رشد است، خرید ریسک دارد!"
        except:
            pass

        # 1. روند و ATR
        df['ema50'] = df['Close'].ewm(span=50, adjust=False).mean()
        df['ema200'] = df['Close'].ewm(span=200, adjust=False).mean()
        macro_trend = "BULLISH" if df['ema50'].iloc[-1] > df['ema200'].iloc[-1] else "BEARISH"
        df['TR'] = np.maximum(df['High'] - df['Low'], np.maximum(abs(df['High'] - df['Close'].shift()), abs(df['Low'] - df['Close'].shift())))
        df['ATR'] = df['TR'].rolling(window=14).mean()
        atr = df['ATR'].iloc[-1]

        # 2. ساختار
        recent_high = df['High'].tail(30).max()
        recent_low = df['Low'].tail(30).min()
        structure = "RANGING"
        is_sweep = False
        bos_choch = None
        last_candle = df.iloc[-1]

        if last_candle['High'] > recent_high:
            if last_candle['Close'] < recent_high: structure = "SWEEP HIGH"; is_sweep = True
            else: structure = "BOS BULLISH"; bos_choch = {"type": "BOS", "level": recent_high, "color": "#00E676"}
        elif last_candle['Low'] < recent_low:
            if last_candle['Close'] > recent_low: structure = "SWEEP LOW"; is_sweep = True
            else: structure = "BOS BEARISH"; bos_choch = {"type": "CHoCH", "level": recent_low, "color": "#FF5252"}

        # 3. Equal Highs/Lows
        eq_warning = ""
        if abs(recent_high - df['High'].tail(30).iloc[:-1].max()) < (atr * 0.2):
            eq_warning = "🧲 نقدینگی برابر در سقف (EQH) شناسایی شد."

        # 4. OB & FVG (منطق دقیق بدنه کندل)
        obs, fvgs = [], []
        for i in range(len(df)-2, len(df)-100, -1):
            if len(obs) >= 3: break
            if df['Close'].iloc[i] < df['Open'].iloc[i] and (df['Open'].iloc[i] - df['Close'].iloc[i]) > (df['ATR'].iloc[i] * 1.2):
                for j in range(i-1, i-4, -1):
                    if df['Close'].iloc[j] > df['Open'].iloc[j]:
                        zone = (df['Low'].iloc[j], df['High'].iloc[j])
                        # چک کردن بدنه کندل برای تست شده بودن
                        tested = any((max(df['Open'].iloc[k], df['Close'].iloc[k]) >= zone[0] and min(df['Open'].iloc[k], df['Close'].iloc[k]) <= zone[1]) for k in range(j+1, len(df)))
                        obs.append({"zone": zone, "idx": j, "type": "BEARISH", "status": "Tested" if tested else "Fresh"})
                        break
            if df['Close'].iloc[i] > df['Open'].iloc[i] and (df['Close'].iloc[i] - df['Open'].iloc[i]) > (df['ATR'].iloc[i] * 1.2):
                for j in range(i-1, i-4, -1):
                    if df['Close'].iloc[j] < df['Open'].iloc[j]:
                        zone = (df['Low'].iloc[j], df['High'].iloc[j])
                        tested = any((min(df['Open'].iloc[k], df['Close'].iloc[k]) <= zone[1] and max(df['Open'].iloc[k], df['Close'].iloc[k]) >= zone[0]) for k in range(j+1, len(df)))
                        obs.append({"zone": zone, "idx": j, "type": "BULLISH", "status": "Tested" if tested else "Fresh"})
                        break
                        
        for i in range(len(df)-2, len(df)-100, -1):
            if len(fvgs) >= 3: break
            if df['Low'].iloc[i] > df['High'].iloc[i-2]:
                zone = (df['High'].iloc[i-2], df['Low'].iloc[i])
                tested = any(min(df['Low'].iloc[k], df['Close'].iloc[k]) <= zone[1] for k in range(i+1, len(df)))
                fvgs.append({"zone": zone, "idx": i, "type": "BULLISH", "status": "Tested" if tested else "Fresh"})
            elif df['High'].iloc[i] < df['Low'].iloc[i-2]:
                zone = (df['High'].iloc[i], df['Low'].iloc[i-2])
                tested = any(max(df['High'].iloc[k], df['Close'].iloc[k]) >= zone[0] for k in range(i+1, len(df)))
                fvgs.append({"zone": zone, "idx": i, "type": "BEARISH", "status": "Tested" if tested else "Fresh"})

        # مرتب‌سازی (Fresh ها اول)
        obs = sorted(obs, key=lambda x: x['status'] != "Fresh")[:3]
        fvgs = sorted(fvgs, key=lambda x: x['status'] != "Fresh")[:3]

        # 5. امتیازدهی
        score = 0
        reasons = []
        if strategy in ["SMC", "COMBINED"]:
            if "BOS" in structure: score += 3; reasons.append("[SMC] BOS")
            if any(o['status']=="Fresh" for o in obs): score += 3; reasons.append("[SMC] OB Fresh")
            if (macro_trend == "BULLISH" and current_close < (recent_high+recent_low)/2) or (macro_trend == "BEARISH" and current_close > (recent_high+recent_low)/2): score += 2
        if strategy in ["ICT", "COMBINED"]:
            if is_sweep: score += 2; reasons.append("[ICT] Sweep")
            if any(f['status']=="Fresh" for f in fvgs): score += 2; reasons.append("[ICT] FVG Fresh")
            if (time(7, 0) <= datetime.utcnow().time() <= time(10, 0)): score += 1; reasons.append("[ICT] London Killzone")

        # 6. سیگنال و TP ها
        signal, entry, sl, tp1, tp2, tp3 = "WAIT", None, None, None, None, None
        if score >= 7:
            if "BULLISH" in structure and macro_trend == "BULLISH":
                signal = "BUY"
                entry = current_close
                sl = entry - (atr * atr_mult)
            elif "BEARISH" in structure and macro_trend == "BEARISH":
                signal = "SELL"
                entry = current_close
                sl = entry + (atr * atr_mult)
            
            if entry:
                risk = abs(entry - sl)
                tp1 = entry + (risk * 2) if signal == "BUY" else entry - (risk * 2)
                tp2 = entry + (risk * 3) if signal == "BUY" else entry - (risk * 3)
                tp3 = entry + (risk * 4) if signal == "BUY" else entry - (risk * 4)

        return df, {
            "msg": "Analysis Ready", "signal": signal, "entry": entry, "sl": sl, 
            "tp1": tp1, "tp2": tp2, "tp3": tp3, "obs": obs, "fvgs": fvgs, 
            "bos": bos_choch, "trend": macro_trend, "htf": htf_trend, "dxy": dxy_warning, "eq": eq_warning,
            "score": score, "reasons": reasons, "atr": atr, "digits": digits,
            "ema50": df['ema50'].tail(90).values, "ema200": df['ema200'].tail(90).values,
            "strategy": strategy, "symbol": symbol, "tf": interval
        }, None
    except Exception as e:
        return None, None, str(e)

# ==========================================
# بخش ۳: رسم چارت (آبی/خاکستری، خطوط مشکی)
# ==========================================
def generate_chart(df, sd):
    try:
        mc = mpf.make_marketcolors(up='#3b82f6', down='#9ca3af', edge='inherit', wick='inherit') # صعودی آبی، نزولی خاکستری
        s = mpf.make_mpf_style(marketcolors=mc, gridstyle='-', y_on_right=True, facecolor='white', edgecolor='white', figcolor='white', gridcolor='#F0F0F0', rc={'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black', 'font.size': 10})
        
        plot_data = df.tail(90).copy() 
        apds = [
            mpf.make_addplot(sd['ema50'], color='#FF9800', width=1.2),
            mpf.make_addplot(sd['ema200'], color='#E91E63', width=1.2)
        ]
        fig, axes = mpf.plot(plot_data, type='candle', style=s, volume=False, addplot=apds, returnfig=True, figsize=(12, 7), scale_padding={'left': 0.5, 'right': 1.5, 'top': 1, 'bottom': 1}, xrotation=0)
        ax = axes[0]
        ax.set_xticklabels([])
        offset, end_x = len(df) - 90, 89

        # OB ها (خط نازک مشکی، داخل خالی، متن مشکی)
        for ob in sd['obs']:
            start_x = ob['idx'] - offset
            if start_x >= 0:
                y_bot, y_top = ob['zone']
                ax.add_patch(patches.Rectangle((start_x, y_bot), end_x - start_x, y_top - y_bot, linewidth=0.8, edgecolor='black', facecolor='none', zorder=1))
                ax.text(start_x + 1, (y_top+y_bot)/2, f"{ob['type'][0]}-{ob['status']}", fontsize=8, color='black', ha='left', va='center', zorder=3)

        # FVG ها (خط نازک مشکی)
        for fvg in sd['fvgs']:
            start_x = fvg['idx'] - offset
            if start_x >= 0:
                y_bot, y_top = fvg['zone']
                ax.add_patch(patches.Rectangle((start_x, y_bot), end_x - start_x, y_top - y_bot, linewidth=0.8, edgecolor='black', facecolor='none', linestyle='--', zorder=1))
                ax.text(start_x + 1, (y_top+y_bot)/2, f"FVG-{fvg['status']}", fontsize=8, color='black', ha='left', va='center', zorder=3)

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

# ==========================================
# بخش ۴: تولید پیام و ویس
# ==========================================
def generate_message(sd):
    msg = f"🏛 **{sd['symbol']} | {sd['tf']} | {sd['strategy']}**\n"
    msg += f"⚖️ **Score:** {sd['score']}/10 | Trend: {sd['trend']}\n"
    if sd['htf'] != "UNKNOWN": msg += f"🧭 MTF ({sd['htf']}): {sd['htf']}\n"
    if sd['dxy']: msg += f"{sd['dxy']}\n"
    if sd['eq']: msg += f"{sd['eq']}\n"
    msg += f"━━━━━━━━━━━━━━━━━━━━━━\n🚦 **SIGNAL: {sd['signal']}**\n"
    if sd['entry']:
        msg += f"📍 Entry: `{sd['entry']:.{sd['digits']}f}`\n🛑 SL: `{sd['sl']:.{sd['digits']}f}`\n"
        msg += f"🎯 TP1 (1:2): `{sd['tp1']:.{sd['digits']}f}`\n🎯 TP2 (1:3): `{sd['tp2']:.{sd['digits']}f}`\n🎯 TP3 (1:4): `{sd['tp3']:.{sd['digits']}f}`"
    return msg

def generate_voice(text):
    try:
        tts = gTTS(text=text, lang='fa', slow=False)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        buf.seek(0)
        return buf
    except:
        return None

# ==========================================
# بخش ۵: رابط کاربری (دکمه‌ها)
# ==========================================
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = "👑 **ترمینال افسانه‌ای (God-Tier)**\n\nبه سیستم تحلیل و ژورنال خود خوش آمدید."
    keyboard = [
        [InlineKeyboardButton("📊 تحلیل بازار", callback_data="menu_analyze")],
        [InlineKeyboardButton("📂 ژورنال (Journal)", callback_data="menu_journal"), InlineKeyboardButton("⚙️ تنظیمات", callback_data="menu_settings")]
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)
    if update.message:
        await update.message.reply_text(text, reply_markup=reply_markup, parse_mode='Markdown')
    else:
        await update.callback_query.message.edit_text(text, reply_markup=reply_markup, parse_mode='Markdown')

async def menu_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    data = query.data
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
        if item[6] != "WAIT": text += f"📍 E:{item[7]:.5f} | SL:{item[8]:.5f}\n🎯 TP1:{item[9]:.5f} | TP2:{item[10]:.5f} | TP3:{item[11]:.5f}\n"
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
        await query.answer("Updated!")
        await menu_handler(update, context)

    elif data.startswith("jdel_"):
        j_id = int(data.split("_")[1])
        conn = sqlite3.connect('bot_data.db')
        conn.execute("DELETE FROM journal WHERE id=?", (j_id,))
        conn.commit(); conn.close()
        await query.answer("Deleted!")
        await menu_handler(update, context)

    elif data.startswith("jnote_"):
        context.user_data['note_j_id'] = int(data.split("_")[1])
        await query.message.edit_text("📝 Please type your note:", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("Cancel", callback_data="menu_journal")]]))

    elif data.startswith("jphoto_"):
        context.user_data['photo_j_id'] = int(data.split("_")[1])
        await query.message.edit_text("📷 Please send the chart photo:", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("Cancel", callback_data="menu_journal")]]))

    elif data == "menu_settings":
        st = get_user_settings(user_id)
        text = "⚙️ **Settings**\n\n"
        text += f"🔔 Auto Scan: {'ON 🟢' if st['auto_scan'] else 'OFF 🔴'}\n"
        text += f"⏱ Scan Interval: {st['scan_interval']} mins\n"
        text += f"⏳ Scan TF: {st['scan_tf']}\n"
        text += f"📏 ATR Multiplier: {st['atr_mult']}\n"
        text += f"⚖️ Risk/Reward: 1:{st['rr_ratio']}\n"
        
        kb = [
            [InlineKeyboardButton(f"Toggle Scan: {'OFF' if st['auto_scan'] else 'ON'}", callback_data="tog_scan")],
            [InlineKeyboardButton("Set Interval (15/30/60)", callback_data="set_int")],
            [InlineKeyboardButton("Set TF (5m/15m/1h)", callback_data="set_tf")],
            [InlineKeyboardButton("🔙 Back", callback_data="menu_main")]
        ]
        await query.message.edit_text(text, reply_markup=InlineKeyboardMarkup(kb), parse_mode='Markdown')

    elif data == "tog_scan":
        st = get_user_settings(user_id)
        update_user_setting(user_id, 'auto_scan', 0 if st['auto_scan'] else 1)
        await menu_handler(update, context)
    elif data == "set_int":
        kb = [[InlineKeyboardButton("15 Min", callback_data="int_15"), InlineKeyboardButton("30 Min", callback_data="int_30"), InlineKeyboardButton("60 Min", callback_data="int_60")], [InlineKeyboardButton("Back", callback_data="menu_settings")]]
        await query.message.edit_text("Select Interval:", reply_markup=InlineKeyboardMarkup(kb))
    elif data.startswith("int_"):
        update_user_setting(user_id, 'scan_interval', int(data.split("_")[1]))
        await menu_handler(update, context)
    elif data == "set_tf":
        kb = [[InlineKeyboardButton("5m", callback_data="stf_5m"), InlineKeyboardButton("15m", callback_data="stf_15m"), InlineKeyboardButton("1h", callback_data="stf_1h")], [InlineKeyboardButton("Back", callback_data="menu_settings")]]
        await query.message.edit_text("Select TF:", reply_markup=InlineKeyboardMarkup(kb))
    elif data.startswith("stf_"):
        update_user_setting(user_id, 'scan_tf', data.split("_")[1])
        await menu_handler(update, context)

    elif data.startswith("sym_"):
        context.user_data['symbol'] = data.replace("sym_", "")
        await show_timeframe_menu(query, context.user_data['symbol'])
    elif data.startswith("tf_"):
        parts = data.split("_")
        await show_strategy_menu(query, parts[1], parts[2])
    elif data.startswith("strat_"):
        parts = data.split("_")
        symbol, tf, strat = parts[1], parts[2], parts[3]
        await query.message.edit_text(f"⏳ Analyzing {symbol} ({tf})...")
        
        df, sd, err = analyze_market(symbol, tf, strat, user_id)
        if err:
            await query.message.edit_text(f"❌ Error: {err}")
            return
        
        msg = generate_message(sd)
        await query.message.reply_text(msg, parse_mode='Markdown')
        
        chart = generate_chart(df, sd)
        if chart: await query.message.reply_photo(photo=chart)
        
        # ارسال ویس
        voice_text = f"تحلیل {symbol} در تایم فریم {tf} آماده شد. سیگنال {sd['signal']} است. امتیاز {sd['score']} از 10. نقطه ورود {sd['entry']}."
        voice = generate_voice(voice_text)
        if voice: await query.message.reply_voice(voice=voice)

        context.user_data['last_signal'] = sd
        kb = [
            [InlineKeyboardButton("📝 Save to Journal", callback_data="save_jrnl")],
            [InlineKeyboardButton("⏱ Change TF", callback_data=f"back_tf_{symbol}"), InlineKeyboardButton("💱 Change Symbol", callback_data="menu_analyze")],
            [InlineKeyboardButton("🏠 Main Menu", callback_data="menu_main")]
        ]
        await query.message.reply_text("🔄 **Next:**", reply_markup=InlineKeyboardMarkup(kb))
        await query.delete_message()

    elif data == "save_jrnl":
        sd = context.user_data.get('last_signal')
        if sd:
            conn = sqlite3.connect('bot_data.db')
            c = conn.cursor()
            c.execute("INSERT INTO journal (user_id, date, symbol, tf, strategy, signal, entry, sl, tp1, tp2, tp3, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                      (user_id, datetime.now().strftime("%Y-%m-%d %H:%M"), sd['symbol'], sd['tf'], sd['strategy'], sd['signal'], sd['entry'], sd['sl'], sd['tp1'], sd['tp2'], sd['tp3'], "Pending"))
            conn.commit(); conn.close()
            await query.answer("✅ Saved to Journal!")
            
    elif data.startswith("back_tf_"):
        await show_timeframe_menu(query, data.replace("back_tf_", ""))

async def show_timeframe_menu(query, symbol):
    kb = [[InlineKeyboardButton("5m", callback_data=f"tf_{symbol}_5m"), InlineKeyboardButton("15m", callback_data=f"tf_{symbol}_15m"), InlineKeyboardButton("1h", callback_data=f"tf_{symbol}_1h")], [InlineKeyboardButton("🔙 Back", callback_data="menu_analyze")]]
    await query.message.edit_text(f"⏱ **Timeframe for {symbol}:**", reply_markup=InlineKeyboardMarkup(kb), parse_mode='Markdown')

async def show_strategy_menu(query, symbol, tf):
    kb = [[InlineKeyboardButton("⚡ ICT", callback_data=f"strat_{symbol}_{tf}_ICT"), InlineKeyboardButton("🏛 SMC", callback_data=f"strat_{symbol}_{tf}_SMC")], [InlineKeyboardButton("👑 Combined", callback_data=f"strat_{symbol}_{tf}_COMBINED")], [InlineKeyboardButton("🔙 Back", callback_data=f"back_tf_{symbol}")]]
    await query.message.edit_text(f"⚙️ **Strategy for {symbol} ({tf}):**", reply_markup=InlineKeyboardMarkup(kb), parse_mode='Markdown')

# ==========================================
# بخش ۶: سیستم‌های خودکار (JobQueue)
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
                try: await context.bot.send_message(chat_id=user_id, text=msg, parse_mode='Markdown')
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
            if sig == "BUY":
                if high >= tp3: hit_tp = "TP3"
                elif high >= tp2: hit_tp = "TP2"
                elif high >= tp1: hit_tp = "TP1"
                if low <= sl: hit_sl = True
            elif sig == "SELL":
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
# بخش ۷: راه‌اندازی
# ==========================================
async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if context.user_data.get('note_j_id'):
        j_id = context.user_data['note_j_id']
        conn = sqlite3.connect('bot_data.db')
        conn.execute("UPDATE journal SET note=? WHERE id=?", (update.message.text, j_id))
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
    
    # راه‌اندازی JobQueue
    jq = app.job_queue
    jq.run_repeating(auto_scanner_job, interval=1800, first=10) # اسکنر هر 30 دقیقه
    jq.run_repeating(live_tracker_job, interval=300, first=10)  # ردیاب هر 5 دقیقه
    jq.run_daily(daily_report_job, time=time(hour=23, minute=0)) # گزارش روزانه ساعت 23:00

    print("✅ God-Tier Terminal is running...")
    app.run_polling()

if __name__ == "__main__":
    main()
