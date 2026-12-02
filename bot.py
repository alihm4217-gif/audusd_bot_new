import os
import io
import sqlite3
import numpy as np
import pandas as pd
import mplfinance as mpf
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from datetime import datetime, time
from biquote import Biquote
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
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
# بخش ۲: موتور تحلیل (ICT + SMC)
# ==========================================
def analyze_market(symbol="AUDUSD", interval="5m", strategy="COMBINED", user_id=0):
    try:
        settings = get_user_settings(user_id)
        atr_mult = settings['atr_mult']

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

        # 1. روند و ATR
        df['ema50'] = df['Close'].ewm(span=50, adjust=False).mean()
        df['ema200'] = df['Close'].ewm(span=200, adjust=False).mean()
        macro_trend = "BULLISH" if df['ema50'].iloc[-1] > df['ema200'].iloc[-1] else "BEARISH"
        
        df['TR'] = np.maximum(df['High'] - df['Low'], np.maximum(abs(df['High'] - df['Close'].shift()), abs(df['Low'] - df['Close'].shift())))
        df['ATR'] = df['TR'].rolling(window=14).mean()
        atr = df['ATR'].iloc[-1]

        # 2. ساختار (BOS/CHoCH)
        recent_high = df['High'].tail(30).max()
        recent_low = df['Low'].tail(30).min()
        structure = "RANGING"
        bos_choch = None
        last_candle = df.iloc[-1]

        if last_candle['High'] > recent_high:
            if last_candle['Close'] >= recent_high:
                structure = "BOS BULLISH"
                bos_choch = {"type": "BOS", "level": recent_high, "color": "#00E676"}
        elif last_candle['Low'] < recent_low:
            if last_candle['Close'] <= recent_low:
                structure = "BOS BEARISH"
                bos_choch = {"type": "CHoCH", "level": recent_low, "color": "#FF5252"}

        # 3. تشخیص دابل تاپ/باتم (EQH/EQL)
        eq_levels = []
        highs = df['High'].tail(60).values
        lows = df['Low'].tail(60).values
        for i in range(10, len(highs)-10):
            if abs(highs[i] - highs[-1]) < (atr * 0.15) and highs[i] > highs[i-5] and highs[i] > highs[i+5]:
                eq_levels.append({"type": "EQH", "level": highs[i]})
                break
        for i in range(10, len(lows)-10):
            if abs(lows[i] - lows[-1]) < (atr * 0.15) and lows[i] < lows[i-5] and lows[i] < lows[i+5]:
                eq_levels.append({"type": "EQL", "level": lows[i]})
                break

        # 4. OB و FVG
        obs, fvgs = [], []
        for i in range(len(df)-2, len(df)-100, -1):
            if len(obs) >= 4: break
            # OB نزولی
            if df['Close'].iloc[i] < df['Open'].iloc[i] and (df['Open'].iloc[i] - df['Close'].iloc[i]) > (df['ATR'].iloc[i] * 1.2):
                for j in range(i-1, i-4, -1):
                    if df['Close'].iloc[j] > df['Open'].iloc[j]:
                        zone = (df['Low'].iloc[j], df['High'].iloc[j])
                        # چک کردن بدنه کندل (نه فتیله)
                        tested = any((min(df['Open'].iloc[k], df['Close'].iloc[k]) <= zone[1] and max(df['Open'].iloc[k], df['Close'].iloc[k]) >= zone[0]) for k in range(j+1, len(df)))
                        obs.append({"zone": zone, "idx": j, "type": "Bearish", "status": "Tested" if tested else "Fresh"})
                        break
            # OB صعودی
            if df['Close'].iloc[i] > df['Open'].iloc[i] and (df['Close'].iloc[i] - df['Open'].iloc[i]) > (df['ATR'].iloc[i] * 1.2):
                for j in range(i-1, i-4, -1):
                    if df['Close'].iloc[j] < df['Open'].iloc[j]:
                        zone = (df['Low'].iloc[j], df['High'].iloc[j])
                        tested = any((max(df['Open'].iloc[k], df['Close'].iloc[k]) >= zone[0] and min(df['Open'].iloc[k], df['Close'].iloc[k]) <= zone[1]) for k in range(j+1, len(df)))
                        obs.append({"zone": zone, "idx": j, "type": "Bullish", "status": "Tested" if tested else "Fresh"})
                        break
                        
        for i in range(len(df)-2, len(df)-100, -1):
            if len(fvgs) >= 4: break
            if df['Low'].iloc[i] > df['High'].iloc[i-2]:
                zone = (df['High'].iloc[i-2], df['Low'].iloc[i])
                tested = any(min(df['Low'].iloc[k], df['Close'].iloc[k]) <= zone[1] for k in range(i+1, len(df)))
                fvgs.append({"zone": zone, "idx": i, "type": "Bullish", "status": "Tested" if tested else "Fresh"})
            elif df['High'].iloc[i] < df['Low'].iloc[i-2]:
                zone = (df['High'].iloc[i], df['Low'].iloc[i-2])
                tested = any(max(df['High'].iloc[k], df['Close'].iloc[k]) >= zone[0] for k in range(i+1, len(df)))
                fvgs.append({"zone": zone, "idx": i, "type": "Bearish", "status": "Tested" if tested else "Fresh"})

        obs = sorted(obs, key=lambda x: x['status'] != "Fresh")[:3]
        fvgs = sorted(fvgs, key=lambda x: x['status'] != "Fresh")[:3]

        # 5. امتیازدهی
        score = 0
        reasons = []
        if strategy in ["SMC", "COMBINED"]:
            if "BOS" in structure: score += 3; reasons.append("[SMC] BOS تایید شد")
            if any(o['status']=="Fresh" for o in obs): score += 3; reasons.append("[SMC] OB دست‌نخورده")
            if (macro_trend == "BULLISH" and current_close < (recent_high+recent_low)/2) or (macro_trend == "BEARISH" and current_close > (recent_high+recent_low)/2): score += 2; reasons.append("[SMC] هم‌سویی ناحیه قیمتی")
        
        if strategy in ["ICT", "COMBINED"]:
            if any(f['status']=="Fresh" for f in fvgs): score += 2; reasons.append("[ICT] FVG دست‌نخورده")
            if eq_levels: score += 1; reasons.append(f"[ICT] نقدینگی {eq_levels[0]['type']}")
            if (time(7, 0) <= datetime.utcnow().time() <= time(10, 0)): score += 1; reasons.append("[ICT] London Killzone")

        # 6. سیگنال
        signal, entry, sl, tp1, tp2, tp3 = "WAIT (منتظر بمانید)", None, None, None, None, None
        if score >= 6:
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
                tp1 = entry + (risk * 2) if signal == "BUY (خرید)" else entry - (risk * 2)
                tp2 = entry + (risk * 3) if signal == "BUY (خرید)" else entry - (risk * 3)
                tp3 = entry + (risk * 4) if signal == "BUY (خرید)" else entry - (risk * 4)

        return df, {
            "signal": signal, "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "tp3": tp3, 
            "obs": obs, "fvgs": fvgs, "bos": bos_choch, "trend": macro_trend, "eq_levels": eq_levels,
            "score": score, "reasons": reasons, "digits": digits,
            "ema50": df['ema50'].tail(90).values, "ema200": df['ema200'].tail(90).values,
            "strategy": strategy, "symbol": symbol, "tf": interval
        }, None
    except Exception as e:
        return None, None, str(e)

# ==========================================
# بخش ۳: رسم چارت
# ==========================================
def generate_chart(df, sd):
    try:
        mc = mpf.make_marketcolors(up='#3b82f6', down='#9ca3af', edge='inherit', wick='inherit')
        s = mpf.make_mpf_style(marketcolors=mc, gridstyle='-', y_on_right=True, facecolor='white', edgecolor='white', figcolor='white', gridcolor='#F0F0F0', rc={'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black', 'font.size': 10})
        
        plot_data = df.tail(90).copy() 
        apds = [mpf.make_addplot(sd['ema50'], color='#FF9800', width=1.2), mpf.make_addplot(sd['ema200'], color='#E91E63', width=1.2)]
        fig, axes = mpf.plot(plot_data, type='candle', style=s, volume=False, addplot=apds, returnfig=True, figsize=(12, 7), scale_padding={'left': 0.5, 'right': 1.5, 'top': 1, 'bottom': 1}, xrotation=0)
        ax = axes[0]
        ax.set_xticklabels([])
        offset, end_x = len(df) - 90, 89

        # رسم OB (خط نازک مشکی، داخل خالی)
        for ob in sd['obs']:
            start_x = ob['idx'] - offset
            if start_x >= 0:
                y_bot, y_top = ob['zone']
                ax.add_patch(patches.Rectangle((start_x, y_bot), end_x - start_x, y_top - y_bot, linewidth=0.8, edgecolor='black', facecolor='none', zorder=1))
                ax.text(start_x + 1, (y_top+y_bot)/2, f"OB ({ob['type']} - {ob['status']})", fontsize=8, color='black', ha='left', va='center', zorder=3)

        # رسم FVG
        for fvg in sd['fvgs']:
            start_x = fvg['idx'] - offset
            if start_x >= 0:
                y_bot, y_top = fvg['zone']
                ax.add_patch(patches.Rectangle((start_x, y_bot), end_x - start_x, y_top - y_bot, linewidth=0.8, edgecolor='black', facecolor='none', linestyle='--', zorder=1))
                ax.text(start_x + 1, (y_top+y_bot)/2, f"FVG ({fvg['status']})", fontsize=8, color='black', ha='left', va='center', zorder=3)

        # رسم دابل تاپ/باتم (EQH/EQL)
        for eq in sd['eq_levels']:
            ax.axhline(y=eq['level'], color='#9C27B0', linestyle=':', linewidth=1.5, zorder=2)
            ax.text(end_x, eq['level'], f" {eq['type']} ", fontsize=9, color='white', bbox=dict(facecolor='#9C27B0', edgecolor='none'), ha='right', va='bottom')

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
# بخش ۴: رابط کاربری
# ==========================================
def generate_message(sd):
    tf_fa = {"1m": "۱ دقیقه", "5m": "۵ دقیقه", "15m": "۱۵ دقیقه", "30m": "۳۰ دقیقه", "1h": "۱ ساعت", "4h": "۴ ساعت", "1d": "روزانه"}
    msg = f"🏛 **تحلیل {sd['symbol']} | {tf_fa.get(sd['tf'], sd['tf'])}**\n"
    msg += f"⚙️ **استراتژی:** {sd['strategy']}\n"
    msg += f"📈 **روند کلان:** {sd['trend']}\n"
    msg += f"🧠 **امتیاز ستاپ:** `{sd['score']} / 10`\n"
    msg += f"📋 **دلایل ورود:**\n"
    for r in sd['reasons']: msg += f"  ✅ {r}\n"
    msg += f"━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += f"🚦 **سیگنال:** {sd['signal']}\n"
    if sd['entry']:
        msg += f"📍 Entry: `{sd['entry']:.{sd['digits']}f}`\n🛑 SL: `{sd['sl']:.{sd['digits']}f}`\n"
        msg += f"🎯 TP1 (1:2): `{sd['tp1']:.{sd['digits']}f}`\n🎯 TP2 (1:3): `{sd['tp2']:.{sd['digits']}f}`\n🎯 TP3 (1:4): `{sd['tp3']:.{sd['digits']}f}`"
    return msg

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = "👑 **ترمینال افسانه‌ای (God-Tier)**\n\nبه سیستم تحلیل و ژورنال خود خوش آمدید."
    keyboard = [
        [InlineKeyboardButton("📊 تحلیل بازار", callback_data="menu_analyze")],
        [InlineKeyboardButton("📂 ژورنال (Journal)", callback_data="menu_journal"), InlineKeyboardButton("⚙️ تنظیمات", callback_data="menu_settings")]
    ]
    if update.message:
        await update.message.reply_text(text, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')
    else:
        await update.callback_query.message.edit_text(text, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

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
        
        kb = [
            [InlineKeyboardButton(f"Toggle Scan: {'OFF' if st['auto_scan'] else 'ON'}", callback_data="tog_scan")],
            [InlineKeyboardButton("Set Interval (15/30/60)", callback_data="set_int")],
            [InlineKeyboardButton("Set TF (15m/1h/4h)", callback_data="set_tf")],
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
        kb = [[InlineKeyboardButton("15m", callback_data="stf_15m"), InlineKeyboardButton("1h", callback_data="stf_1h"), InlineKeyboardButton("4h", callback_data="stf_4h")], [InlineKeyboardButton("Back", callback_data="menu_settings")]]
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
        await query.message.edit_text(f"⏳ در حال تحلیل {symbol} در {tf}...")
        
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
    kb = [[InlineKeyboardButton("⚡ ICT", callback_data=f"strat_{symbol}_{tf}_ICT"), InlineKeyboardButton("🏛 SMC", callback_data=f"strat_{symbol}_{tf}_SMC")], [InlineKeyboardButton("👑 ترکیبی", callback_data=f"strat_{symbol}_{tf}_COMBINED")], [InlineKeyboardButton("🔙 بازگشت", callback_data=f"back_tf_{symbol}")]]
    await query.message.edit_text(f"⚙️ **استراتژی برای {symbol} ({tf}):**", reply_markup=InlineKeyboardMarkup(kb), parse_mode='Markdown')

# ==========================================
# بخش ۵: سیستم‌های خودکار و راه‌اندازی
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
    
    jq = app.job_queue
    jq.run_repeating(auto_scanner_job, interval=1800, first=10)
    jq.run_repeating(live_tracker_job, interval=300, first=10)
    jq.run_daily(daily_report_job, time=time(hour=23, minute=0))

    print("✅ God-Tier Terminal is running...")
    app.run_polling()

if __name__ == "__main__":
    main()
