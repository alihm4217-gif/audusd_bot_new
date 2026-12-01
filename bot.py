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
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, ReplyKeyboardMarkup, KeyboardButton
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes, CallbackQueryHandler

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
bq = Biquote()

# ==========================================
# بخش ۱: دیتابیس (ژورنال پیشرفته)
# ==========================================
def init_db():
    conn = sqlite3.connect('journal.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS journal 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT, symbol TEXT, tf TEXT, strategy TEXT, 
                  signal TEXT, entry TEXT, sl TEXT, tp TEXT, status TEXT, note TEXT, image_id TEXT)''')
    # برای دیتابیس‌های قدیمی که ستون عکس ندارن
    try:
        c.execute("ALTER TABLE journal ADD COLUMN image_id TEXT")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    conn.close()

def save_to_journal(symbol, tf, strategy, signal, entry, sl, tp):
    conn = sqlite3.connect('journal.db')
    c = conn.cursor()
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    c.execute("INSERT INTO journal (date, symbol, tf, strategy, signal, entry, sl, tp, status, note, image_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", 
              (date_str, symbol, tf, strategy, signal, str(entry), str(sl), str(tp), "Pending", "", None))
    journal_id = c.lastrowid
    conn.commit()
    conn.close()
    return journal_id

def get_journal_list():
    conn = sqlite3.connect('journal.db')
    c = conn.cursor()
    c.execute("SELECT id, date, symbol, tf, signal, status FROM journal ORDER BY id DESC LIMIT 5")
    rows = c.fetchall()
    conn.close()
    return rows

def get_journal_stats():
    conn = sqlite3.connect('journal.db')
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM journal WHERE status='Win'")
    wins = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM journal WHERE status='Loss'")
    losses = c.fetchone()[0]
    conn.close()
    total = wins + losses
    win_rate = (wins / total * 100) if total > 0 else 0
    return wins, losses, win_rate

def get_journal_item(j_id):
    conn = sqlite3.connect('journal.db')
    c = conn.cursor()
    c.execute("SELECT * FROM journal WHERE id=?", (j_id,))
    row = c.fetchone()
    conn.close()
    return row

def update_journal_item(j_id, status, note, image_id=None):
    conn = sqlite3.connect('journal.db')
    c = conn.cursor()
    if image_id:
        c.execute("UPDATE journal SET status=?, note=?, image_id=? WHERE id=?", (status, note, image_id, j_id))
    else:
        c.execute("UPDATE journal SET status=?, note=? WHERE id=?", (status, note, j_id))
    conn.commit()
    conn.close()

# ==========================================
# بخش ۲: موتور تحلیل (اولویت با OB های Fresh)
# ==========================================
def analyze_market(symbol="AUDUSD", interval="5m", strategy="COMBINED"):
    try:
        raw = bq.ohlc(symbol, interval=interval, limit=300)
        if not raw or len(raw) < 100:
            return None, None, f"⚠️ داده کافی برای {symbol} دریافت نشد."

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

        df['ema50'] = df['Close'].ewm(span=50, adjust=False).mean()
        df['ema200'] = df['Close'].ewm(span=200, adjust=False).mean()
        macro_trend = "BULLISH" if df['ema50'].iloc[-1] > df['ema200'].iloc[-1] else "BEARISH"

        df['TR'] = np.maximum(df['High'] - df['Low'], np.maximum(abs(df['High'] - df['Close'].shift()), abs(df['Low'] - df['Close'].shift())))
        df['ATR'] = df['TR'].rolling(window=14).mean()
        atr = df['ATR'].iloc[-1]

        recent_high = df['High'].tail(30).max()
        recent_low = df['Low'].tail(30).min()
        structure = "RANGING"
        is_sweep = False
        bos_choch = None
        last_candle = df.iloc[-1]

        if last_candle['High'] > recent_high:
            if last_candle['Close'] < recent_high:
                structure = "SWEEP HIGH"
                is_sweep = True
            else:
                structure = "BOS BULLISH"
                bos_choch = {"type": "BOS", "level": recent_high, "color": "#00E676"}
        elif last_candle['Low'] < recent_low:
            if last_candle['Close'] > recent_low:
                structure = "SWEEP LOW"
                is_sweep = True
            else:
                structure = "BOS BEARISH"
                bos_choch = {"type": "CHoCH", "level": recent_low, "color": "#FF5252"}

        high_range = df['High'].tail(60).max()
        low_range = df['Low'].tail(60).min()
        equilibrium = (high_range + low_range) / 2
        pd_status = "PREMIUM" if current_close > equilibrium else "DISCOUNT"

        # ==========================================
        # پیدا کردن OB و FVG (با اولویت Fresh ها)
        # ==========================================
        obs = []
        fvgs = []

        # پیدا کردن OBها
        for i in range(len(df)-2, len(df)-100, -1):
            if len(obs) >= 4: break # حداکثر ۴ تا OB پیدا کن
            
            # Bearish OB (کندل صعودی قبل از حرکت نزولی شارپ)
            if df['Close'].iloc[i] < df['Open'].iloc[i] and (df['Open'].iloc[i] - df['Close'].iloc[i]) > (df['ATR'].iloc[i] * 1.2):
                for j in range(i-1, i-4, -1):
                    if df['Close'].iloc[j] > df['Open'].iloc[j]:
                        zone = (df['Low'].iloc[j], df['High'].iloc[j])
                        tested = False
                        # بررسی اینکه آیا قیمت بعد از OB به ناحیه برگشته یا نه
                        if df['High'].iloc[j+1:].max() >= zone[0]: tested = True
                        obs.append({"zone": zone, "idx": j, "type": "BEARISH", "status": "Tested" if tested else "Fresh"})
                        break
            
            # Bullish OB (کندل نزولی قبل از حرکت صعودی شارپ)
            if df['Close'].iloc[i] > df['Open'].iloc[i] and (df['Close'].iloc[i] - df['Open'].iloc[i]) > (df['ATR'].iloc[i] * 1.2):
                for j in range(i-1, i-4, -1):
                    if df['Close'].iloc[j] < df['Open'].iloc[j]:
                        zone = (df['Low'].iloc[j], df['High'].iloc[j])
                        tested = False
                        if df['Low'].iloc[j+1:].min() <= zone[1]: tested = True
                        obs.append({"zone": zone, "idx": j, "type": "BULLISH", "status": "Tested" if tested else "Fresh"})
                        break

        # مرتب‌سازی OBها: اول Fresh ها، بعد Tested ها (و جدیدترها اولویت دارن)
        obs_fresh = [o for o in obs if o['status'] == "Fresh"]
        obs_tested = [o for o in obs if o['status'] == "Tested"]
        obs = (obs_fresh + obs_tested)[:3] # فقط ۳ تا برای نمایش

        # پیدا کردن FVGها
        for i in range(len(df)-2, len(df)-100, -1):
            if len(fvgs) >= 4: break
            
            if df['Low'].iloc[i] > df['High'].iloc[i-2]:
                zone = (df['High'].iloc[i-2], df['Low'].iloc[i])
                tested = False
                if df['Low'].iloc[i+1:].min() <= zone[1]: tested = True
                fvgs.append({"zone": zone, "idx": i, "type": "BULLISH", "status": "Tested" if tested else "Fresh"})
            elif df['High'].iloc[i] < df['Low'].iloc[i-2]:
                zone = (df['High'].iloc[i], df['Low'].iloc[i-2])
                tested = False
                if df['High'].iloc[i+1:].max() >= zone[0]: tested = True
                fvgs.append({"zone": zone, "idx": i, "type": "BEARISH", "status": "Tested" if tested else "Fresh"})

        fvg_fresh = [f for f in fvgs if f['status'] == "Fresh"]
        fvg_tested = [f for f in fvgs if f['status'] == "Tested"]
        fvgs = (fvg_fresh + fvg_tested)[:3]

        # ==========================================
        # سیستم امتیازدهی
        # ==========================================
        score = 0
        reasons = []
        
        if strategy in ["SMC", "COMBINED"]:
            if "BOS" in structure: score += 3; reasons.append("[SMC] BOS تایید شد")
            if len(obs_fresh) > 0: score += 3; reasons.append(f"[SMC] OB دست‌نخورده یافت شد")
            elif len(obs_tested) > 0: score += 1; reasons.append(f"[SMC] OB تست‌شده یافت شد")
            
            if (macro_trend == "BULLISH" and "DISCOUNT" in pd_status) or (macro_trend == "BEARISH" and "PREMIUM" in pd_status):
                score += 2; reasons.append("[SMC] هم‌سویی با ناحیه قیمتی")

        if strategy in ["ICT", "COMBINED"]:
            if is_sweep: score += 2; reasons.append("[ICT] شکار نقدینگی (Sweep)")
            if len(fvg_fresh) > 0: score += 2; reasons.append("[ICT] FVG دست‌نخورده")
            now_utc = datetime.utcnow().time()
            if (time(7, 0) <= now_utc <= time(10, 0)) or (time(13, 30) <= now_utc <= time(16, 0)):
                score += 1; reasons.append("[ICT] در Killzone")

        mtf_warning = ""
        if htf_trend != "UNKNOWN":
            if (htf_trend == "BULLISH" and "BEARISH" in structure) or (htf_trend == "BEARISH" and "BULLISH" in structure):
                mtf_warning = f"⚠️ هشدار MTF: روند {htf_interval} مخالف سیگنال است!"
                score -= 2
            else:
                score += 1; reasons.append(f"هم‌سویی با {htf_interval}")

        signal = "WAIT (منتظر بمانید)"
        entry_price, sl_price, tp_price = None, None, None

        if score >= 7 and "BULLISH" in structure and macro_trend == "BULLISH":
            signal = "BUY (خرید)"
            entry_price = current_close
            sl_price = entry_price - (atr * 1.5)
            tp_price = entry_price + (atr * 4.5)
        elif score >= 7 and "BEARISH" in structure and macro_trend == "BEARISH":
            signal = "SELL (فروش)"
            entry_price = current_close
            sl_price = entry_price + (atr * 1.5)
            tp_price = entry_price - (atr * 4.5)

        tf_map = {"1m": "1 Min", "5m": "5 Min", "15m": "15 Min", "30m": "30 Min", "1h": "1 Hour", "4h": "4 Hour"}
        sym_display = symbol[:3] + "/" + symbol[3:] if len(symbol) == 6 else symbol

        msg = f"🏛 **تحلیل {sym_display} | {tf_map.get(interval, interval)}**\n"
        msg += f"⚙️ **استراتژی:** {strategy}\n"
        msg += f"━━━━━━━━━━━━━━━━━━━━━━\n"
        msg += f"💵 قیمت: `{current_close:.{digits}f}`\n"
        msg += f"📈 روند {interval}: {macro_trend}\n"
        msg += f"🧭 روند {htf_interval} (MTF): {htf_trend}\n"
        if mtf_warning: msg += f"{mtf_warning}\n"
        msg += f"🔹 ساختار: {structure}\n"
        msg += f"⚖️ ناحیه: {pd_status}\n\n"
        msg += f"🧠 **امتیاز ستاپ:** `{score} / 10`\n"
        msg += f"📋 **دلایل ورود:**\n"
        for r in reasons: msg += f"  ✅ {r}\n"
        msg += f"━━━━━━━━━━━━━━━━━━━━━━\n"
        msg += f"🚦 **سیگنال:** {signal}\n"
        
        if entry_price:
            msg += f"📍 Entry: `{entry_price:.{digits}f}`\n🛑 SL: `{sl_price:.{digits}f}`\n🎯 TP: `{tp_price:.{digits}f}`\n"
            msg += f"📊 R:R = `1 : 3.0`"

        return df, {
            "msg": msg, "obs": obs, "fvgs": fvgs,
            "bos_choch": bos_choch, "entry": entry_price, "sl": sl_price, "tp": tp_price, 
            "tf": tf_map.get(interval, interval), "symbol": symbol, "digits": digits, "eq": equilibrium,
            "ema50": df['ema50'].tail(90).values, "ema200": df['ema200'].tail(90).values,
            "strategy": strategy, "raw_signal": signal
        }, None
    except Exception as e:
        return None, None, f"❌ خطا: {str(e)}"

# ==========================================
# بخش ۳: رسم چارت (خطوط نازک و رنگی)
# ==========================================
def generate_chart(df, signal_data):
    try:
        mc = mpf.make_marketcolors(up='white', down='#2962FF', edge='#2962FF', wick='#2962FF')
        s = mpf.make_mpf_style(marketcolors=mc, gridstyle='-', y_on_right=True, facecolor='white', edgecolor='white', figcolor='white', gridcolor='#F0F0F0', rc={'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black', 'font.size': 10})
        
        plot_data = df.tail(90).copy() 
        apds = [
            mpf.make_addplot(signal_data['ema50'], color='#FF9800', width=1.2),
            mpf.make_addplot(signal_data['ema200'], color='#E91E63', width=1.2)
        ]
        
        fig, axes = mpf.plot(plot_data, type='candle', style=s, volume=False, addplot=apds, returnfig=True, figsize=(12, 7), scale_padding={'left': 0.5, 'right': 1.5, 'top': 1, 'bottom': 1}, xrotation=0)
        ax = axes[0]
        ax.set_xticklabels([])
        offset, end_x = len(df) - 90, 89

        # رسم OBها
        if signal_data['strategy'] in ["SMC", "COMBINED"]:
            for ob in signal_data['obs']:
                start_x = ob['idx'] - offset
                if start_x >= 0:
                    y_bot, y_top = ob['zone']
                    color = '#2962FF' if ob['type'] == "BULLISH" else '#F44336'
                    # خطوط نازک و بدون رنگ داخل
                    ax.add_patch(patches.Rectangle((start_x, y_bot), end_x - start_x, y_top - y_bot, 
                                                   linewidth=1.2, edgecolor=color, facecolor='none', zorder=1))
                    # قرار دادن متن در سمت چپ باکس
                    ax.text(start_x + 1, (y_top+y_bot)/2, f"OB ({ob['type'][0]}-{ob['status']})", 
                            fontsize=9, fontweight='bold', color=color, ha='left', va='center', zorder=3)

        # رسم FVGها
        if signal_data['strategy'] in ["ICT", "COMBINED"]:
            for fvg in signal_data['fvgs']:
                start_x = fvg['idx'] - offset
                if start_x >= 0:
                    y_bot, y_top = fvg['zone']
                    ax.add_patch(patches.Rectangle((start_x, y_bot), end_x - start_x, y_top - y_bot, 
                                                   linewidth=1.2, edgecolor='#FFD700', facecolor='none', zorder=1))
                    ax.text(start_x + 1, (y_top+y_bot)/2, f"FVG ({fvg['status']})", 
                            fontsize=9, fontweight='bold', color='#B8860B', ha='left', va='center', zorder=3)

        if signal_data['bos_choch']:
            bc = signal_data['bos_choch']
            ax.axhline(y=bc['level'], color=bc['color'], linestyle='solid', linewidth=1.5, zorder=2)
            ax.text(end_x, bc['level'], f' {bc["type"]} ', fontsize=11, fontweight='bold', color='white', bbox=dict(facecolor=bc['color'], alpha=0.8, edgecolor='none'), ha='right', va='bottom', zorder=3)

        if signal_data.get('eq'):
            ax.axhline(y=signal_data['eq'], color='#9E9E9E', linestyle='-.', linewidth=1.2, zorder=2)

        if signal_data['entry']:
            ax.axhline(y=signal_data['entry'], color='#FF9800', linestyle='--', linewidth=1.5, zorder=2)
            ax.text(end_x, signal_data['entry'], f' ENTRY: {signal_data["entry"]:.{signal_data["digits"]}f} ', fontsize=10, fontweight='bold', color='white', bbox=dict(facecolor='#FF9800', alpha=0.9, edgecolor='none'), ha='right', va='bottom', zorder=3)
        if signal_data['sl']:
            ax.axhline(y=signal_data['sl'], color='#F44336', linestyle='--', linewidth=1.5, zorder=2)
            ax.text(end_x, signal_data['sl'], f' STOP LOSS: {signal_data["sl"]:.{signal_data["digits"]}f} ', fontsize=10, fontweight='bold', color='white', bbox=dict(facecolor='#F44336', alpha=0.9, edgecolor='none'), ha='right', va='bottom', zorder=3)
        if signal_data['tp']:
            ax.axhline(y=signal_data['tp'], color='#4CAF50', linestyle='--', linewidth=1.5, zorder=2)
            ax.text(end_x, signal_data['tp'], f' TAKE PROFIT: {signal_data["tp"]:.{signal_data["digits"]}f} ', fontsize=10, fontweight='bold', color='white', bbox=dict(facecolor='#4CAF50', alpha=0.9, edgecolor='none'), ha='right', va='bottom', zorder=3)

        buf = io.BytesIO()
        plt.savefig(buf, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
        buf.seek(0)
        plt.close(fig)
        return buf
    except Exception as e:
        print(f"Chart Error: {e}")
        return None

# ==========================================
# بخش ۴: رابط کاربری و ژورنال (با قابلیت عکس)
# ==========================================
def get_persistent_keyboard():
    return ReplyKeyboardMarkup([[KeyboardButton("🏠 منوی اصلی (Main Menu)")]], resize_keyboard=True, is_persistent=True)

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = "👑 **ترمینال افسانه‌ای (God-Tier)**\n\nبه سیستم تحلیل و ژورنال خود خوش آمدید."
    keyboard = [
        [InlineKeyboardButton("📊 تحلیل بازار", callback_data="menu_analyze")],
        [InlineKeyboardButton("📂 ژورنال معاملات", callback_data="menu_journal")]
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)
    if update.message:
        await update.message.reply_text(text, reply_markup=reply_markup, parse_mode='Markdown')
        await update.message.reply_text("👇", reply_markup=get_persistent_keyboard())
    else:
        await update.callback_query.message.edit_text(text, reply_markup=reply_markup, parse_mode='Markdown')

async def show_analyze_menu(update: Update, context: ContextTypes.DEFAULT_TYPE):
    keyboard = [
        [InlineKeyboardButton("XAU/USD 🥇", callback_data="sym_XAUUSD"), InlineKeyboardButton("EUR/USD 🇪🇺", callback_data="sym_EURUSD")],
        [InlineKeyboardButton("GBP/USD 🇬🇧", callback_data="sym_GBPUSD"), InlineKeyboardButton("AUD/USD 🇦🇺", callback_data="sym_AUDUSD")],
        [InlineKeyboardButton("🔙 بازگشت", callback_data="menu_main")]
    ]
    if update.message:
        await update.message.reply_text("💎 **جفت‌ارز:**", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')
    else:
        await update.callback_query.message.edit_text("💎 **جفت‌ارز:**", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

async def menu_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    data = query.data

    if data == "menu_analyze": await show_analyze_menu(update, context)
    elif data == "menu_main": await start(update, context)
    
    elif data == "menu_journal":
        wins, losses, win_rate = get_journal_stats()
        rows = get_journal_list()
        
        text = f"📂 **ژورنال معاملات**\n\n🏆 برد: {wins} | ❌ باخت: {losses}\n📈 وین‌ریت: {win_rate:.1f}%\n━━━━━━━━━━━━━━\n"
        keyboard = []
        if not rows:
            text += "لیست خالی است."
        else:
            for r in rows:
                status_emoji = "⏳" if r[5]=="Pending" else ("✅" if r[5]=="Win" else ("❌" if r[5]=="Loss" else "⚖️"))
                keyboard.append([InlineKeyboardButton(f"{status_emoji} {r[1]} | {r[2]} {r[3]} ({r[4][:10]})", callback_data=f"jrnl_{r[0]}")])
        
        keyboard.append([InlineKeyboardButton("🔙 بازگشت", callback_data="menu_main")])
        await query.message.edit_text(text, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

    elif data.startswith("jrnl_"):
        j_id = int(data.split("_")[1])
        item = get_journal_item(j_id)
        if not item:
            await query.message.edit_text("❌ یافت نشد.")
            return
        
        text = f"📝 **جزئیات سیگنال #{j_id}**\n\n"
        text += f"💎 {item[2]} | {item[3]} | {item[4]}\n"
        text += f"🚦 سیگنال: {item[5]}\n"
        if item[5] != "WAIT (منتظر بمانید)":
            text += f"📍 Entry: {item[6]} | SL: {item[7]} | TP: {item[8]}\n"
        text += f"📊 وضعیت: {item[9]}\n"
        text += f"📝 یادداشت: {item[10] if item[10] else 'ندارد'}\n"
        
        keyboard = [
            [InlineKeyboardButton("✅ برد", callback_data=f"jstat_{j_id}_Win"), InlineKeyboardButton("❌ باخت", callback_data=f"jstat_{j_id}_Loss")],
            [InlineKeyboardButton("⚖️ سر به سر", callback_data=f"jstat_{j_id}_BE"), InlineKeyboardButton("📝 افزودن یادداشت", callback_data=f"jnote_{j_id}")],
            [InlineKeyboardButton("📷 افزودن عکس چارت", callback_data=f"jphoto_{j_id}")],
            [InlineKeyboardButton("🔙 بازگشت به ژورنال", callback_data="menu_journal")]
        ]
        
        await query.message.edit_text(text, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')
        
        # اگر عکسی قبلا ثبت شده بود، بفرست
        if item[11]:
            await query.message.reply_photo(photo=item[11], caption="📷 عکس ثبت‌شده برای این سیگنال")

    elif data.startswith("jstat_"):
        parts = data.split("_")
        j_id, status = int(parts[1]), parts[2]
        item = get_journal_item(j_id)
        update_journal_item(j_id, status, item[10], item[11])
        await query.answer(f"وضعیت به {status} تغییر کرد.")
        await menu_handler(update, context)

    elif data.startswith("jnote_"):
        j_id = int(data.split("_")[1])
        context.user_data['note_j_id'] = j_id
        await query.message.edit_text("📝 لطفاً یادداشت خود را برای این سیگنال تایپ کرده و بفرستید:", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🔙 انصراف", callback_data=f"jrnl_{j_id}")]]))

    elif data.startswith("jphoto_"):
        j_id = int(data.split("_")[1])
        context.user_data['photo_j_id'] = j_id
        await query.message.edit_text("📷 لطفاً عکس چارت خود را برای این سیگنال ارسال کنید:", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🔙 انصراف", callback_data=f"jrnl_{j_id}")]]))

    elif data.startswith("sym_"):
        context.user_data['symbol'] = data.replace("sym_", "")
        await show_timeframe_menu(query, context.user_data['symbol'])

    elif data.startswith("tf_"):
        parts = data.split("_")
        symbol, tf = parts[1], parts[2]
        context.user_data['tf'] = tf
        await show_strategy_menu(query, symbol, tf)

    elif data.startswith("strat_"):
        parts = data.split("_")
        symbol, tf, strategy = parts[1], parts[2], parts[3]
        
        await query.message.edit_text(f"⏳ در حال تحلیل {symbol} در {tf}...")
        df, signal_data, error = analyze_market(symbol=symbol, interval=tf, strategy=strategy)
        
        if error:
            await query.message.edit_text(error)
            return

        await query.message.reply_text(signal_data['msg'], parse_mode='Markdown')
        chart_buf = generate_chart(df, signal_data)
        if chart_buf:
            await query.message.reply_photo(photo=chart_buf)
        
        context.user_data['last_signal'] = {
            "symbol": symbol, "tf": tf, "strategy": strategy, "signal": signal_data['raw_signal'],
            "entry": signal_data['entry'], "sl": signal_data['sl'], "tp": signal_data['tp']
        }
        
        quick_keyboard = [
            [InlineKeyboardButton("📝 ثبت در ژورنال", callback_data="save_jrnl")],
            [InlineKeyboardButton("⏱ تغییر تایم‌فریم", callback_data=f"back_tf_{symbol}"), InlineKeyboardButton("💱 تغییر جفت‌ارز", callback_data="menu_analyze")],
            [InlineKeyboardButton("🔄 تحلیل مجدد", callback_data=f"strat_{symbol}_{tf}_{strategy}"), InlineKeyboardButton("🏠 منوی اصلی", callback_data="menu_main")]
        ]
        await query.message.reply_text("🔄 **عملیات بعدی:**", reply_markup=InlineKeyboardMarkup(quick_keyboard))
        await query.delete_message()

    elif data == "save_jrnl":
        sig = context.user_data.get('last_signal')
        if sig:
            j_id = save_to_journal(sig['symbol'], sig['tf'], sig['strategy'], sig['signal'], sig['entry'], sig['sl'], sig['tp'])
            await query.answer(f"✅ سیگنال با شماره #{j_id} در ژورنال ثبت شد.")
        else:
            await query.answer("❌ خطا: سیگنالی یافت نشد.")

    elif data.startswith("back_tf_"):
        await show_timeframe_menu(query, data.replace("back_tf_", ""))

async def show_timeframe_menu(query, symbol):
    keyboard = [
        [InlineKeyboardButton("1m", callback_data=f"tf_{symbol}_1m"), InlineKeyboardButton("5m", callback_data=f"tf_{symbol}_5m"), InlineKeyboardButton("15m", callback_data=f"tf_{symbol}_15m")],
        [InlineKeyboardButton("30m", callback_data=f"tf_{symbol}_30m"), InlineKeyboardButton("1h", callback_data=f"tf_{symbol}_1h"), InlineKeyboardButton("4h", callback_data=f"tf_{symbol}_4h")],
        [InlineKeyboardButton("🔙 تغییر جفت‌ارز", callback_data="menu_analyze")]
    ]
    await query.message.edit_text(f"⏱ **تایم‌فریم برای {symbol}:**", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

async def show_strategy_menu(query, symbol, tf):
    keyboard = [
        [InlineKeyboardButton("⚡ ICT", callback_data=f"strat_{symbol}_{tf}_ICT"), InlineKeyboardButton("🏛 SMC", callback_data=f"strat_{symbol}_{tf}_SMC")],
        [InlineKeyboardButton("👑 ترکیبی", callback_data=f"strat_{symbol}_{tf}_COMBINED")],
        [InlineKeyboardButton("🔙 تغییر تایم‌فریم", callback_data=f"back_tf_{symbol}")]
    ]
    await query.message.edit_text(f"⚙️ **استراتژی برای {symbol} ({tf}):**", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text
    if text == "🏠 منوی اصلی (Main Menu)":
        await start(update, context)
        return

    if context.user_data.get('note_j_id'):
        j_id = context.user_data['note_j_id']
        item = get_journal_item(j_id)
        update_journal_item(j_id, item[9], text, item[11])
        context.user_data['note_j_id'] = None
        
        keyboard = [[InlineKeyboardButton("🔙 بازگشت به ژورنال", callback_data=f"jrnl_{j_id}")]]
        await update.message.reply_text("✅ یادداشت ذخیره شد.", reply_markup=InlineKeyboardMarkup(keyboard))

async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if context.user_data.get('photo_j_id'):
        j_id = context.user_data['photo_j_id']
        photo_file_id = update.message.photo[-1].file_id
        item = get_journal_item(j_id)
        update_journal_item(j_id, item[9], item[10], photo_file_id)
        context.user_data['photo_j_id'] = None
        
        keyboard = [[InlineKeyboardButton("🔙 بازگشت به ژورنال", callback_data=f"jrnl_{j_id}")]]
        await update.message.reply_text("✅ عکس با موفقیت به سیگنال متصل شد.", reply_markup=InlineKeyboardMarkup(keyboard))

def main():
    if not TELEGRAM_BOT_TOKEN: return
    init_db()
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("analyze", show_analyze_menu))
    app.add_handler(CallbackQueryHandler(menu_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    print("✅ Terminal is running...")
    app.run_polling()

if __name__ == "__main__":
    main()
