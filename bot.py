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
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes, CallbackQueryHandler, ConversationHandler

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
bq = Biquote()

# ==========================================
# بخش ۱: دیتابیس (ژورنال سیگنال‌ها)
# ==========================================
def init_db():
    conn = sqlite3.connect('signals.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS journal 
                 (date TEXT, symbol TEXT, tf TEXT, strategy TEXT, signal TEXT, entry TEXT, sl TEXT, tp TEXT)''')
    conn.commit()
    conn.close()

def save_signal(symbol, tf, strategy, signal, entry, sl, tp):
    conn = sqlite3.connect('signals.db')
    c = conn.cursor()
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    c.execute("INSERT INTO journal VALUES (?, ?, ?, ?, ?, ?, ?, ?)", 
              (date_str, symbol, tf, strategy, signal, str(entry), str(sl), str(tp)))
    conn.commit()
    conn.close()

def get_journal():
    conn = sqlite3.connect('signals.db')
    c = conn.cursor()
    c.execute("SELECT * FROM journal ORDER BY date DESC LIMIT 10")
    rows = c.fetchall()
    conn.close()
    return rows

# ==========================================
# بخش ۲: موتور تحلیل (ICT + SMC + MTF)
# ==========================================
# ==========================================
# موتور تحلیل (اصلاح شده با OB دقیق)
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

        # --- تحلیل MTF ---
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

        # 1. روند کلان
        df['ema50'] = df['Close'].ewm(span=50, adjust=False).mean()
        df['ema200'] = df['Close'].ewm(span=200, adjust=False).mean()
        macro_trend = "BULLISH" if df['ema50'].iloc[-1] > df['ema200'].iloc[-1] else "BEARISH"

        # 2. ATR
        df['TR'] = np.maximum(df['High'] - df['Low'], np.maximum(abs(df['High'] - df['Close'].shift()), abs(df['Low'] - df['Close'].shift())))
        df['ATR'] = df['TR'].rolling(window=14).mean()
        atr = df['ATR'].iloc[-1]

        # 3. ساختار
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

        # 4. پریمیوم/دیسکانت
        high_range = df['High'].tail(60).max()
        low_range = df['Low'].tail(60).min()
        equilibrium = (high_range + low_range) / 2
        pd_status = "PREMIUM" if current_close > equilibrium else "DISCOUNT"

        # ==========================================
        # 5. الگوریتم پیشرفته پیدا کردن OB و FVG
        # ==========================================
        ob_zone, ob_idx, ob_type = None, None, None
        fvg_zone, fvg_idx, fvg_type = None, None, None

        # جستجو از جدیدترین کندل‌ها به سمت عقب
        for i in range(len(df)-2, len(df)-80, -1):
            # پیدا کردن کندل نزولی انفجاری (Displacement)
            if df['Close'].iloc[i] < df['Open'].iloc[i] and (df['Open'].iloc[i] - df['Close'].iloc[i]) > (df['ATR'].iloc[i] * 1.2):
                # پیدا کردن آخرین کندل صعودی قبل از این حرکت (همون OB که مدنظر تو بود)
                for j in range(i-1, i-5, -1):
                    if df['Close'].iloc[j] > df['Open'].iloc[j]:
                        ob_zone, ob_idx, ob_type = (df['Low'].iloc[j], df['High'].iloc[j]), j, "BEARISH"
                        break
                if ob_zone: break
            
            # پیدا کردن کندل صعودی انفجاری
            if df['Close'].iloc[i] > df['Open'].iloc[i] and (df['Close'].iloc[i] - df['Open'].iloc[i]) > (df['ATR'].iloc[i] * 1.2):
                for j in range(i-1, i-5, -1):
                    if df['Close'].iloc[j] < df['Open'].iloc[j]:
                        ob_zone, ob_idx, ob_type = (df['Low'].iloc[j], df['High'].iloc[j]), j, "BULLISH"
                        break
                if ob_zone: break

        # پیدا کردن جدیدترین FVG
        for i in range(len(df)-2, len(df)-80, -1):
            if df['Low'].iloc[i] > df['High'].iloc[i-2]: # Bullish FVG
                fvg_zone, fvg_idx, fvg_type = (df['High'].iloc[i-2], df['Low'].iloc[i]), i, "BULLISH"
                break
            elif df['High'].iloc[i] < df['Low'].iloc[i-2]: # Bearish FVG
                fvg_zone, fvg_idx, fvg_type = (df['High'].iloc[i], df['Low'].iloc[i-2]), i, "BEARISH"
                break

        # 6. سیستم امتیازدهی
        score = 0
        reasons = []
        
        if strategy in ["SMC", "COMBINED"]:
            if "BOS" in structure: score += 3; reasons.append("[SMC] BOS تایید شد")
            if ob_zone: score += 2; reasons.append("[SMC] OB معتبر (Displacement) یافت شد")
            if (macro_trend == "BULLISH" and "DISCOUNT" in pd_status) or (macro_trend == "BEARISH" and "PREMIUM" in pd_status):
                score += 2; reasons.append("[SMC] هم‌سویی با ناحیه قیمتی")

        if strategy in ["ICT", "COMBINED"]:
            if is_sweep: score += 2; reasons.append("[ICT] شکار نقدینگی (Sweep)")
            if fvg_zone: score += 2; reasons.append("[ICT] FVG فعال")
            now_utc = datetime.utcnow().time()
            if (time(7, 0) <= now_utc <= time(10, 0)) or (time(13, 30) <= now_utc <= time(16, 0)):
                score += 1; reasons.append("[ICT] در Killzone")

        # MTF Check
        mtf_warning = ""
        if htf_trend != "UNKNOWN":
            if (htf_trend == "BULLISH" and "BEARISH" in structure) or (htf_trend == "BEARISH" and "BULLISH" in structure):
                mtf_warning = f"⚠️ هشدار MTF: روند {htf_interval} مخالف سیگنال فعلی است!"
                score -= 2
            else:
                score += 1; reasons.append(f"هم‌سویی با تایم‌فریم {htf_interval}")

        # 7. سیگنال
        signal = "WAIT (منتظر بمانید)"
        entry_price, sl_price, tp_price = None, None, None

        if score >= 6 and "BULLISH" in structure and macro_trend == "BULLISH":
            signal = "BUY (خرید)"
            entry_price = current_close
            sl_price = entry_price - (atr * 1.5)
            tp_price = entry_price + (atr * 4.5)
        elif score >= 6 and "BEARISH" in structure and macro_trend == "BEARISH":
            signal = "SELL (فروش)"
            entry_price = current_close
            sl_price = entry_price + (atr * 1.5)
            tp_price = entry_price - (atr * 4.5)

        if entry_price and strategy != "WAIT":
            save_signal(symbol, interval, strategy, signal, entry_price, sl_price, tp_price)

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
            "msg": msg, "ob_zone": ob_zone, "ob_idx": ob_idx, "ob_type": ob_type,
            "fvg_zone": fvg_zone, "fvg_idx": fvg_idx, "fvg_type": fvg_type,
            "bos_choch": bos_choch, "entry": entry_price, "sl": sl_price, "tp": tp_price, 
            "tf": tf_map.get(interval, interval), "symbol": symbol, "digits": digits, "eq": equilibrium,
            "ema50": df['ema50'].tail(90).values, "ema200": df['ema200'].tail(90).values,
            "strategy": strategy
        }, None
    except Exception as e:
        return None, None, f"❌ خطا: {str(e)}"
        
# ==========================================
# بخش ۳: رسم چارت
# ==========================================
def generate_chart(df, signal_data):
    try:
        mc = mpf.make_marketcolors(up='white', down='#2962FF', edge='#2962FF', wick='#2962FF')
        s = mpf.make_mpf_style(marketcolors=mc, gridstyle='-', y_on_right=True, facecolor='white', edgecolor='white', figcolor='white', gridcolor='#F0F0F0', rc={'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black', 'font.size': 11})
        
        plot_data = df.tail(90).copy() 
        apds = [
            mpf.make_addplot(signal_data['ema50'], color='#FF9800', width=1.5, label='EMA 50'),
            mpf.make_addplot(signal_data['ema200'], color='#E91E63', width=1.5, label='EMA 200')
        ]
        
        fig, axes = mpf.plot(plot_data, type='candle', style=s, volume=False, addplot=apds, returnfig=True, figsize=(12, 7), scale_padding={'left': 0.5, 'right': 1.5, 'top': 1, 'bottom': 1}, xrotation=0)
        ax = axes[0]
        ax.set_xticklabels([])
        offset, end_x = len(df) - 90, 89

        # OB (فقط اگر استراتژی SMC یا COMBINED باشه)
        if signal_data['strategy'] in ["SMC", "COMBINED"] and signal_data['ob_zone'] and signal_data['ob_idx'] is not None:
            start_x = signal_data['ob_idx'] - offset
            if start_x >= 0:
                y_bot, y_top = signal_data['ob_zone']
                ax.add_patch(patches.Rectangle((start_x, y_bot), end_x - start_x, y_top - y_bot, linewidth=2, edgecolor='#2962FF', facecolor='#2962FF', alpha=0.2, zorder=1))
                ax.text(start_x + (end_x-start_x)/2, (y_top+y_bot)/2, f'OB ({signal_data["ob_type"]})', 
                        fontsize=12, fontweight='bold', color='white', bbox=dict(facecolor='#2962FF', alpha=0.8, edgecolor='none'), ha='center', va='center', zorder=3)

        # FVG (فقط اگر استراتژی ICT یا COMBINED باشه)
        if signal_data['strategy'] in ["ICT", "COMBINED"] and signal_data['fvg_zone'] and signal_data['fvg_idx'] is not None:
            start_x = signal_data['fvg_idx'] - offset
            if start_x >= 0:
                y_bot, y_top = signal_data['fvg_zone']
                ax.add_patch(patches.Rectangle((start_x, y_bot), end_x - start_x, y_top - y_bot, linewidth=2, edgecolor='#FFD700', facecolor='#FFD700', alpha=0.3, zorder=1))
                ax.text(start_x + (end_x-start_x)/2, (y_top+y_bot)/2, f'FVG', 
                        fontsize=12, fontweight='bold', color='#333', bbox=dict(facecolor='#FFD700', alpha=0.8, edgecolor='none'), ha='center', va='center', zorder=3)

        # BOS/CHoCH
        if signal_data['bos_choch']:
            bc = signal_data['bos_choch']
            ax.axhline(y=bc['level'], color=bc['color'], linestyle='solid', linewidth=2, zorder=2)
            ax.text(end_x, bc['level'], f' {bc["type"]} ', fontsize=12, fontweight='bold', color='white', bbox=dict(facecolor=bc['color'], alpha=0.8, edgecolor='none'), ha='right', va='bottom', zorder=3)

        # EQ
        if signal_data.get('eq'):
            ax.axhline(y=signal_data['eq'], color='#9E9E9E', linestyle='-.', linewidth=1.5, zorder=2)
            ax.text(0, signal_data['eq'], ' EQ (50%) ', fontsize=10, fontweight='bold', color='#9E9E9E', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'), ha='left', va='bottom')

        # Entry/SL/TP
        if signal_data['entry']:
            ax.axhline(y=signal_data['entry'], color='#FF9800', linestyle='--', linewidth=2, zorder=2)
            ax.text(end_x, signal_data['entry'], f' ENTRY: {signal_data["entry"]:.{signal_data["digits"]}f} ', fontsize=11, fontweight='bold', color='white', bbox=dict(facecolor='#FF9800', alpha=0.9, edgecolor='none'), ha='right', va='bottom', zorder=3)
        if signal_data['sl']:
            ax.axhline(y=signal_data['sl'], color='#F44336', linestyle='--', linewidth=2, zorder=2)
            ax.text(end_x, signal_data['sl'], f' STOP LOSS: {signal_data["sl"]:.{signal_data["digits"]}f} ', fontsize=11, fontweight='bold', color='white', bbox=dict(facecolor='#F44336', alpha=0.9, edgecolor='none'), ha='right', va='bottom', zorder=3)
        if signal_data['tp']:
            ax.axhline(y=signal_data['tp'], color='#4CAF50', linestyle='--', linewidth=2, zorder=2)
            ax.text(end_x, signal_data['tp'], f' TAKE PROFIT: {signal_data["tp"]:.{signal_data["digits"]}f} ', fontsize=11, fontweight='bold', color='white', bbox=dict(facecolor='#4CAF50', alpha=0.9, edgecolor='none'), ha='right', va='bottom', zorder=3)

        ax.legend(loc='upper left', facecolor='white', edgecolor='black', labelcolor='black')
        buf = io.BytesIO()
        plt.savefig(buf, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
        buf.seek(0)
        plt.close(fig)
        return buf
    except Exception as e:
        print(f"Chart Error: {e}")
        return None

# ==========================================
# بخش ۴: منوها و کیبوردها
# ==========================================
def get_persistent_keyboard():
    keyboard = [[KeyboardButton("🏠 منوی اصلی (Main Menu)")]]
    return ReplyKeyboardMarkup(keyboard, resize_keyboard=True, is_persistent=True)

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (
        "👑 **به ترمینال افسانه‌ای تحلیل ICT & SMC خوش آمدید**\n\n"
        "اینجا ترکیبی از بهترین استراتژی‌های جهان برای شکار پول هوشمند پیاده شده است. 📉📈\n"
        "برای شروع، گزینه مورد نظر خود را انتخاب کنید:"
    )
    keyboard = [
        [InlineKeyboardButton("📊 شروع تحلیل بازار", callback_data="menu_analyze")],
        [InlineKeyboardButton("📂 تاریخچه سیگنال‌ها (Journal)", callback_data="menu_journal")],
        [InlineKeyboardButton("⚖️ ماشین‌حساب ریسک", callback_data="menu_risk"), InlineKeyboardButton("⚙️ تنظیمات", callback_data="menu_settings")]
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)
    
    if update.message:
        await update.message.reply_text(text, reply_markup=reply_markup, parse_mode='Markdown')
        await update.message.reply_text("برای دسترسی سریع همیشه از دکمه زیر استفاده کنید 👇", reply_markup=get_persistent_keyboard())
    else:
        await update.callback_query.message.edit_text(text, reply_markup=reply_markup, parse_mode='Markdown')

async def show_analyze_menu(update: Update, context: ContextTypes.DEFAULT_TYPE):
    keyboard = [
        [InlineKeyboardButton("AUD/USD 🇦🇺", callback_data="sym_AUDUSD"), InlineKeyboardButton("XAU/USD 🥇", callback_data="sym_XAUUSD")],
        [InlineKeyboardButton("EUR/USD 🇪🇺", callback_data="sym_EURUSD"), InlineKeyboardButton("GBP/USD 🇬🇧", callback_data="sym_GBPUSD")],
        [InlineKeyboardButton("🔙 بازگشت", callback_data="menu_main")]
    ]
    if update.message:
        await update.message.reply_text("💎 **جفت‌ارز مورد نظر خود را انتخاب کنید:**", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')
    else:
        await update.callback_query.message.edit_text("💎 **جفت‌ارز مورد نظر خود را انتخاب کنید:**", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

async def show_timeframe_menu(query, symbol):
    keyboard = [
        [InlineKeyboardButton("1m", callback_data=f"tf_{symbol}_1m"), InlineKeyboardButton("5m", callback_data=f"tf_{symbol}_5m"), InlineKeyboardButton("15m", callback_data=f"tf_{symbol}_15m")],
        [InlineKeyboardButton("30m", callback_data=f"tf_{symbol}_30m"), InlineKeyboardButton("1h", callback_data=f"tf_{symbol}_1h"), InlineKeyboardButton("4h", callback_data=f"tf_{symbol}_4h")],
        [InlineKeyboardButton("🔙 تغییر جفت‌ارز", callback_data="menu_analyze")]
    ]
    await query.message.edit_text(f"⏱ **تایم‌فریم مورد نظر برای {symbol} را انتخاب کنید:**", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

async def show_strategy_menu(query, symbol, tf):
    keyboard = [
        [InlineKeyboardButton("⚡ ICT (اسکالپ و تایمینگ)", callback_data=f"strat_{symbol}_{tf}_ICT")],
        [InlineKeyboardButton("🏛 SMC (ساختار و OB)", callback_data=f"strat_{symbol}_{tf}_SMC")],
        [InlineKeyboardButton("👑 ترکیبی (ICT + SMC)", callback_data=f"strat_{symbol}_{tf}_COMBINED")],
        [InlineKeyboardButton("🔙 تغییر تایم‌فریم", callback_data=f"back_tf_{symbol}")]
    ]
    await query.message.edit_text(f"⚙️ **استراتژی تحلیل خود را برای {symbol} ({tf}) انتخاب کنید:**", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

# ==========================================
# بخش ۵: هندلرها (دکمه‌ها و ماشین‌حساب)
# ==========================================
async def menu_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    data = query.data

    if data == "menu_analyze":
        await show_analyze_menu(update, context)
    elif data == "menu_main":
        await start(update, context)
    elif data == "menu_journal":
        rows = get_journal()
        text = "📂 **۱۰ سیگنال اخیر شما:**\n\n"
        if not rows:
            text = "تاریخچه‌ای یافت نشد. اولین تحلیل خود را انجام دهید!"
        else:
            for r in rows:
                text += f"📅 {r[0]} | {r[1]} ({r[2]})\n"
                text += f"⚙️ {r[3]} | 🚦 {r[4]}\n"
                if r[4] not in ["WAIT (منتظر بمانید)", "WAIT"]:
                    text += f"📍 E:{r[5]} | SL:{r[6]} | TP:{r[7]}\n"
                text += "➖➖➖➖➖➖\n"
        keyboard = [[InlineKeyboardButton("🔙 بازگشت به منو", callback_data="menu_main")]]
        await query.message.edit_text(text, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')
    
    elif data == "menu_risk":
        context.user_data['calc_step'] = 'balance'
        await query.message.edit_text("⚖️ **ماشین‌حساب ریسک**\n\nلطفاً **موجودی حساب** خود را به دلار وارد کنید (مثلاً `1000`):")
    
    elif data == "menu_settings":
        keyboard = [[InlineKeyboardButton("🔙 بازگشت", callback_data="menu_main")]]
        await query.message.edit_text("⚙️ **تنظیمات:**\nبه‌زودی قابلیت‌های پیشرفته اضافه می‌شود.", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

    elif data.startswith("sym_"):
        symbol = data.replace("sym_", "")
        context.user_data['symbol'] = symbol
        await show_timeframe_menu(query, symbol)

    elif data.startswith("tf_"):
        parts = data.split("_")
        symbol, tf = parts[1], parts[2]
        context.user_data['tf'] = tf
        await show_strategy_menu(query, symbol, tf)

    elif data.startswith("strat_"):
        parts = data.split("_")
        symbol, tf, strategy = parts[1], parts[2], parts[3]
        
        await query.message.edit_text(f"⏳ در حال اسکن {symbol} در {tf} با موتور {strategy}...")
        df, signal_data, error = analyze_market(symbol=symbol, interval=tf, strategy=strategy)
        
        if error:
            await query.message.edit_text(error)
            return

        await query.message.reply_text(signal_data['msg'], parse_mode='Markdown')
        chart_buf = generate_chart(df, signal_data)
        if chart_buf:
            await query.message.reply_photo(photo=chart_buf, caption=f"📈 **{symbol} - {signal_data['tf']} - {strategy}**")
        
        quick_keyboard = [
            [InlineKeyboardButton("🔄 تحلیل مجدد", callback_data=f"strat_{symbol}_{tf}_{strategy}"), InlineKeyboardButton("💱 تغییر جفت‌ارز", callback_data="menu_analyze")],
            [InlineKeyboardButton("🏠 منوی اصلی", callback_data="menu_main")]
        ]
        await query.message.reply_text("🔄 **عملیات بعدی را انتخاب کنید:**", reply_markup=InlineKeyboardMarkup(quick_keyboard))
        await query.delete_message()

    elif data.startswith("back_tf_"):
        symbol = data.replace("back_tf_", "")
        await show_timeframe_menu(query, symbol)

# هندلر متن‌ها (برای ماشین‌حساب و دکمه منوی اصلی)
async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text
    if text == "🏠 منوی اصلی (Main Menu)":
        await start(update, context)
        return

    step = context.user_data.get('calc_step')
    if step:
        try:
            if step == 'balance':
                context.user_data['balance'] = float(text.replace('$', '').replace(',', ''))
                context.user_data['calc_step'] = 'risk'
                await update.message.reply_text("✅ موجودی ثبت شد.\n\nلطفاً **درصد ریسک** خود را وارد کنید (مثلاً `1` برای ۱٪):")
            elif step == 'risk':
                context.user_data['risk'] = float(text.replace('%', ''))
                context.user_data['calc_step'] = 'sl'
                await update.message.reply_text("✅ ریسک ثبت شد.\n\nلطفاً **حد ضرر (SL)** خود را به **پیپ** وارد کنید (مثلاً `20`):")
            elif step == 'sl':
                sl_pips = float(text)
                balance = context.user_data['balance']
                risk = context.user_data['risk']
                
                # محاسبه لات (فرمول استاندارد برای جفت‌ارزها: 1 Lot = $10 per pip)
                risk_amount = balance * (risk / 100)
                lot_size = risk_amount / (sl_pips * 10)
                
                msg = f"🧮 **نتیجه محاسبه:**\n\n"
                msg += f"💵 سرمایه: `${balance}`\n"
                msg += f"⚠️ ریسک: `{risk}%` (معادل `${risk_amount:.2f}`)\n"
                msg += f"🛑 حد ضرر: `{sl_pips} Pip`\n"
                msg += f"━━━━━━━━━━━━━━━━\n"
                msg += f"📊 **حجم پیشنهادی برای ورود:** `{lot_size:.2f} Lot`\n\n"
                msg += f"_(برای طلا و شاخص‌ها محاسبه پیپ متفاوت است، این محاسبه برای جفت‌ارزهای فارکس است)_"
                
                keyboard = [[InlineKeyboardButton("🔙 بازگشت به منو", callback_data="menu_main")]]
                await update.message.reply_text(msg, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')
                context.user_data['calc_step'] = None
        except ValueError:
            await update.message.reply_text("❌ لطفاً فقط عدد وارد کنید (بدون حروف).")
            return

    elif "سیگنال" in text.lower() or "signal" in text.lower() or "تحلیل" in text.lower():
        await show_analyze_menu(update, context)

def main():
    if not TELEGRAM_BOT_TOKEN:
        return
    init_db()
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("analyze", show_analyze_menu))
    app.add_handler(CallbackQueryHandler(menu_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    
    print("✅ God-Tier Terminal is running...")
    app.run_polling()

if __name__ == "__main__":
    main()
