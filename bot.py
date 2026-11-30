import os
import io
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
# موتور افسانه‌ای (ICT + Al Brooks + Soros)
# ==========================================
def analyze_ict_pro(symbol="AUDUSD", interval="5m", limit=300):
    try:
        raw = bq.ohlc(symbol, interval=interval, limit=limit)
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

        # 1. روند کلان (EMA 50 & 200)
        df['ema50'] = df['Close'].ewm(span=50, adjust=False).mean()
        df['ema200'] = df['Close'].ewm(span=200, adjust=False).mean()
        macro_trend = "BULLISH" if df['ema50'].iloc[-1] > df['ema200'].iloc[-1] else "BEARISH"
        
        # 2. محاسبه نوسان (ATR)
        df['TR'] = np.maximum(df['High'] - df['Low'], np.maximum(abs(df['High'] - df['Close'].shift()), abs(df['Low'] - df['Close'].shift())))
        df['ATR'] = df['TR'].rolling(window=14).mean()
        atr = df['ATR'].iloc[-1]

        # 3. ساختار بازار (BOS/CHoCH)
        recent_high = df['High'].tail(30).max()
        recent_low = df['Low'].tail(30).min()
        
        structure = "RANGING"
        is_sweep = False
        bos_choch = None
        
        last_candle = df.iloc[-1]
        if last_candle['High'] > recent_high:
            if last_candle['Close'] < recent_high:
                structure = "SWEEP HIGH (شکار نقدینگی)"
                is_sweep = True
            else:
                structure = "BOS BULLISH"
                bos_choch = {"type": "BOS", "level": recent_high, "color": "#00E676"}
        elif last_candle['Low'] < recent_low:
            if last_candle['Close'] > recent_low:
                structure = "SWEEP LOW (شکار نقدینگی)"
                is_sweep = True
            else:
                structure = "BOS BEARISH"
                bos_choch = {"type": "CHoCH", "level": recent_low, "color": "#FF5252"}

        # 4. پریمیوم/دیسکانت
        high_range = df['High'].tail(60).max()
        low_range = df['Low'].tail(60).min()
        equilibrium = (high_range + low_range) / 2
        pd_status = "PREMIUM" if current_close > equilibrium else "DISCOUNT"

        # 5. پیدا کردن OB معتبر و تست‌نشده (تا ۱۰۰ کندل عقب‌تر)
        ob_zone, ob_idx, ob_type = None, None, None
        
        # جستجو از 80 کندل قبل تا 10 کندل قبل
        for i in range(len(df)-80, len(df)-10):
            # OB صعودی: کندل نزولی قبل از یک حرکت صعودی قوی
            if df['Close'].iloc[i] < df['Open'].iloc[i] and df['Close'].iloc[i+1] > df['High'].iloc[i]:
                # چک کردن اینکه آیا قیمت بعد از تشکیل OB بهش برخورد کرده یا نه (تست‌نشده باشه)
                future_lows = df['Low'].iloc[i+2:].min()
                if future_lows > df['High'].iloc[i]:
                    ob_zone, ob_idx, ob_type = (df['Low'].iloc[i], df['High'].iloc[i]), i, "BULLISH"
                    break # اولین OB معتبر رو بگیر
            
            # OB نزولی: کندل صعودی قبل از یک حرکت نزولی قوی
            if df['Close'].iloc[i] > df['Open'].iloc[i] and df['Close'].iloc[i+1] < df['Low'].iloc[i]:
                future_highs = df['High'].iloc[i+2:].max()
                if future_highs < df['Low'].iloc[i]:
                    ob_zone, ob_idx, ob_type = (df['Low'].iloc[i], df['High'].iloc[i]), i, "BEARISH"
                    break

        # 6. الگوی کندلی و مومنتوم
        body_size = abs(last_candle['Close'] - last_candle['Open'])
        is_momentum_ignition = body_size > (atr * 1.5)
        
        prev_candle = df.iloc[-2]
        is_brooks_reversal = False
        if macro_trend == "BULLISH" and last_candle['Close'] > last_candle['Open'] and last_candle['Close'] > prev_candle['High']:
            is_brooks_reversal = True
        elif macro_trend == "BEARISH" and last_candle['Close'] < last_candle['Open'] and last_candle['Close'] < prev_candle['Low']:
            is_brooks_reversal = True

        # 7. سیستم امتیازدهی
        score = 0
        reasons = []
        
        if "BOS" in structure: score += 3; reasons.append("BOS تایید شد")
        if is_sweep: score += 2; reasons.append("Sweep انجام شد")
        if ob_zone: score += 2; reasons.append("OB معتبر یافت شد")
        if is_momentum_ignition: score += 2; reasons.append("Momentum Ignition (سوروس)")
        if is_brooks_reversal: score += 1; reasons.append("Price Action (آل بروکس)")
        
        if (macro_trend == "BULLISH" and "DISCOUNT" in pd_status) or (macro_trend == "BEARISH" and "PREMIUM" in pd_status):
            score += 2
            reasons.append("هم‌سویی با روند کلان و ناحیه قیمتی")

        # 8. تولید سیگنال
        signal = "WAIT (صبر کنید)"
        entry_price, sl_price, tp_price = None, None, None

        if score >= 7:
            if macro_trend == "BULLISH":
                signal = "BUY (خرید افسانه‌ای 🚀)"
                entry_price = current_close
                sl_price = entry_price - (atr * 1.5)
                tp_price = entry_price + (atr * 4.5)
            else:
                signal = "SELL (فروش افسانه‌ای 🔻)"
                entry_price = current_close
                sl_price = entry_price + (atr * 1.5)
                tp_price = entry_price - (atr * 4.5)
        elif score >= 5:
            signal = "WEAK SIGNAL (سیگنال ضعیف - با احتیاط)"
        else:
            reasons.append("شرایط بازار مبهم است")

        # 9. فیلتر زمان
        now_utc = datetime.utcnow().time()
        is_london = time(7, 0) <= now_utc <= time(10, 0)
        is_ny = time(13, 30) <= now_utc <= time(16, 0)
        session_status = "🔥 Killzone فعال" if (is_london or is_ny) else "⚠️ خارج از Killzone"

        tf_map = {"1m": "1 Min", "5m": "5 Min", "15m": "15 Min", "30m": "30 Min", "1h": "1 Hour"}
        sym_display = symbol[:3] + "/" + symbol[3:] if len(symbol) == 6 else symbol

        msg = f"👑 **تحلیل افسانه‌ای {sym_display} | {tf_map.get(interval, interval)}**\n"
        msg += f"━━━━━━━━━━━━━━━━━━━━━━\n"
        msg += f"💵 قیمت: `{current_close:.{digits}f}`\n"
        msg += f"📈 روند کلان: {macro_trend}\n"
        msg += f"🔹 ساختار: {structure}\n"
        msg += f"⚖️ ناحیه: {pd_status}\n"
        msg += f"⏰ زمان: {session_status}\n\n"
        msg += f"🧠 **امتیاز ستاپ:** `{score} / 10`\n"
        msg += f"📋 **دلایل ورود:**\n"
        for r in reasons:
            msg += f"  ✅ {r}\n"
        
        msg += f"━━━━━━━━━━━━━━━━━━━━━━\n"
        msg += f"🚦 **سیگنال:** {signal}\n"
        if entry_price:
            msg += f"📍 Entry: `{entry_price:.{digits}f}`\n"
            msg += f"🛑 SL (ATR): `{sl_price:.{digits}f}`\n"
            msg += f"🎯 TP: `{tp_price:.{digits}f}`\n"
            msg += f"📊 R:R = `1 : 3.0`"
        else:
            msg += f"💡 منتظر بمانید تا امتیاز به بالای ۷ برسد."

        return df, {
            "msg": msg, "ob_zone": ob_zone, "ob_idx": ob_idx, 
            "bos_choch": bos_choch, "entry": entry_price, "sl": sl_price, "tp": tp_price, 
            "tf": tf_map.get(interval, interval), "symbol": symbol, "digits": digits, "eq": equilibrium,
            "ema50": df['ema50'].tail(90).values, "ema200": df['ema200'].tail(90).values
        }, None
    except Exception as e:
        return None, None, f"❌ خطا: {str(e)}"

# ==========================================
# رسم چارت (با تحلیل کامل و واضح روی چارت)
# ==========================================
def generate_chart(df, signal_data):
    try:
        mc = mpf.make_marketcolors(up='white', down='#2962FF', edge='#2962FF', wick='#2962FF')
        s = mpf.make_mpf_style(marketcolors=mc, gridstyle='-', y_on_right=True, facecolor='white', edgecolor='white', figcolor='white', gridcolor='#F0F0F0', rc={'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black', 'font.size': 11})
        
        # 90 کندل آخر برای نمایش
        plot_data = df.tail(90).copy() 
        
        apds = [
            mpf.make_addplot(signal_data['ema50'], color='#FF9800', width=1.5, label='EMA 50'),
            mpf.make_addplot(signal_data['ema200'], color='#E91E63', width=1.5, label='EMA 200')
        ]
        
        fig, axes = mpf.plot(plot_data, type='candle', style=s, volume=False, addplot=apds, returnfig=True, figsize=(12, 7), scale_padding={'left': 0.5, 'right': 1.5, 'top': 1, 'bottom': 1}, xrotation=0)
        ax = axes[0]
        ax.set_xticklabels([])
        
        offset = len(df) - 90
        end_x = 89

        # کشیدن باکس OB (وسیع و واضح)
        if signal_data['ob_zone'] and signal_data['ob_idx'] is not None:
            start_x = signal_data['ob_idx'] - offset
            if start_x >= 0:
                y_bot, y_top = signal_data['ob_zone']
                # رسم مستطیل رنگی
                ax.add_patch(patches.Rectangle((start_x, y_bot), end_x - start_x, y_top - y_bot, linewidth=2, edgecolor='#2962FF', facecolor='#2962FF', alpha=0.2, zorder=1))
                # خط چین وسط
                ax.hlines((y_top+y_bot)/2, start_x, end_x, colors='#2962FF', linestyles='dashed', linewidth=1.5, zorder=2)
                # نوشتن متن واضح روی باکس
                ax.text(start_x + (end_x-start_x)/2, (y_top+y_bot)/2, f'OB ({signal_data["ob_type"]})', 
                        fontsize=12, fontweight='bold', color='white', 
                        bbox=dict(facecolor='#2962FF', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.3'),
                        ha='center', va='center', zorder=3)

        # کشیدن خط BOS/CHoCH
        if signal_data['bos_choch']:
            bc = signal_data['bos_choch']
            ax.axhline(y=bc['level'], color=bc['color'], linestyle='solid', linewidth=2, zorder=2)
            ax.text(end_x, bc['level'], f' {bc["type"]} ', fontsize=12, fontweight='bold', color='white', 
                    bbox=dict(facecolor=bc['color'], alpha=0.8, edgecolor='none', boxstyle='round,pad=0.2'),
                    ha='right', va='bottom', zorder=3)

        # خط تعادل (EQ)
        if signal_data.get('eq'):
            ax.axhline(y=signal_data['eq'], color='#9E9E9E', linestyle='-.', linewidth=1.5, zorder=2)
            ax.text(0, signal_data['eq'], ' EQ (50%) ', fontsize=10, fontweight='bold', color='#9E9E9E', 
                    bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'),
                    ha='left', va='bottom')

        # خطوط Entry, SL, TP با لیبل واضح
        if signal_data['entry']:
            ax.axhline(y=signal_data['entry'], color='#FF9800', linestyle='--', linewidth=2, zorder=2)
            ax.text(end_x, signal_data['entry'], f' ENTRY: {signal_data["entry"]:.{signal_data["digits"]}f} ', 
                    fontsize=11, fontweight='bold', color='white', 
                    bbox=dict(facecolor='#FF9800', alpha=0.9, edgecolor='none', boxstyle='round,pad=0.2'),
                    ha='right', va='bottom', zorder=3)
            
        if signal_data['sl']:
            ax.axhline(y=signal_data['sl'], color='#F44336', linestyle='--', linewidth=2, zorder=2)
            ax.text(end_x, signal_data['sl'], f' STOP LOSS: {signal_data["sl"]:.{signal_data["digits"]}f} ', 
                    fontsize=11, fontweight='bold', color='white', 
                    bbox=dict(facecolor='#F44336', alpha=0.9, edgecolor='none', boxstyle='round,pad=0.2'),
                    ha='right', va='bottom', zorder=3)
            
        if signal_data['tp']:
            ax.axhline(y=signal_data['tp'], color='#4CAF50', linestyle='--', linewidth=2, zorder=2)
            ax.text(end_x, signal_data['tp'], f' TAKE PROFIT: {signal_data["tp"]:.{signal_data["digits"]}f} ', 
                    fontsize=11, fontweight='bold', color='white', 
                    bbox=dict(facecolor='#4CAF50', alpha=0.9, edgecolor='none', boxstyle='round,pad=0.2'),
                    ha='right', va='bottom', zorder=3)

        ax.legend(loc='upper left', facecolor='white', edgecolor='black', labelcolor='black', framealpha=0.9)

        buf = io.BytesIO()
        plt.savefig(buf, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
        buf.seek(0)
        plt.close(fig)
        return buf
    except Exception as e:
        print(f"Chart Error: {e}")
        return None

# ==========================================
# بخش رابط کاربری (دقیقاً مثل قبل)
# ==========================================
def get_persistent_keyboard():
    keyboard = [[KeyboardButton("🏠 منوی اصلی (Main Menu)")]]
    return ReplyKeyboardMarkup(keyboard, resize_keyboard=True, is_persistent=True)

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (
        "👑 **به ترمینال افسانه‌ای تحلیل ICT خوش آمدید**\n\n"
        "اینجا ترکیبی از استراتژی‌های **ICT**، **Al Brooks** و **George Soros** برای شکار پول هوشمند استفاده میشه. 📉📈\n"
        "ربات فقط زمانی سیگنال میده که همه شواهد و امتیازها به نفع شما باشه.\n\n"
        "برای شروع، گزینه مورد نظر خود را انتخاب کنید:"
    )
    keyboard = [
        [InlineKeyboardButton("📊 شروع تحلیل بازار", callback_data="menu_analyze")],
        [InlineKeyboardButton("⚙️ تنظیمات پیشرفته", callback_data="menu_settings")]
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
    text = "💎 **جفت‌ارز مورد نظر خود را انتخاب کنید:**"
    if update.message:
        await update.message.reply_text(text, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')
    else:
        await update.callback_query.message.edit_text(text, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

async def show_timeframe_menu(query, symbol):
    keyboard = [
        [InlineKeyboardButton("1m", callback_data=f"tf_{symbol}_1m"), InlineKeyboardButton("5m", callback_data=f"tf_{symbol}_5m"), InlineKeyboardButton("15m", callback_data=f"tf_{symbol}_15m")],
        [InlineKeyboardButton("30m", callback_data=f"tf_{symbol}_30m"), InlineKeyboardButton("1h", callback_data=f"tf_{symbol}_1h")],
        [InlineKeyboardButton("🔙 تغییر جفت‌ارز", callback_data="menu_analyze")]
    ]
    await query.message.edit_text(f"⏱ **تایم‌فریم مورد نظر برای {symbol} را انتخاب کنید:**", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

async def menu_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    data = query.data

    if data == "menu_analyze":
        await show_analyze_menu(update, context)
    elif data == "menu_main":
        await start(update, context)
    elif data == "menu_settings":
        keyboard = [[InlineKeyboardButton("🔙 بازگشت", callback_data="menu_main")]]
        await query.message.edit_text("⚙️ **تنظیمات:**\nبه‌زودی قابلیت هشدار خودکار اضافه می‌شود.", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')
    elif data.startswith("sym_"):
        symbol = data.replace("sym_", "")
        context.user_data['symbol'] = symbol
        await show_timeframe_menu(query, symbol)
    elif data.startswith("tf_"):
        parts = data.split("_")
        symbol, tf = parts[1], parts[2]
        context.user_data['symbol'] = symbol
        
        await query.message.edit_text(f"⏳ در حال شکار ستاپ‌های افسانه‌ای {symbol} در {tf}...")
        df, signal_data, error = analyze_ict_pro(symbol=symbol, interval=tf)
        
        if error:
            await query.message.edit_text(error)
            return

        await query.message.reply_text(signal_data['msg'], parse_mode='Markdown')
        chart_buf = generate_chart(df, signal_data)
        if chart_buf:
            await query.message.reply_photo(photo=chart_buf, caption=f"📈 **{symbol} - {signal_data['tf']}**")
        
        quick_keyboard = [
            [InlineKeyboardButton("⏱ تغییر تایم‌فریم", callback_data=f"back_tf_{symbol}"), InlineKeyboardButton("💱 تغییر جفت‌ارز", callback_data="menu_analyze")],
            [InlineKeyboardButton("🏠 منوی اصلی", callback_data="menu_main")]
        ]
        await query.message.reply_text("🔄 **عملیات بعدی را انتخاب کنید:**", reply_markup=InlineKeyboardMarkup(quick_keyboard))
        await query.delete_message()
    elif data.startswith("back_tf_"):
        symbol = data.replace("back_tf_", "")
        await show_timeframe_menu(query, symbol)
    elif data == "ignore":
        pass

async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text
    if text == "🏠 منوی اصلی (Main Menu)":
        await start(update, context)
    elif "سیگنال" in text.lower() or "signal" in text.lower() or "تحلیل" in text.lower():
        await show_analyze_menu(update, context)

def main():
    if not TELEGRAM_BOT_TOKEN:
        return
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("analyze", show_analyze_menu))
    app.add_handler(CallbackQueryHandler(menu_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    
    print("✅ God-Tier Terminal is running...")
    app.run_polling()

if __name__ == "__main__":
    main()
