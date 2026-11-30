import os
import io
import pandas as pd
import mplfinance as mpf
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from datetime import datetime
from biquote import Biquote
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes, CallbackQueryHandler

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
bq = Biquote()

# ==========================================
# بخش ۱: منطق تحلیل و پیدا کردن BOS/CHoCH
# ==========================================
def analyze_ict_pro(symbol="AUDUSD", interval="5m", limit=300):
    try:
        raw = bq.ohlc(symbol, interval=interval, limit=limit)
        if not raw or len(raw) < 50:
            return None, None, f"⚠️ داده کافی برای {symbol} در تایم‌فریم {interval} دریافت نشد."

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
        recent_high = df['High'].tail(20).max()
        recent_low = df['Low'].tail(20).min()

        # روند و ساختار کلی
        df['ema20'] = df['Close'].ewm(span=20, adjust=False).mean()
        df['ema50'] = df['Close'].ewm(span=50, adjust=False).mean()
        trend = "BULLISH (صعودی)" if df['ema20'].iloc[-1] > df['ema50'].iloc[-1] else "BEARISH (نزولی)"

        # پیدا کردن آخرین سقف و کف مهم برای BOS/CHoCH
        swing_high_idx = df['High'].iloc[-60:-1].idxmax()
        swing_low_idx = df['Low'].iloc[-60:-1].idxmin()
        swing_high = df['High'].loc[swing_high_idx]
        swing_low = df['Low'].loc[swing_low_idx]

        structure = "خنثی (Ranging)"
        bos_choch = None
        
        # تشخیص BOS یا CHoCH
        if current_close > swing_high:
            structure = "BOS صعودی (شکست سقف)"
            bos_choch = {"type": "BOS", "level": swing_high, "idx": df.index.get_loc(swing_high_idx), "color": "#00E676"}
        elif current_close < swing_low:
            structure = "BOS نزولی (شکست کف)"
            bos_choch = {"type": "CHoCH", "level": swing_low, "idx": df.index.get_loc(swing_low_idx), "color": "#FF5252"}

        # نقدینگی
        liquidity_sweep = "ندارد"
        if df['High'].iloc[-1] > recent_high and df['Close'].iloc[-1] < recent_high:
            liquidity_sweep = "شکار نقدینگی بالا (Sweep High)"
        elif df['Low'].iloc[-1] < recent_low and df['Close'].iloc[-1] > recent_low:
            liquidity_sweep = "شکار نقدینگی پایین (Sweep Low)"

        # پیدا کردن OB
        ob_zone, ob_idx, ob_type = None, None, None
        for i in range(len(df)-30, len(df)-2):
            if df['Close'].iloc[i] < df['Open'].iloc[i] and df['Close'].iloc[i+1] > df['High'].iloc[i]:
                ob_zone, ob_idx, ob_type = (df['Low'].iloc[i], df['High'].iloc[i]), i, "Bullish"
            if df['Close'].iloc[i] > df['Open'].iloc[i] and df['Close'].iloc[i+1] < df['Low'].iloc[i]:
                ob_zone, ob_idx, ob_type = (df['Low'].iloc[i], df['High'].iloc[i]), i, "Bearish"

        digits = 2 if "XAU" in symbol else 5
        ob_text = f"OB {ob_type} در `{ob_zone[0]:.{digits}f}` - `{ob_zone[1]:.{digits}f}`" if ob_zone else "OB یافت نشد"

        signal, entry_price, sl_price, tp_price = "WAIT (منتظر بمانید)", None, None, None
        if "BOS صعودی" in structure and "BULLISH" in trend:
            signal = "BUY (خرید)"
            entry_price = current_close
            sl_price = (ob_zone[0] - 0.0003) if ob_zone else (recent_low - 0.0003)
            tp_price = recent_high + 0.0010
        elif "BOS نزولی" in structure and "BEARISH" in trend:
            signal = "SELL (فروش)"
            entry_price = current_close
            sl_price = (ob_zone[1] + 0.0003) if ob_zone else (recent_high + 0.0003)
            tp_price = recent_low - 0.0010

        tf_map = {"1m": "1 Min", "5m": "5 Min", "15m": "15 Min", "30m": "30 Min", "1h": "1 Hour"}
        sym_display = symbol[:3] + "/" + symbol[3:] if len(symbol) == 6 else symbol

        msg = f"🏛 **تحلیل {sym_display} | {tf_map.get(interval, interval)}**\n"
        msg += f"━━━━━━━━━━━━━━━━━━━━━━\n"
        msg += f"💵 قیمت: `{current_close:.{digits}f}`\n"
        msg += f"📈 روند: {trend}\n"
        msg += f"🔹 ساختار: {structure}\n"
        msg += f"💧 نقدینگی: {liquidity_sweep}\n\n"
        msg += f"🎯 **نواحی کلیدی:**\n"
        msg += f"🔹 {ob_text}\n"
        msg += f"━━━━━━━━━━━━━━━━━━━━━━\n"
        msg += f"🚦 **سیگنال:** {signal}\n"
        if entry_price:
            msg += f"📍 Entry: `{entry_price:.{digits}f}`\n"
            msg += f"🛑 SL: `{sl_price:.{digits}f}`\n"
            msg += f"🎯 TP: `{tp_price:.{digits}f}`\n"
            msg += f"📊 R:R = `1 : {abs(tp_price - entry_price) / abs(sl_price - entry_price):.1f}`"

        return df, {
            "msg": msg, "ob_zone": ob_zone, "ob_idx": ob_idx, 
            "bos_choch": bos_choch, "entry": entry_price, "sl": sl_price, "tp": tp_price, 
            "tf": tf_map.get(interval, interval), "symbol": symbol, "digits": digits
        }, None
    except Exception as e:
        return None, None, f"❌ خطا: {str(e)}"

# ==========================================
# بخش ۲: رسم چارت (حذف FVG و اضافه شدن BOS/CHoCH)
# ==========================================
def generate_chart(df, signal_data):
    try:
        mc = mpf.make_marketcolors(up='white', down='#2962FF', edge='#2962FF', wick='#2962FF')
        s = mpf.make_mpf_style(marketcolors=mc, gridstyle='-', y_on_right=True, facecolor='white', edgecolor='white', figcolor='white', gridcolor='#F0F0F0', rc={'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black'})
        
        plot_data = df.tail(70).copy() # 70 کندل برای زوم بهتر
        fig, axes = mpf.plot(plot_data, type='candle', style=s, volume=False, returnfig=True, figsize=(10, 6), scale_padding={'left': 0.5, 'right': 1.5, 'top': 1, 'bottom': 1}, xrotation=0)
        ax = axes[0]
        ax.set_xticklabels([])
        offset, end_x = len(df) - 70, 69

        # کشیدن باکس OB (فقط OB، بدون FVG)
        if signal_data['ob_zone'] and signal_data['ob_idx'] is not None:
            start_x = signal_data['ob_idx'] - offset
            if start_x >= 0:
                y_bot, y_top = signal_data['ob_zone']
                ax.add_patch(patches.Rectangle((start_x, y_bot), end_x - start_x, y_top - y_bot, linewidth=1, edgecolor='#666', facecolor='#D3D3D3', alpha=0.4, zorder=1))
                ax.hlines((y_top+y_bot)/2, start_x, end_x, colors='#444', linestyles='dashed', linewidth=1, zorder=2)
                ax.text(start_x + (end_x-start_x)/2, (y_top+y_bot)/2, 'OB', fontsize=14, fontweight='bold', color='#555', ha='center', va='center', zorder=3)

        # کشیدن خط BOS یا CHoCH
        if signal_data['bos_choch']:
            bc = signal_data['bos_choch']
            start_x = bc['idx'] - offset
            if start_x >= 0:
                # خط افقی از سقف/کف شکسته شده تا آخر چارت
                ax.hlines(bc['level'], start_x, end_x, colors=bc['color'], linestyles='solid', linewidth=1.5, zorder=2)
                # نوشتن متن BOS یا CHoCH
                ax.text(start_x + (end_x-start_x)/2, bc['level'], bc['type'], fontsize=12, fontweight='bold', color=bc['color'], ha='center', va='bottom', zorder=3)

        # خطوط Entry, SL, TP
        if signal_data['entry']: ax.axhline(y=signal_data['entry'], color='#FF9800', linestyle='--', linewidth=1.5)
        if signal_data['sl']: ax.axhline(y=signal_data['sl'], color='#F44336', linestyle='--', linewidth=1.5)
        if signal_data['tp']: ax.axhline(y=signal_data['tp'], color='#4CAF50', linestyle='--', linewidth=1.5)

        buf = io.BytesIO()
        plt.savefig(buf, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
        buf.seek(0)
        plt.close(fig)
        return buf
    except Exception as e:
        print(e)
        return None

# ==========================================
# بخش ۳: منوها و دکمه‌ها (UX حرفه‌ای)
# ==========================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (
        "👑 **به ترمینال حرفه‌ای تحلیل ICT خوش آمدید**\n\n"
        "اینجا جاییه که پول هوشمند (Smart Money) رو رصد می‌کنیم. 📉📈\n"
        "ساختار بازار، نواحی نقدینگی و اردربلاک‌ها رو دقیق تحلیل کن و یک قدم جلوتر از بازار باش.\n\n"
        "برای شروع، گزینه مورد نظر خود را انتخاب کنید:"
    )
    keyboard = [
        [InlineKeyboardButton("📊 شروع تحلیل بازار", callback_data="menu_analyze")],
        [InlineKeyboardButton("⚙️ تنظیمات پیشرفته", callback_data="menu_settings")]
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)
    
    if update.message:
        await update.message.reply_text(text, reply_markup=reply_markup, parse_mode='Markdown')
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
        await query.message.edit_text("⚙️ **تنظیمات:**\nبه‌زودی قابلیت‌های پیشرفته مثل هشدار خودکار اضافه می‌شود.", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

    elif data.startswith("sym_"):
        symbol = data.replace("sym_", "")
        context.user_data['symbol'] = symbol
        await show_timeframe_menu(query, symbol)

    elif data.startswith("tf_"):
        parts = data.split("_")
        symbol, tf = parts[1], parts[2]
        context.user_data['symbol'] = symbol
        
        await query.message.edit_text(f"⏳ در حال اسکن {symbol} در تایم‌فریم {tf}...")
        df, signal_data, error = analyze_ict_pro(symbol=symbol, interval=tf)
        
        if error:
            await query.message.edit_text(error)
            return

        # ارسال متن تحلیل
        await query.message.reply_text(signal_data['msg'], parse_mode='Markdown')
        
        # ارسال چارت
        chart_buf = generate_chart(df, signal_data)
        if chart_buf:
            await query.message.reply_photo(photo=chart_buf, caption=f"📈 **{symbol} - {signal_data['tf']}**")
        
        # دکمه‌های تغییر سریع برای اینکه کاربر مجبور نشه از اول بیاد
        quick_keyboard = [
            [InlineKeyboardButton("⏱ تغییر تایم‌فریم", callback_data=f"back_tf_{symbol}"), InlineKeyboardButton("💱 تغییر جفت‌ارز", callback_data="menu_analyze")],
            [InlineKeyboardButton("🏠 منوی اصلی", callback_data="menu_main")]
        ]
        await query.message.reply_text("🔄 **عملیات بعدی را انتخاب کنید:**", reply_markup=InlineKeyboardMarkup(quick_keyboard))
        
        await query.delete_message()

    elif data.startswith("back_tf_"):
        # برگشت به منوی تایم فریم با حفظ جفت ارز فعلی
        symbol = data.replace("back_tf_", "")
        await show_timeframe_menu(query, symbol)

    elif data == "ignore":
        pass

async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.lower()
    if "سیگنال" in text or "signal" in text or "تحلیل" in text:
        await show_analyze_menu(update, context)

def main():
    if not TELEGRAM_BOT_TOKEN:
        return
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("analyze", show_analyze_menu))
    app.add_handler(CallbackQueryHandler(menu_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    
    print("✅ Pro Terminal is running...")
    app.run_polling()

if __name__ == "__main__":
    main()
