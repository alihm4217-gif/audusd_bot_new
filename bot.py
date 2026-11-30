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
# بخش ۱: منطق تحلیل و رسم چارت (همون کدهای قبلی)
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

        df['ema20'] = df['Close'].ewm(span=20, adjust=False).mean()
        df['ema50'] = df['Close'].ewm(span=50, adjust=False).mean()
        trend = "BULLISH (صعودی)" if df['ema20'].iloc[-1] > df['ema50'].iloc[-1] else "BEARISH (نزولی)"

        lookback_high = df['High'].iloc[-30:-1].max()
        lookback_low = df['Low'].iloc[-30:-1].min()
        structure = "خنثی (Ranging)"
        if current_close > lookback_high:
            structure = "BOS صعودی"
        elif current_close < lookback_low:
            structure = "BOS نزولی"

        liquidity_sweep = "ندارد (NONE)"
        if df['High'].iloc[-1] > recent_high and df['Close'].iloc[-1] < recent_high:
            liquidity_sweep = "شکار نقدینگی بالا (Sweep High)"
        elif df['Low'].iloc[-1] < recent_low and df['Close'].iloc[-1] > recent_low:
            liquidity_sweep = "شکار نقدینگی پایین (Sweep Low)"

        fvg_zone, ob_zone = None, None
        fvg_idx, ob_idx = None, None
        fvg_type, ob_type = None, None

        for i in range(len(df)-20, len(df)-2):
            if df['Low'].iloc[i+2] > df['High'].iloc[i]:
                fvg_zone, fvg_idx, fvg_type = (df['High'].iloc[i], df['Low'].iloc[i+2]), i, "Bullish"
                break
            elif df['High'].iloc[i+2] < df['Low'].iloc[i]:
                fvg_zone, fvg_idx, fvg_type = (df['High'].iloc[i+2], df['Low'].iloc[i]), i, "Bearish"
                break

        for i in range(len(df)-30, len(df)-2):
            if df['Close'].iloc[i] < df['Open'].iloc[i] and df['Close'].iloc[i+1] > df['High'].iloc[i]:
                ob_zone, ob_idx, ob_type = (df['Low'].iloc[i], df['High'].iloc[i]), i, "Bullish"
            if df['Close'].iloc[i] > df['Open'].iloc[i] and df['Close'].iloc[i+1] < df['Low'].iloc[i]:
                ob_zone, ob_idx, ob_type = (df['Low'].iloc[i], df['High'].iloc[i]), i, "Bearish"

        fvg_text = f"FVG {fvg_type} در `{fvg_zone[0]:.5f}` - `{fvg_zone[1]:.5f}`" if fvg_zone else "FVG یافت نشد"
        ob_text = f"OB {ob_type} در `{ob_zone[0]:.5f}` - `{ob_zone[1]:.5f}`" if ob_zone else "OB یافت نشد"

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
        
        msg = f"🏛 **تحلیل {symbol} | {tf_map.get(interval, interval)}**\n"
        msg += f"━━━━━━━━━━━━━━━━━━━━━━\n"
        msg += f"💵 قیمت: `{current_close:.5f}`\n"
        msg += f"📈 روند: {trend}\n🔹 ساختار: {structure}\n💧 نقدینگی: {liquidity_sweep}\n\n"
        msg += f"🎯 **نواحی کلیدی:**\n🔸 {fvg_text}\n🔹 {ob_text}\n"
        msg += f"━━━━━━━━━━━━━━━━━━━━━━\n"
        msg += f"🚦 **سیگنال:** {signal}\n"
        if entry_price:
            msg += f"📍 Entry: `{entry_price:.5f}`\n🛑 SL: `{sl_price:.5f}`\n🎯 TP: `{tp_price:.5f}`\n"
            msg += f"📊 R:R = `1 : {abs(tp_price - entry_price) / abs(sl_price - entry_price):.1f}`"

        return df, {"msg": msg, "ob_zone": ob_zone, "fvg_zone": fvg_zone, "ob_idx": ob_idx, "fvg_idx": fvg_idx, "entry": entry_price, "sl": sl_price, "tp": tp_price, "tf": tf_map.get(interval, interval)}, None
    except Exception as e:
        return None, None, f"❌ خطا: {str(e)}"

def generate_chart(df, signal_data):
    try:
        mc = mpf.make_marketcolors(up='white', down='#2962FF', edge='#2962FF', wick='#2962FF')
        s = mpf.make_mpf_style(marketcolors=mc, gridstyle='-', y_on_right=True, facecolor='white', edgecolor='white', figcolor='white', gridcolor='#F0F0F0', rc={'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black'})
        
        plot_data = df.tail(80).copy()
        fig, axes = mpf.plot(plot_data, type='candle', style=s, volume=False, returnfig=True, figsize=(10, 6), scale_padding={'left': 0.5, 'right': 1.5, 'top': 1, 'bottom': 1}, xrotation=0)
        ax = axes[0]
        ax.set_xticklabels([])
        offset, end_x = len(df) - 80, 79

        if signal_data['fvg_zone'] and signal_data['fvg_idx'] is not None:
            start_x = signal_data['fvg_idx'] - offset
            if start_x >= 0:
                y_bot, y_top = signal_data['fvg_zone']
                ax.add_patch(patches.Rectangle((start_x, y_bot), end_x - start_x, y_top - y_bot, linewidth=1, edgecolor='#666', facecolor='#D3D3D3', alpha=0.4, zorder=1))
                ax.hlines((y_top+y_bot)/2, start_x, end_x, colors='#444', linestyles='dashed', linewidth=1, zorder=2)
                ax.text(start_x + (end_x-start_x)/2, (y_top+y_bot)/2, 'FVG', fontsize=14, fontweight='bold', color='#555', ha='center', va='center', zorder=3)

        if signal_data['ob_zone'] and signal_data['ob_idx'] is not None:
            start_x = signal_data['ob_idx'] - offset
            if start_x >= 0:
                y_bot, y_top = signal_data['ob_zone']
                ax.add_patch(patches.Rectangle((start_x, y_bot), end_x - start_x, y_top - y_bot, linewidth=1, edgecolor='#666', facecolor='#D3D3D3', alpha=0.4, zorder=1))
                ax.hlines((y_top+y_bot)/2, start_x, end_x, colors='#444', linestyles='dashed', linewidth=1, zorder=2)
                ax.text(start_x + (end_x-start_x)/2, (y_top+y_bot)/2, 'OB', fontsize=14, fontweight='bold', color='#555', ha='center', va='center', zorder=3)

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
# بخش ۲: ویژگی‌های خودِ ربات تلگرام (منوها و دکمه‌ها)
# ==========================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # منوی اصلی ربات
    keyboard = [
        [InlineKeyboardButton("📊 شروع تحلیل (Analyze)", callback_data="menu_analyze")],
        [InlineKeyboardButton("⚙️ تنظیمات", callback_data="menu_settings"), InlineKeyboardButton("📚 راهنما", callback_data="menu_help")],
        [InlineKeyboardButton("ℹ️ درباره ربات", callback_data="menu_about")]
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)
    text = "👋 **به ربات تحلیل حرفه‌ای ICT خوش آمدید!**\n\nمن می‌توانم ساختار بازار، نواحی پول هوشمند (OB, FVG) و سیگنال‌های دقیق را به شما بدهم.\nلطفاً از منوی زیر انتخاب کنید:"
    
    if update.message:
        await update.message.reply_text(text, reply_markup=reply_markup, parse_mode='Markdown')
    else:
        await update.callback_query.message.edit_text(text, reply_markup=reply_markup, parse_mode='Markdown')

async def menu_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    data = query.data

    if data == "menu_analyze":
        # لیست جفت ارزها
        keyboard = [
            [InlineKeyboardButton("AUD/USD 🇦🇺", callback_data="sym_AUDUSD"), InlineKeyboardButton("XAU/USD (طلا) 🥇", callback_data="sym_XAUUSD")],
            [InlineKeyboardButton("EUR/USD 🇪🇺", callback_data="sym_EURUSD"), InlineKeyboardButton("BTC/USD ₿", callback_data="sym_BTCUSD")],
            [InlineKeyboardButton("🔙 بازگشت به منو", callback_data="menu_main")]
        ]
        await query.message.edit_text("💎 **لطفاً جفت‌ارز مورد نظر خود را انتخاب کنید:**", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

    elif data == "menu_settings":
        keyboard = [
            [InlineKeyboardButton("🔔 هشدار خودکار (بزودی)", callback_data="ignore")],
            [InlineKeyboardButton("🌐 زبان (فارسی/انگلیسی)", callback_data="ignore")],
            [InlineKeyboardButton("🔙 بازگشت به منو", callback_data="menu_main")]
        ]
        await query.message.edit_text("⚙️ **تنظیمات ربات:**\nدر نسخه‌های بعدی می‌توانید هشدار خودکار دریافت کنید.", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

    elif data == "menu_help":
        keyboard = [[InlineKeyboardButton("🔙 بازگشت به منو", callback_data="menu_main")]]
        help_text = (
            "📚 **راهنمای استفاده از ربات:**\n\n"
            "1️⃣ دکمه **شروع تحلیل** را بزنید.\n"
            "2️⃣ جفت‌ارز و تایم‌فریم را انتخاب کنید.\n"
            "3️⃣ ربات چارت و تحلیل کامل را برای شما ارسال می‌کند.\n\n"
            "⚠️ **هشدار:** این ربات ابزار کمکی است و مسئولیت معاملات با خود شماست."
        )
        await query.message.edit_text(help_text, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

    elif data == "menu_about":
        keyboard = [[InlineKeyboardButton("🔙 بازگشت به منو", callback_data="menu_main")]]
        await query.message.edit_text("🤖 **ربات تحلیل ICT & SMC**\nنسخه 2.0\nطراحی شده برای تریدرهای حرفه‌ای.", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

    elif data == "menu_main":
        await start(update, context)

    elif data.startswith("sym_"):
        # کاربر جفت ارز رو انتخاب کرده، حالا تایم فریم رو نشون بده
        symbol = data.replace("sym_", "")
        context.user_data['symbol'] = symbol
        keyboard = [
            [InlineKeyboardButton("1m", callback_data="tf_1m"), InlineKeyboardButton("5m", callback_data="tf_5m"), InlineKeyboardButton("15m", callback_data="tf_15m")],
            [InlineKeyboardButton("30m", callback_data="tf_30m"), InlineKeyboardButton("1h", callback_data="tf_1h")],
            [InlineKeyboardButton("🔙 بازگشت به جفت‌ارزها", callback_data="menu_analyze")]
        ]
        await query.message.edit_text(f"⏱ **تایم‌فریم مورد نظر برای {symbol} را انتخاب کنید:**", reply_markup=InlineKeyboardMarkup(keyboard), parse_mode='Markdown')

    elif data.startswith("tf_"):
        # کاربر تایم فریم رو انتخاب کرده، حالا تحلیل رو اجرا کن
        tf = data.replace("tf_", "")
        symbol = context.user_data.get('symbol', 'AUDUSD')
        
        await query.message.edit_text(f"⏳ در حال اسکن {symbol} در تایم‌فریم {tf}... لطفاً صبر کنید.")
        
        df, signal_data, error = analyze_ict_pro(symbol=symbol, interval=tf)
        
        if error:
            keyboard = [[InlineKeyboardButton("🔙 بازگشت", callback_data="menu_analyze")]]
            await query.message.edit_text(error, reply_markup=InlineKeyboardMarkup(keyboard))
            return

        # ارسال متن تحلیل
        await query.message.reply_text(signal_data['msg'], parse_mode='Markdown')
        
        # ارسال چارت
        chart_buf = generate_chart(df, signal_data)
        if chart_buf:
            await query.message.reply_photo(photo=chart_buf, caption=f"📈 **{symbol} - {signal_data['tf']}**")
        
        # پیام پایانی با دکمه منو
        keyboard = [[InlineKeyboardButton("🔙 بازگشت به منوی اصلی", callback_data="menu_main")]]
        await query.message.reply_text("✅ تحلیل به پایان رسید. آیا کار دیگری لازم دارید؟", reply_markup=InlineKeyboardMarkup(keyboard))
        await query.delete_message()

    elif data == "ignore":
        pass

def main():
    if not TELEGRAM_BOT_TOKEN:
        return
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    
    # هندلرهای اصلی
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CallbackQueryHandler(menu_handler))
    
    # این هندلر اجازه میده کاربر با تایپ کلمه "سیگنال" هم منو بیاد
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, lambda u, c: start(u, c)))
    
    print("✅ Bot App is running...")
    app.run_polling()

if __name__ == "__main__":
    main()
