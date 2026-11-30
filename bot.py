import os
import pandas as pd
from datetime import datetime
from biquote import Biquote
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes, CallbackQueryHandler

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
bq = Biquote()

def analyze_ict_pro(symbol="AUDUSD", interval="5m", limit=300):
    try:
        raw = bq.ohlc(symbol, interval=interval, limit=limit)
        if not raw or len(raw) < 50:
            return f"⚠️ داده کافی برای تایم‌فریم {interval} دریافت نشد."

        df = pd.DataFrame(raw)
        df.columns = [c.lower() for c in df.columns]
        
        if 'time' in df.columns:
            df = df.sort_values(by='time').reset_index(drop=True)
        elif 'opentime' in df.columns:
            df = df.sort_values(by='opentime').reset_index(drop=True)

        current_close = df['close'].iloc[-1]
        recent_high = df['high'].tail(20).max()
        recent_low = df['low'].tail(20).min()

        # 1. تحلیل اولیه و روند (EMA)
        df['ema20'] = df['close'].ewm(span=20, adjust=False).mean()
        df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
        trend = "🟢 صعودی" if df['ema20'].iloc[-1] > df['ema50'].iloc[-1] else "🔴 نزولی"

        # 2. تشخیص BOS / CHoCH (ساختار بازار)
        lookback_high = df['high'].iloc[-30:-1].max()
        lookback_low = df['low'].iloc[-30:-1].min()
        structure = "خنثی (رنج)"
        if current_close > lookback_high:
            structure = "🟢 BOS صعودی (شکست ساختار به بالا)"
        elif current_close < lookback_low:
            structure = "🔴 BOS نزولی (شکست ساختار به پایین)"

        # 3. شکار نقدینگی (Liquidity Sweep)
        liquidity_sweep = "ندارد"
        if df['high'].iloc[-1] > recent_high and df['close'].iloc[-1] < recent_high:
            liquidity_sweep = "⚠️ شکار نقدینگی بالا (احتمال ریزش)"
        elif df['low'].iloc[-1] < recent_low and df['close'].iloc[-1] > recent_low:
            liquidity_sweep = "⚠️ شکار نقدینگی پایین (احتمال رشد)"

        # 4. پیدا کردن FVG (Fair Value Gap)
        fvg_bull = df['low'] > df['high'].shift(2)
        fvg_bear = df['high'] < df['low'].shift(2)
        fvg_text = "⚪ FVG فعالی یافت نشد."
        if fvg_bull.any():
            last_bull = df[fvg_bull].iloc[-1]
            fvg_text = f"🟩 FVG صعودی: `{last_bull['high']:.5f}` - `{last_bull['low']:.5f}`"
        elif fvg_bear.any():
            last_bear = df[fvg_bear].iloc[-1]
            fvg_text = f"🟥 FVG نزولی: `{last_bear['high']:.5f}` - `{last_bear['low']:.5f}`"

        # 5. پیدا کردن Order Block (OB)
        ob_text = "⚪ OB قوی یافت نشد."
        for i in range(len(df)-3, len(df)-50, -1):
            if df['close'].iloc[i] < df['open'].iloc[i] and df['close'].iloc[i+1] > df['high'].iloc[i]:
                ob_text = f"🟩 OB صعودی (خرید): `{df['high'].iloc[i]:.5f}` - `{df['low'].iloc[i]:.5f}`"
                break
            if df['close'].iloc[i] > df['open'].iloc[i] and df['close'].iloc[i+1] < df['low'].iloc[i]:
                ob_text = f"🟥 OB نزولی (فروش): `{df['high'].iloc[i]:.5f}` - `{df['low'].iloc[i]:.5f}`"
                break

        # 6. پریمیوم و دیسکانت
        high_range = df['high'].tail(60).max()
        low_range = df['low'].tail(60).min()
        equilibrium = (high_range + low_range) / 2
        pd_text = "🔴 پریمیوم (گران)" if current_close > equilibrium else "🟢 دیسکانت (ارزان)"

        # 7. جمع‌بندی سیگنال
        signal = "⚪ منتظر تاییدیه (No Trade)"
        if structure == "🟢 BOS صعودی (شکست ساختار به بالا)" and trend == "🟢 صعودی":
            signal = "🟢 **ستاپ خرید (Long) معتبر**"
        elif structure == "🔴 BOS نزولی (شکست ساختار به پایین)" and trend == "🔴 نزولی":
            signal = "🔴 **ستاپ فروش (Short) معتبر**"

        # تبدیل نام تایم فریم برای نمایش بهتر
        tf_display = {"1m": "۱ دقیقه", "5m": "۵ دقیقه", "15m": "۱۵ دقیقه", "30m": "۳۰ دقیقه", "1h": "۱ ساعت"}.get(interval, interval)

        text = f"🏛 **تحلیل جامع ICT & SMC**\n"
        text += f"💎 جفت‌ارز: `AUD/USD` | تایم‌فریم: **{tf_display}**\n"
        text += "━━━━━━━━━━━━━━━━━━\n"
        text += f"💵 قیمت فعلی: `{current_close:.5f}`\n"
        text += f"📊 سقف ۲۰ کندل: `{recent_high:.5f}`\n"
        text += f"📉 کف ۲۰ کندل: `{recent_low:.5f}`\n"
        text += f"📈 روند کلی: {trend}\n"
        text += f"⚖️ وضعیت ناحیه: {pd_text}\n"
        text += "━━━━━━━━━━━━━━━━━━\n"
        text += "🧱 **ساختار بازار (Smart Money):**\n"
        text += f"🔹 وضعیت: {structure}\n"
        text += f"💧 نقدینگی: {liquidity_sweep}\n\n"
        text += "🎯 **نواحی کلیدی (POI):**\n"
        text += f"{fvg_text}\n"
        text += f"{ob_text}\n"
        text += "━━━━━━━━━━━━━━━━━━\n"
        text += f"🚦 **سیگنال نهایی:** {signal}\n"
        
        if "خرید" in signal:
            text += "🛑 حد ضرر (SL): زیر Order Block\n"
            text += "🎯 حد سود (TP): سقف‌های قبلی (نقدینگی بالا)"
        elif "فروش" in signal:
            text += "🛑 حد ضرر (SL): بالای Order Block\n"
            text += "🎯 حد سود (TP): کف‌های قبلی (نقدینگی پایین)"
        else:
            text += "⏳ منتظر بمان تا قیمت ساختار (BOS) را بشکند یا به OB/FVG برگردد."
            
        text += f"\n\n⏰ زمان تحلیل: {datetime.now().strftime('%H:%M:%S')}"
        return text
    except Exception as e:
        return f"❌ خطا در تحلیل {interval}: {str(e)}"

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("سلام! 👋\nمن ربات تحلیل حرفه‌ای AUD/USD هستم.\nدستور /signal را بزن تا منوی انتخاب تایم‌فریم رو بیارم.")

async def signal_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # ساخت دکمه‌های شیشه‌ای برای انتخاب تایم‌فریم
    keyboard = [
        [
            InlineKeyboardButton("⏱ ۱ دقیقه", callback_data='1m'),
            InlineKeyboardButton("⏱ ۵ دقیقه", callback_data='5m'),
            InlineKeyboardButton("⏱ ۱۵ دقیقه", callback_data='15m'),
        ],
        [
            InlineKeyboardButton("⏱ ۳۰ دقیقه", callback_data='30m'),
            InlineKeyboardButton("⏱ ۱ ساعت", callback_data='1h'),
        ]
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)
    await update.message.reply_text(
        "لطفاً تایم‌فریم مورد نظر خود را برای تحلیل انتخاب کنید:",
        reply_markup=reply_markup
    )

async def button_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    
    interval = query.data
    tf_display = {"1m": "۱ دقیقه", "5m": "۵ دقیقه", "15m": "۱۵ دقیقه", "30m": "۳۰ دقیقه", "1h": "۱ ساعت"}.get(interval, interval)
    
    # نمایش پیام انتظار
    await query.edit_message_text(text=f"⏳ در حال تحلیل تایم‌فریم {tf_display}...")
    
    # اجرای تحلیل
    result = analyze_ict_pro(interval=interval)
    
    # نمایش نتیجه نهایی
    await query.edit_message_text(text=result, parse_mode='Markdown')

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if "سیگنال" in update.message.text or "signal" in update.message.text.lower():
        await signal_command(update, context)

def main():
    if not TELEGRAM_BOT_TOKEN:
        print("❌ توکن تنظیم نشده است.")
        return
    print("✅ ربات روشن شد...")
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("signal", signal_command))
    # اضافه کردن هندلر برای دکمه‌های شیشه‌ای
    app.add_handler(CallbackQueryHandler(button_callback))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    
    app.run_polling()

if __name__ == "__main__":
    main()
