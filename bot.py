import os
import pandas as pd
from datetime import datetime
from biquote import Biquote
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

# توکن از محیط خوانده می‌شود
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
bq = Biquote()

def analyze_ict(symbol="AUDUSD", interval="5m", limit=100):
    try:
        raw = bq.ohlc(symbol, interval=interval, limit=limit)
        if not raw or len(raw) < 20:
            return "⚠️ داده کافی برای تحلیل دریافت نشد."

        df = pd.DataFrame(raw)
        df.columns = [c.lower() for c in df.columns]
        
        # مرتب‌سازی زمان
        if 'time' in df.columns:
            df = df.sort_values(by='time').reset_index(drop=True)
        elif 'opentime' in df.columns:
            df = df.sort_values(by='opentime').reset_index(drop=True)

        current_close = df['close'].iloc[-1]
        recent_high = df['high'].tail(20).max()
        recent_low = df['low'].tail(20).min()

        lookback_high = df['high'].iloc[-15:-1].max() if len(df) >= 15 else recent_high
        lookback_low = df['low'].iloc[-15:-1].min() if len(df) >= 15 else recent_low

        text = f"📊 **تحلیل AUD/USD ({interval})**\n\n"
        text += f"قیمت فعلی: `{current_close:.5f}`\n"
        text += f"سقف ۲۰ کندل: `{recent_high:.5f}`\n"
        text += f"کف ۲۰ کندل: `{recent_low:.5f}`\n\n"

        if current_close > lookback_high:
            text += "🟢 **سیگنال خرید (BOS صعودی)**\n"
            text += "ساختار بازار به سمت بالا شکسته شده است.\n"
            text += "🎯 TP: نزدیک سقف اخیر یا بالاتر\n"
            text += "🛑 SL: زیر آخرین کف ساختاری (FVG/OB)"
        elif current_close < lookback_low:
            text += "🔴 **سیگنال فروش (BOS نزولی)**\n"
            text += "ساختار بازار به سمت پایین شکسته شده است.\n"
            text += "🎯 TP: نزدیک کف اخیر یا پایین‌تر\n"
            text += "🛑 SL: بالای آخرین سقف ساختاری (FVG/OB)"
        else:
            text += "⚪ **سیگنال مشخصی وجود ندارد.**\n"
            text += "قیمت هنوز ساختار مشخصی را نشکسته است. منتظر بمان."

        text += f"\n\n⏰ زمان تحلیل: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        return text
    except Exception as e:
        return f"❌ خطا در دریافت داده: {str(e)}"

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("سلام! 👋\nمن ربات سیگنال AUD/USD هستم.\nبرای دریافت تحلیل، دستور /signal را بزن یا کلمه «سیگنال» را بفرست.")

async def signal_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("⏳ در حال تحلیل بازار...")
    result = analyze_ict()
    await update.message.reply_text(result, parse_mode='Markdown')

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if "سیگنال" in update.message.text or "signal" in update.message.text.lower():
        await signal_command(update, context)

def main():
    if not TELEGRAM_BOT_TOKEN:
        print("❌ توکن ربات تنظیم نشده است.")
        return
    print("✅ ربات روشن شد...")
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("signal", signal_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.run_polling()

if __name__ == "__main__":
    main()
