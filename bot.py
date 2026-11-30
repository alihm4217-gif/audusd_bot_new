import os
import io
import pandas as pd
import mplfinance as mpf
import matplotlib.pyplot as plt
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
            return None, None, f"⚠️ داده کافی برای تایم‌فریم {interval} دریافت نشد."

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
        if 'volume' in df.columns:
            df.rename(columns={'volume': 'Volume'}, inplace=True)
        else:
            df['Volume'] = 0

        current_close = df['Close'].iloc[-1]
        recent_high = df['High'].tail(20).max()
        recent_low = df['Low'].tail(20).min()

        # 1. Trend Analysis
        df['ema20'] = df['Close'].ewm(span=20, adjust=False).mean()
        df['ema50'] = df['Close'].ewm(span=50, adjust=False).mean()
        trend = "BULLISH (صعودی)" if df['ema20'].iloc[-1] > df['ema50'].iloc[-1] else "BEARISH (نزولی)"

        # 2. Market Structure (BOS)
        lookback_high = df['High'].iloc[-30:-1].max()
        lookback_low = df['Low'].iloc[-30:-1].min()
        structure = "خنثی (Ranging)"
        if current_close > lookback_high:
            structure = "BOS صعودی (Break of Structure)"
        elif current_close < lookback_low:
            structure = "BOS نزولی (Break of Structure)"

        # 3. Liquidity Sweep
        liquidity_sweep = "ندارد (NONE)"
        if df['High'].iloc[-1] > recent_high and df['Close'].iloc[-1] < recent_high:
            liquidity_sweep = "شکار نقدینگی بالا (Sweep High)"
        elif df['Low'].iloc[-1] < recent_low and df['Close'].iloc[-1] > recent_low:
            liquidity_sweep = "شکار نقدینگی پایین (Sweep Low)"

        # 4. Fair Value Gap (FVG)
        fvg_bull = df['Low'] > df['High'].shift(2)
        fvg_bear = df['High'] < df['Low'].shift(2)
        fvg_text = "FVG فعالی یافت نشد"
        fvg_zone = None
        if fvg_bull.any():
            last_bull = df[fvg_bull].iloc[-1]
            fvg_text = f"FVG صعودی: `{last_bull['High']:.5f}` - `{last_bull['Low']:.5f}`"
            fvg_zone = (last_bull['Low'], last_bull['High'])
        elif fvg_bear.any():
            last_bear = df[fvg_bear].iloc[-1]
            fvg_text = f"FVG نزولی: `{last_bear['High']:.5f}` - `{last_bear['Low']:.5f}`"
            fvg_zone = (last_bear['Low'], last_bear['High'])

        # 5. Order Block (OB)
        ob_text = "OB قوی یافت نشد"
        ob_zone = None
        ob_type = None
        for i in range(len(df)-3, len(df)-50, -1):
            if df['Close'].iloc[i] < df['Open'].iloc[i] and df['Close'].iloc[i+1] > df['High'].iloc[i]:
                ob_text = f"OB صعودی (خرید): `{df['High'].iloc[i]:.5f}` - `{df['Low'].iloc[i]:.5f}`"
                ob_zone = (df['Low'].iloc[i], df['High'].iloc[i])
                ob_type = "bullish"
                break
            if df['Close'].iloc[i] > df['Open'].iloc[i] and df['Close'].iloc[i+1] < df['Low'].iloc[i]:
                ob_text = f"OB نزولی (فروش): `{df['High'].iloc[i]:.5f}` - `{df['Low'].iloc[i]:.5f}`"
                ob_zone = (df['Low'].iloc[i], df['High'].iloc[i])
                ob_type = "bearish"
                break

        # 6. Premium / Discount
        high_range = df['High'].tail(60).max()
        low_range = df['Low'].tail(60).min()
        equilibrium = (high_range + low_range) / 2
        pd_text = "Premium (گران - احتمال ریزش)" if current_close > equilibrium else "Discount (ارزان - احتمال رشد)"

        # 7. Signal Generation
        signal = "WAIT (منتظر بمانید)"
        entry_price, sl_price, tp_price = None, None, None
        
        if structure == "BOS صعودی (Break of Structure)" and "BULLISH" in trend and ob_zone and ob_type == "bullish":
            signal = "BUY (خرید - Long)"
            entry_price = current_close
            sl_price = ob_zone[0] - 0.0002
            tp_price = recent_high + 0.0005
        elif structure == "BOS نزولی (Break of Structure)" and "BEARISH" in trend and ob_zone and ob_type == "bearish":
            signal = "SELL (فروش - Short)"
            entry_price = current_close
            sl_price = ob_zone[1] + 0.0002
            tp_price = recent_low - 0.0005

        tf_display = {"1m": "1 Min", "5m": "5 Min", "15m": "15 Min", "30m": "30 Min", "1h": "1 Hour"}.get(interval, interval)

        # پیام اول: خلاصه وضعیت
        msg1 = f"🏛 **تحلیل جامع ICT & SMC**\n"
        msg1 += f"💎 جفت‌ارز: `AUD/USD` | تایم‌فریم: `{tf_display}`\n"
        msg1 += f"━━━━━━━━━━━━━━━━━━━━━━\n"
        msg1 += f"💵 قیمت فعلی: `{current_close:.5f}`\n"
        msg1 += f"📊 سقف ۲۰ کندل: `{recent_high:.5f}`\n"
        msg1 += f"📉 کف ۲۰ کندل: `{recent_low:.5f}`\n"
        msg1 += f"📈 روند کلی: {trend}\n"
        msg1 += f"⚖️ وضعیت ناحیه: {pd_text}\n"

        # پیام دوم: ساختار بازار و نواحی
        msg2 = f"━━━━━━━━━━━━━━━━━━━━━━\n"
        msg2 += f"🧱 **ساختار بازار (Smart Money):**\n"
        msg2 += f"🔹 وضعیت: {structure}\n"
        msg2 += f"💧 نقدینگی: {liquidity_sweep}\n\n"
        msg2 += f"🎯 **نواحی کلیدی (POI):**\n"
        msg2 += f"🔸 {fvg_text}\n"
        msg2 += f"🔹 {ob_text}\n"

        # پیام سوم: سیگنال نهایی
        msg3 = f"━━━━━━━━━━━━━━━━━━━━━━\n"
        msg3 += f"🚦 **سیگنال نهایی:** {signal}\n"
        if "BUY" in signal or "SELL" in signal:
            msg3 += f"📍 نقطه ورود (Entry): `{entry_price:.5f}`\n"
            msg3 += f"🛑 حد ضرر (SL): `{sl_price:.5f}`\n"
            msg3 += f"🎯 حد سود (TP): `{tp_price:.5f}`\n"
            rr = abs(tp_price - entry_price) / abs(sl_price - entry_price)
            msg3 += f"📊 نسبت ریسک به ریوارد: `1 : {rr:.1f}`"
        else:
            msg3 += f"⏳ منتظر بمانید تا قیمت ساختار (BOS) را بشکند یا به OB/FVG برگردد."

        msg3 += f"\n\n⏰ زمان تحلیل: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"

        return df, {"msg1": msg1, "msg2": msg2, "msg3": msg3, "ob_zone": ob_zone, "fvg_zone": fvg_zone, "entry": entry_price, "sl": sl_price, "tp": tp_price, "tf": tf_display}, None

    except Exception as e:
        return None, None, f"❌ خطا در تحلیل: {str(e)}"

def generate_chart(df, signal_data):
    try:
        # رسم چارت با ظاهری تیره و حرفه‌ای (شبیه تریدینگ ویو)
        mc = mpf.make_marketcolors(up='#00ff00', down='#ff0000', edge='inherit', wick='inherit', volume='in')
        s  = mpf.make_mpf_style(marketcolors=mc, gridstyle=':', y_on_right=True, facecolor='#131722', edgecolor='#131722', figcolor='#131722', gridcolor='#363a45', rc={'axes.labelcolor': 'white', 'xtick.color': 'white', 'ytick.color': 'white', 'font.size': 10})

        fig, axes = mpf.plot(
            df.tail(100),
            type='candle',
            style=s,
            title=f"AUDUSD - {signal_data['tf']}",
            ylabel='Price',
            volume=False,
            returnfig=True,
            figsize=(10, 6),
            scale_padding={'left': 0.5, 'right': 1.5, 'top': 1, 'bottom': 1}
        )
        ax = axes[0]

        if signal_data['ob_zone']:
            ax.axhspan(signal_data['ob_zone'][0], signal_data['ob_zone'][1], alpha=0.3, color='blue', label='Order Block')
        if signal_data['fvg_zone']:
            ax.axhspan(signal_data['fvg_zone'][0], signal_data['fvg_zone'][1], alpha=0.3, color='yellow', label='FVG')

        if signal_data['entry']:
            ax.axhline(y=signal_data['entry'], color='#f39c12', linestyle='--', linewidth=1.5, label='Entry')
        if signal_data['sl']:
            ax.axhline(y=signal_data['sl'], color='#e74c3c', linestyle='--', linewidth=1.5, label='Stop Loss')
        if signal_data['tp']:
            ax.axhline(y=signal_data['tp'], color='#2ecc71', linestyle='--', linewidth=1.5, label='Take Profit')

        ax.legend(loc='upper left', facecolor='#131722', edgecolor='white', labelcolor='white')

        buf = io.BytesIO()
        plt.savefig(buf, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
        buf.seek(0)
        plt.close(fig)
        return buf
    except Exception as e:
        print(f"Chart Error: {e}")
        return None

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("👋 سلام! من ربات تحلیل حرفه‌ای ICT & Smart Money برای AUD/USD هستم.\n\nدستور /signal را بزن تا منوی انتخاب تایم‌فریم رو بیارم و تحلیل دقیق + چارت رو تحویلت بدم.")

async def signal_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    keyboard = [
        [InlineKeyboardButton("⏱ 1 Min", callback_data='1m'), InlineKeyboardButton("⏱ 5 Min", callback_data='5m'), InlineKeyboardButton("⏱ 15 Min", callback_data='15m')],
        [InlineKeyboardButton("⏱ 30 Min", callback_data='30m'), InlineKeyboardButton("⏱ 1 Hour", callback_data='1h')]
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)
    await update.message.reply_text("📊 **لطفاً تایم‌فریم مورد نظر خود را انتخاب کنید:**", reply_markup=reply_markup, parse_mode='Markdown')

async def button_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    interval = query.data
    tf_display = {"1m": "1 Min", "5m": "5 Min", "15m": "15 Min", "30m": "30 Min", "1h": "1 Hour"}.get(interval, interval)
    
    await query.edit_message_text(text=f"⏳ در حال اسکن ساختار بازار برای تایم‌فریم {tf_display}... لطفاً صبر کنید.")
    
    df, signal_data, error = analyze_ict_pro(interval=interval)
    
    if error:
        await query.edit_message_text(text=error)
        return

    # ارسال ۳ پیام تحلیل
    await query.message.reply_text(signal_data['msg1'], parse_mode='Markdown')
    await query.message.reply_text(signal_data['msg2'], parse_mode='Markdown')
    await query.message.reply_text(signal_data['msg3'], parse_mode='Markdown')

    # ارسال عکس چارت
    chart_buf = generate_chart(df, signal_data)
    if chart_buf:
        await query.message.reply_photo(
            photo=chart_buf, 
            caption=f"📈 **Chart Analysis - {tf_display}**\nنواحی آبی: Order Block\nناحیه زرد: FVG\nخطوط: Entry, SL, TP", 
            parse_mode='Markdown'
        )
    
    await query.delete_message()

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.lower()
    if "signal" in text or "سیگنال" in text:
        await signal_command(update, context)

def main():
    if not TELEGRAM_BOT_TOKEN:
        print("❌ توکن ربات تنظیم نشده است.")
        return
    print("✅ ربات روشن شد...")
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("signal", signal_command))
    app.add_handler(CallbackQueryHandler(button_callback))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    
    app.run_polling()

if __name__ == "__main__":
    main()
