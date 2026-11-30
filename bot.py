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
            liquidity_sweep = "شکار نقدینگی بالا (Sweep High) - سیگنال نزولی"
        elif df['Low'].iloc[-1] < recent_low and df['Close'].iloc[-1] > recent_low:
            liquidity_sweep = "شکار نقدینگی پایین (Sweep Low) - سیگنال صعودی"

        # 4. FVG & OB Detection (منطق دقیق تریدری)
        fvg_zone = None
        ob_zone = None
        fvg_idx = None
        ob_idx = None
        fvg_type = None
        ob_type = None

        # FVG Detection (جستجو در 20 کندل آخر)
        for i in range(len(df)-20, len(df)-2):
            # Bullish FVG: Low of candle 3 > High of candle 1
            if df['Low'].iloc[i+2] > df['High'].iloc[i]:
                fvg_zone = (df['High'].iloc[i], df['Low'].iloc[i+2])
                fvg_idx = i
                fvg_type = "Bullish"
                break
            # Bearish FVG: High of candle 3 < Low of candle 1
            elif df['High'].iloc[i+2] < df['Low'].iloc[i]:
                fvg_zone = (df['High'].iloc[i+2], df['Low'].iloc[i])
                fvg_idx = i
                fvg_type = "Bearish"
                break

        # OB Detection (جستجو در 30 کندل آخر برای پیدا کردن آخرین کندل مخالف قبل از حرکت شارپ)
        for i in range(len(df)-30, len(df)-2):
            # Bullish OB: آخرین کندل نزولی قبل از یک حرکت صعودی قوی
            if df['Close'].iloc[i] < df['Open'].iloc[i] and df['Close'].iloc[i+1] > df['High'].iloc[i] and df['Close'].iloc[i+1] > df['Open'].iloc[i+1]:
                ob_zone = (df['Low'].iloc[i], df['High'].iloc[i])
                ob_idx = i
                ob_type = "Bullish"
            # Bearish OB: آخرین کندل صعودی قبل از یک حرکت نزولی قوی
            if df['Close'].iloc[i] > df['Open'].iloc[i] and df['Close'].iloc[i+1] < df['Low'].iloc[i] and df['Close'].iloc[i+1] < df['Open'].iloc[i+1]:
                ob_zone = (df['Low'].iloc[i], df['High'].iloc[i])
                ob_idx = i
                ob_type = "Bearish"

        # متن های حرفه ای برای نواحی
        fvg_text = "FVG فعالی یافت نشد"
        if fvg_zone:
            if fvg_type == "Bullish":
                fvg_text = f"FVG صعودی (تقاضا) در `{fvg_zone[0]:.5f}` - `{fvg_zone[1]:.5f}` (انتظار واکنش صعودی)"
            else:
                fvg_text = f"FVG نزولی (عرضه) در `{fvg_zone[0]:.5f}` - `{fvg_zone[1]:.5f}` (انتظار واکنش نزولی)"

        ob_text = "OB فعالی یافت نشد"
        if ob_zone:
            if ob_type == "Bullish":
                ob_text = f"OB صعودی (خرید پول هوشمند) در `{ob_zone[0]:.5f}` - `{ob_zone[1]:.5f}`"
            else:
                ob_text = f"OB نزولی (فروش پول هوشمند) در `{ob_zone[0]:.5f}` - `{ob_zone[1]:.5f}`"

        # 5. Premium / Discount
        high_range = df['High'].tail(60).max()
        low_range = df['Low'].tail(60).min()
        equilibrium = (high_range + low_range) / 2
        pd_text = "Premium (گران - احتمال ریزش)" if current_close > equilibrium else "Discount (ارزان - احتمال رشد)"

        # 6. Signal Generation
        signal = "WAIT (منتظر بمانید)"
        entry_price, sl_price, tp_price = None, None, None
        
        # شرط ورود بهینه: همسو بودن روند، ساختار و وجود OB
        if "BOS صعودی" in structure and "BULLISH" in trend:
            signal = "BUY (خرید - Long)"
            entry_price = current_close
            sl_price = (ob_zone[0] - 0.0003) if ob_zone else (recent_low - 0.0003)
            tp_price = recent_high + 0.0010
        elif "BOS نزولی" in structure and "BEARISH" in trend:
            signal = "SELL (فروش - Short)"
            entry_price = current_close
            sl_price = (ob_zone[1] + 0.0003) if ob_zone else (recent_high + 0.0003)
            tp_price = recent_low - 0.0010

        tf_display = {"1m": "1 Min", "5m": "5 Min", "15m": "15 Min", "30m": "30 Min", "1h": "1 Hour"}.get(interval, interval)

        msg1 = f"🏛 **تحلیل جامع ICT & SMC**\n"
        msg1 += f"💎 جفت‌ارز: `AUD/USD` | تایم‌فریم: `{tf_display}`\n"
        msg1 += f"━━━━━━━━━━━━━━━━━━━━━━\n"
        msg1 += f"💵 قیمت فعلی: `{current_close:.5f}`\n"
        msg1 += f"📈 روند کلی (Trend): {trend}\n"
        msg1 += f"⚖️ ناحیه قیمتی: {pd_text}\n"
        msg1 += f"📊 سقف/کف اخیر: `{recent_high:.5f}` / `{recent_low:.5f}`\n"

        msg2 = f"━━━━━━━━━━━━━━━━━━━━━━\n"
        msg2 += f"🧱 **ساختار بازار (Market Structure):**\n"
        msg2 += f"🔹 وضعیت: {structure}\n"
        msg2 += f"💧 نقدینگی: {liquidity_sweep}\n\n"
        msg2 += f"🎯 **نواحی کلیدی (POI):**\n"
        msg2 += f"🔸 {fvg_text}\n"
        msg2 += f"🔹 {ob_text}\n"

        msg3 = f"━━━━━━━━━━━━━━━━━━━━━━\n"
        msg3 += f"🚦 **سیگنال نهایی:** {signal}\n"
        if "BUY" in signal or "SELL" in signal:
            msg3 += f"📍 Entry: `{entry_price:.5f}`\n"
            msg3 += f"🛑 Stop Loss: `{sl_price:.5f}`\n"
            msg3 += f"🎯 Take Profit: `{tp_price:.5f}`\n"
            rr = abs(tp_price - entry_price) / abs(sl_price - entry_price)
            msg3 += f"📊 R:R = `1 : {rr:.1f}`\n\n"
            msg3 += f"💡 **دلیل ورود:** شکست ساختار (BOS) در جهت روند."
        else:
            msg3 += f"⏳ بازار در حالت رِنج است. منتظر BOS معتبر بمانید."

        return df, {"msg1": msg1, "msg2": msg2, "msg3": msg3, "ob_zone": ob_zone, "fvg_zone": fvg_zone, "ob_idx": ob_idx, "fvg_idx": fvg_idx, "entry": entry_price, "sl": sl_price, "tp": tp_price, "tf": tf_display}, None

    except Exception as e:
        return None, None, f"❌ خطا در تحلیل: {str(e)}"

def generate_chart(df, signal_data):
    try:
        # 🎨 تنظیمات دقیق رنگ ها و تم مثل عکس TradingView
        mc = mpf.make_marketcolors(
            up='white',        # کندل صعودی: توخالی (سفید)
            down='#2962FF',    # کندل نزولی: پر (آبی)
            edge='#2962FF',    # حاشیه کندل ها: آبی
            wick='#2962FF',    # فتیله کندل ها: آبی
            volume='inherit'
        )
        
        s = mpf.make_mpf_style(
            marketcolors=mc, 
            gridstyle='-', 
            y_on_right=True, 
            facecolor='white',     # پس زمینه سفید
            edgecolor='white', 
            figcolor='white', 
            gridcolor='#F0F0F0',   # گرید خیلی محو
            rc={'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black', 'font.size': 10}
        )

        # نمایش 80 کندل آخر برای زوم بهتر
        plot_data = df.tail(80).copy()
        
        fig, axes = mpf.plot(
            plot_data,
            type='candle',
            style=s,
            volume=False,
            returnfig=True,
            figsize=(10, 6),
            scale_padding={'left': 0.5, 'right': 1.5, 'top': 1, 'bottom': 1},
            xrotation=0
        )
        ax = axes[0]
        
        # حذف خطوط محور x برای تمیز بودن
        ax.set_xticklabels([])

        offset = len(df) - 80
        end_x = 79

        # ✏️ رسم باکس FVG (خاکستری با خط چین در وسط و متن)
        if signal_data['fvg_zone'] and signal_data['fvg_idx'] is not None:
            start_x = signal_data['fvg_idx'] - offset
            if start_x >= 0:
                y_bottom, y_top = signal_data['fvg_zone']
                rect_fvg = patches.Rectangle(
                    (start_x, y_bottom), end_x - start_x, y_top - y_bottom,
                    linewidth=1, edgecolor='#666666', facecolor='#D3D3D3', alpha=0.4, zorder=1
                )
                ax.add_patch(rect_fvg)
                # خط چین وسط
                ax.hlines((y_top+y_bottom)/2, start_x, end_x, colors='#444444', linestyles='dashed', linewidth=1, zorder=2)
                # نوشتن متن FVG وسط باکس
                ax.text(start_x + (end_x-start_x)/2, (y_top+y_bottom)/2, 'FVG', 
                        fontsize=14, fontweight='bold', color='#555555', ha='center', va='center', zorder=3)

        # ✏️ رسم باکس OB (خاکستری با خط چین در وسط و متن)
        if signal_data['ob_zone'] and signal_data['ob_idx'] is not None:
            start_x = signal_data['ob_idx'] - offset
            if start_x >= 0:
                y_bottom, y_top = signal_data['ob_zone']
                rect_ob = patches.Rectangle(
                    (start_x, y_bottom), end_x - start_x, y_top - y_bottom,
                    linewidth=1, edgecolor='#666666', facecolor='#D3D3D3', alpha=0.4, zorder=1
                )
                ax.add_patch(rect_ob)
                # خط چین وسط
                ax.hlines((y_top+y_bottom)/2, start_x, end_x, colors='#444444', linestyles='dashed', linewidth=1, zorder=2)
                # نوشتن متن OB وسط باکس
                ax.text(start_x + (end_x-start_x)/2, (y_top+y_bottom)/2, 'OB', 
                        fontsize=14, fontweight='bold', color='#555555', ha='center', va='center', zorder=3)

        # خطوط Entry, SL, TP با استایل تریدینگ ویو
        if signal_data['entry']:
            ax.axhline(y=signal_data['entry'], color='#FF9800', linestyle='--', linewidth=1.5, label='Entry')
        if signal_data['sl']:
            ax.axhline(y=signal_data['sl'], color='#F44336', linestyle='--', linewidth=1.5, label='SL')
        if signal_data['tp']:
            ax.axhline(y=signal_data['tp'], color='#4CAF50', linestyle='--', linewidth=1.5, label='TP')

        # ذخیره عکس
        buf = io.BytesIO()
        plt.savefig(buf, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
        buf.seek(0)
        plt.close(fig)
        return buf
    except Exception as e:
        print(f"Chart Error: {e}")
        return None

# --- (توابع تلگرام دقیقا مثل قبل هستند) ---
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

    await query.message.reply_text(signal_data['msg1'], parse_mode='Markdown')
    await query.message.reply_text(signal_data['msg2'], parse_mode='Markdown')
    await query.message.reply_text(signal_data['msg3'], parse_mode='Markdown')

    chart_buf = generate_chart(df, signal_data)
    if chart_buf:
        await query.message.reply_photo(
            photo=chart_buf, 
            caption=f"📈 **Chart Analysis - {tf_display}**\nنواحی خاکستری: OB & FVG", 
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
