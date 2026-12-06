#!/usr/bin/env python3
"""TSETMC watch-filter port. Python 3.10/3.11; see README-fa.md."""
import argparse
from datetime import datetime, time
from importlib.metadata import version
import math
import os
from pathlib import Path
import sqlite3
from statistics import mean, pstdev
import sys
from zoneinfo import ZoneInfo

import pandas as pd
import requests

TEHRAN = ZoneInfo('Asia/Tehran')
LABELS = ('جمع شدن صف فروش', 'حجم مشکوک', 'ورود پول هوشمند')
SEND_URLS = {
    'TELEGRAM': 'https://api.telegram.org/bot{token}/sendMessage',
    'BALE': 'https://tapi.bale.ai/bot{token}/sendMessage',
    'EITAA': 'https://eitaayar.ir/api/{token}/sendMessage',
}
NA = 'ناموجود'


def num(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def div(a, b):
    return a / b if a is not None and b not in (None, 0) else None


def rnd(x, digits=0):
    """JavaScript Math.round: ties toward positive infinity."""
    if x is None:
        return None
    factor = 10 ** digits
    return math.floor(x * factor + 0.5) / factor


def fmt(x):
    if x is None:
        return NA
    return x if isinstance(x, str) else f'{x:,.12g}'


def pc_change(price, yesterday):
    return div(100 * (price - yesterday), yesterday)


def load_snapshot(ticker, now):
    r = ticker.get_ticker_real_time_info_response()
    if r.last_date is None:
        raise ValueError('تاریخ آخرین معامله از منبع دریافت نشد')
    if r.last_date.date() != now.date():
        raise ValueError(f'دادهٔ تابلو مربوط به امروز نیست ({r.last_date.date()})')
    fields = ('last_price', 'adj_close', 'yesterday_price', 'open_price',
              'high_price', 'low_price', 'count', 'volume', 'value')
    s = {key: num(getattr(r, key)) for key in fields}
    if any(s[key] is None or s[key] <= 0 for key in fields):
        raise ValueError('تابلو ناقص است یا هنوز معامله‌ای ثبت نشده است')

    def optional(name):
        try:
            return num(getattr(ticker, name))
        except Exception as exc:
            print(f'{ticker.symbol}: فیلد {name} در دسترس نیست ({type(exc).__name__})', file=sys.stderr)
            return None

    s.update({key: optional(key) for key in ('base_volume', 'sta_min', 'sta_max', 'p_e_ratio')})
    ct = r.individual_trade_summary
    s.update({k: num(getattr(ct, k, None)) for k in ('buy_vol', 'sell_vol', 'buy_count', 'sell_count')})
    s.update(buy_orders=r.buy_orders, sell_orders=r.sell_orders)
    return s


def load_history(history, today):
    h = history.copy()
    h['date'] = pd.to_datetime(h['date'], errors='coerce').dt.normalize()
    cols = ['open', 'high', 'low', 'close', 'adjClose', 'volume', 'yesterday']
    h[cols] = h[cols].apply(pd.to_numeric, errors='coerce')
    # Keep historical rows only; [ih][0] is the previous session, not today's partial candle.
    return (h[h['date'] < pd.Timestamp(today)].dropna(subset=cols)
            .sort_values('date', ascending=False, kind='stable').drop_duplicates('date'))


def load_volume_stats():
    # Use the pinned library's endpoint and parser, but fetch only the one
    # resource we need; get_stats() also calls two unrelated legacy endpoints.
    from pytse_client.stats import _get_list_of_processed_stats
    from pytse_client.tse_settings import KEY_STATS_URL

    response = requests.get(KEY_STATS_URL, timeout=8)
    response.raise_for_status()
    ids, rows = _get_list_of_processed_stats(response.text)
    stats = {}
    for index, row in zip(ids, rows):
        pairs = dict(part.split(',', 1) for part in row.split(';') if ',' in part)
        stats[index] = (num(pairs.get('5')), num(pairs.get('6')))
    if not stats:
        raise ValueError('پاسخ آمار رسمی خالی یا نامعتبر است')
    return stats


def average_from_history(h, today, months):
    day = pd.Timestamp(today)
    start = day - pd.DateOffset(months=months)
    # No fallback for newly listed instruments without a full calendar window.
    if h.empty or h['date'].min() > start:
        return None
    series = h.loc[h['date'] >= start, 'volume']
    return num(series.mean()) if not series.empty else None


def signals(s, is5, is6):
    pl, pc, vol = s['last_price'], s['adj_close'], s['volume']
    buy = div(s['buy_vol'], s['buy_count'])
    sell = div(s['sell_vol'], s['sell_count'])
    return (
        s['base_volume'] is not None and s['sta_min'] is not None
        and vol > s['base_volume'] and s['low_price'] == s['sta_min']
        and 100 * (pl - pc) / pl > 1.5 and s['count'] > 20
        and s['buy_count'] is not None and s['sell_count'] is not None
        and s['sell_count'] >= s['buy_count'],
        is5 is not None and is6 is not None and vol > is5 and vol > 2 * is6,
        is6 is not None and vol > 1.5 * is6 and buy is not None and sell is not None
        and buy >= sell and pl >= pc and pl > s['yesterday_price'],
    )


def order_power(buy, sell):
    if buy is None or sell is None:
        return None
    b = buy[0].count if buy else 0
    s = sell[0].count if sell else 0
    if b <= 0 or s <= 0:
        return 'صف خرید' if b > 0 else 'صف فروش' if s > 0 else 'خالی'

    def avg(orders):
        return div(sum(x.volume * x.count for x in orders[:3]), sum(x.volume for x in orders[:3]))

    return rnd(div(avg(buy), avg(sell)), 2)


def rsi(gain, loss):
    return 100 - 100 / (1 + gain / loss) if loss else 100.0 if gain else None


def rsi_pair(h):
    def averages(changes):
        return mean(max(c, 0) for c in changes), mean(max(-c, 0) for c in changes)

    ch = (h['adjClose'] - h['yesterday']).tolist()
    simple = rsi(*averages(ch[:14])) if len(ch) >= 14 else None
    if len(ch) < 20:
        return rnd(simple), None
    seq = ch[:20][::-1]
    g, l = averages(seq[:14])
    # Deliberately preserve the JS loop: index 14 is skipped.
    for c in seq[15:]:
        g, l = (g * 13 + max(c, 0)) / 14, (l * 13 + max(-c, 0)) / 14
    return rnd(simple), rnd(rsi(g, l))


def ema(xs, n):
    if len(xs) < n:
        return []
    out = [mean(xs[:n])]
    for x in xs[n:]:
        out.append(out[-1] + (x - out[-1]) * 2 / (n + 1))
    return out


def macd(xs):
    if len(xs) < 35:
        return None
    short, long = ema(xs, 12), ema(xs, 26)
    line = [a - b for a, b in zip(short[14:], long)]
    signal = ema(line, 9)
    before, last = line[-2] - signal[-2], line[-1] - signal[-1]
    return '🔺 کراس صعودی' if before < 0 <= last else '↔️ خنثی'


def ichimoku(traded):
    if len(traded) < 27:
        return None

    def mid(n, offset):
        h = traded.iloc[offset:offset + n]
        return (h['high'].max() + h['low'].min()) / 2

    return 'کراس' if mid(9, 0) >= mid(26, 0) and mid(9, 1) < mid(26, 1) else 'کراس انجام نشده'


def cci(h):
    if len(h) < 22:
        return None
    points = ((h['high'] + h['adjClose'] + h['low']) / 3).iloc[:22].tolist()[::-1]
    # Preserve the original running-mean deviation (not standard CCI).
    deviation = mean(abs(mean(points[:i + 1]) - x) for i, x in enumerate(points))
    return rnd(div(points[-1] - mean(points), 0.015 * deviation))


def candles(s, h):
    pl, pc, pf, py = (s[k] for k in ('last_price', 'adj_close', 'open_price', 'yesterday_price'))
    low, high = s['low_price'], s['high_price']
    width = s['sta_max'] - s['sta_min'] if None not in (s['sta_max'], s['sta_min']) else 0
    prev = h.iloc[0] if len(h) else None
    if low < pl == pf and pl / pf < 1.005 and pf > pc:
        return 'سنجاقک'
    if prev is not None and pl > pf and prev['close'] < prev['open'] < pl and pf < prev['close']:
        return 'پوشا'
    if width > 0 and pl > pf and (pl - pf) / width > .7 and (high - low) / width > .6:
        return 'مارابوزو'
    if high - low > 3 * (pf - pl) and all((high - p) / (.001 + high - low) > .6 for p in (pl, pf)):
        return 'چکش معکوس'
    if pl > pc and high > low and high == pl and pl > py and pf >= py and pl > low and pl > pf and 1.005 < pl / pf < 1.015 and s['count'] > 1:
        return 'چکش'
    if pl > pf and high > pl > low and py > pc and pl / pf < 1.004 and py > pf:
        return 'صلیب'
    if prev is not None and prev['close'] < prev['open'] < pl < pf < prev['close']:
        return 'انگالفینگ صعودی'
    if prev is not None and prev['close'] > prev['open'] > pl > pf > prev['close']:
        return 'انگالفینگ نزولی'
    return 'معتبر نیست'


def levels(h, pc, pl):
    highs, lows = h['high'].tolist(), h['low'].tolist()
    peaks, bottoms = [], []
    for i in range(6, len(h) - 5):
        if highs[i] > 0 and highs[i] == max(highs[i-5:i+5]):
            peaks.append(highs[i])
        if lows[i] > 0 and lows[i] == min(lows[i-5:i+5]):
            bottoms.append(lows[i])
    overlap = (None, None)
    for i, peak in enumerate(peaks):
        for bottom in bottoms[i + 1:]:
            if abs(peak - bottom) / peak < .01:
                overlap = (peak, bottom)
    low = min((x for x in lows if x != 0), default=None)
    high = max(highs, default=None)
    bottom = min(pc, low) if low is not None else pc
    top = max(pc, high) if high is not None else pc
    span = top - bottom
    fs = [top - x * span for x in (.236, .382, .5, .618, .786)]
    fib = next((f'بین سطوح {a} تا {b} درصد' for u, v, (a, b) in
                zip(fs, fs[1:], [(23, 38), (38, 50), (50, 61), (61, 78)]) if v < pc < u),
               'بین سطوح معتبر نیست') if len(h) else None
    pull = None
    if len(h) >= 60:
        max10, max_rest = max(highs[:10]), max(highs[10:60])
        pull = 'پولبک زده' if max10 > max_rest and max_rest < pl < max10 * .9 else 'پولبک نزده'
    return peaks, bottoms, overlap, low, high, fib, pull


def technical(s, h):
    h = h.head(60)
    pl, pc = s['last_price'], s['adj_close']
    ma = mean(h['adjClose'].iloc[:21]) if len(h) >= 21 else None
    ma_txt = None
    if ma is not None:
        a, b = h['close'].iloc[1:3]
        ma_txt = ('عبور از م.متحرک ↔️' if a >= ma >= b else 'بالای م.متحرک 🔺' if min(a, b) >= ma
                  else 'زیر م.متحرک 🔻' if max(a, b) < ma else 'عبور نزولی از م.متحرک 🔻')
    atr_ratio = None
    if len(h) >= 16:
        hi, lo, cl = (h[k].tolist() for k in ('high', 'low', 'close'))
        tr = [max(hi[i] - lo[i], abs(hi[i] - cl[i+1]), abs(lo[i] - cl[i+1])) for i in range(15)]
        atr_ratio = rnd(div(mean(tr[:14]), mean(tr[1:])), 2)
    bb = None
    if len(h) >= 20:
        prices = h['adjClose'].iloc[:20]
        m, sd = mean(prices), pstdev(prices)
        bb = '🔺 بالای باند' if pl > m + 2 * sd else '🔻 زیر باند' if pl < m - 2 * sd else '↔️ داخل باند'
    simple, smooth = rsi_pair(h)
    traded = h[h['volume'] > 0]
    peaks, bottoms, overlap, low, high, fib, pull = levels(h, pc, s['low_price'])
    return dict(ma=ma_txt, atr=atr_ratio, bb=bb, simple=simple, smooth=smooth,
                cci=cci(h), macd=macd(traded['close'].tolist()[::-1]),
                ichimoku=ichimoku(traded), peaks=peaks, bottoms=bottoms, overlap=overlap,
                floor=low, ceiling=high, fib=fib, pull=pull, candle=candles(s, h))


def report(symbol, s, h, flags, now, full=False):
    pl, pc, py, vol = (s[k] for k in ('last_price', 'adj_close', 'yesterday_price', 'volume'))
    lines = [' | '.join('🚨 ' + label for label, yes in zip(LABELS, flags) if yes) or 'بدون هشدار',
             f'📊 نماد: {symbol}', f'💰 آخرین معامله: {fmt(pl)} ریال | {pc_change(pl, py):+.2f}٪',
             f'💰 قیمت پایانی: {fmt(pc)} ریال | {pc_change(pc, py):+.2f}٪']
    if full:
        t = technical(s, h)
        buy, sell = (div(s[f'{k}_vol'], s[f'{k}_count']) for k in ('buy', 'sell'))
        bh, sh = (float(f'{x * s["value"] / vol / 10_000_000:.2f}') if x is not None else None for x in (buy, sell))
        cash = rnd((s['buy_vol'] - s['sell_vol']) * pl / 10_000_000) if None not in (s['buy_vol'], s['sell_vol']) else None
        money = NA if cash is None else 'بدون جریان خالص' if not cash else (
            ('ورود پول ' if cash > 0 else 'خروج پول ') +
            (f'{fmt(rnd(abs(cash)/1000))} میلیارد تومان' if abs(cash) > 1000 else f'{fmt(abs(cash))} میلیون تومان'))
        stars = ('💚' if t['candle'] == 'سنجاقک' else '') + ('💚' if cash is not None and cash > 0 else '💔' if cash is not None and cash < 0 else '') + ('💚' if t['ma'] == 'بالای م.متحرک 🔺' else '')

        def trend(a, b, digits):
            return rnd(div(h['volume'].iloc[:a].mean(), h['volume'].iloc[:b].mean()), digits) if len(h) >= b else None

        v316, v315, v1040 = trend(3, 16, 2), trend(3, 15, 1), trend(10, 40, 1)
        side = ('خرید' if t['simple'] < 30 else 'فروش' if t['simple'] > 70 else 'احتیاط') if t['simple'] is not None and vol > 10000 else 'بدون سیگنال'
        f = 100 * (s['high_price'] - s['low_price']) / s['low_price']
        low, high = t['floor'], t['ceiling']
        peaks, bottoms = t['peaks'], t['bottoms']
        c = t['cci']
        lines += ['➖➖➖ تابلو ➖➖➖',
                  f'سرانهٔ خرید / فروش (میلیون تومان): {fmt(bh)} / {fmt(sh)}',
                  f'نسبت سرانه: {fmt(rnd(div(bh, sh), 2))} | قدرت خریدار: {fmt(rnd(div(buy, sell), 2))}',
                  f'💵 {money}', f'نسبت حجم ۳/۱۶: {fmt(v316)} | ۳/۱۵: {fmt(v315)} | ۱۰/۴۰: {fmt(v1040)}',
                  f'قدرت صف: {fmt(order_power(s["buy_orders"], s["sell_orders"]))}',
                  '➖➖➖ تکنیکال ➖➖➖', f'RSI: {side} | ساده: {fmt(t["simple"])} | هموار: {fmt(t["smooth"])}',
                  f'نسبت ATR: {fmt(t["atr"])} | قدرمطلق P/E: {fmt(abs(s["p_e_ratio"]) if s["p_e_ratio"] is not None else None)}',
                  f'CCI: {fmt(c)} {"🔺" if c is not None and c > 0 else "🔻" if c is not None else ""}',
                  f'MACD: {fmt(t["macd"])}', f'بولینگر: {fmt(t["bb"])}', f'ایچیموکو: {fmt(t["ichimoku"])}',
                  f'فیبوناچی: {fmt(t["fib"])}', f'پولبک: {fmt(t["pull"])}', f'میانگین متحرک: {fmt(t["ma"])}',
                  f'کندل: {t["candle"]} | نوسان روزانه: {fmt(rnd(f)) + "٪" if f >= 6 else "کمتر از ۶٪"}',
                  f'🏆 امتیاز: {stars or "—"}',
                  f'مقاومت: {"، ".join(map(fmt, peaks)) or NA}', f'حمایت: {"، ".join(map(fmt, bottoms)) or NA}',
                  f'فاصله تا مقاومت / حمایت (ریال): {fmt(peaks[0]-pl if peaks else None)} / {fmt(pl-bottoms[0] if bottoms else None)}',
                  f'مقاومت و حمایت نزدیک: {fmt(t["overlap"][0])} / {fmt(t["overlap"][1])}',
                  f'فاصله از کف: {fmt(rnd(div(100*(pc-low), low)))}٪ ({fmt(low)})' if low else f'فاصله از کف: {NA}',
                  f'فاصله از سقف: {fmt(rnd(100*(high-pc)/pc))}٪ ({fmt(high)})' if high else f'فاصله از سقف: {NA}']
    lines += [f'📅 {now:%Y-%m-%d %H:%M:%S} (تهران)', 'Directed by: Vahid Shamshiry', '@Bourse_intelligent_bot']
    return '\n'.join(lines)


def phase(now, flags):
    t = now.time()
    if t >= time(12, 30):
        return 'full' if all(flags) else None
    if t >= time(9):
        return 'short' if any(flags) else None
    return None


def configured_channels(parser):
    result = []
    for name in SEND_URLS:
        token, dest = os.getenv(f'{name}_BOT_TOKEN'), os.getenv(f'{name}_CHAT_ID')
        if bool(token) != bool(dest):
            parser.error(f'متغیرهای {name}_BOT_TOKEN و {name}_CHAT_ID باید با هم تنظیم شوند.')
        if token and dest:
            result.append((name, token, dest))
    if not result:
        parser.error('برای --send دست‌کم یک پیام‌رسان تنظیم کنید.')
    return result


def send_once(db, day, symbol, kind, channel, message):
    name, token, dest = channel
    key = (day.isoformat(), symbol, kind, name, dest)
    url = SEND_URLS[name].format(token=token)
    with db:
        db.execute('BEGIN IMMEDIATE')
        if db.execute('SELECT 1 FROM sent WHERE day=? AND symbol=? AND kind=? AND channel=? AND dest=?', key).fetchone():
            return False
        try:
            r = requests.post(url, data={'chat_id': dest, 'text': message}, timeout=10)
            r.raise_for_status()
            result = r.json()
            if not isinstance(result, dict) or result.get('ok') not in (True, 'true'):
                raise ValueError('API did not acknowledge the message')
        except (requests.RequestException, ValueError) as exc:
            # Do not print request exceptions: their URL can contain the token.
            raise RuntimeError(f'{name}: تأیید ارسال دریافت نشد ({type(exc).__name__})') from None
        db.execute('INSERT INTO sent VALUES (?, ?, ?, ?, ?)', key)
    return True


def main():
    p = argparse.ArgumentParser(description='تبدیل فیلتر بورس تهران به پایتون')
    p.add_argument('symbols', nargs='+', help='نام یک یا چند نماد')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--send', action='store_true', help='فعال کردن ارسال به پیام‌رسان')
    g.add_argument('--report-all', action='store_true', help='گزارش کاملِ آزمایشی حتی بدون هشدار')
    p.add_argument('--estimate-is', action='store_true', help='تخمین آمار حجم از تاریخچه، فقط اگر آمار رسمی موجود نباشد')
    p.add_argument('--state-db', type=Path, default=Path(__file__).with_name('tsetmc_alerts.sqlite3'))
    a = p.parse_args()
    channels = configured_channels(p) if a.send else []
    if version('pytse-client') != '0.19.1':
        p.error('نسخهٔ موردنیاز: pytse-client==0.19.1')
    import pytse_client as tse

    now = datetime.now(TEHRAN)
    if now.time() < time(9) and not a.report_all:
        print('هنوز در بازهٔ هشدار تهران نیست؛ برای بررسی دستی از --report-all استفاده کنید.')
        return 0
    try:
        stats = load_volume_stats()
    except (requests.RequestException, ValueError) as exc:
        stats = {}
        print(f'آمار رسمی حجم دریافت نشد: {exc}', file=sys.stderr)
    db = sqlite3.connect(a.state_db, timeout=45) if channels else None
    if db is not None:
        with db:
            db.execute('CREATE TABLE IF NOT EXISTS sent (day TEXT, symbol TEXT, kind TEXT, channel TEXT, dest TEXT, PRIMARY KEY(day,symbol,kind,channel,dest))')
    failed = False
    try:
        for raw in dict.fromkeys(a.symbols):
            symbol = raw.strip().translate(str.maketrans('يك', 'یک'))
            try:
                ticker = tse.Ticker(symbol, adjust=False)
                s = load_snapshot(ticker, now)
                h = load_history(ticker.history, now.date())
                refs = list(stats.get(str(ticker.index), (None, None)))
                for i, months in enumerate((3, 12)):
                    if refs[i] is None and a.estimate_is:
                        refs[i] = average_from_history(h, now.date(), months)
                        if refs[i] is not None:
                            print(f'{symbol}: میانگین حجم {months}ماهه از تاریخچه تخمین زده شد.', file=sys.stderr)
                    if refs[i] is None:
                        print(f'{symbol}: میانگین حجم {months}ماهه ناموجود؛ شرط وابسته ارزیابی نمی‌شود.', file=sys.stderr)
                flags = signals(s, *refs)
                kind = phase(now, flags)
                if kind is None and not a.report_all:
                    print(f'{symbol}: شرط ارسال برقرار نیست.')
                    continue
                text = report(symbol, s, h, flags, now, full=(kind == 'full' or a.report_all))
                print(text + '\n')
                for ch in channels:
                    try:
                        sent = send_once(db, now.date(), str(ticker.index), kind, ch, text)
                        print(f'{symbol} / {ch[0]}: ' + ('ارسال شد.' if sent else 'قبلاً ارسال شده است.'))
                    except (RuntimeError, sqlite3.Error) as exc:
                        failed = True
                        print(f'{symbol}: {exc}', file=sys.stderr)
            except Exception as exc:
                failed = True
                print(f'{symbol}: {type(exc).__name__}: {exc}', file=sys.stderr)
    finally:
        if db is not None:
            db.close()
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
