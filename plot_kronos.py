"""Draw XAU/USD 5m candles with the Kronos levels from a forecast_mtf.py run.

    .venv/bin/python forecast_mtf.py --json /tmp/kronos_gold.json
    .venv/bin/python plot_kronos.py --json /tmp/kronos_gold.json --offset -21 --out kronos_chart.png

--offset is added to every price, to convert Yahoo GC=F futures to the spot
price on your broker's chart (spot minus futures, usually about -15 to -25).

Plotted:
- 5m candles from the previous trading day 08:00 UTC to now
- Kronos: 1H median target, 1H P10/P90 stop (by trade direction), 5m entry zone,
  4H median, and the 5m P10-P90 range over its 3-hour horizon
- Chart marks: today's high and low, previous day's high and low (in view)
- London open and the London-New York overlap, times in IST
"""
from __future__ import annotations

import argparse
import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from fetch_xauusd import fetch_yfinance  # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)
IST = "Asia/Kolkata"
# Dark theme, values from the reference palette (dark steps)
SURFACE, GRID = "#191919", "#2a2a2a"
TEXT, TEXT_2 = "#efefef", "#9c9c9c"
UP, DOWN = "#00a888", "#eb6263"
BLUE = "#338ced"          # entry zone
GOOD, CRITICAL = "#0aac23", "#dc3c3d"  # target / stop (always labelled)
VIOLET = "#9887ef"        # 4H median
BAND = "#84b9f3"          # 5m P10-P90 range


def to_ist(ts) -> pd.Timestamp:
    return pd.Timestamp(ts).tz_localize("UTC").tz_convert(IST).tz_localize(None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", required=True, help="output of forecast_mtf.py --json")
    ap.add_argument("--offset", type=float, default=0.0, help="spot minus futures, added to all prices")
    ap.add_argument("--out", default="kronos_chart.png")
    args = ap.parse_args()

    run = json.load(open(args.json))
    r = {x["timeframe"]: x for x in run["results"]}
    off = args.offset
    p = lambda v: v + off  # noqa: E731

    df = fetch_yfinance("5min", 2000)
    last = df["timestamps"].iloc[-1]
    df["day"] = (df["timestamps"] + pd.Timedelta(hours=2)).dt.normalize()
    days = sorted(df["day"].unique())
    today, prev = days[-1], days[-2]
    df = df[(df["day"] == today) | ((df["day"] == prev) & (df["timestamps"] >= prev + pd.Timedelta(hours=8)))]
    df = df.reset_index(drop=True)
    for c in ("open", "high", "low", "close"):
        df[c] = df[c] + off
    df["t"] = df["timestamps"].map(to_ist)

    today_df = df[df["day"] == today]
    prev_df = df[df["day"] == prev]
    prev_name = pd.Timestamp(prev).strftime("%a")

    # x = candle index (gaps skipped, like TradingView); future times continue at 5 minutes per step
    n = len(df)
    t_last = df["t"].iloc[-1]

    def X(t):
        t = pd.Timestamp(t)
        if t > t_last:
            return n - 1 + (t - t_last) / pd.Timedelta(minutes=5)
        return float(df["t"].searchsorted(t))
    h4, h1, m5 = r["4H"], r["1H"], r["5m"]
    aligned = h4["bias"] == h1["bias"] and h4["bias"] != "Neutral"
    long = h4["bias"] == "Bullish"

    # x range: start of data to the end of today's London-NY overlap (17:00 London, about 22:30 IST)
    ov = run["session"]["overlap_ist"].split("-")
    day_ist = to_ist(last).normalize()
    ov_s = day_ist + pd.Timedelta(ov[0] + ":00")
    ov_e = day_ist + pd.Timedelta(ov[1] + ":00")
    lon = day_ist + pd.Timedelta(run["session"]["london_open_ist"] + ":00")
    x0, x1 = -1.0, X(ov_e + pd.Timedelta(minutes=30))

    fig, ax = plt.subplots(figsize=(14, 7.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    # sessions
    ax.axvspan(X(ov_s), X(ov_e), color=TEXT_2, alpha=0.08, lw=0)
    ax.text((X(ov_s) + X(ov_e)) / 2, 1.0, "London-NY overlap", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", color=TEXT_2, fontsize=9)
    ax.axvline(X(lon), color=TEXT_2, lw=1, ls=":")
    ax.text(X(lon), 1.0, "London open", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            color=TEXT_2, fontsize=9)

    # candles
    w = 0.7
    for i, row in enumerate(df.itertuples()):
        col = UP if row.close >= row.open else DOWN
        ax.vlines(i, row.low, row.high, color=col, lw=0.8)
        lo, hi = sorted((row.open, row.close))
        ax.add_patch(Rectangle((i - w / 2, lo), w, max(hi - lo, 0.15), color=col, lw=0))

    # 5m forecast range over its horizon
    f0, f1 = X(to_ist(m5["last_bar_utc"])) + 0.5, X(to_ist(m5["horizon_end_utc"]))
    ax.add_patch(Rectangle((f0, p(m5["p10"])), f1 - f0, m5["p90"] - m5["p10"], color=BAND, alpha=0.18, lw=0))
    ax.hlines(p(m5["median"]), f0, f1, color=BAND, lw=2)
    ax.text(f1, p(m5["p90"]), "  5m forecast (3h)\n  P10-P90", color=TEXT, fontsize=8, va="top")

    xr = x1  # right edge for Kronos labels

    def kline(y, color, label, ls="-", lw=2):
        ax.axhline(y, color=color, lw=lw, ls=ls, alpha=0.9)
        ax.text(xr, y, f" {label}  ${y:,.2f}", color=TEXT, fontsize=9, va="center", ha="left",
                bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=color, lw=1.2))

    kline(p(h4["median"]), VIOLET, "4H median (48h)", ls="--", lw=1.5)
    if aligned:
        tgt = p(h1["median"])
        stop = p(h1["p10"] if long else h1["p90"])
        z_hi, z_lo = (p(m5["p10"]), p(m5["path_low_p10"])) if long else (p(m5["path_high_p90"]), p(m5["p90"]))
        kline(tgt, GOOD, "Target: 1H median")
        kline(stop, CRITICAL, f"Stop: 1H {'P10' if long else 'P90'}")
        ax.axhspan(min(z_lo, z_hi), max(z_lo, z_hi), color=BLUE, alpha=0.35, lw=0)
        ax.text(xr, (z_lo + z_hi) / 2, f" {'Buy' if long else 'Sell'} zone  ${min(z_lo, z_hi):,.0f}-{max(z_lo, z_hi):,.0f}",
                color=TEXT, fontsize=9, va="center", ha="left",
                bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=BLUE, lw=1.2))
        verdict = f"4H and 1H agree: {h4['bias']}"
    else:
        verdict = f"No alignment: 4H {h4['bias']}, 1H {h1['bias']}"

    # chart marks (left edge labels, dashed gray)
    marks = [("Today's high", today_df["high"].max()), ("Today's low", today_df["low"].min()),
             (f"{prev_name} high", prev_df["high"].max()), (f"{prev_name} low", prev_df["low"].min())]
    klines = [p(h4["median"])] + ([tgt, stop] if aligned else [])
    for name, y in marks:
        ax.axhline(y, color=TEXT_2, lw=1, ls=(0, (4, 3)), alpha=0.8)
        above = not any(0 <= k - y < 4 for k in klines)  # keep the label off a Kronos line just above
        ax.text(x0, y, f"{name} ${y:,.2f} ", color=TEXT_2, fontsize=8.5, ha="left",
                va="bottom" if above else "top")

    # last price
    lp = df["close"].iloc[-1]
    ax.annotate(f"${lp:,.2f}", (n - 1, lp), xytext=(8, 0), textcoords="offset points",
                color=TEXT, fontsize=9, va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="#383838", ec="none"))

    # axes
    ax.set_xlim(x0, x1)
    ys = [df["low"].min(), df["high"].max(), p(h4["median"]), p(m5["p10"]), p(m5["p90"])]
    if aligned:
        ys += [tgt, stop]
    pad = (max(ys) - min(ys)) * 0.06
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ticks = pd.date_range(df["t"].iloc[0].ceil("3h"), ov_e, freq="3h")
    ticks = [t for t in ticks if t > t_last or df["t"].isin([t]).any()]
    keep = []
    for t in ticks:  # drop ticks crowded by the weekend jump
        if not keep or X(t) - X(keep[-1]) > 30:
            keep.append(t)
    ax.set_xticks([X(t) for t in keep], [t.strftime("%a %H:%M") for t in keep])
    ax.yaxis.tick_right()
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.grid(color=GRID, lw=0.6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=TEXT_2, labelsize=8.5, length=0)
    ax.set_xlabel("Time (IST)", color=TEXT_2, fontsize=9)

    src = "spot (futures + offset)" if off else "GC=F futures"
    fig.suptitle(f"XAU/USD 5m with Kronos levels  ·  {verdict}", color=TEXT, fontsize=13, x=0.01, ha="left", y=0.985)
    fig.text(0.01, 0.935, f"Forecast run {run['session']['now_ist']}  ·  prices: {src}, offset {off:+.2f}  ·  "
             "Model output, not advice: in backtest Kronos direction calls were not better than chance",
             color=TEXT_2, fontsize=8.5, ha="left")
    fig.subplots_adjust(left=0.01, right=0.86, top=0.88, bottom=0.08)
    fig.savefig(args.out, facecolor=SURFACE)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
