"""Walk-forward backtest of the 4H / 1H Kronos gold forecasts in forecast_mtf.py.

At many past moments it runs the same forecast (same models, lookbacks,
horizons, 30 paths, T=1.0, top_p=0.9) using only candles that had closed by
then, and compares the forecast with what price actually did.

    .venv/bin/python backtest_mtf.py --points 120          # run / resume
    .venv/bin/python backtest_mtf.py --report-only          # just print the report

Results are appended to backtest/results.csv as each point finishes, so the run
can be stopped and resumed. The report goes to stdout and backtest/REPORT.md.

What it measures
- Direction hit rate of each timeframe's bias (Neutral calls excluded),
  against two baselines: "always up" and 24-bar momentum.
- Calibration: how often the real close landed inside P10-P90 (ideal ~80%).
- Median error vs a "no change" forecast.
- The alignment trade from CLAUDE.md, simplified: when 4H and 1H agree,
  enter at the close, target the 1H median, stop at the 1H P10 (long) or
  P90 (short), exit after 24 hours if neither is hit. If one 1H candle touches
  both, the stop is assumed first. No spread, slippage or 5m entry zone.

Data: Yahoo GC=F (1h for up to 730 days, 4h resampled from it). The 5m model is
not backtested: Yahoo keeps only 60 days of 5m candles.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

from fetch_xauusd import fetch_yfinance
from forecast_mtf import SAMPLE_COUNT, TEMPERATURE, TIMEFRAMES, TOP_P, classify_bias, get_predictor

warnings.filterwarnings("ignore", category=DeprecationWarning)

OUT_DIR = "backtest"
RESULTS = os.path.join(OUT_DIR, "results.csv")
REPORT = os.path.join(OUT_DIR, "REPORT.md")
TF = {t.label: t for t in TIMEFRAMES}


def load_history() -> dict[str, pd.DataFrame]:
    return {"1H": fetch_yfinance("1h", 100_000), "4H": fetch_yfinance("4h", 100_000)}


def eval_times(data: dict[str, pd.DataFrame], points: int) -> list[pd.Timestamp]:
    """Evenly spaced 4H bar closes where both timeframes have full lookback and horizon."""
    h4, h1 = data["4H"], data["1H"]
    ends4 = h4["timestamps"] + pd.Timedelta(hours=4)
    ends1 = h1["timestamps"] + pd.Timedelta(hours=1)
    ok = []
    for i4, t in enumerate(ends4):
        if i4 < TF["4H"].lookback - 1 or i4 + TF["4H"].pred_len >= len(h4):
            continue
        i1 = ends1.searchsorted(t, side="right") - 1
        if i1 < TF["1H"].lookback - 1 or i1 + TF["1H"].pred_len >= len(h1):
            continue
        ok.append(t)
    if not ok:
        raise RuntimeError("not enough history for any evaluation point")
    idx = np.unique(np.linspace(0, len(ok) - 1, min(points, len(ok))).round().astype(int))
    return [ok[i] for i in idx]


def forecast_at(label: str, df: pd.DataFrame, t: pd.Timestamp, device: str | None) -> dict:
    tf = TF[label]
    step = pd.Timedelta(hours=4 if label == "4H" else 1)
    i = (df["timestamps"] + step).searchsorted(t, side="right") - 1
    hist = df.iloc[i - tf.lookback + 1: i + 1].reset_index(drop=True)
    fut = df.iloc[i + 1: i + 1 + tf.pred_len].reset_index(drop=True)

    paths = get_predictor(tf.model, device).predict_batch(
        df_list=[hist[["open", "high", "low", "close", "volume"]]] * SAMPLE_COUNT,
        x_timestamp_list=[hist["timestamps"]] * SAMPLE_COUNT,
        y_timestamp_list=[fut["timestamps"]] * SAMPLE_COUNT,
        pred_len=tf.pred_len, T=TEMPERATURE, top_p=TOP_P, sample_count=1, verbose=False,
    )
    final = np.array([p["close"].iloc[-1] for p in paths])
    spot = float(hist["close"].iloc[-1])
    median = float(np.median(final))
    p10, p90 = (float(v) for v in np.percentile(final, [10, 90]))
    _, bias = classify_bias(spot, median, p10, p90)
    momentum = spot - float(df["close"].iloc[max(0, i - 24)])
    return {f"{label}_spot": spot, f"{label}_median": median, f"{label}_p10": p10, f"{label}_p90": p90,
            f"{label}_prob_up": float((final > spot).mean()), f"{label}_bias": bias,
            f"{label}_actual": float(fut["close"].iloc[-1]), f"{label}_momentum": momentum}


def simulate_trade(row: pd.Series, h1: pd.DataFrame) -> dict:
    """Alignment trade on the next 24 1H candles. Returns pnl in $ and in R (risk units)."""
    if row["4H_bias"] != row["1H_bias"] or row["4H_bias"] == "Neutral":
        return {"trade": "", "pnl": np.nan, "r": np.nan, "exit": ""}
    long = row["4H_bias"] == "Bullish"
    entry, target = row["1H_spot"], row["1H_median"]
    stop = row["1H_p10"] if long else row["1H_p90"]
    risk = (entry - stop) if long else (stop - entry)
    if risk <= 0 or (target - entry) * (1 if long else -1) <= 0:
        return {"trade": "skip", "pnl": np.nan, "r": np.nan, "exit": "bad levels"}

    t = pd.Timestamp(row["time"])
    fut = h1[h1["timestamps"] >= t].head(TF["1H"].pred_len)
    exit_px, how = float(fut["close"].iloc[-1]), "time"
    for _, c in fut.iterrows():
        hit_stop = c["low"] <= stop if long else c["high"] >= stop
        hit_tgt = c["high"] >= target if long else c["low"] <= target
        if hit_stop:
            exit_px, how = stop, "stop"
            break
        if hit_tgt:
            exit_px, how = target, "target"
            break
    pnl = (exit_px - entry) if long else (entry - exit_px)
    return {"trade": "long" if long else "short", "pnl": pnl, "r": pnl / risk, "exit": how}


def pct(x: float) -> str:
    return "n/a" if np.isnan(x) else f"{x:.0%}"


def report(df: pd.DataFrame, h1: pd.DataFrame) -> str:
    lines = ["# Kronos gold backtest (walk-forward)", "",
             f"- Points: {len(df)}, from {df['time'].min()} to {df['time'].max()} (UTC)",
             f"- Data: Yahoo GC=F; {SAMPLE_COUNT} paths per forecast, T={TEMPERATURE}, top_p={TOP_P}", "",
             "## Forecast quality", "",
             "| TF | Calls (non-neutral) | Hit rate | Always-up hit rate | Momentum hit rate | P10-P90 coverage | Median error vs no-change |",
             "|---|---|---|---|---|---|---|"]
    for label in ("4H", "1H"):
        spot, actual = df[f"{label}_spot"], df[f"{label}_actual"]
        up = actual > spot
        calls = df[df[f"{label}_bias"] != "Neutral"]
        c_up = calls[f"{label}_actual"] > calls[f"{label}_spot"]
        hit = ((calls[f"{label}_bias"] == "Bullish") == c_up).mean() if len(calls) else np.nan
        mom = ((df[f"{label}_momentum"] > 0) == up).mean()
        cover = ((actual >= df[f"{label}_p10"]) & (actual <= df[f"{label}_p90"])).mean()
        mae_model = (df[f"{label}_median"] - actual).abs().mean()
        mae_naive = (spot - actual).abs().mean()
        lines.append(f"| {label} | {len(calls)} / {len(df)} | {pct(hit)} | {pct(up.mean())} | {pct(mom)} "
                     f"| {pct(cover)} | {mae_model / mae_naive:.2f}x (${mae_model:,.0f} vs ${mae_naive:,.0f}) |")

    trades = pd.DataFrame([simulate_trade(r, h1) for _, r in df.iterrows()])
    taken = trades[trades["trade"].isin(["long", "short"])]
    lines += ["", "## Alignment trade (4H and 1H agree)", ""]
    if taken.empty:
        lines.append("No aligned signals with valid levels in this sample.")
    else:
        wins = (taken["pnl"] > 0).mean()
        lines += [
            f"- Signals: {len(taken)} of {len(df)} points ({(taken['trade'] == 'long').sum()} long, "
            f"{(taken['trade'] == 'short').sum()} short)",
            f"- Win rate: {wins:.0%}",
            f"- Average result: ${taken['pnl'].mean():,.2f} per trade, {taken['r'].mean():+.2f} R",
            f"- Total: ${taken['pnl'].sum():,.2f} per 1 oz, before spread and slippage",
            f"- Exits: {taken['exit'].value_counts().to_dict()}",
        ]
    lines += ["", "Reading it: a hit rate that doesn't clearly beat the baselines, or coverage far from 80%, "
              "means the forecast adds little. Small samples are noisy: treat fewer than ~50 trades as anecdotal.",
              "", "_Backtest of model output, not financial advice._"]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", type=int, default=120, help="evaluation points across the history")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    data = load_history()
    done = pd.read_csv(RESULTS) if os.path.exists(RESULTS) else pd.DataFrame()

    if not args.report_only:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        times = eval_times(data, args.points)
        seen = set(done["time"]) if not done.empty else set()
        todo = [t for t in times if str(t) not in seen]
        print(f"[backtest] {len(times)} points, {len(todo)} to run", file=sys.stderr)
        for n, t in enumerate(todo, 1):
            t0 = time.time()
            row = {"time": str(t)}
            for label in ("4H", "1H"):
                row.update(forecast_at(label, data[label], t, args.device))
            pd.DataFrame([row]).to_csv(RESULTS, mode="a", header=not os.path.exists(RESULTS), index=False)
            print(f"[backtest] {n}/{len(todo)} {t} 4H={row['4H_bias']} 1H={row['1H_bias']} "
                  f"({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
        done = pd.read_csv(RESULTS)

    if done.empty:
        sys.exit("no results yet")
    text = report(done, data["1H"])
    with open(REPORT, "w") as fh:
        fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
