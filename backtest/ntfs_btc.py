"""NTFS buy-signal backtest on Bitcoin.

Rule from the video ("2027년 비트코인, 가장 강력한 매수 신호는?", 3년후 연구소):
  - NTFS = 3-month forward rate 18 months ahead  -  current 3-month T-bill yield
  - NTFS negative for 15 consecutive business days  ->  buy signal
  - Optional filters: core PCE inflation slowing, unemployment stable,
    and Bitcoin in a drawdown ("하락장").

Data (FRED, no API key): DGS3MO, DGS1, DGS2, CBBTCUSD, PCEPILFE, UNRATE.

NTFS approximation
------------------
The Fed's original NTFS (Engstrom & Sharpe, 2018) uses a fitted zero-coupon
curve. FRED only has constant-maturity par yields, so here the 18m and 21m
zero rates are linearly interpolated between the 1y and 2y yields, and the
forward rate between 18m and 21m is
    f = (1.75 * y(1.75) - 1.5 * y(1.5)) / 0.25  =  y1 + 2.25 * (y2 - y1)
It is close in sign and turning points to the Fed series but not identical.

Usage:  python3 backtest/ntfs_btc.py [--data-dir DIR] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import io
import os
import urllib.request

import numpy as np
import pandas as pd

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
SERIES = ["DGS3MO", "DGS1", "DGS2", "CBBTCUSD", "PCEPILFE", "UNRATE"]
STREAK = 15                      # business days NTFS must stay negative
HORIZONS = {"1M": 21, "3M": 63, "6M": 126, "12M": 252}   # trading days (BTC series is daily incl. weekends -> converted below)
MACRO_LAG_MONTHS = 2             # monthly data is usable ~1-2 months after the reference month


def load(series: str, data_dir: str) -> pd.Series:
    path = os.path.join(data_dir, f"{series}.csv")
    if not os.path.exists(path):
        with urllib.request.urlopen(FRED.format(series), timeout=60) as r:
            raw = r.read()
        with open(path, "wb") as f:
            f.write(raw)
    df = pd.read_csv(path)
    df.columns = ["date", series]
    df["date"] = pd.to_datetime(df["date"])
    df[series] = pd.to_numeric(df[series], errors="coerce")
    return df.set_index("date")[series]


def build(data_dir: str) -> tuple[pd.DataFrame, pd.Series]:
    s = {k: load(k, data_dir) for k in SERIES}

    rates = pd.concat([s["DGS3MO"], s["DGS1"], s["DGS2"]], axis=1).dropna()
    fwd = rates["DGS1"] + 2.25 * (rates["DGS2"] - rates["DGS1"])
    ntfs = (fwd - rates["DGS3MO"]).rename("ntfs")

    # streak of consecutive negative business days
    neg = ntfs < 0
    streak = neg.groupby((~neg).cumsum()).cumsum()

    # macro filters, shifted by publication lag, forward-filled to daily
    pce = s["PCEPILFE"].dropna()
    pce_yoy = pce.pct_change(12) * 100
    pce_slowing = (pce_yoy.diff(3) < 0)           # YoY lower than 3 months earlier
    ur = s["UNRATE"].dropna()
    ur_stable = (ur.rolling(3).mean() - ur.rolling(12).min()) < 0.5   # Sahm-style: no recession jump
    macro = pd.concat([pce_yoy.rename("pce_yoy"), pce_slowing.rename("pce_slowing"),
                       ur.rename("unrate"), ur_stable.rename("ur_stable")], axis=1)
    macro.index = macro.index + pd.DateOffset(months=MACRO_LAG_MONTHS)
    macro = macro.reindex(ntfs.index, method="ffill")

    btc = s["CBBTCUSD"].dropna().rename("btc")
    df = pd.concat([ntfs, streak.rename("streak"), macro], axis=1)
    df = df.join(btc, how="left")
    df["btc"] = df["btc"].ffill()
    df = df.dropna(subset=["btc"])
    df["drawdown"] = df["btc"] / df["btc"].cummax() - 1
    return df, btc


def forward_returns(btc: pd.Series, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar-day forward returns on the 7-day-a-week BTC series."""
    cal = {"1M": 30, "3M": 91, "6M": 182, "12M": 365}
    out = {}
    for name, days in cal.items():
        vals = []
        for d in dates:
            p0 = btc.asof(d)
            t = d + pd.Timedelta(days=days)
            vals.append(btc.asof(t) / p0 - 1 if t <= btc.index[-1] else np.nan)
        out[name] = vals
    # max drawdown after entry within 12M
    mdd = []
    for d in dates:
        w = btc.loc[d: d + pd.Timedelta(days=365)]
        mdd.append((w / w.iloc[0]).min() - 1 if len(w) else np.nan)
    out["MDD_12M"] = mdd
    return pd.DataFrame(out, index=dates)


def events(df: pd.DataFrame, mask: pd.Series) -> pd.DatetimeIndex:
    """First day of each NTFS episode on which the signal (incl. filters) is on.
    An episode ends when NTFS turns non-negative; then the signal can re-arm."""
    episode = (df["ntfs"] >= 0).cumsum()
    on = mask & (df["streak"] >= STREAK)
    first = on & ~on.groupby(episode).shift(1, fill_value=False).astype(bool)
    # keep only the first trigger per episode
    first = first & (first.groupby(episode).cumsum() == 1)
    return df.index[first]


def baseline(btc: pd.Series, start) -> pd.Series:
    """Unconditional forward returns from every day since `start`."""
    d = btc.loc[start:].index
    return forward_returns(btc, d[:: 5])     # weekly sampling keeps it fast


def strategy(df: pd.DataFrame, mask: pd.Series, hold_days: int = 365) -> pd.Series:
    """Equity curve: go long on each event, hold `hold_days` calendar days, else cash."""
    ev = events(df, mask)
    pos = pd.Series(0.0, index=df.index)
    for d in ev:
        pos.loc[d: d + pd.Timedelta(days=hold_days)] = 1.0
    ret = df["btc"].pct_change().fillna(0)
    return (1 + ret * pos.shift(1).fillna(0)).cumprod()


def main() -> None:
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--data-dir", default=os.path.join(here, "data"))
    ap.add_argument("--out-dir", default=os.path.join(here, "output"))
    a = ap.parse_args()
    os.makedirs(a.data_dir, exist_ok=True)
    os.makedirs(a.out_dir, exist_ok=True)

    df, btc = build(a.data_dir)
    print(f"Sample: {df.index[0].date()} .. {df.index[-1].date()}  ({len(df)} business days)")
    print(f"Latest NTFS: {df['ntfs'].iloc[-1]:+.2f}%p, negative streak {int(df['streak'].iloc[-1])} days\n")

    true = pd.Series(True, index=df.index)
    variants = {
        "A. NTFS 15d<0 only": true,
        "B. A + BTC drawdown >30%": df["drawdown"] < -0.30,
        "C. A + PCE slowing & UR stable": df["pce_slowing"].astype(bool) & df["ur_stable"].astype(bool),
        "D. B + C (all conditions)": (df["drawdown"] < -0.30) & df["pce_slowing"].astype(bool) & df["ur_stable"].astype(bool),
    }

    base = baseline(btc, df.index[0])
    lines = ["# NTFS buy signal on Bitcoin — backtest\n",
             f"Sample {df.index[0].date()} to {df.index[-1].date()}. Forward returns in %. "
             "Baseline = every week in the sample.\n"]
    lines.append("| Variant | N | 1M | 3M | 6M | 12M | Hit 12M | MDD after entry |")
    lines.append("|---|---|---|---|---|---|---|---|")

    def row(name, fr):
        n = len(fr)
        med = fr[["1M", "3M", "6M", "12M"]].median() * 100
        hit = (fr["12M"].dropna() > 0).mean() * 100 if fr["12M"].notna().any() else np.nan
        return (f"| {name} | {n} | " + " | ".join(f"{v:+.0f}" if pd.notna(v) else "–" for v in med)
                + f" | {hit:.0f}% | {fr['MDD_12M'].median()*100:.0f}% |")

    lines.append(row("Baseline (median)", base))
    detail = []
    for name, m in variants.items():
        ev = events(df, m)
        fr = forward_returns(btc, ev)
        lines.append(row(name, fr))
        detail.append(f"\n## {name}\n")
        detail.append("| Signal date | BTC | NTFS | 1M | 3M | 6M | 12M | MDD 12M |")
        detail.append("|---|---|---|---|---|---|---|---|")
        for d, r in fr.iterrows():
            detail.append(f"| {d.date()} | {df.loc[d, 'btc']:,.0f} | {df.loc[d, 'ntfs']:+.2f} | "
                          + " | ".join(f"{r[k]*100:+.0f}%" if pd.notna(r[k]) else "–" for k in ["1M", "3M", "6M", "12M", "MDD_12M"])
                          + " |")
    report = "\n".join(lines + detail)
    print(report)
    with open(os.path.join(a.out_dir, "report.md"), "w") as f:
        f.write(report + "\n")
    df.to_csv(os.path.join(a.out_dir, "ntfs_daily.csv"))

    # chart
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), sharex=True,
                                        gridspec_kw={"height_ratios": [3, 1.4, 1.6]})
    ax1.semilogy(df.index, df["btc"], color="#333", lw=1)
    colors = {"A": "#2a7de1", "B": "#e1772a", "C": "#2aa876", "D": "#c0392b"}
    for name, m in variants.items():
        ev = events(df, m)
        k = name[0]
        ax1.scatter(ev, df.loc[ev, "btc"] * {"A": 1, "B": 0.8, "C": 0.64, "D": 0.51}[k],
                    marker="^", s=60, color=colors[k], label=name, zorder=3)
    ax1.set_ylabel("BTC (USD, log)")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.set_title("NTFS buy signals on Bitcoin (signal = NTFS < 0 for 15 business days)")
    ax2.plot(df.index, df["ntfs"], color="#2a7de1", lw=1)
    ax2.axhline(0, color="#999", lw=0.8)
    ax2.fill_between(df.index, df["ntfs"], 0, where=df["streak"] >= STREAK, color="#2a7de1", alpha=0.25)
    ax2.set_ylabel("NTFS (%p)")
    eqA = strategy(df, variants["A. NTFS 15d<0 only"])
    eqB = strategy(df, variants["B. A + BTC drawdown >30%"])
    ax3.semilogy(df.index, df["btc"] / df["btc"].iloc[0], color="#333", lw=1, label="Buy & hold")
    ax3.semilogy(eqA.index, eqA, color=colors["A"], lw=1.2, label="A: buy on signal, hold 12M, else cash")
    ax3.semilogy(eqB.index, eqB, color=colors["B"], lw=1.2, label="B: same, with drawdown filter")
    ax3.set_ylabel("Growth of $1 (log)")
    ax3.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "ntfs_btc.png"), dpi=130)

    def stats(eq):
        yrs = (eq.index[-1] - eq.index[0]).days / 365.25
        cagr = eq.iloc[-1] ** (1 / yrs) - 1
        mdd = (eq / eq.cummax() - 1).min()
        return cagr, mdd
    print("\nStrategy (12M hold after each signal, cash otherwise):")
    for nm, eq in [("Buy & hold", df["btc"] / df["btc"].iloc[0]), ("A", eqA), ("B", eqB)]:
        c, m = stats(eq)
        print(f"  {nm:<11} CAGR {c*100:+.1f}%   MaxDD {m*100:.0f}%   final x{eq.iloc[-1]:.1f}")


if __name__ == "__main__":
    main()
