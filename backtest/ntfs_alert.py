"""Weekly NTFS buy-signal check (standalone; needs only pandas).

Signal: NTFS < 0 for 15 consecutive business days (first day the streak hits 15
in the current negative episode). See ntfs_btc.py for the NTFS approximation.

Prints one JSON object:
  data_date      last date with yield data
  ntfs           latest NTFS (%p)
  streak         current consecutive negative business days
  signal_date    date the signal fired in the current episode, or null
  new_signal     true if signal_date is within the last LOOKBACK_DAYS calendar days
  btc            latest Bitcoin price (Coinbase, FRED CBBTCUSD)

Usage: python3 ntfs_alert.py [--lookback-days 10]
"""
from __future__ import annotations

import argparse
import io
import json
import urllib.request
from datetime import date, timedelta

import pandas as pd

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
STREAK = 15


def fred(series: str) -> pd.Series:
    with urllib.request.urlopen(FRED.format(series), timeout=60) as r:
        df = pd.read_csv(io.BytesIO(r.read()))
    df.columns = ["date", series]
    df["date"] = pd.to_datetime(df["date"])
    return pd.to_numeric(df.set_index("date")[series], errors="coerce")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookback-days", type=int, default=10)
    a = ap.parse_args()

    r = pd.concat([fred("DGS3MO"), fred("DGS1"), fred("DGS2")], axis=1, sort=True).dropna()
    ntfs = r["DGS1"] + 2.25 * (r["DGS2"] - r["DGS1"]) - r["DGS3MO"]
    neg = ntfs < 0
    streak = neg.groupby((~neg).cumsum()).cumsum()

    signal_date = None
    if streak.iloc[-1] >= STREAK:
        signal_date = streak.index[len(streak) - int(streak.iloc[-1]) + STREAK - 1].date()
    btc = fred("CBBTCUSD").dropna()

    out = {
        "data_date": str(ntfs.index[-1].date()),
        "ntfs": round(float(ntfs.iloc[-1]), 3),
        "streak": int(streak.iloc[-1]),
        "signal_date": str(signal_date) if signal_date else None,
        "new_signal": bool(signal_date and signal_date >= date.today() - timedelta(days=a.lookback_days)),
        "btc": round(float(btc.iloc[-1]), 2),
        "btc_date": str(btc.index[-1].date()),
    }
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
