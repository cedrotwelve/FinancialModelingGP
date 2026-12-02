"""Save the emergency copy of the data used by the Streamlit app (data/prices_snapshot.csv).

The app ALWAYS downloads live data from Yahoo Finance first. It reads this copy only if that download
fails (for example when Yahoo rate-limits Streamlit Cloud), and then shows a warning with the save date.
The notebook never uses this file: it always retrieves the data through the API.

Run before the submission, from the repository folder:   python make_snapshot.py
"""
from datetime import date
from pathlib import Path

import backtest_core as core

TICKERS = ["SPY", "EFA", "IEF", "GLD", "^IRX"]          # same assets and risk-free series as the app
DATA_START, END = "2005-01-01", "2025-12-31"
OUT = Path(__file__).parent / "data" / "prices_snapshot.csv"

if __name__ == "__main__":
    raw = core.download_monthly_prices(TICKERS, DATA_START, END)
    raw = raw.join(core.download_cpi(DATA_START, END)[0], how="left")   # US CPI, for results after inflation
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w") as f:
        f.write(f"# Emergency copy of month-end prices (Yahoo Finance, auto_adjust=True) and US CPI (FRED), saved {date.today()}\n")
        raw.to_csv(f)
    print(f"Saved {raw.shape[0]} months x {raw.shape[1]} series "
          f"({raw.index[0]:%Y-%m} to {raw.index[-1]:%Y-%m}) to {OUT}")
