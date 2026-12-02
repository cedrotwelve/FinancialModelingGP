"""Backtest engine of the trend-filtered 4-ETF portfolio (2270 Financial Modeling group assignment).

GENERATED FILE: these functions are the same source as the function cells of the notebook
FM_trend_portfolio.ipynb, so the notebook and the Streamlit app run identical code.
"""
import numpy as np
import pandas as pd
import yfinance as yf
import statsmodels.api as sm

def download_monthly_prices(tickers, start, end):
    """Month-end prices from Yahoo Finance. We download daily adjusted closes (auto_adjust=True: adjusted
    for splits and dividends) and keep the last close of each month. `end` is included."""
    end_excl = pd.Timestamp(end) + pd.Timedelta(days=1)          # yfinance does not include its `end` date
    daily = yf.download(tickers, start=start, end=end_excl, interval="1d",
                        auto_adjust=True, progress=False)["Close"]
    monthly = daily.resample("ME").last()                        # last close of each month
    missing = [t for t in tickers if t not in monthly.columns or monthly[t].isna().all()]
    if missing:
        raise RuntimeError(f"Yahoo Finance returned no data for {missing}. Wait a minute and run the cell again.")
    return monthly[tickers].rename_axis("date")


def rf_from_irx(irx_pct, periods_per_year=12):
    """^IRX is the 13-week T-bill yield in % p.a. The yield observed at month-end t is the
    (known) return on cash during month t+1, converted to a monthly rate."""
    y = irx_pct.ffill() / 100
    return ((1 + y) ** (1 / periods_per_year) - 1).shift(1).rename("rf")


def download_cpi(start, end, series="CPIAUCSL"):
    """US consumer price index (FRED, monthly, seasonally adjusted), dated at month-end.
    Used only to measure results after inflation; it never enters an investment decision.
    Months missing in FRED (October 2025 had no release, during the US government shutdown) are filled
    by geometric interpolation between the neighbouring months, which splits the inflation evenly.
    Returns the CPI series and the list of filled months."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={start}&coed={end}"
    cpi = pd.read_csv(url, index_col=0, parse_dates=True).iloc[:, 0]
    cpi = pd.to_numeric(cpi, errors="coerce")                    # a month without a release becomes NaN
    cpi = cpi.resample("ME").last()                              # dated at month-end, like the prices
    filled = list(cpi.index[cpi.isna()].strftime("%Y-%m"))
    cpi = np.exp(np.log(cpi).interpolate())                      # geometric interpolation of missing months
    return cpi.rename("CPI").rename_axis("date"), filled


def data_fingerprint(prices, irx, cpi, start, window=10):
    """Short code identifying the information that drives the results: every month-end trend signal
    (price above or below its `window`-month average) plus the T-bill yield and CPI at their published precision.
    Yahoo's adjusted prices differ by about one millionth from one download to the next. That noise flips no
    signal and changes no reported number, so it leaves the code unchanged. A revision that flips a signal,
    or a change in the T-bill or CPI series, changes the code."""
    import hashlib
    first = prices.index[prices.index.searchsorted(pd.Timestamp(start)) - 1]
    signals = (prices > prices.rolling(window).mean()).loc[first:].astype(int)
    irx, cpi = irx.reindex(prices.index).rename("IRX"), cpi.reindex(prices.index).rename("CPI")
    text = signals.to_csv() + irx.round(3).to_csv() + cpi.round(3).to_csv()
    return hashlib.sha256(text.encode()).hexdigest()[:10]


def target_weights(prices, base_weights, window=10, use_filter=True):
    """Weights decided at each month-end, using prices up to that month-end only.
    With the filter, an asset keeps its base weight while its price is above its `window`-month simple
    moving average and goes to cash otherwise (Faber, 2007). Without the filter the weights are fixed.
    Whatever is not invested in the assets is held in cash."""
    base = pd.Series(base_weights).reindex(prices.columns).fillna(0.0)
    if not use_filter:
        return pd.DataFrame(1.0, index=prices.index, columns=prices.columns) * base
    above = prices > prices.rolling(window).mean()     # False while the average is not available yet
    return above * base


def backtest(prices, target, rf, tc_bps, start):
    """Vectorized monthly backtest with simple returns (the method of Lecture 4).
    target : weights decided at each month-end (from target_weights)
    rf     : return on cash during each month
    start  : first month with a return; the first decision is taken at the month-end before it
    Returns (res, held): res has the gross and net return, turnover and cost of each month;
    held has the asset weights held during each month."""
    rets = prices.pct_change(fill_method=None)
    held = target.shift(1).loc[start:]               # decided at month-end t, held during month t+1
    rets = rets.loc[start:]
    gross = (held * rets).sum(axis=1) + (1 - held.sum(axis=1)) * rf.reindex(held.index)
    # during each month the weights drift with prices; at month-end we trade back to the new target
    drifted = (held * (1 + rets)).div(1 + gross, axis=0).shift(1).fillna(0.0)   # first month: all in cash
    turnover = (held - drifted).abs().sum(axis=1)
    cost = turnover * tc_bps / 10_000                # paid when trading, so it reduces the money invested
    net = (1 + gross) * (1 - cost) - 1
    res = pd.DataFrame({"gross": gross, "net": net, "turnover": turnover, "cost": cost})
    return res, held


def run_all(prices, rf, base_weights, bench_weights, ma_window=10, use_filter=True, tc_bps=10.0,
            start=None, ref_weights=None):
    """The strategy, the same mix without the filter, the benchmark and (optionally) a reference portfolio,
    on the same sample and net of the same trading cost. Used by both the notebook and the Streamlit app."""
    n_hist = len(prices.loc[:start])                 # month-ends up to the first decision
    if use_filter and n_hist < ma_window:
        raise ValueError(f"A {ma_window}-month moving average needs {ma_window} month-ends before {start}, "
                         f"but the data have {n_hist}. Start the download earlier or shorten the window.")
    strat, weights = backtest(prices, target_weights(prices, base_weights, ma_window, use_filter), rf, tc_bps, start)
    static, _ = backtest(prices, target_weights(prices, base_weights, use_filter=False), rf, tc_bps, start)
    bench, _ = backtest(prices, target_weights(prices, bench_weights, use_filter=False), rf, tc_bps, start)
    out = {"strategy": strat, "weights": weights, "static": static,
           "benchmark": bench, "rf": rf.reindex(strat.index)}
    if ref_weights is not None:
        out["reference"], _ = backtest(prices, target_weights(prices, ref_weights, use_filter=False),
                                       rf, tc_bps, start)
    return out


def sharpe_ratio(r, rf, ppy=12):
    """Annualized Sharpe ratio: average excess return x 12 over volatility of excess returns x sqrt(12)."""
    ex = r - rf
    return ex.mean() * ppy / (ex.std() * np.sqrt(ppy))


def perf_stats(r, rf, bench=None, ppy=12):
    """Performance measures of a monthly simple-return series (definitions in the notebook)."""
    ex = r - rf
    wealth = (1 + r).cumprod()
    out = {
        "Avg. return (ann.)":     r.mean() * ppy,
        "CAGR":                   wealth.iloc[-1] ** (ppy / len(r)) - 1,
        "Volatility (ann.)":      r.std() * np.sqrt(ppy),
        "Sharpe ratio (ann.)":    sharpe_ratio(r, rf, ppy),
        "Max drawdown":           (wealth / wealth.cummax() - 1).min(),
        "Worst 12-month return":  (1 + r).rolling(ppy).apply(np.prod, raw=True).min() - 1,
    }
    if bench is not None:
        bex = bench - rf
        fit = sm.OLS(ex.values, sm.add_constant(bex.values)).fit()
        alpha, beta = fit.params
        sigma_eps = np.sqrt(fit.mse_resid)
        active = r - bench
        out.update({
            "Beta":                     beta,
            "Alpha (ann.)":             alpha * ppy,
            "Alpha t-stat":             fit.tvalues[0],
            "R-squared":                fit.rsquared,
            "Information ratio":        alpha / sigma_eps * np.sqrt(ppy),      # headline: alpha / sigma(eps)
            "Tracking error (ann.)":    active.std() * np.sqrt(ppy),
            "Info. ratio (TE-based)":   active.mean() * ppy / (active.std() * np.sqrt(ppy)),  # for completeness
        })
    return pd.Series(out)


PCT_ROWS = ["Avg. return (ann.)", "CAGR", "Volatility (ann.)", "Max drawdown",
            "Worst 12-month return", "Alpha (ann.)", "Tracking error (ann.)",
            "Annual turnover", "Avg. cash weight", "Cost drag (ann.)"]

def format_table(t, pct_rows=PCT_ROWS):
    """Percentages for return-type rows, 2 decimals for ratios."""
    f = t.copy().astype(object)
    for row in t.index:
        f.loc[row] = [("" if pd.isna(v) else (f"{v:.2%}" if row in pct_rows else f"{v:.2f}"))
                      for v in t.loc[row]]
    return f


def cum_index(r, start_date):
    """Cumulative value of 1 invested at start_date (the series starts at exactly 1)."""
    return pd.concat([pd.Series([1.0], index=[start_date]), (1 + r).cumprod()])


def calendar_returns(r):
    """Compounded return per calendar year."""
    return (1 + r).groupby(r.index.year).prod() - 1


def trade_log(weights, prices, window):
    """Every switch of the trend filter: an ETF moved to T-bills (sell) or back into the portfolio (buy).
    The decision is taken at the month-end before the holding month, using that month-end's price and
    moving average. The initial purchase is not listed."""
    sma = prices.rolling(window).mean()
    change = (weights > 0).astype(int).diff()          # +1: back into the ETF, -1: moved to T-bills
    rows = []
    for asset in change.columns:
        for when in change.index[change[asset].fillna(0) != 0]:
            decided = when - pd.offsets.MonthEnd(1)    # the month-end before the holding month
            p, m = prices.loc[decided, asset], sma.loc[decided, asset]
            rows.append({"decided at": decided, "holding month": when, "ETF": asset,
                         "action": "Buy (back above average)" if change.loc[when, asset] > 0 else "Sell (below average)",
                         "price": p, "moving average": m, "price vs average": p / m - 1})
    cols = ["decided at", "holding month", "ETF", "action", "price", "moving average", "price vs average"]
    return pd.DataFrame(rows, columns=cols).sort_values(["decided at", "ETF"]).reset_index(drop=True)


def signal_table(prices, weights, window, decided):
    """What the rule saw at month-end `decided` and what happened in the following month."""
    sma = prices.rolling(window).mean()
    i = prices.index.get_loc(decided)
    nxt = prices.index[i + 1]
    held = weights.loc[nxt] if nxt in weights.index else pd.Series(np.nan, index=prices.columns)
    return pd.DataFrame({
        "price": prices.loc[decided], "moving average": sma.loc[decided],
        "price vs average": prices.loc[decided] / sma.loc[decided] - 1,
        "signal": np.where(prices.loc[decided] > sma.loc[decided], "above: hold", "below: T-bills"),
        "weight next month": held, "ETF return next month": prices.loc[nxt] / prices.loc[decided] - 1,
    })


def near_threshold(prices, window, start, band=0.005):
    """Number of decisions (ETF x month-end) in which the price was within `band` of its moving average.
    These signals can flip after small revisions of Yahoo's adjusted prices."""
    gap = (prices / prices.rolling(window).mean() - 1)
    first = prices.index[prices.index.searchsorted(pd.Timestamp(start)) - 1]
    gap = gap.loc[first:].iloc[:-1]                      # decision dates only
    return int((gap.abs() < band).sum().sum()), int(gap.notna().sum().sum())


STRESS_PERIODS = {   # (first, last) month of returns, both included
    "Global financial crisis (Nov 2007 - Feb 2009)": ("2007-11", "2009-02"),
    "Rebound after the crisis (Mar 2009 - Dec 2009)": ("2009-03", "2009-12"),
    "Euro debt crisis (May 2011 - Sep 2011)": ("2011-05", "2011-09"),
    "Equity sell-off (Oct 2018 - Dec 2018)": ("2018-10", "2018-12"),
    "Covid crash (Feb 2020 - Mar 2020)": ("2020-02", "2020-03"),
    "Covid rebound (Apr 2020 - Dec 2020)": ("2020-04", "2020-12"),
    "Inflation and rate shock (Jan 2022 - Dec 2022)": ("2022-01", "2022-12"),
}


def stress_returns(series, periods=STRESS_PERIODS):
    """Compounded return of each portfolio in each stress period. series: dict {name: monthly returns}."""
    df = pd.DataFrame(series)
    return pd.DataFrame({label: (1 + df.loc[a:b]).prod() - 1 for label, (a, b) in periods.items()}).T


def relative_stats(r, rf, others, ppy=12):
    """The strategy against each other portfolio: OLS alpha/beta on excess returns, correlation,
    tracking error and information ratios. others: dict {name: monthly return series}."""
    out = {}
    for name, b in others.items():
        st = perf_stats(r, rf, b, ppy)
        out[f"vs {name}"] = {"Alpha (ann.)": st["Alpha (ann.)"], "Alpha t-stat": st["Alpha t-stat"],
                             "Beta": st["Beta"], "Correlation": r.corr(b),
                             "Tracking error (ann.)": st["Tracking error (ann.)"],
                             "Information ratio": st["Information ratio"],
                             "Info. ratio (TE-based)": st["Info. ratio (TE-based)"]}
    return pd.DataFrame(out)


ROBUSTNESS_ROWS = ["Avg. return (ann.)", "Volatility (ann.)", "Sharpe ratio (ann.)", "Max drawdown",
                   "Worst 12-month return", "Alpha (ann.)", "Information ratio", "Annual turnover"]


def window_sensitivity(prices, rf, base_weights, bench_weights, windows, tc_bps, start=None, ppy=12):
    """The strategy with each moving-average window (all portfolios net of tc_bps), plus the unfiltered mix."""
    cols = {}
    for m in windows:
        o = run_all(prices, rf, base_weights, bench_weights, m, True, tc_bps, start)
        cols[f"{m} months"] = perf_stats(o["strategy"]["net"], o["rf"], o["benchmark"]["net"], ppy)
        cols[f"{m} months"]["Annual turnover"] = o["strategy"]["turnover"].iloc[1:].mean() * ppy
    cols["No filter"] = perf_stats(o["static"]["net"], o["rf"], o["benchmark"]["net"], ppy)
    cols["No filter"]["Annual turnover"] = o["static"]["turnover"].iloc[1:].mean() * ppy
    return pd.DataFrame(cols).loc[ROBUSTNESS_ROWS]


def breakeven_cost(prices, rf, base_weights, bench_weights, ma_window, versus="static", start=None,
                   max_bps=300, ppy=12):
    """Trading cost in bp (paid by every portfolio) at which the strategy's Sharpe ratio falls to that of the
    static mix (versus="static") or of the benchmark (versus="benchmark").
    As in Lecture 4, we try costs of 0, 1, 2, ... bp; between the last cost at which the strategy is still
    ahead and the first at which it is not, we interpolate linearly.
    Returns 0 if the strategy is behind already at 0 bp and None if it is still ahead at `max_bps`."""
    previous = None
    for c in range(max_bps + 1):
        o = run_all(prices, rf, base_weights, bench_weights, ma_window, True, c, start)
        gap = sharpe_ratio(o["strategy"]["net"], o["rf"], ppy) - sharpe_ratio(o[versus]["net"], o["rf"], ppy)
        if gap <= 0:
            return 0.0 if previous is None else (c - 1) + previous / (previous - gap)
        previous = gap
    return None


def inflation_stats(series, inflation, ppy=12):
    """Results after inflation. series: dict {name: monthly returns}; inflation: monthly CPI change."""
    infl = inflation.reindex(next(iter(series.values())).index)
    years = len(infl) / ppy
    cpi_growth = (1 + infl).prod()
    out = {}
    for name, r in series.items():
        real = (1 + r) / (1 + infl) - 1
        cal_real = (1 + real).groupby(real.index.year).prod() - 1
        out[name] = {"CAGR": (1 + r).prod() ** (1 / years) - 1,
                     "Inflation (CAGR)": cpi_growth ** (1 / years) - 1,
                     "Real CAGR": (1 + real).prod() ** (1 / years) - 1,
                     "Real value of 1": (1 + real).prod(),
                     "Years beating inflation": (cal_real > 0).mean(),
                     "Worst real 12-month return": (1 + real).rolling(ppy).apply(np.prod, raw=True).min() - 1}
    return pd.DataFrame(out)


def rolling_annualized(r, months, ppy=12):
    """Annualized return over every window of `months` consecutive months (overlapping, monthly step)."""
    return (1 + r).rolling(months).apply(np.prod, raw=True).dropna() ** (ppy / months) - 1


def horizon_stats(series, inflation, years=(5, 10), ppy=12):
    """Outcomes over the client's horizon: every window of 5 or 10 years in the sample (overlapping)."""
    infl = inflation.reindex(next(iter(series.values())).index)
    out = {}
    for y in years:
        m = y * ppy
        for name, r in series.items():
            nominal = rolling_annualized(r, m, ppy)
            real = rolling_annualized((1 + r) / (1 + infl) - 1, m, ppy)
            out[(f"{y}-year windows", name)] = {
                "Number of windows": len(nominal), "Worst (ann.)": nominal.min(), "Median (ann.)": nominal.median(),
                "Best (ann.)": nominal.max(), "Share with a loss": (nominal < 0).mean(),
                "Share below inflation": (real < 0).mean(), "Worst real (ann.)": real.min()}
    return pd.DataFrame(out)

