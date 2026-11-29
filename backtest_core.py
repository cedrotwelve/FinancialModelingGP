"""Backtest engine of the trend-filtered 4-ETF portfolio (2270 Financial Modeling group assignment).

GENERATED FILE: these functions are the same source as the function cells of the notebook
FM_trend_portfolio.ipynb, so the notebook and the Streamlit app run identical code.
"""
import time
import numpy as np
import pandas as pd
import yfinance as yf
import statsmodels.api as sm

def download_monthly_prices(tickers, start, end, retries=3, pause=5):
    """Daily adjusted closes from Yahoo Finance (auto_adjust=True: split- and dividend-adjusted)
    -> last available close of each calendar month. `end` is INCLUSIVE here
    (yfinance's own `end` argument is exclusive)."""
    tickers = [tickers] if isinstance(tickers, str) else list(tickers)
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    missing = tickers
    for attempt in range(retries):
        try:
            raw = yf.download(tickers, start=start, end=end_excl, interval="1d",
                              auto_adjust=True, progress=False)
            px = raw["Close"]
        except Exception as e:                       # network error / rate limit
            print(f"Download attempt {attempt + 1} failed: {e}")
            px = pd.DataFrame(columns=tickers)
        if isinstance(px, pd.Series):
            px = px.to_frame(name=tickers[0])
        missing = [t for t in tickers if t not in px.columns or px[t].isna().all()]
        if not missing:
            break
        if attempt + 1 < retries:
            print(f"No data for {missing}, retrying in {pause}s ...")
            time.sleep(pause)
    if missing:
        raise RuntimeError(f"Yahoo Finance returned no data for {missing}. "
                           "Re-run the cell (Yahoo rate limits are common).")
    px = px[tickers]
    if px.index.tz is not None:
        px = px.tz_localize(None)
    monthly = px.groupby(px.index.to_period("M")).last()          # last close of each month
    monthly.index = monthly.index.to_timestamp(how="end").normalize()
    monthly.index.name = "date"
    return monthly


def rf_from_irx(irx_pct, periods_per_year=12):
    """^IRX is the 13-week T-bill yield in % p.a. The yield observed at month-end t is the
    (known) return on cash during month t+1, converted to a monthly rate."""
    y = irx_pct.ffill() / 100
    return ((1 + y) ** (1 / periods_per_year) - 1).shift(1).rename("rf")


def download_cpi(start, end, series="CPIAUCSL", retries=3, pause=5, return_filled=False):
    """US consumer price index (FRED, monthly, seasonally adjusted), relabelled at month-end.
    Used only to measure results after inflation; it never enters an investment decision.
    Months missing in FRED (October 2025 had no release, during the US government shutdown) are filled
    by geometric interpolation between the neighbouring months, which splits the inflation evenly."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={start}&coed={end}"
    for attempt in range(retries):
        try:
            cpi = pd.read_csv(url, index_col=0, parse_dates=True).iloc[:, 0]
            break
        except Exception as e:
            if attempt + 1 == retries:
                raise RuntimeError(f"FRED did not return {series}: {e}. Re-run the cell.")
            time.sleep(pause)
    cpi = pd.to_numeric(cpi, errors="coerce").dropna()
    months = pd.period_range(cpi.index[0], cpi.index[-1], freq="M")
    cpi.index = cpi.index.to_period("M")
    cpi = cpi.reindex(months)
    filled = [str(m) for m in cpi.index[cpi.isna()]]
    cpi = np.exp(np.log(cpi).interpolate())                  # geometric interpolation of missing months
    cpi.index = cpi.index.to_timestamp(how="end").normalize()
    cpi.index.name = "date"
    cpi = cpi.rename("CPI")
    return (cpi, filled) if return_filled else cpi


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


def make_fixed_rule(weights):
    """Constant target weights (used for the 60/40 benchmark)."""
    w = pd.Series(weights, dtype=float)
    def rule(prices_hist):
        return w.copy()
    return rule


def make_trend_rule(base_weights, window=10, use_filter=True):
    """Faber (2007)-style trend filter. At each month-end, an asset keeps its base weight if its
    price is above its `window`-month simple moving average; otherwise its weight goes to cash.
    `prices_hist` contains prices up to and including the decision date only."""
    base = pd.Series(base_weights, dtype=float)
    def rule(prices_hist):
        if not use_filter:
            return base.copy()
        p = prices_hist[base.index].iloc[-window:]
        full = (len(p) == window) & p.notna().all()     # require a complete window
        above = p.iloc[-1] > p.mean()                    # month-end price vs moving average
        return base.where(above & full, 0.0)
    return rule


def rebalance_flags(dates, rule):
    """True on the dates where the portfolio is rebalanced (always on the first date)."""
    flags = np.zeros(len(dates), dtype=bool)
    if rule != "BH":
        freq = {"M": "M", "Q": "Q", "A": "Y"}[rule]
        per = np.asarray(dates.to_period(freq))
        flags[:-1] = per[:-1] != per[1:]               # last observation of each period
    flags[0] = True                                    # initial investment
    return pd.Series(flags, index=dates)


def run_backtest(prices, weight_fn, rebalance="M", tc_bps=0.0, rf=None, start=None):
    """Event-driven monthly backtest.
    prices : month-end prices (may include a warm-up period before `start`)
    start  : first month whose return is recorded. The first decision is taken at the last
             month-end before `start`, using data up to that date only.
    rf     : per-period return earned by the cash weight, indexed by return date
    Returns (res, weights): res has gross/net returns, turnover and cost per return date;
    weights are the asset weights HELD during each return period (decided one period earlier)."""
    rets  = prices.pct_change(fill_method=None)
    dates = prices.index
    i0 = 0
    if start is not None:
        i0 = int(dates.searchsorted(pd.Timestamp(start))) - 1
        if i0 < 0:
            raise ValueError("No month-end before `start`: cannot take the first decision.")
    trade_dates = dates[i0:]
    flags = rebalance_flags(trade_dates, rebalance)
    tc    = tc_bps / 10_000
    w     = pd.Series(0.0, index=prices.columns)       # start in cash
    rows, held, warn = [], [], []

    for k in range(len(trade_dates) - 1):
        t, t_next = trade_dates[k], trade_dates[k + 1]
        turnover = 0.0
        if flags.iloc[k]:
            target = weight_fn(prices.loc[:t]).reindex(prices.columns).fillna(0.0)
            turnover = float((target - w).abs().sum())
            w = target

        r = rets.loc[t_next]
        missing = (w != 0) & r.isna()
        if missing.any():                              # held asset without a return: flag it
            warn.append((t_next.strftime("%Y-%m"), list(r.index[missing])))
        r = r.fillna(0.0)

        rf_t = 0.0 if rf is None else rf.get(t_next, np.nan)
        if pd.isna(rf_t):
            warn.append((t_next.strftime("%Y-%m"), "risk-free missing"))
            rf_t = 0.0
        cash_w = 1.0 - float(w.sum())
        gross  = float((w * r).sum() + cash_w * rf_t)
        cost   = turnover * tc                          # paid at the trade, at month-end t
        net    = (1 + gross) * (1 - cost) - 1

        rows.append((t_next, gross, net, turnover, cost))
        held.append(w.rename(t_next))
        w = w * (1 + r) / (1 + gross)                  # weights drift until the next rebalance

    if warn:
        print(f"WARNING: {len(warn)} data issues (returns set to 0):", warn[:5])
    res = pd.DataFrame(rows, columns=["date", "gross", "net", "turnover", "cost"]).set_index("date")
    return res, pd.DataFrame(held)


def run_all(prices, rf, base_weights, bench_weights, ma_window=10, use_filter=True,
            tc_bps=10.0, bench_tc_bps=None, rebalance="M", start=None, ref_weights=None):
    """Runs the strategy, the unfiltered static mix, the benchmark and (optionally) a reference
    portfolio on the same sample. By default all portfolios pay the same trading cost (tc_bps);
    bench_tc_bps sets a different cost for the benchmark and the reference.
    This is the single entry point used by both the notebook and the Streamlit app."""
    if use_filter and start is not None:
        n_hist = int(prices.index.searchsorted(pd.Timestamp(start)))   # month-ends up to the first decision
        if n_hist < ma_window:
            raise ValueError(f"A {ma_window}-month moving average needs {ma_window} month-ends before {start}, "
                             f"but the data have {n_hist}. Start the download earlier or shorten the window.")
    if bench_tc_bps is None:
        bench_tc_bps = tc_bps
    strat, weights = run_backtest(prices, make_trend_rule(base_weights, ma_window, use_filter),
                                  rebalance, tc_bps, rf, start)
    static, _ = run_backtest(prices, make_trend_rule(base_weights, ma_window, False),
                             rebalance, tc_bps, rf, start)
    bench, _ = run_backtest(prices, make_fixed_rule(bench_weights),
                            rebalance, bench_tc_bps, rf, start)
    out = {"strategy": strat, "weights": weights, "static": static,
           "benchmark": bench, "rf": rf.reindex(strat.index)}
    if ref_weights is not None:
        out["reference"], _ = run_backtest(prices, make_fixed_rule(ref_weights),
                                           rebalance, bench_tc_bps, rf, start)
    return out


def perf_stats(r, rf, bench=None, ppy=12):
    """Performance measures of a periodic simple-return series (definitions in the notebook)."""
    ex = r - rf
    wealth = (1 + r).cumprod()
    out = {
        "Avg. return (ann.)":     r.mean() * ppy,
        "CAGR":                   wealth.iloc[-1] ** (ppy / len(r)) - 1,
        "Volatility (ann.)":      r.std() * np.sqrt(ppy),
        "Sharpe ratio (ann.)":    ex.mean() * ppy / (ex.std() * np.sqrt(ppy)),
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
    held = (weights > 0).astype(int)
    rows = []
    for asset in held.columns:
        change = held[asset].diff()
        for when in change.index[change.fillna(0) != 0]:
            decided = prices.index[prices.index.get_loc(when) - 1]
            p, m = prices.loc[decided, asset], sma.loc[decided, asset]
            rows.append({"decided at": decided, "holding month": when, "ETF": asset,
                         "action": "Buy (back above average)" if change[when] > 0 else "Sell (below average)",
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
    """Compounded return of each portfolio in each stress period (periods not fully in the sample are skipped).
    series: dict {name: monthly return series}."""
    df = pd.DataFrame(series)
    months = df.index.to_period("M")
    rows = {}
    for label, (a, b) in periods.items():
        inside = (months >= pd.Period(a, "M")) & (months <= pd.Period(b, "M"))
        if inside.sum() == len(pd.period_range(a, b, freq="M")):
            rows[label] = (1 + df[inside]).prod() - 1
    return pd.DataFrame(rows).T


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


def window_sensitivity(prices, rf, base_weights, bench_weights, windows, tc_bps, rebalance="M", start=None, ppy=12):
    """The strategy with each moving-average window (all portfolios net of tc_bps), plus the unfiltered mix."""
    cols = {}
    for m in list(windows) + [None]:
        o = run_all(prices, rf, base_weights, bench_weights, m or 10, m is not None, tc_bps, tc_bps, rebalance, start)
        st = perf_stats(o["strategy"]["net"], o["rf"], o["benchmark"]["net"], ppy)
        st["Annual turnover"] = o["strategy"]["turnover"].iloc[1:].mean() * ppy
        cols["No filter" if m is None else f"{m} months"] = st
    return pd.DataFrame(cols).loc[ROBUSTNESS_ROWS]


def breakeven_cost(prices, rf, base_weights, bench_weights, ma_window, versus="static", rebalance="M",
                   start=None, hi=300.0, ppy=12):
    """Trading cost in bp (paid by every portfolio) at which the strategy's Sharpe ratio falls to that of the
    static mix (versus="static") or of the benchmark (versus="benchmark"). Found by bisection.
    Returns 0 if the strategy is already behind at 0 bp and None if it is still ahead at `hi` bp."""
    def gap(c):
        o = run_all(prices, rf, base_weights, bench_weights, ma_window, True, c, c, rebalance, start)
        s_ = perf_stats(o["strategy"]["net"], o["rf"], None, ppy)["Sharpe ratio (ann.)"]
        b_ = perf_stats(o[versus]["net"], o["rf"], None, ppy)["Sharpe ratio (ann.)"]
        return s_ - b_
    lo, up = 0.0, float(hi)
    if gap(lo) <= 0:
        return 0.0
    if gap(up) > 0:
        return None
    for _ in range(12):                      # precision: hi / 2**12, about 0.07 bp
        mid = (lo + up) / 2
        lo, up = (mid, up) if gap(mid) > 0 else (lo, mid)
    return (lo + up) / 2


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

