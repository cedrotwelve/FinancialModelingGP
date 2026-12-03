"""Streamlit app for the trend-filtered 4-ETF portfolio (2270 Financial Modeling group assignment).

All calculations come from backtest_core.py, which contains the same functions as the notebook
FM_trend_portfolio.ipynb. With the prospectus settings the app reproduces the notebook's numbers.
Run locally with:  streamlit run streamlit_app.py
"""
import hashlib
import importlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backtest_core as core

# Streamlit Cloud keeps imported modules in memory across code updates: reload the engine so the app
# always runs the backtest_core.py currently in the repository.
core = importlib.reload(core)
with open(core.__file__, "rb") as _f:
    CORE_VERSION = hashlib.md5(_f.read()).hexdigest()       # cached results are dropped if the engine changes

# ---- Fixed assumptions: identical to Section 1 of the notebook -------------------
BASE_WEIGHTS  = {"SPY": 0.25, "EFA": 0.25, "IEF": 0.25, "GLD": 0.25}
BENCH_WEIGHTS = {"SPY": 0.60, "IEF": 0.40}   # benchmark: alpha, beta, information ratio
REF_WEIGHTS   = {"SPY": 1.00}                # reference only: US equities alone
RF_TICKER     = "^IRX"
DATA_START, START, END = "2005-01-01", "2006-01-01", "2025-12-31"
PERIODS_PER_YEAR = 12
CLIENT_PAIN_DD = 0.20              # the client would sell in panic after a ~20% fall (prospectus)
PROSPECTUS = {"use_filter": True, "ma_window": 10, "tc_bps": 10}   # settings used in the prospectus

STRATEGY_NAME  = "Trend-filtered 4-ETF"
STATIC_NAME    = "Static 25% mix (no filter)"
BENCHMARK_NAME = "60/40 SPY/IEF"
REF_NAME       = "S&P 500 (SPY)"
PROSPECTUS_NAME = "Strategy, prospectus settings"
COLORS = {STRATEGY_NAME: "#E42313", STATIC_NAME: "#009BD0", BENCHMARK_NAME: "#033F85", REF_NAME: "#8A94A0"}
DASH   = {REF_NAME: "dot"}
ASSET_COLORS = {"SPY": "#541C65", "EFA": "#A58BC2", "IEF": "#2E7D6B", "GLD": "#C9A227"}
ASSET_LABELS = {"SPY": "SPY · US equities", "EFA": "EFA · developed ex-US equities",
                "IEF": "IEF · 7–10y US Treasuries", "GLD": "GLD · gold"}
GITHUB_URL = "https://github.com/cedrotwelve/FinancialModelingGP"
COLAB_URL = ("https://colab.research.google.com/github/cedrotwelve/FinancialModelingGP/blob/main/"
             "FM_trend_portfolio.ipynb")

st.set_page_config(page_title="Trend-filtered ETF portfolio", page_icon="📈", layout="wide")


# ---- Data and calculations (cached) ---------------------------------------------
SNAPSHOT = Path(__file__).parent / "data" / "prices_snapshot.csv"   # emergency copy, see make_snapshot.py


@st.cache_data(ttl=24 * 3600, show_spinner="Downloading monthly prices from Yahoo Finance ...")
def load_live():
    for attempt in range(3):                       # Yahoo often rate-limits cloud servers: try three times
        try:
            raw = core.download_monthly_prices(list(BASE_WEIGHTS) + [RF_TICKER], DATA_START, END)
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5)
    raw = raw.join(core.download_cpi(DATA_START, END)[0], how="left")      # US CPI from FRED
    return raw, pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")


def load_data():
    """Live Yahoo Finance data. Only if that download fails, the emergency copy saved in the repository.
    Failures are not cached, so the app goes back to live data as soon as Yahoo answers again."""
    try:
        raw, when = load_live()
        source = "live"
    except Exception as live_error:
        if not SNAPSHOT.exists():
            raise live_error
        raw = pd.read_csv(SNAPSHOT, index_col=0, parse_dates=True, comment="#")
        with open(SNAPSHOT) as f:
            when = f.readline().split("saved")[-1].strip()
        source = "snapshot"
    fingerprint = core.data_fingerprint(raw[list(BASE_WEIGHTS)], raw[RF_TICKER], raw["CPI"], START,
                                        PROSPECTUS["ma_window"])
    # the source string includes the fingerprint, so cached results are recomputed if the data change
    return (raw[list(BASE_WEIGHTS)], core.rf_from_irx(raw[RF_TICKER], PERIODS_PER_YEAR),
            raw["CPI"].pct_change(), f"{source} {fingerprint} {when}")


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def compute(ma_window, use_filter, tc_bps, core_version, data_source):
    prices, rf_ret, _, _ = load_data()
    return core.run_all(prices, rf_ret, BASE_WEIGHTS, BENCH_WEIGHTS, ma_window, use_filter,
                        tc_bps, START, ref_weights=REF_WEIGHTS)   # same costs for all portfolios


@st.cache_data(ttl=24 * 3600, show_spinner="Running the backtest for every moving-average window ...")
def robustness(tc_bps, core_version, data_source):
    prices, rf_ret, _, _ = load_data()
    return core.window_sensitivity(prices, rf_ret, BASE_WEIGHTS, BENCH_WEIGHTS, range(2, 13), tc_bps,
                                   START, PERIODS_PER_YEAR)


@st.cache_data(ttl=24 * 3600, show_spinner="Finding the breakeven trading cost ...")
def breakevens(ma_window, core_version, data_source):
    prices, rf_ret, _, _ = load_data()
    return tuple(core.breakeven_cost(prices, rf_ret, BASE_WEIGHTS, BENCH_WEIGHTS, ma_window, v, START)
                 for v in ("static", "benchmark"))


def series_of(out):
    return {STRATEGY_NAME: out["strategy"]["net"], STATIC_NAME: out["static"]["net"],
            BENCHMARK_NAME: out["benchmark"]["net"], REF_NAME: out["reference"]["net"]}


def stats_of(out):
    s, rf = series_of(out), out["rf"]
    bench = s[BENCHMARK_NAME]
    t = pd.DataFrame({
        STRATEGY_NAME:  core.perf_stats(s[STRATEGY_NAME], rf, bench, PERIODS_PER_YEAR),
        STATIC_NAME:    core.perf_stats(s[STATIC_NAME],   rf, bench, PERIODS_PER_YEAR),
        BENCHMARK_NAME: core.perf_stats(bench,            rf, None,  PERIODS_PER_YEAR),
        REF_NAME:       core.perf_stats(s[REF_NAME],      rf, None,  PERIODS_PER_YEAR),
    })
    return t.reindex(core.perf_stats(s[STRATEGY_NAME], rf, bench, PERIODS_PER_YEAR).index)


# ---- Sidebar: the assumptions the user can change ------------------------------
for k, v in PROSPECTUS.items():
    st.session_state.setdefault(k, v)

def reset_to_prospectus():
    st.session_state.update(PROSPECTUS)

st.sidebar.markdown("**2270 Financial Modeling**")
st.sidebar.caption("Nova SBE · Group BZ")
st.sidebar.divider()
st.sidebar.header("Assumptions")
st.sidebar.toggle("Trend filter on", key="use_filter",
                  help="Off = hold the static 25% mix, rebalanced monthly.")
st.sidebar.slider("Moving-average window (months)", 2, 12, key="ma_window",
                  disabled=not st.session_state.use_filter,
                  help="An ETF priced below its moving average at month-end is held in T-bills next month. "
                       "Maximum 12: prices start in 2005.")
st.sidebar.slider("Transaction cost (bp per unit of turnover)", 0, 100, step=5, key="tc_bps",
                  help="Applied to every portfolio: the strategy, the static mix, the 60/40 benchmark and the S&P 500.")
use_filter, ma_window, tc_bps = st.session_state.use_filter, st.session_state.ma_window, st.session_state.tc_bps
is_default = (use_filter, ma_window, tc_bps) == tuple(PROSPECTUS.values())
st.sidebar.button("↺ Reset to prospectus settings", on_click=reset_to_prospectus,
                  disabled=is_default, width="stretch")
st.sidebar.caption("✅ Prospectus settings: the numbers match the prospectus and the notebook." if is_default
                   else "Prospectus settings: filter on, 10-month window, 10 bp. They are shown as a dashed "
                        "line in the charts for comparison.")
st.sidebar.divider()
st.sidebar.markdown("**Who is this for?**  \nA cautious retail investor aged 50–60, saving for retirement over "
                    "5–10 years, who wants to beat inflation but would sell in panic after a 20% fall.")

# ---- Header --------------------------------------------------------------------
st.title("Trend-filtered multi-asset ETF portfolio")
st.markdown("25% each in US equities, developed ex-US equities, US Treasuries and gold, "
            "with a simple trend filter that moves an ETF to T-bills when its price falls below its "
            "moving average. Monthly backtest, January 2006 – December 2025.")

try:
    prices, rf_ret, inflation, data_source = load_data()
    out = compute(ma_window, use_filter, tc_bps, CORE_VERSION, data_source)
    out_p = compute(PROSPECTUS["ma_window"], PROSPECTUS["use_filter"], PROSPECTUS["tc_bps"], CORE_VERSION,
                    data_source)
except Exception as e:
    st.error(f"Could not download data from Yahoo Finance: {e}")
    if st.button("Try again", type="primary"):
        load_live.clear()
        st.rerun()
    st.stop()
data_kind, data_fp, data_when = data_source.split(" ", 2)
if data_kind != "live":
    st.warning(f"Yahoo Finance or FRED is not responding right now, so this page uses the emergency copy of the same "
               f"data saved on {data_when} (see data/prices_snapshot.csv in the repository). "
               "Reload the page later for live data. The notebook always downloads live data.", icon="⚠️")

series, stats = series_of(out), stats_of(out)
stats_p = stats_of(out_p)
strat = series[STRATEGY_NAME]
start_date = prices.index[prices.index.get_loc(strat.index[0]) - 1]
cum = pd.DataFrame({k: core.cum_index(v, start_date) for k, v in series.items()})
cum_p = core.cum_index(out_p["strategy"]["net"], start_date)
cal = pd.DataFrame({k: core.calendar_returns(v) for k, v in series.items()})
cash_w = 1 - out["weights"].sum(axis=1)

# ---- In plain words (updates with the settings) ----------------------------------
infl_tab = core.inflation_stats(series, inflation, PERIODS_PER_YEAR)
s, b, r = stats[STRATEGY_NAME], stats[BENCHMARK_NAME], stats[REF_NAME]
setting_txt = (f"trend filter on, {ma_window}-month window" if use_filter else "trend filter off") + f", {tc_bps} bp costs"
mdd = -s["Max drawdown"]
position = ("well within" if mdd < CLIENT_PAIN_DD / 2 else "within" if mdd < CLIENT_PAIN_DD else "beyond")
worst_year = cal[STRATEGY_NAME].idxmin()
cash_txt = (f"On average {cash_w.mean():.0%} of the portfolio was held in T-bills." if use_filter
            else "Without the filter the portfolio is always fully invested.")
with st.container(border=True):          # "\\$" keeps the dollar sign literal (no LaTeX) in Streamlit markdown
    st.markdown(f"""
**In plain words** ({setting_txt}): \\$1 invested at the end of {start_date:%B %Y}
grew to **\\${cum[STRATEGY_NAME].iloc[-1]:.2f}** by {strat.index[-1]:%B %Y}, compared with
\\${cum[BENCHMARK_NAME].iloc[-1]:.2f} for the 60/40 and \\${cum[REF_NAME].iloc[-1]:.2f} for the S&P 500.
The largest fall from a previous peak was **{s['Max drawdown']:.0%}**, {position} the client's
{CLIENT_PAIN_DD:.0%} pain threshold (60/40: {b['Max drawdown']:.0%}; S&P 500: {r['Max drawdown']:.0%}).
The worst calendar year was {worst_year} ({cal.loc[worst_year, STRATEGY_NAME]:.1%}). {cash_txt}
After US inflation, the strategy grew by **{infl_tab.loc["Real CAGR", STRATEGY_NAME]:.1%} a year** (60/40: {infl_tab.loc["Real CAGR", BENCHMARK_NAME]:.1%}) and beat inflation in {infl_tab.loc["Years beating inflation", STRATEGY_NAME]:.0%} of calendar years.
""")

# ---- Headline numbers ----------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("CAGR", f"{s['CAGR']:.2%}", f"{s['CAGR'] - b['CAGR']:+.2%} vs 60/40", border=True)
c2.metric("Volatility (ann.)", f"{s['Volatility (ann.)']:.2%}",
          f"{s['Volatility (ann.)'] - b['Volatility (ann.)']:+.2%} vs 60/40", delta_color="inverse", border=True)
c3.metric("Sharpe ratio", f"{s['Sharpe ratio (ann.)']:.2f}",
          f"{s['Sharpe ratio (ann.)'] - b['Sharpe ratio (ann.)']:+.2f} vs 60/40", border=True)
c4.metric("Max drawdown", f"{s['Max drawdown']:.1%}",
          f"{s['Max drawdown'] - b['Max drawdown']:+.1%} vs 60/40", border=True)
if not is_default:
    p = stats_p[STRATEGY_NAME]
    st.caption(f"With the prospectus settings: CAGR {p['CAGR']:.2%} · volatility {p['Volatility (ann.)']:.2%} · "
               f"Sharpe {p['Sharpe ratio (ann.)']:.2f} · max drawdown {p['Max drawdown']:.1%}")


# ---- Charts --------------------------------------------------------------------
def base_layout(fig, title, height=440, pct=False, **kw):
    fig.update_layout(title=title, height=height, hovermode="x unified", template="plotly_white",
                      legend=dict(orientation="h", y=-0.14, x=0), margin=dict(l=10, r=10, t=50, b=10), **kw)
    if pct:
        fig.update_yaxes(tickformat=".0%")
    return fig


LABEL_BG = "rgba(255,255,255,0.85)"   # white background: line labels stay readable over lines and bars


def add_prospectus_line(fig, y):
    if not is_default:
        fig.add_trace(go.Scatter(x=y.index, y=y, name=PROSPECTUS_NAME,
                                 line=dict(color="#F4A39B", width=1.6, dash="dash")))


tab1, tab2, tab8, tab10, tab9, tab3, tab6, tab7, tab4, tab5 = st.tabs(
    ["Performance", "Drawdowns", "Stress tests", "Client goals", "Robustness", "How it works", "Month by month",
     "Trade log", "Allocation", "Calendar years"])

with tab1:
    fig = go.Figure()
    for k in cum:
        fig.add_trace(go.Scatter(x=cum.index, y=cum[k], name=k,
                                 line=dict(color=COLORS[k], dash=DASH.get(k, "solid"),
                                           width=3 if k == STRATEGY_NAME else 1.8)))
    add_prospectus_line(fig, cum_p)
    fig.add_hline(y=1, line=dict(color="#D9D9D9", width=1))
    st.plotly_chart(base_layout(fig, f"Value of $1 invested at the end of {start_date:%b %Y}"), width="stretch")

with tab2:
    dd = cum / cum.cummax() - 1
    fig = go.Figure()
    for k in dd:
        fig.add_trace(go.Scatter(x=dd.index, y=dd[k], name=k,
                                 line=dict(color=COLORS[k], dash=DASH.get(k, "solid"),
                                           width=2.6 if k == STRATEGY_NAME else 1.5)))
    add_prospectus_line(fig, cum_p / cum_p.cummax() - 1)
    fig.add_hline(y=-CLIENT_PAIN_DD, line=dict(color="#111111", dash="dash"),
                  annotation_text=f"client's pain threshold (-{CLIENT_PAIN_DD:.0%})",
                  annotation_position="bottom right", annotation_bgcolor=LABEL_BG)
    st.plotly_chart(base_layout(fig, "Fall from the previous peak (drawdown)", pct=True), width="stretch")

with tab3:
    st.markdown("**The rule in three steps**  \n"
                f"1. At every month-end, compare each ETF's price with its average price over the last "
                f"**{ma_window} months**.  \n"
                "2. Above the average → keep its 25%. Below the average → move that 25% to T-bills.  \n"
                "3. Apply the decision to the next month only, then repeat. Only past prices are used.")
    asset = st.selectbox("Choose an ETF", list(BASE_WEIGHTS), format_func=lambda a: ASSET_LABELS[a])
    px_a = prices[asset]
    ma_a = px_a.rolling(ma_window).mean()
    view = slice(start_date, None)
    fig = go.Figure()
    if use_filter:
        held = out["weights"][asset] > 0
        left = held.index - pd.offsets.MonthEnd(1)                 # each holding month runs (left, date]
        run_start = None
        for i, h in enumerate(held.values):
            if not h and run_start is None:
                run_start = left[i]
            if h and run_start is not None:
                fig.add_vrect(x0=run_start, x1=left[i], fillcolor="#9E9E9E", opacity=0.12, line_width=0)
                run_start = None
        if run_start is not None:
            fig.add_vrect(x0=run_start, x1=held.index[-1], fillcolor="#9E9E9E", opacity=0.12, line_width=0)
    fig.add_trace(go.Scatter(x=px_a.loc[view].index, y=px_a.loc[view], name=f"{asset} month-end price",
                             line=dict(color=ASSET_COLORS[asset], width=2.4)))
    fig.add_trace(go.Scatter(x=ma_a.loc[view].index, y=ma_a.loc[view], name=f"{ma_window}-month moving average",
                             line=dict(color="#7A7A7A", width=1.5, dash="dash")))
    if use_filter:                                                  # legend entry for the shaded months
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Month held in T-bills",
                                 marker=dict(symbol="square", size=12, color="rgba(158,158,158,0.35)")))
    fig.update_xaxes(type="date")
    lo, hi = px_a.loc[view].min(), px_a.loc[view].max()
    ticks = [m * 10 ** e for e in range(-1, 5) for m in (1, 1.5, 2, 3, 5, 7)]
    fig.update_yaxes(tickvals=[t for t in ticks if lo * 0.9 <= t <= hi * 1.1], tickformat=",.0f")
    st.plotly_chart(base_layout(fig, f"{ASSET_LABELS[asset]}: price, moving average and months in T-bills",
                                yaxis_type="log", yaxis_title="Adjusted price (log scale)"), width="stretch")
    if use_filter:
        switches = int(held.astype(int).diff().abs().iloc[1:].sum())
        st.caption(f"{asset} was held in {held.mean():.0%} of the months, with {switches} switches in or out "
                   f"({switches / (len(held) / PERIODS_PER_YEAR):.1f} per year). Each switch costs {tc_bps} bp on "
                   "the amount traded.")
    else:
        st.info("The trend filter is off: every ETF is always held at 25%. Turn it on in the sidebar to see the signals.")

with tab4:
    w = out["weights"]
    fig = go.Figure()
    for a in w.columns:
        fig.add_trace(go.Bar(x=w.index, y=w[a], name=a, marker_color=ASSET_COLORS[a], marker_line_width=0))
    fig.add_trace(go.Bar(x=w.index, y=cash_w, name="T-bills (cash)", marker_color="#E3E3E3", marker_line_width=0))
    fig = base_layout(fig, "Weights held during each month", pct=True, barmode="stack", bargap=0)
    fig.update_layout(legend_traceorder="normal")
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Average cash weight: {cash_w.mean():.0%} · annual turnover: "
               f"{out['strategy']['turnover'].iloc[1:].mean() * PERIODS_PER_YEAR:.0%} · annual cost drag: "
               f"{out['strategy']['cost'].iloc[1:].mean() * PERIODS_PER_YEAR:.2%}")

with tab5:
    fig = go.Figure()
    for k in [STRATEGY_NAME, STATIC_NAME, BENCHMARK_NAME]:
        fig.add_trace(go.Bar(x=cal.index.astype(str), y=cal[k], name=k, marker_color=COLORS[k]))
    st.plotly_chart(base_layout(fig, "Calendar-year returns", pct=True, barmode="group"), width="stretch")

trades = core.trade_log(out["weights"], prices, ma_window) if use_filter else core.trade_log(
    out["weights"].iloc[:0], prices, ma_window)

with tab6:
    st.markdown("Pick a month-end and check the rule by hand: each ETF's price against its moving average, the "
                "decision for the next month, and what happened in that month.")
    decisions = list(prices.index[(prices.index >= start_date) & (prices.index < prices.index[-1])])
    labels = [d.strftime("%b %Y") for d in decisions]
    st.session_state.setdefault("inspect_month", labels[-1])
    b1, b2, b3 = st.columns([1, 6, 1], vertical_alignment="bottom")

    def step(k):
        i = labels.index(st.session_state.inspect_month)
        st.session_state.inspect_month = labels[min(max(i + k, 0), len(labels) - 1)]

    b1.button("◀ Previous", on_click=step, args=(-1,), width="stretch")
    b2.select_slider("Decision taken at the close of", options=labels, key="inspect_month")
    b3.button("Next ▶", on_click=step, args=(1,), width="stretch")
    decided = decisions[labels.index(st.session_state.inspect_month)]
    nxt = prices.index[prices.index.get_loc(decided) + 1]
    tab = core.signal_table(prices, out["weights"], ma_window, decided)
    if not use_filter:
        st.info("The trend filter is off: every ETF is held at 25% whatever the signal says.")
    shown = pd.DataFrame({
        "Price": tab["price"].map(lambda v: f"{v:,.2f}"),
        f"{ma_window}-month average": tab["moving average"].map(lambda v: f"{v:,.2f}"),
        "Price vs average": tab["price vs average"].map(lambda v: f"{v:+.1%}"),
        "Signal": tab["signal"],
        f"Weight in {nxt:%b %Y}": tab["weight next month"].map(lambda v: "" if pd.isna(v) else f"{v:.0%}"),
        f"ETF return in {nxt:%b %Y}": tab["ETF return next month"].map(lambda v: f"{v:+.1%}"),
    })
    st.dataframe(shown, width="stretch")
    cash_next = 1 - tab["weight next month"].sum()
    st.caption(f"Held in T-bills during {nxt:%b %Y}: {cash_next:.0%}, earning {rf_ret.get(nxt, np.nan):.2%} that "
               f"month. Strategy return in {nxt:%b %Y}: {out['strategy']['net'].get(nxt, np.nan):+.2%} "
               f"(60/40: {out['benchmark']['net'].get(nxt, np.nan):+.2%}). Prices are adjusted month-end closes.")

with tab7:
    if trades.empty:
        st.info("No trades: with the filter off the portfolio only rebalances back to 25% each month.")
    else:
        n_years = len(out["weights"]) / PERIODS_PER_YEAR
        sells = int(trades["action"].str.startswith("Sell").sum())
        st.markdown(f"**{len(trades)} switches** in {n_years:.0f} years ({len(trades) / n_years:.1f} a year): "
                    f"{sells} moves to T-bills and {len(trades) - sells} moves back. Each switch trades 25% of the "
                    f"portfolio and costs {tc_bps} bp on that amount.")
        etf = st.multiselect("ETFs", list(BASE_WEIGHTS), default=list(BASE_WEIGHTS))
        log = trades[trades["ETF"].isin(etf)].iloc[::-1]
        st.dataframe(pd.DataFrame({
            "Decided at": log["decided at"].dt.strftime("%b %Y"),
            "Holding month": log["holding month"].dt.strftime("%b %Y"),
            "ETF": log["ETF"], "Action": log["action"],
            "Price": log["price"].map(lambda v: f"{v:,.2f}"),
            "Moving average": log["moving average"].map(lambda v: f"{v:,.2f}"),
            "Price vs average": log["price vs average"].map(lambda v: f"{v:+.1%}"),
        }), hide_index=True, width="stretch", height=420)
        st.download_button("⬇ Trade log (CSV)", trades.to_csv(index=False).encode(),
                           file_name=f"trade_log_ma{ma_window}.csv", mime="text/csv")

with tab8:
    stress = core.stress_returns(series)
    st.markdown("Compounded return in the main stress episodes and in the recoveries that followed. The periods "
                "are fixed in advance from well-known market events, not chosen from the results.")
    order = [STRATEGY_NAME, STATIC_NAME, BENCHMARK_NAME, REF_NAME]
    fig = go.Figure()
    for k in order:
        fig.add_trace(go.Bar(y=stress.index, x=stress[k], name=k, orientation="h", marker_color=COLORS[k],
                             hovertemplate="%{x:.1%}"))
    fig = base_layout(fig, "Returns in stress periods and recoveries", height=120 + 70 * len(stress),
                      barmode="group")
    fig.update_xaxes(tickformat=".0%"); fig.update_yaxes(autorange="reversed")
    fig.update_layout(hovermode="y unified")
    st.plotly_chart(fig, width="stretch")
    table = stress[order].assign(**{"Strategy − static": stress[STRATEGY_NAME] - stress[STATIC_NAME]})
    st.dataframe(table.apply(lambda col: col.map(lambda v: f"{v:+.1%}")), width="stretch")

with tab9:
    st.markdown("Does the result depend on the exact 10-month window, and how much trading cost can the strategy "
                f"bear? Every portfolio pays the cost set in the sidebar ({tc_bps} bp).")
    rob = robustness(tc_bps, CORE_VERSION, data_source)
    win = [c for c in rob.columns if c != "No filter"]
    xs = [int(c.split()[0]) for c in win]
    c1, c2 = st.columns(2)
    for col, metric, pct in [(c1, "Sharpe ratio (ann.)", False), (c2, "Max drawdown", True)]:
        fig = go.Figure(go.Bar(x=xs, y=rob.loc[metric, win].astype(float), name="Strategy",
                               marker_color=[COLORS[STRATEGY_NAME] if (use_filter and m == ma_window) else "#F2B3AD"
                                             for m in xs],
                               hovertemplate="%{x} months: %{y:" + (".1%" if pct else ".2f") + "}<extra></extra>"))
        refs = {k: stats.loc[metric, k] for k in (STATIC_NAME, BENCHMARK_NAME)}
        for ref_name, dash in [(STATIC_NAME, "dash"), (BENCHMARK_NAME, "dot")]:
            other = refs[BENCHMARK_NAME if ref_name == STATIC_NAME else STATIC_NAME]
            # label on the side away from the other line, so the two labels never overlap
            fig.add_hline(y=refs[ref_name], line=dict(color=COLORS[ref_name], dash=dash, width=2),
                          annotation_text=ref_name.split(" (")[0],
                          annotation_position="top left" if refs[ref_name] >= other else "bottom left",
                          annotation_bgcolor=LABEL_BG)
        fig = base_layout(fig, metric, height=340, pct=pct, xaxis_title="Moving-average window (months)")
        fig.update_xaxes(dtick=1); fig.update_layout(hovermode="closest", showlegend=False)
        col.plotly_chart(fig, width="stretch")
    st.dataframe(core.format_table(rob).T, width="stretch")
    if use_filter:
        be_s, be_b = breakevens(ma_window, CORE_VERSION, data_source)
        txt = lambda v: "more than 300 bp" if v is None else f"{v:.0f} bp"
        st.markdown(f"**Breakeven trading cost** ({ma_window}-month window): the strategy keeps a higher Sharpe ratio "
                    f"than the static mix up to **{txt(be_s)}** and than the 60/40 up to **{txt(be_b)}** per unit "
                    f"of turnover, with every portfolio paying the same cost. The prospectus assumes "
                    f"{PROSPECTUS['tc_bps']} bp.")
    else:
        st.info("Turn the trend filter on to see the breakeven trading cost.")

with tab10:
    st.markdown("The target client wants to **beat inflation** over **5 to 10 years** without large losses. "
                "Results after US inflation (CPI), and every 5- and 10-year window in the sample.")
    st.dataframe(core.format_table(infl_tab, pct_rows=["CAGR", "Inflation (CAGR)", "Real CAGR",
                                                       "Years beating inflation", "Worst real 12-month return"]),
                 width="stretch")
    horizons = core.horizon_stats(series, inflation, (5, 10), PERIODS_PER_YEAR)
    years_pick = st.radio("Horizon", ["5-year windows", "10-year windows"], horizontal=True)
    h = horizons[years_pick]
    h_fmt = h.copy().astype(object)
    for row in h.index:
        h_fmt.loc[row] = [f"{v:.0f}" if row == "Number of windows" else f"{v:.1%}" for v in h.loc[row]]
    st.dataframe(h_fmt, width="stretch")
    yrs = int(years_pick.split("-")[0])
    fig = go.Figure()
    for k, r in series.items():
        real = core.rolling_annualized((1 + r) / (1 + inflation.reindex(r.index)) - 1, yrs * PERIODS_PER_YEAR)
        fig.add_trace(go.Scatter(x=real.index, y=real, name=k,
                                 line=dict(color=COLORS[k], dash=DASH.get(k, "solid"),
                                           width=2.8 if k == STRATEGY_NAME else 1.5)))
    fig.add_hline(y=0, line=dict(color="#111111", dash="dash"), annotation_text="inflation only",
                  annotation_position="bottom right", annotation_bgcolor=LABEL_BG)
    st.plotly_chart(base_layout(fig, f"Annualized return after inflation over the previous {yrs} years",
                                pct=True), width="stretch")
    st.caption("Windows overlap (they move one month at a time), so they are not independent observations: they show "
               "what investors starting in different months would have experienced. Inflation is used only to "
               "measure results, never in a decision.")

# ---- Performance table -----------------------------------------------------------
st.subheader("Performance measures")
st.dataframe(core.format_table(stats), width="stretch", height=35 * (len(stats) + 1) + 3)   # all rows visible
st.caption("Monthly simple returns, Jan 2006 – Dec 2025. All portfolios net of the chosen trading cost. Sharpe, alpha and information ratio use excess "
           "returns over the 3-month T-bill (^IRX). Alpha and beta from an OLS regression on the 60/40 excess "
           "return; beta is not annualized. Information ratio = alpha / residual volatility (the tracking-error "
           "version is shown for completeness). Means ×12, volatilities ×√12. Blank cells: the 60/40 is the "
           "benchmark, so its beta is 1 and its alpha 0 by definition and the information ratio is not "
           "defined; the S&P 500 is shown for reference only, without regression measures.")

st.subheader("The strategy against each portfolio")
relative = core.relative_stats(series[STRATEGY_NAME], out["rf"],
                               {k: v for k, v in series.items() if k != STRATEGY_NAME}, PERIODS_PER_YEAR)
st.dataframe(core.format_table(relative), width="stretch")
st.caption("Against the static 25% mix, alpha and the information ratio isolate what the trend filter adds: both "
           "portfolios hold the same four ETFs. The 60/40 remains the main benchmark; the S&P 500 is for "
           "information only.")

# ---- Downloads -------------------------------------------------------------------
monthly = pd.DataFrame({
    "strategy_net": out["strategy"]["net"], "strategy_gross": out["strategy"]["gross"],
    "static_mix_net": out["static"]["net"], "benchmark_60_40": out["benchmark"]["net"],
    "sp500_spy": out["reference"]["net"], "tbill_rf": out["rf"],
})
monthly = monthly.join(out["weights"].add_prefix("weight_")).assign(weight_cash=cash_w)
tag = f"{'ma' + str(ma_window) if use_filter else 'nofilter'}_{tc_bps}bp"
d1, d2 = st.columns(2)
d1.download_button("⬇ Monthly returns and weights (CSV)", monthly.to_csv().encode(),
                   file_name=f"monthly_returns_{tag}.csv", mime="text/csv", width="stretch")
d2.download_button("⬇ Performance measures (CSV)", stats.to_csv().encode(),
                   file_name=f"performance_{tag}.csv", mime="text/csv", width="stretch")

n_near, n_dec = core.near_threshold(prices, ma_window, START)
with st.expander("Verification: data and consistency with the notebook"):
    st.markdown(f"""
- **Data source:** {"live download from Yahoo Finance and FRED" if data_kind == "live" else "emergency copy (Yahoo or FRED not responding)"}, {data_when}.
- **Data fingerprint:** `{data_fp}`. It summarizes everything that drives the results: all trend signals at the prospectus window plus the T-bill and CPI series. Tiny rounding noise between Yahoo downloads does not change it. The notebook prints the same code in Section 2 and in its verification summary. If the two codes match, the app reproduces the notebook's numbers with the prospectus settings.
- **Why the data matter:** in {n_near} of {n_dec} decisions ({n_near / n_dec:.1%}) a price was within 0.5% of its moving average. Small revisions of Yahoo's adjusted prices can flip these signals and move the results slightly. A different fingerprint means the data were revised and explains such differences.
- **Same code:** every number comes from `backtest_core.py`, which contains the same functions as the notebook.
""")

with st.expander("Method, data and limitations"):
    st.markdown(f"""
- **Data:** Yahoo Finance via `yfinance`, daily prices adjusted for splits and dividends, reduced to month-end
  prices. Cash and risk-free: `^IRX` at month-end *t*, earned during month *t+1*.
- **No look-ahead:** the signal uses prices up to month-end *t* only and is applied to the return of month *t+1*.
- **Costs:** {tc_bps} bp per unit of turnover for every portfolio; the initial purchase is included; cash is held at no cost.
- **Limitations:** a backtest is not a forecast. The moving-average window was popularized after studying past
  data; four US-listed ETFs only; returns in USD (a European investor would hold UCITS versions and carry
  EUR/USD risk); taxes and fund-level differences are ignored.
""")
st.caption(f"Data fingerprint `{data_fp}` · Educational project for 2270 Financial Modeling · Group BZ · [Source code]({GITHUB_URL}) · "
           f"[Notebook in Colab]({COLAB_URL}) · Not investment advice.")
