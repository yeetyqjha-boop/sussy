"""Portfolio Optimizer - Streamlit app.

What it does
------------
Takes a list of stock tickers, downloads daily prices from Yahoo Finance, and
runs Markowitz mean-variance optimization:

* maximum-Sharpe (tangency) portfolio
* minimum-volatility portfolio
* the efficient frontier
* an equal-weight baseline for reference
* a comparison against the S&P 500 ETF (SPY)

Run locally
-----------
    pip install -r requirements.txt
    streamlit run app.py

Data source
-----------
Yahoo Finance through the free `yfinance` package. No API key is required.
Prices are adjusted for splits and dividends, and downloads are cached for an
hour with `st.cache_data` so reruns stay fast and polite to the provider.
"""
from __future__ import annotations

from datetime import date, timedelta
from html import escape
from pathlib import Path
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

import portfolio

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BENCHMARK_TICKER = "SPY"
MIN_TICKERS = 2
MIN_OBSERVATIONS = 60          # ~3 months of trading days; fewer is not meaningful
CACHE_TTL_SECONDS = 60 * 60    # Yahoo data is cached for one hour
FRONTIER_POINTS = 30           # one constrained solve per point; 30 is visually smooth

COLORS = {
    "Max Sharpe": "#22D3EE",      # cyan
    "Min Volatility": "#34D399",  # emerald
    "Equal Weight": "#A78BFA",    # violet
    "SPY": "#FBBF24",             # amber
}

# Obsidian palette shared by the CSS (styles.css) and the Plotly charts.
SURFACE_2 = "#162033"
TEXT = "#E6EBF5"
MUTED = "#94A3B8"
GRID = "rgba(148, 163, 184, 0.12)"
HAIRLINE = "rgba(148, 163, 184, 0.28)"
ASSET_COLOR = "#94A3B8"
FRONTIER_COLOR = "#CBD5E1"
CHIP_ACCENTS = ["#34D399", "#22D3EE", "#A78BFA", "#FBBF24"]

SANS_FONT = "Plus Jakarta Sans, Inter, system-ui, sans-serif"
MONO_FONT = "JetBrains Mono, ui-monospace, Menlo, monospace"

# Plotly only offers named easings; cubic-out is the closest to
# cubic-bezier(0.22, 1, 0.36, 1).
CHART_TRANSITION = dict(duration=260, easing="cubic-out")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def parse_tickers(raw: str) -> list[str]:
    """Split a comma/newline separated string into unique upper-case tickers."""
    tickers: list[str] = []
    for chunk in raw.replace("\n", ",").split(","):
        ticker = chunk.strip().upper()
        if ticker and ticker not in tickers:
            tickers.append(ticker)
    return tickers


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def fetch_prices(
    tickers: tuple[str, ...], start: str, end: str
) -> tuple[pd.DataFrame, list[str], str | None]:
    """Download split/dividend-adjusted daily close prices from Yahoo Finance.

    Returns
    -------
    prices : DataFrame indexed by date, one column per ticker with usable data.
    missing : tickers that returned no usable data (invalid symbol, no history).
    error : human-readable message if the download itself failed, else None.
    """
    raw = None
    last_error: Exception | None = None
    # One retry absorbs transient network blips without hiding real failures.
    for _ in range(2):
        try:
            raw = yf.download(
                tickers=list(tickers),
                start=start,
                end=end,             # yfinance treats `end` as exclusive
                auto_adjust=True,    # "Close" is adjusted for splits and dividends
                progress=False,
                threads=True,
            )
            break
        except Exception as exc:     # network error, provider outage, ...
            last_error = exc
            time.sleep(1.5)

    if raw is None:
        return pd.DataFrame(), list(tickers), f"Could not download data from Yahoo Finance: {last_error}"

    if raw.empty:
        return pd.DataFrame(), list(tickers), None

    # yfinance returns MultiIndex columns in some versions even for a single
    # ticker: ("Close", "AAPL") in modern versions, ("AAPL", "Close") in some
    # older ones. Extracting one field from a MultiIndex can collapse to a
    # Series when only one ticker remains on the other level, so every branch
    # below is normalized back to a DataFrame before anything touches .columns.
    if isinstance(raw.columns, pd.MultiIndex):
        first_level = raw.columns.get_level_values(0)
        second_level = raw.columns.get_level_values(1)
        if "Close" in first_level:
            close = raw["Close"]
        elif "Close" in second_level:
            close = raw.xs("Close", axis=1, level=1)
        else:
            return pd.DataFrame(), list(tickers), "Unexpected data format returned by Yahoo Finance."
        if isinstance(close, pd.Series):
            # Collapsed to a single column: figure out which ticker it is from
            # whichever MultiIndex level isn't "Close".
            remaining = [
                value for value in (first_level.unique().tolist() + second_level.unique().tolist())
                if value != "Close"
            ]
            column_name = remaining[0] if remaining else tickers[0]
            close = close.to_frame(name=column_name)
    elif "Close" in raw.columns:
        # Single ticker with flat columns.
        close = raw[["Close"]].rename(columns={"Close": tickers[0]})
    else:
        return pd.DataFrame(), list(tickers), "Unexpected data format returned by Yahoo Finance."

    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])

    close = close.copy()
    close.columns = [str(column).upper() for column in close.columns]
    close = close.loc[:, ~close.columns.duplicated()]
    close = close.sort_index()

    prices = pd.DataFrame(index=close.index)
    missing: list[str] = []
    for ticker in tickers:
        series = close[ticker].dropna() if ticker in close.columns else pd.Series(dtype=float)
        if len(series) >= MIN_OBSERVATIONS:
            prices[ticker] = close[ticker]
        else:
            missing.append(ticker)

    return prices, missing, None


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def run_optimization(
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free_rate: float,
    long_only: bool,
    max_weight: float,
    n_points: int,
) -> tuple[pd.Series | None, pd.Series | None, pd.DataFrame, str | None, str | None]:
    """Solve max-Sharpe, min-volatility and the efficient frontier.

    Cached on the inputs, so UI-only reruns (theme, layout, widgets that do not
    change these values) never re-run the solver. Errors are returned rather
    than raised so the message is shown to the user.

    Returns (max_sharpe, min_vol, frontier, optimization_error, frontier_error).
    """
    empty_frontier = pd.DataFrame(columns=["volatility", "return"])
    try:
        max_sharpe = portfolio.max_sharpe_weights(
            mu, cov, risk_free_rate, long_only=long_only, max_weight=max_weight
        )
        min_vol = portfolio.min_volatility_weights(
            mu, cov, long_only=long_only, max_weight=max_weight
        )
    except ValueError as exc:
        return None, None, empty_frontier, str(exc), None

    try:
        frontier = portfolio.efficient_frontier(
            mu, cov, long_only=long_only, max_weight=max_weight, n_points=n_points
        )
    except ValueError as exc:
        return max_sharpe, min_vol, empty_frontier, None, str(exc)
    return max_sharpe, min_vol, frontier, None, None


def metrics_row(name: str, metrics: portfolio.PortfolioMetrics) -> dict[str, str]:
    """Format one PortfolioMetrics object as a display row."""
    sharpe = f"{metrics.sharpe:.2f}" if np.isfinite(metrics.sharpe) else "n/a"
    return {
        "Portfolio": name,
        "Annualized return": f"{metrics.annual_return:.2%}",
        "Annualized volatility": f"{metrics.annual_volatility:.2%}",
        "Sharpe ratio": sharpe,
        "Max drawdown": f"{metrics.max_drawdown:.2%}",
        "Total return": f"{metrics.total_return:.2%}",
    }


# ---------------------------------------------------------------------------
# Charts (Plotly)
# ---------------------------------------------------------------------------
def style_figure(fig: go.Figure) -> go.Figure:
    """Apply the shared obsidian theme: transparent canvas, mono numerics, soft grid."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=SANS_FONT, color=MUTED, size=12),
        legend=dict(font=dict(family=SANS_FONT, color=TEXT, size=12), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(
            bgcolor=SURFACE_2,
            bordercolor=HAIRLINE,
            font=dict(family=MONO_FONT, color=TEXT, size=12),
        ),
        transition=CHART_TRANSITION,
        modebar=dict(bgcolor="rgba(0,0,0,0)", color=MUTED, activecolor=TEXT),
    )
    fig.update_xaxes(
        gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID,
        tickfont=dict(family=MONO_FONT, size=11, color=MUTED),
        title_font=dict(family=SANS_FONT, size=12, color=MUTED),
    )
    fig.update_yaxes(
        gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID,
        tickfont=dict(family=MONO_FONT, size=11, color=MUTED),
        title_font=dict(family=SANS_FONT, size=12, color=MUTED),
    )
    return fig


def make_frontier_chart(frontier, assets, markers) -> go.Figure:
    """Scatter of individual assets, the efficient frontier, and key portfolios."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=assets["volatility"],
        y=assets["return"],
        mode="markers+text",
        text=assets.index,
        textposition="top center",
        textfont=dict(family=MONO_FONT, size=11, color=MUTED),
        marker=dict(size=9, color=ASSET_COLOR),
        name="Individual assets",
        hovertemplate="%{text}<br>Volatility %{x:.1%}<br>Return %{y:.1%}<extra></extra>",
    ))

    if not frontier.empty:
        fig.add_trace(go.Scatter(
            x=frontier["volatility"],
            y=frontier["return"],
            mode="lines",
            line=dict(color=FRONTIER_COLOR, width=2.5, shape="spline", smoothing=0.6),
            name="Efficient frontier",
            hovertemplate="Volatility %{x:.1%}<br>Return %{y:.1%}<extra></extra>",
        ))

    for name, metrics, color, symbol in markers:
        fig.add_trace(go.Scatter(
            x=[metrics.annual_volatility],
            y=[metrics.annual_return],
            mode="markers",
            name=name,
            marker=dict(size=14, color=color, symbol=symbol, line=dict(width=1.5, color="#0A0E17")),
            hovertemplate=f"{name}<br>Volatility %{{x:.1%}}<br>Return %{{y:.1%}}<extra></extra>",
        ))

    fig.update_layout(
        height=540,
        xaxis_title="Annualized volatility",
        yaxis_title="Annualized return",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".0%",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return style_figure(fig)


def make_weights_chart(weights_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart of the portfolio weights."""
    fig = go.Figure()
    for column in weights_df.columns:
        fig.add_trace(go.Bar(
            x=weights_df.index,
            y=weights_df[column],
            name=column,
            marker_color=COLORS.get(column, "#1f77b4"),
        ))
    fig.update_layout(
        barmode="group",
        height=420,
        yaxis_title="Weight",
        yaxis_tickformat=".0%",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return style_figure(fig)


def make_growth_chart(returns, weights_map, spy_returns) -> go.Figure:
    """Growth of $1 for each portfolio, with SPY as a dashed benchmark."""
    fig = go.Figure()
    for name, weights in weights_map.items():
        # Daily-rebalanced portfolio return = returns @ weights.
        daily = returns.to_numpy(dtype=float) @ weights.to_numpy(dtype=float)
        equity = np.cumprod(1.0 + daily)
        fig.add_trace(go.Scatter(
            x=returns.index,
            y=equity,
            mode="lines",
            name=name,
            line=dict(width=2, color=COLORS.get(name, "#1f77b4")),
        ))

    if spy_returns is not None and not spy_returns.empty:
        spy_equity = (1.0 + spy_returns).cumprod()
        fig.add_trace(go.Scatter(
            x=spy_returns.index,
            y=spy_equity,
            mode="lines",
            name="SPY",
            line=dict(width=2, color=COLORS["SPY"], dash="dash"),
        ))

    fig.update_layout(
        height=430,
        yaxis_title="Value of $1 invested",
        xaxis_title="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return style_figure(fig)


def make_correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    """Heatmap of pairwise correlations of daily returns."""
    fig = go.Figure(data=go.Heatmap(
        z=corr.to_numpy(),
        x=list(corr.columns),
        y=list(corr.index),
        zmin=-1.0,
        zmax=1.0,
        colorscale=[[0.0, "#6D4FD8"], [0.5, "#162033"], [1.0, "#0E8FA8"]],
        text=np.round(corr.to_numpy(), 2),
        texttemplate="%{text}",
        textfont=dict(family=MONO_FONT, size=12, color=TEXT),
        hoverongaps=False,
        xgap=2,
        ygap=2,
        colorbar=dict(
            title=dict(text="Correlation", font=dict(family=SANS_FONT, color=MUTED, size=12)),
            tickfont=dict(family=MONO_FONT, color=MUTED, size=11),
            outlinewidth=0,
        ),
    ))
    fig.update_layout(height=460, margin=dict(l=10, r=10, t=30, b=10))
    return style_figure(fig)


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Portfolio Optimizer", layout="wide")

@st.cache_resource(show_spinner=False)
def load_stylesheet() -> str:
    return Path(__file__).with_name("styles.css").read_text(encoding="utf-8")


# Fonts (Plus Jakarta Sans, JetBrains Mono) are loaded once by the Streamlit
# theme in .streamlit/config.toml, so the stylesheet needs no blocking @import.
st.markdown(f"<style>{load_stylesheet()}</style>", unsafe_allow_html=True)


def ticker_chips_html(symbols: list[str], limit: int = 30) -> str:
    """Pill row previewing the parsed tickers. Symbols are escaped: they are user input."""
    if not symbols:
        return ""
    shown = symbols[:limit]
    chips = "".join(
        f'<span class="chip" style="--i:{index};--accent:{CHIP_ACCENTS[index % len(CHIP_ACCENTS)]}">'
        f"{escape(symbol)}</span>"
        for index, symbol in enumerate(shown)
    )
    extra = len(symbols) - len(shown)
    if extra > 0:
        chips += f'<span class="chip-hint">+{extra} more</span>'
    return f'<div class="chips">{chips}</div>'


def kpi_cards_html(cards: list[tuple[str, portfolio.PortfolioMetrics]]) -> str:
    """Headline Sharpe / return / volatility cards, one per portfolio."""
    parts = []
    for index, (name, metrics) in enumerate(cards):
        color = COLORS.get(name, COLORS["Max Sharpe"])
        sharpe = f"{metrics.sharpe:.2f}" if np.isfinite(metrics.sharpe) else "n/a"
        parts.append(
            f'<div class="kpi" style="--accent:{color};--i:{index}">'
            f'<div class="kpi-label"><span class="dot"></span>{escape(name)}</div>'
            f'<div class="kpi-value">{sharpe}<span class="kpi-unit">SHARPE</span></div>'
            f'<div class="kpi-sub"><span>Return<b>{metrics.annual_return:.1%}</b></span>'
            f'<span>Vol<b>{metrics.annual_volatility:.1%}</b></span></div>'
            f"</div>"
        )
    return f'<div class="kpi-grid">{"".join(parts)}</div>'

st.title("Portfolio Optimizer")
st.markdown(
    "Markowitz mean-variance optimization for a basket of stocks, benchmarked "
    "against **SPY**. Adjust the inputs in the sidebar."
)

# ---------------------------------------------------------------------------
# Sidebar inputs
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Inputs")
    tickers_raw = st.text_area(
        "Tickers (comma-separated)",
        value="AAPL, MSFT, GOOGL, AMZN, NVDA, META",
        height=90,
        help="Yahoo Finance symbols, e.g. AAPL, MSFT, BRK-B. SPY is always loaded as the benchmark.",
    )
    st.markdown(ticker_chips_html(parse_tickers(tickers_raw)), unsafe_allow_html=True)
    today = date.today()
    start_date = st.date_input("Start date", value=today - timedelta(days=3 * 365), max_value=today)
    end_date = st.date_input("End date", value=today, max_value=today)
    risk_free_pct = st.number_input(
        "Risk-free rate (% per year)", min_value=0.0, max_value=20.0, value=4.0, step=0.25
    )
    long_only = st.checkbox("Long-only (no short selling)", value=True)
    max_weight_pct = st.slider(
        "Max weight per asset (%)",
        min_value=5,
        max_value=100,
        value=100,
        step=5,
        disabled=not long_only,
        help="Caps how much can be allocated to any single asset. Only used for long-only portfolios.",
    )
    st.caption("Data: Yahoo Finance via yfinance (adjusted prices, cached for 1 hour).")

# ---------------------------------------------------------------------------
# Validate inputs
# ---------------------------------------------------------------------------
tickers = parse_tickers(tickers_raw)
if len(tickers) < MIN_TICKERS:
    st.warning(f"Enter at least {MIN_TICKERS} distinct tickers.")
    st.stop()

if start_date >= end_date:
    st.warning("The start date must be before the end date.")
    st.stop()

risk_free_rate = risk_free_pct / 100.0
max_weight = max_weight_pct / 100.0
# yfinance's `end` is exclusive, so add one day to include the chosen end date.
end_for_download = (end_date + timedelta(days=1)).isoformat()

# ---------------------------------------------------------------------------
# Data download
# ---------------------------------------------------------------------------
with st.spinner(f"Fetching {len(tickers)} tickers from Yahoo Finance (cached for 1 hour after the first load)..."):
    prices, missing, error = fetch_prices(
        tuple(tickers), start_date.isoformat(), end_for_download
    )

if error is not None:
    st.error(error)
    st.stop()

if missing:
    st.warning(
        "No usable data for: " + ", ".join(missing)
        + ". Check the symbols or lengthen the date range."
    )

if prices.shape[1] < MIN_TICKERS:
    st.error(
        f"Need at least {MIN_TICKERS} tickers with data; got {prices.shape[1]}. "
        "Check the ticker symbols and the date range."
    )
    st.stop()

with st.spinner("Downloading benchmark prices (SPY)..."):
    spy_prices, spy_missing, spy_error = fetch_prices(
        (BENCHMARK_TICKER,), start_date.isoformat(), end_for_download
    )

spy_available = (
    spy_error is None
    and not spy_missing
    and BENCHMARK_TICKER in spy_prices.columns
)
if not spy_available:
    st.warning("Benchmark SPY could not be loaded, so the comparison against SPY is skipped.")

# Use only dates where the stocks and the benchmark all have prices.
if spy_available:
    common_index = prices.index.intersection(spy_prices.index)
    if len(common_index) < MIN_OBSERVATIONS:
        st.warning("Not enough overlapping trading days with SPY; comparison skipped.")
        spy_available = False
    else:
        prices = prices.loc[common_index]
        spy_prices = spy_prices.loc[common_index]

# Drop any dates with missing prices, then compute daily simple returns.
prices = prices.dropna(how="any")
if len(prices) < MIN_OBSERVATIONS:
    st.error(
        f"Only {len(prices)} trading days have complete data; need at least "
        f"{MIN_OBSERVATIONS}. Try a longer date range or fewer tickers."
    )
    st.stop()

returns = prices.pct_change().dropna()

# Assets whose price never moved would make the covariance matrix degenerate.
varying = returns.columns[returns.std() > 0]
dropped_flat = [column for column in returns.columns if column not in varying]
if dropped_flat:
    st.warning("Dropped assets with constant prices: " + ", ".join(dropped_flat))
    returns = returns[varying]
if returns.shape[1] < MIN_TICKERS:
    st.error(f"Need at least {MIN_TICKERS} assets with varying prices.")
    st.stop()

# Annualized expected returns and covariance.
mu, cov = portfolio.annualized_moments(returns)

# Feasibility: with a max-weight cap, the weights can only sum to 1 if
# n_assets * max_weight >= 1.
n_assets = returns.shape[1]
if long_only and max_weight * n_assets < 1.0 - 1e-9:
    st.error(
        f"Max weight {max_weight_pct}% is too low for {n_assets} assets: it must be at "
        f"least {100.0 / n_assets:.1f}% so the weights can sum to 100%."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Optimization
# ---------------------------------------------------------------------------
with st.spinner("Optimizing portfolios and tracing the efficient frontier..."):
    max_sharpe, min_vol, frontier, optimization_error, frontier_error = run_optimization(
        mu, cov, risk_free_rate, long_only, max_weight, FRONTIER_POINTS
    )

if optimization_error is not None:
    st.error(optimization_error)
    st.stop()
if frontier_error is not None:
    st.error(f"Could not trace the efficient frontier: {frontier_error}")

equal_weights = pd.Series(np.full(n_assets, 1.0 / n_assets), index=mu.index)
weights_map = {
    "Max Sharpe": max_sharpe,
    "Min Volatility": min_vol,
    "Equal Weight": equal_weights,
}

# ---------------------------------------------------------------------------
# Metrics (portfolios + SPY benchmark)
# ---------------------------------------------------------------------------
metric_rows = []
metric_by_name: dict[str, portfolio.PortfolioMetrics] = {}
for name, weights in weights_map.items():
    metrics = portfolio.portfolio_metrics(weights, returns, mu, cov, risk_free_rate)
    metric_by_name[name] = metrics
    metric_rows.append(metrics_row(name, metrics))

spy_returns = None
spy_metrics = None
if spy_available:
    spy_returns = spy_prices[BENCHMARK_TICKER].pct_change().dropna()
    # Align to the same dates as the portfolio returns.
    spy_returns = spy_returns.reindex(returns.index).dropna()
    spy_metrics = portfolio.series_metrics(spy_returns, risk_free_rate)
    metric_rows.append(metrics_row("SPY (benchmark)", spy_metrics))

# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------
st.markdown(
    f'<div class="summary-line">Using <span class="num">{n_assets}</span> assets from '
    f'<span class="num">{returns.index[0].date()}</span> to '
    f'<span class="num">{returns.index[-1].date()}</span> '
    f'(<span class="num">{len(returns)}</span> trading days). '
    f'Risk-free rate: <span class="num">{risk_free_pct:.2f}%</span>, '
    f"{'long-only' if long_only else 'short selling allowed'}, "
    f'max weight <span class="num">{max_weight_pct}%</span>.</div>',
    unsafe_allow_html=True,
)

kpi_entries = [(name, metric_by_name[name]) for name in weights_map]
if spy_metrics is not None:
    kpi_entries.append(("SPY", spy_metrics))
st.markdown(kpi_cards_html(kpi_entries), unsafe_allow_html=True)

st.subheader("Risk/return comparison")
st.caption(
    "Return is the annualized mean daily return; volatility is annualized standard deviation; "
    "Sharpe ratio uses the risk-free rate from the sidebar; max drawdown and total return come "
    "from the historical daily-rebalanced equity curve. Past performance does not predict future results."
)
st.dataframe(pd.DataFrame(metric_rows), hide_index=True, use_container_width=True)

# --- Efficient frontier chart ------------------------------------------------
st.subheader("Efficient frontier")
markers = [
    ("Max Sharpe", metric_by_name["Max Sharpe"], COLORS["Max Sharpe"], "circle"),
    ("Min Volatility", metric_by_name["Min Volatility"], COLORS["Min Volatility"], "circle"),
    ("Equal Weight", metric_by_name["Equal Weight"], COLORS["Equal Weight"], "circle"),
]
if spy_metrics is not None:
    markers.append(("SPY", spy_metrics, COLORS["SPY"], "diamond"))

assets = pd.DataFrame({
    "return": mu,
    "volatility": np.sqrt(np.clip(np.diag(cov.to_numpy(dtype=float)), 0.0, None)),
})
st.plotly_chart(make_frontier_chart(frontier, assets, markers), use_container_width=True)

# --- Weights ---------------------------------------------------------------
st.subheader("Portfolio weights")
weights_df = pd.DataFrame(weights_map).sort_values("Max Sharpe", ascending=False)
weights_display = weights_df.apply(lambda column: column.map(lambda value: f"{value:.1%}"))
left, right = st.columns([2, 3])
with left:
    st.dataframe(weights_display, use_container_width=True)
with right:
    st.plotly_chart(make_weights_chart(weights_df), use_container_width=True)

# --- Growth of $1 ------------------------------------------------------------
st.subheader("Growth of $1")
st.caption("Portfolios are assumed rebalanced daily back to their target weights.")
st.plotly_chart(
    make_growth_chart(returns, weights_map, spy_returns), use_container_width=True
)

# --- Extra detail ------------------------------------------------------------
with st.expander("Asset-level annualized return and volatility"):
    asset_table = pd.DataFrame({
        "Annualized return": mu.map(lambda value: f"{value:.2%}"),
        "Annualized volatility": assets["volatility"].map(lambda value: f"{value:.2%}"),
    })
    st.dataframe(asset_table, use_container_width=True)

with st.expander("Correlation matrix of daily returns"):
    st.plotly_chart(make_correlation_heatmap(returns.corr()), use_container_width=True)

with st.expander("How the math works"):
    st.markdown(
        """
1. **Returns** - daily simple returns from split/dividend-adjusted closes.
2. **Annualizing** - expected return is the mean daily return x 252; covariance is the
   daily covariance x 252, so volatility (its square root) grows with sqrt(252).
3. **Portfolio statistics** - return is w.mu, volatility is sqrt(w^T Sigma w), and the
   Sharpe ratio is (w.mu - risk-free rate) / volatility.
4. **Max Sharpe / Min Volatility** - SciPy's SLSQP optimizer picks weights that sum to 1,
   stay within the bounds (0 to max weight if long-only, -1 to 1 if shorting is allowed),
   and maximize the Sharpe ratio or minimize volatility respectively.
5. **Efficient frontier** - for a grid of target returns between the minimum-variance
   portfolio's return and the best single asset's return, the app finds the
   lowest-volatility portfolio that reaches each target.
6. **Max drawdown** - worst peak-to-trough fall of the daily-rebalanced equity curve.
7. **Benchmark** - SPY is scored with the same formulas on the same dates, so the
   comparison is like for like.
        """
    )

st.divider()
st.caption(
    "Educational tool only - not investment advice. Data from Yahoo Finance via yfinance; "
    "historical estimates ignore transaction costs, taxes and estimation error."
)
