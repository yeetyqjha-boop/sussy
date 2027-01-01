# Portfolio Optimizer (Streamlit)

A small, deployable Markowitz portfolio optimizer built with Python and Streamlit.

## What it does

- Downloads split/dividend-adjusted daily prices from Yahoo Finance (`yfinance`, free, no API key).
- Lets you choose tickers, date range, risk-free rate, long-only vs. shorting, and a max weight per asset.
- Solves for:
  - the maximum-Sharpe (tangency) portfolio,
  - the minimum-volatility portfolio,
  - the efficient frontier,
  - an equal-weight baseline.
- Compares each portfolio with **SPY** (S&P 500 ETF) on annualized return, volatility, Sharpe ratio, max drawdown and total return.
- Shows an interactive frontier chart, allocation chart, growth-of-$1 chart and a correlation heatmap.
- Handles invalid tickers gracefully: bad symbols are flagged and skipped, and the app requires at least two valid assets with enough history.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit UI, Yahoo Finance download, charts |
| `portfolio.py` | Pure portfolio math (moments, optimizers, frontier, metrics) |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud (free)

1. Push this folder to a GitHub repository.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **New app**, then pick the repository and branch.
4. Set **Main file path** to `app.py`.
5. Click **Deploy**. No secrets or environment variables are needed.

## How the math works

1. Daily simple returns are computed from adjusted close prices.
2. Annualized expected return = mean daily return x 252.
3. Annualized covariance = daily covariance x 252 (so volatility scales with sqrt(252)).
4. Portfolio return = w.mu; volatility = sqrt(w^T Sigma w); Sharpe = (w.mu - risk-free rate) / volatility.
5. Maximum-Sharpe and minimum-volatility weights come from SciPy's SLSQP optimizer, with weights summing to 1 and bounded (0 to max weight when long-only; -1 to 1 when shorting is allowed).
6. Efficient frontier: for a grid of target returns between the minimum-variance portfolio's return and the best asset's return, minimize volatility subject to reaching the target return.
7. Max drawdown: worst peak-to-trough decline of the daily-rebalanced equity curve.

## Data notes and limitations

- Data comes from Yahoo Finance via `yfinance`; no API key is required. Downloads are cached for one hour with `st.cache_data` so reruns are fast and do not hammer the provider.
- Invalid or delisted symbols are flagged and skipped; at least two valid tickers with enough overlapping history are required.
- The optimizer uses historical estimates and assumes daily rebalancing; it ignores transaction costs, taxes and estimation error.
- This is an educational tool, not investment advice.

## Known limitations

- The `yfinance` column-shape handling (MultiIndex vs. flat columns, including the single-ticker MultiIndex case) was written to cover both layouts but could not be tested against a live `yfinance` response in the sandbox used to build this app (no network access). If a future `yfinance` version changes its column layout again, the error message "Unexpected data format returned by Yahoo Finance" is the symptom to look for; the parsing lives in `fetch_prices` in `app.py`.
- Yahoo Finance data can occasionally be delayed, rate-limited or temporarily unavailable; the app retries once and then shows a clear error instead of crashing.
- The efficient frontier is traced on a fixed 40-point grid, so very small sample sizes or tight max-weight caps may produce a slightly coarse or truncated frontier curve.
- Results depend on the date range chosen. Short windows make annualized estimates noisy; past performance is not a forecast.
