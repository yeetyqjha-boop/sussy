"""Core Markowitz portfolio math (no Streamlit dependencies).

Keeping the math in its own module makes it easy to read, test and explain:
`app.py` only deals with downloads, inputs and charts, while everything in
here is plain NumPy / pandas / SciPy.

Conventions
-----------
* `returns` is a DataFrame of daily simple returns (one column per asset).
* `mu` is a Series of annualized expected returns, same index as `returns`.
* `cov` is a DataFrame of annualized covariance, same labels and order as `mu`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Number of trading days in a year used to annualize daily statistics.
TRADING_DAYS = 252


@dataclass(frozen=True)
class PortfolioMetrics:
    """Summary statistics for a portfolio (or a benchmark) over the sample."""

    annual_return: float
    annual_volatility: float
    sharpe: float
    max_drawdown: float
    total_return: float


# ---------------------------------------------------------------------------
# Inputs: moments of the return distribution
# ---------------------------------------------------------------------------
def annualized_moments(returns: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Annualize the mean daily return and the covariance of daily returns.

    Parameters
    ----------
    returns : daily simple returns, one column per asset.

    Returns
    -------
    mu : annualized expected return per asset (mean daily return x 252).
    cov : annualized covariance matrix (daily covariance x 252).

    Scaling by 252 assumes returns are independent day to day. The mean
    scales linearly with time; variance (and covariance) scales linearly too,
    which is why volatility scales with the square root of 252.
    """
    if returns.empty:
        raise ValueError("returns is empty")
    mu = returns.mean() * TRADING_DAYS
    cov = returns.cov() * TRADING_DAYS
    return mu, cov


def portfolio_return(weights, mu) -> float:
    """Expected annual return of a portfolio: w . mu."""
    return float(np.asarray(weights, dtype=float) @ np.asarray(mu, dtype=float))


def portfolio_volatility(weights, cov) -> float:
    """Annualized volatility: sqrt(w^T Sigma w)."""
    if isinstance(weights, pd.Series) and isinstance(cov, pd.DataFrame):
        # Align the covariance matrix with the weight labels.
        sigma = cov.loc[weights.index, weights.index].to_numpy(dtype=float)
        w = weights.to_numpy(dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
        sigma = cov.to_numpy(dtype=float) if isinstance(cov, pd.DataFrame) else np.asarray(cov, dtype=float)
    variance = float(w @ sigma @ w)
    return float(np.sqrt(max(variance, 0.0)))


def _sharpe(annual_return: float, annual_volatility: float, risk_free_rate: float) -> float:
    """Sharpe ratio: excess return per unit of volatility."""
    if annual_volatility <= 1e-12:
        return math.nan
    return (annual_return - risk_free_rate) / annual_volatility


# ---------------------------------------------------------------------------
# Optimization
# ---------------------------------------------------------------------------
def _bounds(n_assets: int, long_only: bool, max_weight: float) -> list[tuple[float, float]]:
    """Box constraints for the weights.

    Long-only: each weight is between 0 and max_weight.
    Shorting allowed: each weight is between -1 and 1 (no individual cap).
    """
    if long_only:
        return [(0.0, float(max_weight))] * n_assets
    return [(-1.0, 1.0)] * n_assets


def _constraints(mu_array: np.ndarray, target_return: float | None = None) -> list[dict]:
    """Equality constraints: weights sum to 1, and optionally reach a target return."""
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    if target_return is not None:
        constraints.append({
            "type": "eq",
            "fun": lambda w, m=mu_array, t=target_return: float(w @ m - t),
        })
    return constraints


def _solve(objective, n_assets, bounds, constraints, initial=None):
    """Run SLSQP on `objective`; return the weights or None if it fails."""
    if initial is None:
        initial = np.full(n_assets, 1.0 / n_assets)
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    if not result.success:
        return None
    return result.x.astype(float)


def max_sharpe_weights(
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free_rate: float = 0.0,
    long_only: bool = True,
    max_weight: float = 1.0,
) -> pd.Series:
    """Find the tangency portfolio: the weights with the highest Sharpe ratio.

    Maximizes (w.mu - r_f) / sqrt(w^T Sigma w) subject to the weights summing
    to one and respecting the position bounds.
    """
    mu_array = mu.to_numpy(dtype=float)
    cov_array = cov.loc[mu.index, mu.index].to_numpy(dtype=float)
    n_assets = mu_array.size
    bounds = _bounds(n_assets, long_only, max_weight)
    constraints = _constraints(mu_array)

    def negative_sharpe(w: np.ndarray) -> float:
        ret = float(w @ mu_array)
        vol = float(np.sqrt(max(w @ cov_array @ w, 0.0)))
        if vol <= 1e-12:
            return 0.0
        return -(ret - risk_free_rate) / vol

    weights = _solve(negative_sharpe, n_assets, bounds, constraints)
    if weights is None:
        raise ValueError("Could not find a maximum-Sharpe portfolio with the chosen constraints.")
    return pd.Series(weights, index=mu.index, name="weights")


def min_volatility_weights(
    mu: pd.Series,
    cov: pd.DataFrame,
    target_return: float | None = None,
    long_only: bool = True,
    max_weight: float = 1.0,
) -> pd.Series:
    """Find the global minimum-variance portfolio (or the lowest-volatility
    portfolio that reaches `target_return`, used to trace the frontier)."""
    mu_array = mu.to_numpy(dtype=float)
    cov_array = cov.loc[mu.index, mu.index].to_numpy(dtype=float)
    n_assets = mu_array.size
    bounds = _bounds(n_assets, long_only, max_weight)
    constraints = _constraints(mu_array, target_return)

    def volatility(w: np.ndarray) -> float:
        return float(np.sqrt(max(w @ cov_array @ w, 0.0)))

    weights = _solve(volatility, n_assets, bounds, constraints)
    if weights is None:
        raise ValueError("Could not find a minimum-volatility portfolio with the chosen constraints.")
    return pd.Series(weights, index=mu.index, name="weights")


def efficient_frontier(
    mu: pd.Series,
    cov: pd.DataFrame,
    long_only: bool = True,
    max_weight: float = 1.0,
    n_points: int = 40,
) -> pd.DataFrame:
    """Trace the efficient frontier in (volatility, return) space.

    For a grid of target returns between the minimum-variance portfolio's
    return and the best single asset's return, we solve for the portfolio with
    the smallest volatility that reaches that target. Infeasible targets (for
    example when a max-weight cap makes a very high return impossible) are
    simply skipped.
    """
    anchor = min_volatility_weights(mu, cov, long_only=long_only, max_weight=max_weight)
    mu_array = mu.to_numpy(dtype=float)
    lowest = float(anchor.to_numpy() @ mu_array)
    highest = float(mu_array.max())
    if highest <= lowest:
        return pd.DataFrame(columns=["volatility", "return"])

    rows = []
    for target in np.linspace(lowest, highest, n_points):
        try:
            w = min_volatility_weights(
                mu,
                cov,
                target_return=float(target),
                long_only=long_only,
                max_weight=max_weight,
            )
        except ValueError:
            continue
        rows.append({
            "volatility": portfolio_volatility(w, cov),
            "return": float(w.to_numpy() @ mu_array),
        })
    return pd.DataFrame(rows, columns=["volatility", "return"])


# ---------------------------------------------------------------------------
# Performance statistics
# ---------------------------------------------------------------------------
def _drawdown_stats(daily_returns: np.ndarray) -> tuple[float, float]:
    """Return (total return, max drawdown) for a daily-rebalanced equity curve.

    The curve starts at 1.0; max drawdown is the worst peak-to-trough decline.
    """
    if daily_returns.size == 0:
        return 0.0, 0.0
    equity = np.concatenate([[1.0], np.cumprod(1.0 + daily_returns)])
    peaks = np.maximum.accumulate(equity)
    drawdowns = equity / peaks - 1.0
    return float(equity[-1] - 1.0), float(drawdowns.min())


def portfolio_metrics(
    weights,
    returns: pd.DataFrame,
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free_rate: float = 0.0,
) -> PortfolioMetrics:
    """Annualized stats for a fixed weight vector, assuming daily rebalancing.

    `weights` labels, `returns.columns` and `mu.index` must share the same
    order (the app builds them all from the same DataFrame).
    """
    w = np.asarray(weights, dtype=float)
    annual_return = float(w @ mu.to_numpy(dtype=float))
    annual_volatility = portfolio_volatility(w, cov)
    daily = returns.to_numpy(dtype=float) @ w
    total_return, max_drawdown = _drawdown_stats(daily)
    return PortfolioMetrics(
        annual_return=annual_return,
        annual_volatility=annual_volatility,
        sharpe=_sharpe(annual_return, annual_volatility, risk_free_rate),
        max_drawdown=max_drawdown,
        total_return=total_return,
    )


def series_metrics(returns: pd.Series, risk_free_rate: float = 0.0) -> PortfolioMetrics:
    """Same statistics for a single return series (e.g. the SPY benchmark)."""
    annual_return = float(returns.mean() * TRADING_DAYS)
    annual_volatility = (
        float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(returns) > 1 else 0.0
    )
    total_return, max_drawdown = _drawdown_stats(returns.to_numpy(dtype=float))
    return PortfolioMetrics(
        annual_return=annual_return,
        annual_volatility=annual_volatility,
        sharpe=_sharpe(annual_return, annual_volatility, risk_free_rate),
        max_drawdown=max_drawdown,
        total_return=total_return,
    )
