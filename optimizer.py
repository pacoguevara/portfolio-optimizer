"""Mean-variance portfolio optimization from a daily-returns CSV."""

from __future__ import annotations

import io
from typing import Dict, Iterable, Optional

import cvxpy as cp
import numpy as np
import pandas as pd

DATE_COLUMN_NAMES = {"date", "fecha", "time", "timestamp", "datetime", "dates"}
MIN_OBSERVATIONS = 2
WEIGHT_DECIMALS = 6
SOLVERS = ("CLARABEL", "SCS")


class OptimizationError(ValueError):
    """Raised when inputs or constraints cannot produce a valid portfolio."""


def load_returns_csv(content: bytes) -> pd.DataFrame:
    """Parse a returns CSV into a date-by-ticker DataFrame of daily returns."""
    if not content or not content.strip():
        raise OptimizationError("CSV file is empty")

    df = _read_csv(content)
    df = _normalize_orientation(df)
    df = _coerce_returns(df)

    if df.shape[1] < 2:
        raise OptimizationError("CSV must contain at least 2 numeric return series (tickers)")
    if df.shape[0] < MIN_OBSERVATIONS:
        raise OptimizationError(
            f"CSV must contain at least {MIN_OBSERVATIONS} overlapping daily return rows"
        )
    if df.columns.duplicated().any():
        dupes = sorted({str(c) for c in df.columns[df.columns.duplicated()]})
        raise OptimizationError(f"CSV contains duplicate tickers: {', '.join(dupes)}")

    return df


def optimize_portfolio(
    returns: pd.DataFrame,
    risk_level: float,
    max_weight: float,
) -> Dict[str, float]:
    """Maximize expected return subject to volatility, budget, and weight caps."""
    if risk_level <= 0:
        raise OptimizationError("risk_level must be positive")
    if not (0 < max_weight <= 1):
        raise OptimizationError("max_weight must be between 0 and 1")

    tickers = [str(c) for c in returns.columns]
    n_assets = len(tickers)
    if n_assets * max_weight < 1 - 1e-12:
        min_assets = int(np.ceil(1.0 / max_weight - 1e-12))
        raise OptimizationError(
            "No feasible portfolio: max_weight is too small to invest 100% of the "
            f"portfolio across {n_assets} assets. Need max_weight >= {1.0 / n_assets:.6f} "
            f"or at least {min_assets} assets."
        )

    matrix = returns.to_numpy(dtype=float)
    mu = matrix.mean(axis=0)
    sigma = _stable_covariance(matrix)

    min_vol = _minimum_volatility(sigma, max_weight)
    if min_vol is None:
        raise OptimizationError(
            "No feasible portfolio found under the max_weight constraint. "
            "Try increasing max_weight."
        )
    if min_vol > risk_level + 1e-8:
        raise OptimizationError(
            "No feasible portfolio found under the given risk_level. "
            f"The lowest achievable daily volatility is {min_vol:.6f}. "
            "Try increasing risk_level or max_weight."
        )

    weights = _solve_max_return(mu, sigma, risk_level, max_weight)
    weights = _project_weights(weights, max_weight)
    _assert_feasible(weights, sigma, risk_level, max_weight)

    rounded = _round_weights(weights, max_weight)
    return {
        ticker: float(weight)
        for ticker, weight in zip(tickers, rounded)
        if weight > 0
    }


def _read_csv(content: bytes) -> pd.DataFrame:
    last_error: Optional[Exception] = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = content.decode(encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        for sep in (",", ";", "\t"):
            try:
                df = pd.read_csv(io.StringIO(text), sep=sep)
            except Exception as exc:  # noqa: BLE001 - pandas raises many parser errors
                last_error = exc
                continue
            if df.shape[1] >= 2:
                return df
    detail = f": {last_error}" if last_error else ""
    raise OptimizationError(f"Invalid CSV file{detail}")


def _normalize_orientation(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if _is_index_column(df.columns[0], df.iloc[:, 0]):
        first_name = df.columns[0]
        first_values = df.iloc[:, 0]
        rest_headers_are_dates = _looks_like_dates(df.columns[1:])
        first_values_are_dates = _looks_like_dates(first_values)

        # Wide format: optional date column, tickers as headers.
        if first_values_are_dates or first_name.lower() in DATE_COLUMN_NAMES:
            df = df.iloc[:, 1:]
        # Long/transposed format: tickers in the first column, dates as headers.
        elif rest_headers_are_dates and not pd.api.types.is_numeric_dtype(first_values):
            tickers = first_values.astype(str).str.strip()
            df = df.iloc[:, 1:]
            df.index = tickers
            df = df.T
        else:
            df = df.iloc[:, 1:]

    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c and not c.lower().startswith("unnamed")]]
    return df


def _coerce_returns(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.dropna(axis=1, how="all").dropna(axis=0, how="all")
    # Keep only dates where every remaining asset has a return.
    numeric = numeric.dropna(axis=0, how="any")
    numeric = numeric.replace([np.inf, -np.inf], np.nan).dropna(axis=0, how="any")
    if numeric.empty:
        raise OptimizationError("CSV does not contain usable numeric daily returns")
    return numeric


def _is_index_column(name: str, series: pd.Series) -> bool:
    lowered = name.lower()
    if lowered in DATE_COLUMN_NAMES or lowered in {"ticker", "tickers", "asset", "symbol"}:
        return True
    if lowered.startswith("unnamed") or name == "":
        return True
    if not pd.api.types.is_numeric_dtype(series):
        return True
    return False


def _looks_like_dates(values: Iterable) -> bool:
    parsed = pd.to_datetime(pd.Index(list(values)), errors="coerce", utc=False, format="mixed")
    if len(parsed) == 0:
        return False
    return float(parsed.notna().mean()) >= 0.8


def _stable_covariance(matrix: np.ndarray) -> np.ndarray:
    sigma = np.cov(matrix, rowvar=False, ddof=1)
    sigma = np.atleast_2d(np.asarray(sigma, dtype=float))
    sigma = 0.5 * (sigma + sigma.T)
    if not np.all(np.isfinite(sigma)):
        raise OptimizationError("Could not estimate a finite covariance matrix from the CSV")

    eigvals, eigvecs = np.linalg.eigh(sigma)
    eigvals = np.maximum(eigvals, 0.0)
    sigma = (eigvecs * eigvals) @ eigvecs.T
    sigma = 0.5 * (sigma + sigma.T)
    # Tiny ridge keeps the QP strictly convex when histories are short.
    ridge = max(1e-12, 1e-8 * float(np.trace(sigma)) / max(sigma.shape[0], 1))
    sigma = sigma + np.eye(sigma.shape[0]) * ridge
    return sigma


def _minimum_volatility(sigma: np.ndarray, max_weight: float) -> Optional[float]:
    n_assets = sigma.shape[0]
    w = cp.Variable(n_assets)
    problem = cp.Problem(
        cp.Minimize(cp.quad_form(w, sigma)),
        [cp.sum(w) == 1, w >= 0, w <= max_weight],
    )
    status = _solve(problem)
    if status not in {"optimal", "optimal_inaccurate"} or w.value is None:
        return None
    variance = float(w.value @ sigma @ w.value)
    return float(np.sqrt(max(variance, 0.0)))


def _solve_max_return(
    mu: np.ndarray,
    sigma: np.ndarray,
    risk_level: float,
    max_weight: float,
) -> np.ndarray:
    n_assets = len(mu)
    w = cp.Variable(n_assets)
    problem = cp.Problem(
        cp.Maximize(mu @ w),
        [
            cp.sum(w) == 1,
            w >= 0,
            w <= max_weight,
            # Variance cap is DCP-equivalent to volatility <= risk_level.
            cp.quad_form(w, sigma) <= risk_level**2,
        ],
    )
    status = _solve(problem)
    if status not in {"optimal", "optimal_inaccurate"} or w.value is None:
        raise OptimizationError(
            "No feasible portfolio found under given constraints. "
            "Try increasing risk_level or max_weight."
        )
    return np.asarray(w.value, dtype=float)


def _solve(problem: cp.Problem) -> str:
    last_error: Optional[Exception] = None
    for solver_name in SOLVERS:
        solver = getattr(cp, solver_name, None)
        if solver is None:
            continue
        try:
            problem.solve(solver=solver, verbose=False)
            if problem.status in {"optimal", "optimal_inaccurate"}:
                return problem.status
        except Exception as exc:  # noqa: BLE001 - solver backends raise different errors
            last_error = exc
            continue
    if last_error is not None and problem.status is None:
        raise OptimizationError(f"Optimization failed: {last_error}")
    return problem.status or "solver_error"


def _project_weights(weights: np.ndarray, max_weight: float) -> np.ndarray:
    w = np.clip(np.asarray(weights, dtype=float), 0.0, max_weight)
    for _ in range(100):
        total = float(w.sum())
        gap = 1.0 - total
        if abs(gap) <= 1e-12:
            break
        if gap > 0:
            free = w < max_weight - 1e-15
            if not np.any(free):
                break
            w[free] += gap / float(free.sum())
            w = np.minimum(w, max_weight)
        else:
            free = w > 1e-15
            if not np.any(free):
                break
            w[free] += gap / float(free.sum())
            w = np.maximum(w, 0.0)
    total = float(w.sum())
    if total <= 0:
        raise OptimizationError("Optimizer returned invalid weights")
    w = w / total
    w = np.clip(w, 0.0, max_weight)
    w = w / w.sum()
    return w


def _assert_feasible(
    weights: np.ndarray,
    sigma: np.ndarray,
    risk_level: float,
    max_weight: float,
) -> None:
    if np.any(weights < -1e-8) or np.any(weights > max_weight + 1e-6):
        raise OptimizationError("Optimizer returned weights outside [0, max_weight]")
    if abs(float(weights.sum()) - 1.0) > 1e-6:
        raise OptimizationError("Optimizer returned weights that do not sum to 1")
    vol = float(np.sqrt(max(weights @ sigma @ weights, 0.0)))
    if vol > risk_level + 1e-5:
        raise OptimizationError(
            "Optimizer returned a portfolio above the requested risk_level. "
            "Try increasing risk_level or max_weight."
        )


def _round_weights(weights: np.ndarray, max_weight: float) -> np.ndarray:
    rounded = np.round(weights, WEIGHT_DECIMALS)
    rounded[rounded <= 10 ** (-WEIGHT_DECIMALS)] = 0.0
    residual = round(1.0 - float(rounded.sum()), WEIGHT_DECIMALS)
    if residual != 0:
        order = np.argsort(-rounded)
        for idx in order:
            candidate = round(float(rounded[idx] + residual), WEIGHT_DECIMALS)
            if 0 <= candidate <= max_weight + 1e-12:
                rounded[idx] = candidate
                break
    rounded = np.clip(rounded, 0.0, max_weight)
    return rounded
