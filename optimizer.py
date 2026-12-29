"""Mean-variance portfolio optimization from a daily-returns CSV."""

from __future__ import annotations

import csv
import io
import math
from typing import Dict, Iterable, Optional

import cvxpy as cp
import numpy as np
import pandas as pd

DATE_COLUMN_NAMES = {"date", "fecha", "time", "timestamp", "datetime", "dates"}
MIN_OBSERVATIONS = 2
WEIGHT_DECIMALS = 6
WEIGHT_SCALE = 10 ** WEIGHT_DECIMALS
WEIGHT_TICK = 10 ** (-WEIGHT_DECIMALS)
MAX_RISK_LEVEL = 1_000_000.0
SOLVERS = ("CLARABEL", "SCS")


class OptimizationError(ValueError):
    """Raised when inputs or constraints cannot produce a valid portfolio."""


def load_returns_csv(content: bytes) -> pd.DataFrame:
    """Parse a returns CSV into a date-by-ticker DataFrame of daily returns."""
    if not content or not content.strip():
        raise OptimizationError("CSV file is empty")

    df = _read_csv(content)
    df = _normalize_orientation(df)
    _reject_duplicate_tickers(df.columns)

    df = _coerce_returns(df)

    if df.shape[1] < 2:
        raise OptimizationError("CSV must contain at least 2 numeric return series (tickers)")
    if df.shape[0] < MIN_OBSERVATIONS:
        raise OptimizationError(
            f"CSV must contain at least {MIN_OBSERVATIONS} overlapping daily return rows"
        )

    return df


def optimize_portfolio(
    returns: pd.DataFrame,
    risk_level: float,
    max_weight: float,
) -> Dict[str, float]:
    """Maximize expected return subject to volatility, budget, and weight caps."""
    if not math.isfinite(risk_level) or risk_level <= 0 or risk_level > MAX_RISK_LEVEL:
        raise OptimizationError(
            f"risk_level must be a positive finite number no greater than {MAX_RISK_LEVEL:g}"
        )
    if not math.isfinite(max_weight) or not (0 < max_weight <= 1):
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

    chosen = weights
    try:
        rounded = _round_weights(weights, max_weight)
        _assert_feasible(
            rounded,
            sigma,
            risk_level,
            max_weight,
            weight_slack=WEIGHT_TICK,
            sum_slack=WEIGHT_TICK,
        )
        chosen = rounded
    except OptimizationError:
        chosen = weights

    portfolio = {
        ticker: float(weight)
        for ticker, weight in zip(tickers, chosen)
        if weight > 0
    }
    if abs(sum(portfolio.values()) - 1.0) > 1e-6:
        raise OptimizationError("Optimizer returned weights that do not sum to 1")
    return portfolio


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
                _reject_duplicate_tickers(_csv_header_fields(text, sep))
                return df
    detail = f": {last_error}" if last_error else ""
    raise OptimizationError(f"Invalid CSV file{detail}")


def _csv_header_fields(text: str, sep: str) -> list[str]:
    reader = csv.reader(io.StringIO(text), delimiter=sep)
    try:
        header = next(reader)
    except StopIteration:
        return []
    return [str(field).strip() for field in header]


def _reject_duplicate_tickers(columns: Iterable) -> None:
    seen: Dict[str, int] = {}
    dupes = []
    for column in columns:
        name = str(column).strip()
        if not name or name.lower().startswith("unnamed"):
            continue
        seen[name] = seen.get(name, 0) + 1
        if seen[name] == 2:
            dupes.append(name)
    if dupes:
        raise OptimizationError(f"CSV contains duplicate tickers: {', '.join(sorted(dupes))}")


def _normalize_orientation(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    first_name = df.columns[0]
    first_values = df.iloc[:, 0]
    rest_headers_are_dates = _looks_like_dates(df.columns[1:])
    first_values_are_dates = _looks_like_dates(first_values)
    first_name_lower = first_name.lower()
    first_values_are_numeric_returns = _is_mostly_numeric(first_values)

    drop_label_column = (
        first_values_are_dates
        or first_name_lower.startswith("unnamed")
        or first_name == ""
        or _looks_like_row_index(first_values)
        or _looks_like_excel_serial_dates(first_values)
        or (first_name_lower in DATE_COLUMN_NAMES and not first_values_are_numeric_returns)
    )

    # Wide format: optional date/index column, tickers as headers.
    if drop_label_column:
        df = df.iloc[:, 1:]
    # Transposed format: tickers in the first column, dates as headers.
    elif first_name_lower in {"ticker", "tickers", "asset", "symbol"} or (
        rest_headers_are_dates and not first_values_are_numeric_returns
    ):
        tickers = first_values.astype(str).str.strip()
        df = df.iloc[:, 1:]
        df.index = tickers
        df = df.T

    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c and not c.lower().startswith("unnamed")]]
    return df


def _coerce_returns(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.apply(pd.to_numeric, errors="coerce")
    if bool(np.isinf(numeric.to_numpy(dtype=float)).any()):
        raise OptimizationError("CSV contains non-finite return values")

    for column in df.columns:
        original = df[column]
        if isinstance(original, pd.DataFrame):
            raise OptimizationError(f"CSV contains duplicate tickers: {column}")
        missing = original.isna() | original.astype(str).str.strip().isin({"", "nan", "None", "NaN"})
        invalid = numeric[column].isna() & ~missing
        if bool(invalid.any()):
            raise OptimizationError(
                f"CSV column '{column}' contains non-numeric return values"
            )
        if bool(numeric[column].isna().all()):
            raise OptimizationError(
                f"CSV column '{column}' does not contain numeric daily returns"
            )

    numeric = numeric.dropna(axis=0, how="all")
    # Keep only dates where every remaining asset has a return.
    numeric = numeric.dropna(axis=0, how="any")
    if numeric.empty:
        raise OptimizationError("CSV does not contain usable numeric daily returns")
    return numeric


def _is_mostly_numeric(series: pd.Series) -> bool:
    coerced = pd.to_numeric(series, errors="coerce")
    if len(series) == 0:
        return False
    return float(coerced.notna().mean()) >= 0.8


def _looks_like_dates(values: Iterable) -> bool:
    items = [str(value).strip() for value in values]
    if not items:
        return False
    # Plain numbers, including daily returns, are not calendar dates.
    if _is_mostly_numeric(pd.Series(items)):
        return False
    parsed = pd.to_datetime(pd.Index(items), errors="coerce", utc=False, format="mixed")
    if float(parsed.notna().mean()) < 0.8:
        return False
    years = parsed.dropna().year
    if len(years) == 0:
        return False
    return float(((years >= 1900) & (years <= 2100)).mean()) >= 0.8


def _numeric_series(values: Iterable) -> Optional[np.ndarray]:
    coerced = pd.to_numeric(pd.Series(list(values)), errors="coerce")
    if len(coerced) == 0 or float(coerced.notna().mean()) < 0.8:
        return None
    vals = coerced.dropna().to_numpy(dtype=float)
    if len(vals) < 2 or not np.all(np.isfinite(vals)):
        return None
    return vals


def _looks_like_row_index(values: Iterable) -> bool:
    vals = _numeric_series(values)
    if vals is None:
        return False
    if not np.allclose(vals, np.round(vals), atol=1e-9):
        return False
    ints = np.round(vals).astype(np.int64)
    if ints.min() < 0:
        return False
    diffs = np.diff(ints)
    if diffs.size == 0 or not np.all(diffs > 0):
        return False
    if float(np.median(diffs)) > 3:
        return False
    # Row numbers stay small; prices and Excel serials do not.
    return bool(ints.max() <= max(len(ints) * 3, 1000))


def _looks_like_excel_serial_dates(values: Iterable) -> bool:
    vals = _numeric_series(values)
    if vals is None:
        return False
    if not np.allclose(vals, np.round(vals), atol=1e-9):
        return False
    if float(vals.min()) < 10000 or float(vals.max()) > 80000:
        return False
    diffs = np.diff(vals)
    if diffs.size == 0 or not np.all(diffs >= 0) or np.all(diffs == 0):
        return False
    return True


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
    variance_cap = risk_level**2
    if not math.isfinite(variance_cap):
        raise OptimizationError(
            f"risk_level must be a positive finite number no greater than {MAX_RISK_LEVEL:g}"
        )
    problem = cp.Problem(
        cp.Maximize(mu @ w),
        [
            cp.sum(w) == 1,
            w >= 0,
            w <= max_weight,
            # Variance cap is DCP-equivalent to volatility <= risk_level.
            cp.quad_form(w, sigma) <= variance_cap,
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
    if abs(float(w.sum()) - 1.0) > 1e-8:
        raise OptimizationError("Optimizer returned weights that do not sum to 1")
    if np.any(w < -1e-12) or np.any(w > max_weight + 1e-12):
        raise OptimizationError("Optimizer returned weights outside [0, max_weight]")
    return w


def _assert_feasible(
    weights: np.ndarray,
    sigma: np.ndarray,
    risk_level: float,
    max_weight: float,
    weight_slack: float = 1e-6,
    sum_slack: float = 1e-6,
) -> None:
    if np.any(weights < -1e-8) or np.any(weights > max_weight + weight_slack):
        raise OptimizationError("Optimizer returned weights outside [0, max_weight]")
    if abs(float(weights.sum()) - 1.0) > sum_slack:
        raise OptimizationError("Optimizer returned weights that do not sum to 1")
    vol = float(np.sqrt(max(weights @ sigma @ weights, 0.0)))
    if vol > risk_level + 1e-5:
        raise OptimizationError(
            "Optimizer returned a portfolio above the requested risk_level. "
            "Try increasing risk_level or max_weight."
        )


def _max_weight_ticks(max_weight: float) -> int:
    return max(int(math.ceil(max_weight * WEIGHT_SCALE - 1e-9)), 0)


def _round_weights(weights: np.ndarray, max_weight: float) -> np.ndarray:
    raw_weights = np.clip(np.asarray(weights, dtype=float), 0.0, None)
    n_assets = int(raw_weights.size)
    max_ticks = _max_weight_ticks(max_weight)
    if n_assets == 0 or n_assets * max_ticks < WEIGHT_SCALE:
        raise OptimizationError("Optimizer returned weights that do not sum to 1")

    raw = np.minimum(raw_weights, max_weight) * WEIGHT_SCALE
    raw = np.minimum(raw, float(max_ticks))
    ticks = np.floor(raw + 1e-12).astype(int)
    ticks = np.clip(ticks, 0, max_ticks)
    remainders = raw - np.floor(raw + 1e-12)

    shortfall = WEIGHT_SCALE - int(ticks.sum())
    if shortfall > 0:
        _distribute_ticks(ticks, remainders, shortfall, max_ticks, add=True)
    elif shortfall < 0:
        _distribute_ticks(ticks, remainders, -shortfall, max_ticks, add=False)

    if int(ticks.sum()) != WEIGHT_SCALE:
        raise OptimizationError("Optimizer returned weights that do not sum to 1")
    if np.any(ticks < 0) or np.any(ticks > max_ticks):
        raise OptimizationError("Optimizer returned weights outside [0, max_weight]")
    return ticks.astype(float) / WEIGHT_SCALE


def _distribute_ticks(
    ticks: np.ndarray,
    remainders: np.ndarray,
    amount: int,
    max_ticks: int,
    add: bool,
) -> None:
    if amount <= 0:
        return
    if add:
        order = np.argsort(-remainders)
    else:
        order = np.argsort(remainders)
    for idx in order:
        if amount <= 0:
            break
        if add:
            room = max_ticks - int(ticks[idx])
        else:
            room = int(ticks[idx])
        if room <= 0:
            continue
        delta = min(room, amount)
        ticks[idx] += delta if add else -delta
        amount -= delta
    if amount > 0:
        # Second pass ignores remainder order and uses any remaining capacity.
        for idx in range(len(ticks)):
            if amount <= 0:
                break
            if add:
                room = max_ticks - int(ticks[idx])
            else:
                room = int(ticks[idx])
            if room <= 0:
                continue
            delta = min(room, amount)
            ticks[idx] += delta if add else -delta
            amount -= delta
