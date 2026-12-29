import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from main import app
from optimizer import (
    OptimizationError,
    _looks_like_dates,
    _project_weights,
    load_returns_csv,
    optimize_portfolio,
)

client = TestClient(app)


def _sample_csv_bytes() -> bytes:
    with open("sample_returns.csv", "rb") as handle:
        return handle.read()


def _post(csv_bytes: bytes, risk_level: float, max_weight: float, filename: str = "returns.csv"):
    return client.post(
        "/optimize-portfolio",
        files={"file": (filename, csv_bytes, "text/csv")},
        data={"risk_level": str(risk_level), "max_weight": str(max_weight)},
    )


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_assignment_style_request_returns_weights():
    response = _post(_sample_csv_bytes(), risk_level=1.0, max_weight=0.15)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert "optimal_portfolio" in payload
    weights = payload["optimal_portfolio"]
    assert weights
    assert all(0 < w <= 0.15 + 1e-9 for w in weights.values())
    assert abs(sum(weights.values()) - 1.0) < 1e-5


def test_tighter_risk_level_constrains_portfolio():
    loose = _post(_sample_csv_bytes(), risk_level=1.0, max_weight=0.25).json()["optimal_portfolio"]
    tight = _post(_sample_csv_bytes(), risk_level=0.008, max_weight=0.25)
    assert tight.status_code == 200, tight.text
    tight_weights = tight.json()["optimal_portfolio"]

    returns = load_returns_csv(_sample_csv_bytes())
    tickers = list(returns.columns)
    sigma = np.cov(returns.to_numpy(), rowvar=False)

    def vol(weight_map):
        w = np.array([weight_map.get(t, 0.0) for t in tickers])
        return float(np.sqrt(w @ sigma @ w))

    assert vol(tight_weights) <= 0.008 + 1e-4
    assert vol(loose) + 1e-12 >= vol(tight_weights)


def test_infeasible_max_weight():
    response = _post(_sample_csv_bytes(), risk_level=1.0, max_weight=0.05)
    # 10 assets * 0.05 = 0.50 < 1
    assert response.status_code == 400
    assert "max_weight" in response.json()["detail"]


def test_infeasible_risk_level():
    response = _post(_sample_csv_bytes(), risk_level=1e-6, max_weight=0.25)
    assert response.status_code == 400
    assert "risk_level" in response.json()["detail"]


def test_csv_without_date_column():
    csv = "AAPL,MSFT,GOOGL\n0.01,0.02,0.00\n-0.01,0.00,0.01\n0.02,0.01,-0.01\n0.00,0.015,0.005\n"
    response = _post(csv.encode(), risk_level=1.0, max_weight=0.6)
    assert response.status_code == 200, response.text
    assert abs(sum(response.json()["optimal_portfolio"].values()) - 1) < 1e-5


def test_fecha_column_and_semicolon_separator():
    csv = "fecha;AAPL;MSFT;GOOGL\n2023-01-03;0.01;0.02;0.00\n2023-01-04;-0.01;0.00;0.01\n2023-01-05;0.02;0.01;-0.01\n"
    returns = load_returns_csv(csv.encode())
    assert list(returns.columns) == ["AAPL", "MSFT", "GOOGL"]
    response = _post(csv.encode(), risk_level=1.0, max_weight=0.6)
    assert response.status_code == 200, response.text


def test_transposed_ticker_fecha_csv():
    csv = (
        "ticker,2023-01-03,2023-01-04,2023-01-05,2023-01-06\n"
        "AAPL,0.01,-0.01,0.02,0.00\n"
        "MSFT,0.02,0.00,0.01,0.015\n"
        "GOOGL,0.00,0.01,-0.01,0.005\n"
    )
    returns = load_returns_csv(csv.encode())
    assert list(returns.columns) == ["AAPL", "MSFT", "GOOGL"]
    assert returns.shape == (4, 3)


def test_missing_values_are_dropped_not_crashed():
    csv = (
        "date,AAPL,MSFT,GOOGL\n"
        "2023-01-03,0.01,0.02,\n"
        "2023-01-04,-0.01,0.00,0.01\n"
        "2023-01-05,0.02,0.01,-0.01\n"
        "2023-01-06,0.00,0.015,0.005\n"
        "2023-01-09,0.01,0.00,0.002\n"
    )
    response = _post(csv.encode(), risk_level=1.0, max_weight=0.6)
    assert response.status_code == 200, response.text


def test_rejects_invalid_params():
    csv = _sample_csv_bytes()
    assert _post(csv, risk_level=-1, max_weight=0.2).status_code == 400
    assert _post(csv, risk_level=1.0, max_weight=0).status_code == 400
    assert _post(csv, risk_level=1.0, max_weight=1.5).status_code == 400


def test_optimize_respects_max_weight_on_frame():
    returns = load_returns_csv(_sample_csv_bytes())
    weights = optimize_portfolio(returns, risk_level=1.0, max_weight=0.2)
    assert max(weights.values()) <= 0.2 + 1e-9
    assert abs(sum(weights.values()) - 1) < 1e-5


def test_empty_csv():
    with pytest.raises(OptimizationError):
        load_returns_csv(b"")


def test_non_numeric_first_ticker_column_is_rejected():
    csv = (
        "AAPL,MSFT,GOOGL\n"
        "0.01,0.02,0.00\n"
        "bad,0.00,0.01\n"
        "0.02,0.01,-0.01\n"
        "0.00,0.015,0.005\n"
    )
    with pytest.raises(OptimizationError, match="non-numeric"):
        load_returns_csv(csv.encode())
    response = _post(csv.encode(), risk_level=1.0, max_weight=0.6)
    assert response.status_code == 400
    assert "AAPL" in response.json()["detail"]
    assert "non-numeric" in response.json()["detail"]


def test_daily_returns_are_not_treated_as_dates():
    assert _looks_like_dates([0.01, -0.02, 0.03, 0.00]) is False
    assert _looks_like_dates(["2023-01-03", "2023-01-04", "2023-01-05"]) is True


def test_rejects_non_finite_risk_level():
    csv = _sample_csv_bytes()
    nan_response = client.post(
        "/optimize-portfolio",
        files={"file": ("returns.csv", csv, "text/csv")},
        data={"risk_level": "nan", "max_weight": "0.2"},
    )
    inf_response = client.post(
        "/optimize-portfolio",
        files={"file": ("returns.csv", csv, "text/csv")},
        data={"risk_level": "inf", "max_weight": "0.2"},
    )
    assert nan_response.status_code == 400
    assert inf_response.status_code == 400
    assert "risk_level" in nan_response.json()["detail"]
    assert "risk_level" in inf_response.json()["detail"]


def test_project_weights_respects_max_weight():
    projected = _project_weights(np.array([0.9, 0.9, 0.9]), max_weight=0.4)
    assert projected.max() <= 0.4 + 1e-12
    assert abs(projected.sum() - 1.0) < 1e-8


def test_returned_weights_remain_feasible_after_rounding():
    response = _post(_sample_csv_bytes(), risk_level=0.008, max_weight=0.25)
    assert response.status_code == 200, response.text
    weights = response.json()["optimal_portfolio"]
    assert abs(sum(weights.values()) - 1.0) < 1e-6
    assert max(weights.values()) <= 0.25 + 1e-12

    returns = load_returns_csv(_sample_csv_bytes())
    tickers = list(returns.columns)
    sigma = np.cov(returns.to_numpy(), rowvar=False)
    vector = np.array([weights.get(ticker, 0.0) for ticker in tickers])
    vol = float(np.sqrt(vector @ sigma @ vector))
    assert vol <= 0.008 + 1e-4


def _equal_cap_csv(n_assets: int, n_rows: int = 12) -> bytes:
    rng = np.random.default_rng(n_assets)
    columns = [f"T{i}" for i in range(n_assets)]
    frame = pd.DataFrame(rng.normal(0.0003, 0.01, size=(n_rows, n_assets)), columns=columns)
    return frame.to_csv(index=False).encode()


def test_max_weight_equal_to_one_over_n_is_feasible():
    for n_assets in (3, 6, 7, 9, 12):
        max_weight = 1.0 / n_assets
        response = _post(_equal_cap_csv(n_assets), risk_level=1.0, max_weight=max_weight)
        assert response.status_code == 200, (n_assets, response.text)
        weights = response.json()["optimal_portfolio"]
        assert abs(sum(weights.values()) - 1.0) < 1e-9
        assert max(weights.values()) <= max_weight + 1e-6
        assert min(weights.values()) > 0


def test_named_index_column_is_dropped():
    csv = (
        "index,AAPL,MSFT,GOOGL\n"
        "0,0.01,0.02,0.00\n"
        "1,-0.01,0.00,0.01\n"
        "2,0.02,0.01,-0.01\n"
        "3,0.00,0.015,0.005\n"
    )
    returns = load_returns_csv(csv.encode())
    assert list(returns.columns) == ["AAPL", "MSFT", "GOOGL"]
    response = _post(csv.encode(), risk_level=1.0, max_weight=0.6)
    assert response.status_code == 200, response.text
    assert "index" not in response.json()["optimal_portfolio"]


def test_excel_serial_date_column_is_dropped():
    csv = (
        "Day,AAPL,MSFT,GOOGL\n"
        "44927,0.01,0.02,0.00\n"
        "44928,-0.01,0.00,0.01\n"
        "44929,0.02,0.01,-0.01\n"
        "44930,0.00,0.015,0.005\n"
    )
    returns = load_returns_csv(csv.encode())
    assert list(returns.columns) == ["AAPL", "MSFT", "GOOGL"]
    response = _post(csv.encode(), risk_level=1.0, max_weight=0.6)
    assert response.status_code == 200, response.text
    assert "Day" not in response.json()["optimal_portfolio"]


def test_time_and_date_tickers_with_numeric_returns_are_kept():
    csv = "TIME,DATE,GOOGL\n0.01,0.02,0.00\n-0.01,0.00,0.01\n0.02,0.01,-0.01\n0.00,0.015,0.005\n"
    returns = load_returns_csv(csv.encode())
    assert list(returns.columns) == ["TIME", "DATE", "GOOGL"]


def test_duplicate_tickers_are_rejected():
    wide = "AAPL,MSFT,AAPL\n0.01,0.02,0.03\n-0.01,0.00,0.01\n0.02,0.01,-0.01\n0.00,0.015,0.005\n"
    spaced = "AAPL,MSFT, AAPL\n0.01,0.02,0.03\n-0.01,0.00,0.01\n0.02,0.01,-0.01\n0.00,0.015,0.005\n"
    transposed = (
        "ticker,2023-01-03,2023-01-04,2023-01-05,2023-01-06\n"
        "AAPL,0.01,-0.01,0.02,0.00\n"
        "AAPL,0.02,0.00,0.01,0.015\n"
        "GOOGL,0.00,0.01,-0.01,0.005\n"
    )
    for csv in (wide, spaced, transposed):
        with pytest.raises(OptimizationError, match="duplicate tickers"):
            load_returns_csv(csv.encode())
        response = _post(csv.encode(), risk_level=1.0, max_weight=0.6)
        assert response.status_code == 400
        assert "duplicate tickers" in response.json()["detail"]


def test_rejects_non_finite_returns():
    csv = "AAPL,MSFT,GOOGL\ninf,0.02,0.00\n-0.01,0.00,0.01\n0.02,0.01,-0.01\n0.00,0.015,0.005\n"
    with pytest.raises(OptimizationError, match="non-finite"):
        load_returns_csv(csv.encode())
    response = _post(csv.encode(), risk_level=1.0, max_weight=0.6)
    assert response.status_code == 400
    assert "non-finite" in response.json()["detail"]


def test_rejects_oversized_risk_level():
    response = _post(_sample_csv_bytes(), risk_level=1e155, max_weight=0.15)
    assert response.status_code == 400
    assert "risk_level" in response.json()["detail"]


def test_rejects_oversized_csv():
    oversized = b"AAPL,MSFT\n" + b"0" * (5 * 1024 * 1024)
    response = _post(oversized, risk_level=1.0, max_weight=0.6)
    assert response.status_code == 400
    assert "5 MB" in response.json()["detail"]


def test_unexpected_errors_do_not_leak_internals(monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("secret solver state")

    monkeypatch.setattr("main.solve_portfolio", boom)
    response = _post(_sample_csv_bytes(), risk_level=1.0, max_weight=0.15)
    assert response.status_code == 500
    assert response.json()["detail"] == "Optimization failed"
    assert "secret solver state" not in response.text
