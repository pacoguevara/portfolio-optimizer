import math

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from optimizer import OptimizationError, load_returns_csv, optimize_portfolio as solve_portfolio

app = FastAPI(title="Portfolio Optimization Service", version="1.1.0")


@app.get("/")
async def root():
    return {
        "service": "Portfolio Optimization Service",
        "endpoint": "POST /optimize-portfolio",
        "docs": "/docs",
        "health": "/health",
    }


@app.post("/optimize-portfolio")
async def optimize_portfolio(
    file: UploadFile = File(...),
    risk_level: float = Form(...),
    max_weight: float = Form(...),
):
    if not math.isfinite(risk_level) or risk_level <= 0:
        raise HTTPException(status_code=400, detail="risk_level must be a positive finite number")
    if not math.isfinite(max_weight) or not (0 < max_weight <= 1):
        raise HTTPException(status_code=400, detail="max_weight must be between 0 and 1")

    try:
        content = await file.read()
        returns = load_returns_csv(content)
        optimal_portfolio = solve_portfolio(returns, risk_level, max_weight)
    except OptimizationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Optimization failed: {exc}") from exc

    return JSONResponse(content={"optimal_portfolio": optimal_portfolio})


@app.get("/health")
async def health():
    return {"status": "ok"}
