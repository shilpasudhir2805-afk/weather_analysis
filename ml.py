"""Use the saved SARIMAX models for forecasting and comparison."""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAXResults

MODEL_DIR = Path(__file__).parent / "models"
LOG_COLUMNS = {"PRECTOTCORR"}


def fourier(index, k_exog):
    t = (index - pd.Timestamp("2010-01-01")).days
    return pd.DataFrame(
        {f"{name}{k}": f(2 * np.pi * k * t / 365.25)
         for k in range(1, k_exog // 2 + 1)
         for name, f in (("sin", np.sin), ("cos", np.cos))},
        index=index)


def load(column):
    path = MODEL_DIR / f"{column}.pkl"  # original model
    conn = sqlite3.connect(MODEL_DIR.parent / "demo.db", timeout=30)
    try:
        row = conn.execute("SELECT id FROM model_runs WHERE feature = ? AND active = 1",
                           (column,)).fetchone()
        if row:  # deployed model
            path = MODEL_DIR / "runs" / f"{row[0]}.pkl"
    except sqlite3.OperationalError:
        pass  # no runs recorded yet
    finally:
        conn.close()
    return SARIMAXResults.load(str(path))


def training_range(model):
    dates = model.model._index
    return dates[0].date(), dates[-1].date()


def _apply(model, column, series):
    """Run the trained parameters over other data, without refitting."""
    y = series.interpolate()
    if column in LOG_COLUMNS:
        y = np.log1p(y)
    return model.apply(y, exog=fourier(y.index, model.model.k_exog))


def _restore(column, values):
    return np.expm1(values).clip(lower=0) if column in LOG_COLUMNS else values


def forecast(column, series, days):
    model = load(column)
    fit = _apply(model, column, series.iloc[-730:])
    future = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=days)
    pred = fit.forecast(days, exog=fourier(future, model.model.k_exog))
    return _restore(column, pred), training_range(model)


def compare(column, series, start, end):
    """One-day-ahead prediction for each day from start to end."""
    model = load(column)
    window = series[start - pd.Timedelta(days=90):end]  # 90 days of warm-up
    pred = _restore(column, _apply(model, column, window).fittedvalues)[start:end]
    table = pd.DataFrame({
        "predicted": pred,
        "actual": series[start:end],
        "yesterday": series.interpolate().shift(1)[start:end],
    }).dropna()
    table["difference"] = table["predicted"] - table["actual"]
    return table, training_range(model)
