"""Train, score, record and deploy models."""
import itertools
import sqlite3
import threading
import traceback
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

import ml

BASE = Path(__file__).parent
DB = BASE / "demo.db"
RUN_DIR = BASE / "models" / "runs"
# daily data: the yearly cycle is handled by K Fourier pairs, so P = D = Q = 0
P_RANGE, Q_RANGE, K_RANGE = range(4), range(4), range(1, 4)
status = {"running": False, "message": ""}
lock = threading.Lock()


def connect():
    conn = sqlite3.connect(DB, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def init():
    with connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS model_runs (
            id INTEGER PRIMARY KEY, feature TEXT, train_start INTEGER, train_end INTEGER,
            test_year INTEGER, test_last TEXT, p INTEGER, d INTEGER, q INTEGER,
            P_s INTEGER, D_s INTEGER, Q_s INTEGER, K INTEGER, aic REAL, mae REAL,
            rmse REAL, bias REAL, baseline_mae REAL, created TEXT,
            active INTEGER DEFAULT 0)""")


def runs():
    with connect() as conn:
        return conn.execute(
            "SELECT * FROM model_runs ORDER BY feature, test_year DESC, test_last DESC, mae").fetchall()


def deploy(run_id):
    with connect() as conn:
        row = conn.execute("SELECT feature FROM model_runs WHERE id = ?", (run_id,)).fetchone()
        if row and (RUN_DIR / f"{run_id}.pkl").exists():
            conn.execute("UPDATE model_runs SET active = (id = ?) WHERE feature = ?",
                         (run_id, row["feature"]))
            return True
    return False


def delete(run_id):
    """Remove a run and its model file. A model in use is never deleted."""
    with connect() as conn:
        done = conn.execute("DELETE FROM model_runs WHERE id = ? AND active = 0",
                            (run_id,)).rowcount
    if done:
        (RUN_DIR / f"{run_id}.pkl").unlink(missing_ok=True)
    return bool(done)


def use_original(column):
    with connect() as conn:
        conn.execute("UPDATE model_runs SET active = 0 WHERE feature = ?", (column,))


def read_series(column):
    with connect() as conn:  # column is checked by the caller
        df = pd.read_sql(f"SELECT date, {column} FROM weather ORDER BY date", conn,
                         parse_dates=["date"], index_col="date")
    return df[column].asfreq("D")


def train_one(column, first, last, test_year):
    series = read_series(column)
    train = series[f"{first}":f"{last}"].interpolate()
    test = series[f"{test_year}":f"{test_year}"].dropna()
    if len(train) < 365 * (last - first + 1) - 5 or test.empty:
        raise ValueError("not enough data for those years")
    y = np.log1p(train) if column in ml.LOG_COLUMNS else train

    best = None
    for p, q, K in itertools.product(P_RANGE, Q_RANGE, K_RANGE):
        status["message"] = f"{column}: trying p={p}, q={q}, K={K}"
        try:
            fit = SARIMAX(y, exog=ml.fourier(y.index, 2 * K), order=(p, 0, q),
                          trend="c").fit(disp=False)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if np.isfinite(fit.aic) and (best is None or fit.aic < best[0].aic):
            best = (fit, p, q, K)
    if best is None:
        raise ValueError("no model could be fitted")
    fit, p, q, K = best

    window = series[pd.Timestamp(f"{test_year}-01-01") - pd.Timedelta(days=90):test.index[-1]]
    pred = ml._restore(column, ml._apply(fit, column, window).fittedvalues)[test.index]
    error = pred - test
    baseline = (series.interpolate().shift(1)[test.index] - test).abs().mean()
    values = (column, first, last, test_year, str(test.index[-1].date()), p, 0, q, 0, 0, 0, K,
              float(fit.aic), float(error.abs().mean()), float((error ** 2).mean() ** 0.5),
              float(error.mean()), float(baseline), datetime.now().strftime("%Y-%m-%d %H:%M"))
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        used = [int(f.stem) for f in RUN_DIR.glob("*.pkl") if f.stem.isdigit()]
        top = conn.execute("SELECT COALESCE(MAX(id), 0) FROM model_runs").fetchone()[0]
        new_id = max([top, *used]) + 1
        run_id = conn.execute(
            "INSERT INTO model_runs (id, feature, train_start, train_end, test_year, test_last, "
            "p, d, q, P_s, D_s, Q_s, K, aic, mae, rmse, bias, baseline_mae, created) "
            f"VALUES (?,{','.join('?' * len(values))})", (new_id, *values)).lastrowid
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        fit.save(str(RUN_DIR / f"{run_id}.pkl"))  # a failed save cancels the row


def start(columns, first, last, test_year):
    """Train in the background. Returns False if a job is already running."""
    with lock:
        if status["running"]:
            return False
        status.update(running=True, message="Starting")

    def job():
        problems = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for column in columns:
                try:
                    train_one(column, first, last, test_year)
                except Exception as e:
                    traceback.print_exc()
                    problems.append(f"{column}: {e}")
        status.update(running=False,
                      message="; ".join(problems) or "Training finished.")

    threading.Thread(target=job, daemon=True).start()
    return True
