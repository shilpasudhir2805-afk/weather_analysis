import secrets
import sqlite3
import subprocess
import sys
from datetime import date, timedelta
from functools import wraps

import pandas as pd
from flask import Flask, abort, flash, g, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

import ml
import training

app = Flask(__name__)
app.secret_key = secrets.token_hex(32)  # logins reset when the server restarts
app.config["DATABASE"] = "demo.db"

# slug: (menu label, database column, unit)
FEATURES = {
    "temperature": ("Temperature", "T2M", "°C"),
    "wind": ("Wind", "WS2M", "m/s"),
    "precipitation": ("Precipitation", "PRECTOTCORR", "mm/day"),
    "humidity": ("Humidity", "RH2M", "%"),
    "pressure": ("Pressure", "PS", "kPa"),
    "solar": ("Solar", "ALLSKY_SFC_SW_DWN", "MJ/m²/day"),
}

# admin section: (title, button label), all dummy for now
ADMIN_PAGES = {
    "retraining": ("Model retraining", "Retrain model"),
    "data": ("Data update", "Update data"),
}


def db():
    if "db" not in g:
        g.db = sqlite3.connect(app.config["DATABASE"])
    return g.db


@app.teardown_appcontext
def close_db(_):
    if "db" in g:
        g.pop("db").close()


def init_db():
    db().execute("""CREATE TABLE IF NOT EXISTS login (
        id INTEGER PRIMARY KEY,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL)""")
    db().commit()


@app.context_processor
def shared():
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(16)
    return {"features": FEATURES, "admin_pages": ADMIN_PAGES, "csrf": session["csrf"]}


@app.before_request
def check_csrf():
    if request.method == "POST" and (
        not session.get("csrf") or request.form.get("csrf") != session["csrf"]
    ):
        abort(400)


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("signin"))
        if session.get("role") != "admin":
            abort(403)
        return view(*args, **kwargs)
    return wrapped


def monthly(column):
    try:  # column comes only from FEATURES, never from the user
        return db().execute(
            f"SELECT substr(date, 1, 7), ROUND(AVG({column}), 2) FROM weather GROUP BY 1 ORDER BY 1"
        ).fetchall()
    except sqlite3.OperationalError:
        return []


@app.route("/")
def home():
    try:
        latest = db().execute(
            "SELECT date, T2M, WS2M, PRECTOTCORR, RH2M, PS, ALLSKY_SFC_SW_DWN "
            "FROM weather ORDER BY date DESC LIMIT 1").fetchone()
    except sqlite3.OperationalError:
        latest = None
    return render_template("home.html", latest=latest)


@app.route("/feature/<slug>")
def feature(slug):
    if slug not in FEATURES:
        abort(404)
    label, column, unit = FEATURES[slug]
    return render_template("feature.html", label=label, unit=unit, rows=monthly(column))


def daily(column):
    try:  # column comes only from FEATURES
        df = pd.read_sql(f"SELECT date, {column} FROM weather ORDER BY date", db(),
                         parse_dates=["date"], index_col="date")
    except pd.errors.DatabaseError:
        return pd.Series(dtype=float)
    return df[column].asfreq("D")


def chosen_feature():
    slug = request.args.get("feature", "temperature")
    if slug not in FEATURES:
        abort(404)
    return slug


@app.route("/forecast")
def forecast():
    slug = chosen_feature()
    label, column, unit = FEATURES[slug]
    days = min(max(request.args.get("days", 7, type=int), 1), 30)
    series = daily(column).loc[:pd.Timestamp(date.today())]
    rows, trained, last, error = [], None, None, None
    try:
        if series.dropna().empty:
            raise ValueError("No weather data in demo.db.")
        series = series[:series.last_valid_index()]
        last = series.index[-1].date()
        pred, trained = ml.forecast(column, series, days)
        rows = [(d.strftime("%Y-%m-%d"), round(float(v), 2)) for d, v in pred.items()]
    except FileNotFoundError:
        error = f"No saved model for {label}. Train it first."
    except ValueError as e:
        error = str(e)
    return render_template("forecast.html", slug=slug, label=label, unit=unit, days=days,
                           rows=rows, trained=trained, last=last, error=error)


@app.route("/compare")
def compare():
    slug = chosen_feature()
    label, column, unit = FEATURES[slug]
    series = daily(column)
    last = series.last_valid_index()
    last_day = last.date() if last is not None else date.today()
    end = request.args.get("end", last_day, type=date.fromisoformat)
    start = request.args.get("start", end - timedelta(days=89), type=date.fromisoformat)
    rows, stats, trained, error = [], None, None, None
    try:
        if last is None:
            raise ValueError("No weather data in demo.db.")
        if start > end or (end - start).days > 1100:
            raise ValueError("Pick a start before the end, at most 3 years apart.")
        table, trained = ml.compare(column, series, pd.Timestamp(start), pd.Timestamp(end))
        if table.empty:
            raise ValueError("No actual data between those dates.")
        diff = table["difference"]
        stats = {
            "Average error": diff.abs().mean(),
            "RMSE": (diff ** 2).mean() ** 0.5,
            "Bias (predicted minus actual)": diff.mean(),
            "Error if using yesterday's value": (table["yesterday"] - table["actual"]).abs().mean(),
        }
        rows = [(d.strftime("%Y-%m-%d"), round(float(r.predicted), 2),
                 round(float(r.actual), 2), round(float(r.difference), 2))
                for d, r in table.iterrows()]
    except FileNotFoundError:
        error = f"No saved model for {label}. Train it first."
    except (ValueError, OverflowError) as e:
        error = str(e)
    overlap = bool(rows) and start <= trained[1] and end >= trained[0]
    return render_template("compare.html", slug=slug, label=label, unit=unit, start=start,
                           end=end, rows=rows, stats=stats, trained=trained,
                           overlap=overlap, error=error)


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if not name or len(password) < 8:
            flash("Enter a username and a password of at least 8 characters.")
        else:
            try:
                # one statement, so only the very first account can become admin
                db().execute(
                    "INSERT INTO login (username, password_hash, role) SELECT ?, ?, "
                    "CASE WHEN EXISTS (SELECT 1 FROM login) THEN 'user' ELSE 'admin' END",
                    (name, generate_password_hash(password)))
                db().commit()
                flash("Account created. Sign in to continue.")
                return redirect(url_for("signin"))
            except sqlite3.IntegrityError:
                flash("That username is taken. Choose another.")
    return render_template("auth.html", title="Sign up")


@app.route("/signin", methods=["GET", "POST"])
def signin():
    if request.method == "POST":
        row = db().execute(
            "SELECT username, password_hash, role FROM login WHERE username = ?",
            (request.form.get("username", "").strip(),)).fetchone()
        if row and check_password_hash(row[1], request.form.get("password", "")):
            session.clear()
            session["user"], session["role"] = row[0], row[2]
            return redirect(url_for("admin" if row[2] == "admin" else "home"))
        flash("Wrong username or password.")
    return render_template("auth.html", title="Sign in")


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("home"))


def last_date():
    try:
        return db().execute("SELECT MAX(date) FROM weather").fetchone()[0]
    except sqlite3.OperationalError:
        return None


def update_data():
    """Download new days, then load the CSV into demo.db."""
    for script in ["power_collector.py", "to_dbs.py"]:
        print(f">>> starting {script}", flush=True)
        try:
            run = subprocess.run([sys.executable, script], cwd=app.root_path,
                                 capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            flash(f"{script}: took too long and was stopped.")
            return
        print(f">>> {script} finished, exit code {run.returncode}\n{run.stdout}{run.stderr}", flush=True)
        lines = (run.stdout + run.stderr).strip().splitlines()
        flash(f"{script}: {lines[-1] if lines else 'done'}")


def retraining_action():
    action = request.form.get("action")
    columns = [f[1] for f in FEATURES.values()]
    if action == "deploy":
        ok = training.deploy(request.form.get("run_id", type=int))
        flash("Model deployed." if ok else "That model file is missing.")
    elif action == "delete":
        ok = training.delete(request.form.get("run_id", type=int))
        flash("Model deleted." if ok else "A model in use can't be deleted.")
    elif action == "original" and request.form.get("column") in columns:
        training.use_original(request.form["column"])
        flash("Original model restored.")
    elif action == "train":
        first, last, test = (request.form.get(k, type=int) for k in ("first", "last", "test"))
        chosen = request.form.get("column")
        if None in (first, last, test) or not 2010 <= first <= last < test <= date.today().year:
            flash("Use years from 2010, with the test year after the training years.")
        elif chosen != "all" and chosen not in columns:
            flash("Choose a feature.")
        elif training.start(columns if chosen == "all" else [chosen], first, last, test):
            flash("Training started.")
        else:
            flash("Training is already running.")


@app.route("/admin", methods=["GET", "POST"])
@app.route("/admin/<page>", methods=["GET", "POST"])
@admin_required
def admin(page="retraining"):
    if page not in ADMIN_PAGES:
        abort(404)
    if request.method == "POST":
        if page == "data":
            update_data()
        else:
            retraining_action()
        return redirect(url_for("admin", page=page))
    return render_template("admin.html", page=page, last=last_date(), job=training.status,
                           runs=training.runs(),
                           names={f[1]: f[0] for f in FEATURES.values()})


with app.app_context():
    init_db()
    training.init()

if __name__ == "__main__":
    app.run(debug=True)
