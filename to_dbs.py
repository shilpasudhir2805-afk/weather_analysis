import sqlite3
import pandas as pd

df = pd.read_csv("weather_data.csv")

with sqlite3.connect("demos.db") as conn:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS weather (
            date TEXT PRIMARY KEY,
            T2M REAL, T2M_MAX REAL, T2M_MIN REAL, RH2M REAL,
            PRECTOTCORR REAL, WS2M REAL, PS REAL, ALLSKY_SFC_SW_DWN REAL
        )
    """)
    cols = ", ".join(df.columns)
    marks = ", ".join("?" * len(df.columns))
    conn.executemany(
        f"INSERT OR REPLACE INTO weather ({cols}) VALUES ({marks})",
        df.values.tolist(),
    )
    print(conn.execute("SELECT COUNT(*), MIN(date), MAX(date) FROM weather").fetchone())

conn.close()