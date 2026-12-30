from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

DATA_FILE = Path("weather_data.csv")
TRACK_FILE = Path("last_inserted_date.csv")

# start the day after the last inserted date, or from 2010 on the first run
if TRACK_FILE.exists() and DATA_FILE.exists():
    last = pd.read_csv(TRACK_FILE)["last_date"].iloc[-1]
    start = date.fromisoformat(last) + timedelta(days=1)
else:
    start = date(2010, 1, 1)
end = date.today() - timedelta(days=1)

if start > end:
    raise SystemExit("Already up to date")

r = requests.get("https://power.larc.nasa.gov/api/temporal/daily/point", timeout=120, params={
    "parameters": "T2M,T2M_MAX,T2M_MIN,RH2M,PRECTOTCORR,WS2M,PS,ALLSKY_SFC_SW_DWN",
    "community": "AG",
    "latitude": 8.5241, "longitude": 76.9366,  # Trivandrum
    "start": f"{start:%Y%m%d}",
    "end": f"{end:%Y%m%d}",
    "format": "JSON",
})
r.raise_for_status()
payload = r.json()
fill = payload.get("header", {}).get("fill_value", -999)  # NASA's missing-value marker

new = pd.DataFrame(payload["properties"]["parameter"])
new.index = pd.to_datetime(new.index, format="%Y%m%d").strftime("%Y-%m-%d")
new.index.name = "date"
new = new.replace(fill, float("nan")).dropna()  # drop rows with any missing value

if new.empty:
    raise SystemExit("No complete new rows yet")

if DATA_FILE.exists():
    new = pd.concat([pd.read_csv(DATA_FILE, index_col="date"), new])
data = new[~new.index.duplicated(keep="last")].sort_index()  # one row per date

data.to_csv(DATA_FILE)
pd.DataFrame({"last_date": [data.index[-1]]}).to_csv(TRACK_FILE, index=False)
print(f"{len(data)} rows saved, last date {data.index[-1]}")