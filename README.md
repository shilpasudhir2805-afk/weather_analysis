# weather_analysis

A Flask web app that shows daily weather history for Trivandrum (Thiruvananthapuram), Kerala, and forecasts it with SARIMAX time-series models. The data comes from [NASA POWER](https://power.larc.nasa.gov/) (gridded estimates, not weather-station readings) for 8.5241° N, 76.9366° E, starting on 1 January 2010.

## Features

- **Home:** values for the latest complete day.
- **Feature pages:** a chart of monthly averages for each variable.
- **Forecast:** predictions for 1 to 30 days after the last day of data.
- **Compare:** one-day-ahead predictions against actual values, with average error, RMSE, bias and a "use yesterday's value" baseline.
- **Accounts:** sign up, sign in and log out, with hashed passwords and CSRF checks.
- **Admin:** a data update button. The model retraining screen is a placeholder and changes nothing.

| Variable | Column | Unit |
|---|---|---|
| Temperature | `T2M` | °C |
| Wind speed | `WS2M` | m/s |
| Precipitation | `PRECTOTCORR` | mm/day |
| Humidity | `RH2M` | % |
| Surface pressure | `PS` | kPa |
| Solar radiation | `ALLSKY_SFC_SW_DWN` | MJ/m²/day |

The data also includes daily maximum and minimum temperature (`T2M_MAX`, `T2M_MIN`), which the app does not display.

## Tech stack

Python, Flask, SQLite, pandas, NumPy, statsmodels, Jinja templates and Chart.js 4.4.1 (loaded from a CDN).

## Project structure

```
weather_app/
├── app.py                  # Flask routes, authentication, admin actions
├── ml.py                   # Loads saved models; forecast and compare
├── power_collector.py      # Downloads new days from NASA POWER into the CSV
├── to_dbs.py               # Loads the CSV into demo.db
├── test.py                 # Prints the latest date NASA has for each variable (not a unit test)
├── research.ipynb          # Model selection, evaluation and training
├── models/                 # One saved SARIMAX model (.pkl) per variable
├── templates/              # Pages and partials
├── static/style.css
├── weather_data.csv        # Daily weather data
├── last_inserted_date.csv  # Where the next download starts from
├── best_orders.csv         # Orders from the first model search
├── demo.db                 # SQLite database
└── requirements.txt
```

## Setup

Run all commands from the project folder, because the scripts use relative paths.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install requests            # needed by the data download, not yet in requirements.txt

python power_collector.py       # download any new days
python to_dbs.py                # load them into demo.db
python app.py
```

Open <http://127.0.0.1:5000>.

### Admin account

The first account created in an empty `login` table becomes the admin. Later accounts are normal users. Passwords need at least 8 characters. If you are using a copied `demo.db` that already has an account, new sign-ups will not be admins.

## Updating data

Run the two scripts above, or sign in as admin and use **Data update → Update data**. The download covers dates up to yesterday and keeps only rows where every variable is available, so the latest date can lag by several days.

## Models

Each variable has its own SARIMAX model with sine and cosine (Fourier) terms for the yearly cycle. Precipitation is modelled on a `log(1 + x)` scale.

The training cell in `research.ipynb` fits on 2015–2018 and tests on 2019. The app reuses those fitted parameters on newer data without refitting.

Mean absolute error for one-day-ahead predictions on 2019, as recorded in the notebook:

| Variable | Model | Yesterday's value |
|---|---|---|
| Temperature (°C) | 0.330 | 0.337 |
| Wind speed (m/s) | 0.475 | 0.507 |
| Precipitation (mm/day) | 3.363 | 3.806 |
| Humidity (%) | 2.167 | 2.387 |
| Pressure (kPa) | 0.049 | 0.055 |
| Solar (MJ/m²/day) | 2.455 | 2.496 |

The models beat the baseline on all six, though only slightly for temperature and solar radiation. These figures do not measure accuracy for forecasts several days ahead.

To retrain, run the training cell in `research.ipynb`. It overwrites the files in `models/` and replaces the `predictions` table in `demo.db`.

## Routes

| Route | Description |
|---|---|
| `/` | Latest day |
| `/feature/<name>` | Monthly averages (`temperature`, `wind`, `precipitation`, `humidity`, `pressure`, `solar`) |
| `/forecast?feature=&days=` | Forecast |
| `/compare?feature=&start=&end=` | Predicted and actual (up to about 3 years) |
| `/signup`, `/signin`, `/logout` | Accounts |
| `/admin/retraining`, `/admin/data` | Admin only |

## Limitations

- `app.py` runs with `debug=True`. Turn this off before deploying.
- The secret key is generated at startup, so a restart signs everyone out.
- Package versions are not pinned. Saved models may fail to load under a different statsmodels version.
- `.gitignore` does not exclude `demo.db`, which stores usernames and password hashes.
