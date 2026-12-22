import numpy as np
import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry
from pathlib import Path

# Go up 2 directories from the current working directory, then into "data/"
output_path = Path("..") / ".." / "data" / "gb_weather_weighted_30m.csv"

# Ensure the destination folder exists (won't error if it already does)
output_path.parent.mkdir(parents=True, exist_ok=True)

# 1. Setup the Open-Meteo API client with cache and retry on error
cache_session = requests_cache.CachedSession(".cache", expire_after=-1)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

# 2. Define the 20 Great Britain cities (lat, lon, approximate population)
# Populations are rough city-proper/metro weights for weighting demand
cities_info = {
    "London": {"lat": 51.5072, "lon": -0.1275, "pop": 8900000},
    "Birmingham": {"lat": 52.4810, "lon": -1.9000, "pop": 1150000},
    "Glasgow": {"lat": 55.8650, "lon": -4.2580, "pop": 635000},
    "Manchester": {"lat": 53.4810, "lon": -2.2370, "pop": 555000},
    "Sheffield": {"lat": 53.3830, "lon": -1.4660, "pop": 556000},
    "Leeds": {"lat": 53.7960, "lon": -1.5480, "pop": 516000},
    "Edinburgh": {"lat": 55.9520, "lon": -3.1960, "pop": 506000},
    "Liverpool": {"lat": 53.4110, "lon": -2.9780, "pop": 486000},
    "Bristol": {"lat": 51.4550, "lon": -2.5970, "pop": 472000},
    "Cardiff": {"lat": 51.4800, "lon": -3.1800, "pop": 362000},
    "Leicester": {"lat": 52.6390, "lon": -1.1320, "pop": 368000},
    "Bradford": {"lat": 53.7940, "lon": -1.7520, "pop": 350000},
    "Coventry": {"lat": 52.4100, "lon": -1.5100, "pop": 345000},
    "Nottingham": {"lat": 52.9500, "lon": -1.1500, "pop": 324000},
    "Newcastle": {"lat": 54.9700, "lon": -1.6100, "pop": 300000},
    "Hull": {"lat": 53.7400, "lon": -0.3400, "pop": 267000},
    "Plymouth": {"lat": 50.3700, "lon": -4.1400, "pop": 264000},
    "Stoke-on-Trent": {"lat": 53.0000, "lon": -2.1900, "pop": 258000},
    "Southampton": {"lat": 50.9000, "lon": -1.4000, "pop": 249000},
    "Derby": {"lat": 52.9200, "lon": -1.4800, "pop": 261000},
}

city_names = list(cities_info.keys())
latitudes = [cities_info[c]["lat"] for c in city_names]
longitudes = [cities_info[c]["lon"] for c in city_names]

# Normalize populations so weights sum to 1.0
pops = np.array([cities_info[c]["pop"] for c in city_names], dtype=float)
weights = pops / pops.sum()

# 3. Request hourly weather for all 20 cities in one call
url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": latitudes,
    "longitude": longitudes,
    "start_date": "2016-01-01",
    "end_date": "2026-11-25",
    "hourly": ["temperature_2m", "relative_humidity_2m"],
    "timezone": "UTC",
}
responses = openmeteo.weather_api(url, params=params)

# 4. Accumulate the weighted average across all cities
weighted_temp = None
weighted_rh = None
date_index = None

for city, weight, response in zip(city_names, weights, responses):
    hourly = response.Hourly()
    temp = hourly.Variables(0).ValuesAsNumpy()
    rh = hourly.Variables(1).ValuesAsNumpy()

    # Build the UTC timestamp index once (same for all cities)
    if date_index is None:
        date_index = pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left",
        )
        weighted_temp = np.zeros_like(temp, dtype=float)
        weighted_rh = np.zeros_like(rh, dtype=float)

    weighted_temp += weight * temp
    weighted_rh += weight * rh

# 5. Build hourly DataFrame
hourly_df = pd.DataFrame(
    {
        "temperature_2m": weighted_temp,
        "relative_humidity_2m": weighted_rh,
    },
    index=date_index,
)
hourly_df.index.name = "datetime_utc"

# 6. Resample to 30-minute intervals to match NESO settlement periods
weather_30m = hourly_df.resample("30min").interpolate(method="linear")

# Save the CSV
weather_30m.to_csv(output_path)

# Print the exact full path so you can verify where it landed
print("Saved to:", output_path.resolve())

print("Saved shape:", weather_30m.shape)
print(weather_30m.head())