import requests
import json
from script import load_data
import pandas as pd

url = 'http://localhost:9696/predict'

todays_data = {'SETTLEMENT_PERIOD': 26.0,
 'YEAR': 2024.0,
 'DAY_OF_YEAR': 66.0,
 'IS_WEEKEND': 0.0,
 'GD': 38.923,
 'TSD': 31.599,
 'PUMP_STORAGE_PUMPING': 0.007,
 'TEMPERATURE': 8.83109637442606,
 'HUMIDITY': 75.1610913862555,
 'RES_LAG_DAY': 39.371,
 'RES_LAG_WEEK': 40.828}

response = requests.post(url, json=todays_data)

print(f"Response status code: {response.status_code}")   # e.g. 200
#response.raise_for_status()   # raises an error if the server returned 4xx or 5xx

date_ = pd.to_datetime(f"{todays_data['YEAR']}{todays_data['DAY_OF_YEAR']:03d}", format="%Y%j")
time_ = f"{int(todays_data['SETTLEMENT_PERIOD']/2.)}:"
time_ += "00" if int(todays_data['SETTLEMENT_PERIOD'])%2 == 1 else "30"
print(f"Date: {date_}, time: {time_} hs")
response_data = response.json()
print(json.dumps(response_data, indent=2))