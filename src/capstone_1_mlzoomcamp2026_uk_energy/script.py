import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def add_fourier_features(df, harms):
    df = df.copy()
    freqs = pd.DataFrame()
    fourier_cols = []
    kday, kmonth, kyear = harms# The number of harmonics for each cycle

    # Daily cycle (period = 48 half-hours)
    for k in range(1, kday+1):
        s_col, c_col = f'DAY_SIN_{k}', f'DAY_COS_{k}'
        freqs[s_col] = np.sin(2 * np.pi * k * df['SETTLEMENT_PERIOD'] / 48)
        freqs[c_col] = np.cos(2 * np.pi * k * df['SETTLEMENT_PERIOD'] / 48)
        fourier_cols.extend([s_col, c_col])

    # Weekly cycle (period = 7 days)
    """
    for k in range(1, kweek+1):
        s_col, c_col = f'WEEK_SIN_{k}', f'WEEk_COS_{k}'
        freqs[s_col] = np.sin(2 * np.pi * k * df['DAY_OF_YEAR'] / 7)
        freqs[c_col] = np.cos(2 * np.pi * k * df['DAY_OF_YEAR'] / 7)
        fourier_cols.extend([s_col, c_col])
    """
    # Monthly cycle (period = 30.4 days)
    for k in range(1, kmonth+1):
        s_col, c_col = f'MONTH_SIN_{k}', f'MONTH_COS_{k}'
        freqs[s_col] = np.sin(2 * np.pi * k * df['DAY_OF_YEAR'] / 30.43)
        freqs[c_col] = np.cos(2 * np.pi * k * df['DAY_OF_YEAR'] / 30.43)
        fourier_cols.extend([s_col, c_col])
        
    # Annual cycle (period = 365.25 days)
    for k in range(1, kyear+1):
        s_col, c_col = f'YEAR_SIN_{k}', f'YEAR_COS_{k}'
        freqs[s_col] = np.sin(2 * np.pi * k * df['DAY_OF_YEAR'] / 365.25)
        freqs[c_col] = np.cos(2 * np.pi * k * df['DAY_OF_YEAR'] / 365.25)
        fourier_cols.extend([s_col, c_col])

    return freqs, fourier_cols
    
def load_data():
    df = pd.read_csv(f'../../data/demanddata_2016.csv')
    for year in range(2017, 2027):
        df_year = pd.read_csv(f'../../data/demanddata_{year}.csv')
        df = pd.concat([df, df_year], ignore_index=True, axis=0)
    
    weather = pd.read_csv(f'../../data/gb_weather_weighted_30m.csv')
    
    df = pd.concat([df, weather.drop(columns=['DATE_TIME'])], axis=1)
    
    # Drop the last row with missing temperature and humidity
    df = df.iloc[:-1]
    
    del df['FORECAST_ACTUAL_INDICATOR']
    
    df = df.fillna(0.)
    
    df['GD'] = df['ND'] + df['EMBEDDED_WIND_GENERATION'] + df['EMBEDDED_SOLAR_GENERATION']
    del df['ND']

    
    df["DAY_AHEAD"] = df['GD'].shift(-48)
    df = df.iloc[:-48].copy()

    
    df['FLOW_INTERCONNECTORS'] = np.zeros_like(df['GD'])
    
    for var in df.columns:
        if var.endswith('_FLOW'):
            df['FLOW_INTERCONNECTORS'] += df[var]
    
    df = df.loc[:, ~df.columns.str.endswith('_FLOW')]
    
    df[df.columns.drop(['SETTLEMENT_DATE', 'SETTLEMENT_PERIOD', 'TEMPERATURE', 'HUMIDITY'])] = 1.e-3*df[df.columns.drop(['SETTLEMENT_DATE', 'SETTLEMENT_PERIOD', 'TEMPERATURE', 'HUMIDITY'])]
    
    s = df["SETTLEMENT_DATE"].astype(str).str.strip().str.upper()
    
    d_iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")  # e.g., 2026-01-01
    d4    = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")  # e.g., 01-JAN-2016
    d2    = pd.to_datetime(s, format="%d-%b-%y", errors="coerce")  # e.g., 01-JAN-16
    
    # Combine all three into a single datetime Series
    dates = d_iso.fillna(d4).fillna(d2)
        
    df["YEAR"] = dates.dt.year
    df["DAY_OF_YEAR"] = dates.dt.dayofyear
    df["IS_WEEKEND"] = (dates.dt.dayofweek >= 5).astype(int)
        
    del df["SETTLEMENT_DATE"]
    
    df = df[['SETTLEMENT_PERIOD', 'YEAR', 'DAY_OF_YEAR', 'IS_WEEKEND', 'GD', 'TSD', 'ENGLAND_WALES_DEMAND',
           'EMBEDDED_WIND_GENERATION', 'EMBEDDED_WIND_CAPACITY',
           'EMBEDDED_SOLAR_GENERATION', 'EMBEDDED_SOLAR_CAPACITY', 'NON_BM_STOR',
           'PUMP_STORAGE_PUMPING', 'SCOTTISH_TRANSFER', 'FLOW_INTERCONNECTORS', 'TEMPERATURE', 'HUMIDITY',
           'DAY_AHEAD']]
    
    del df['ENGLAND_WALES_DEMAND']

    # I try with removing these variables
    df = df[df.columns.drop(['EMBEDDED_WIND_GENERATION', 'EMBEDDED_SOLAR_GENERATION', 'EMBEDDED_WIND_CAPACITY', 'EMBEDDED_SOLAR_CAPACITY', 'SCOTTISH_TRANSFER', 'FLOW_INTERCONNECTORS', 'NON_BM_STOR'])]

    # and defining these two
    df["RES_LAG_DAY"] = df["GD"].shift(48)
    df["RES_LAG_WEEK"] = df["GD"].shift(336)
    df = df.iloc[336:].copy()
    
    # Split fraction for the training set
    split = 0.75
    idxsplit = int(split*len(df))
    
    X_train = df[:idxsplit].drop(['DAY_AHEAD'], axis=1)
    X_val = df[idxsplit:].drop(['DAY_AHEAD'], axis=1)
    X_val.reset_index(drop=True, inplace=True)
    
    y_train = df[:idxsplit]['DAY_AHEAD']
    y_val = df[idxsplit:]['DAY_AHEAD']
    y_val.reset_index(drop=True, inplace=True)
    
    harms = 3, 3, 3
    Foufeat, fourier_cols = add_fourier_features(df, harms)
    Foufeat = pd.concat([Foufeat, df['IS_WEEKEND']], axis=1)
    
    Foufeat_train = Foufeat[:idxsplit]
    Foufeat_val = Foufeat[idxsplit:]
    Foufeat_val.reset_index(drop=True, inplace=True)

    model = Ridge(alpha=0.5)
    model.fit(Foufeat_train, y_train)
    
    y_pred = model.predict(Foufeat_val)
    y_pred = pd.Series(y_pred)
    y_pred.reset_index(drop=True, inplace=True)

    Residuals_train = y_train - model.predict(Foufeat_train)
    Residuals_val = y_val - y_pred

    return X_train, X_val, Foufeat_train, Foufeat_val, y_pred, Residuals_train, Residuals_val