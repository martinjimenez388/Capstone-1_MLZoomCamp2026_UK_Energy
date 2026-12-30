from fastapi import FastAPI
import onnxruntime as ort
from typing import Dict
import pickle
import numpy as np
import pandas as pd

def add_fourier_features(df, harms):
    df = df.copy()
    freqs = pd.DataFrame()
    #fourier_cols = []
    kday, kmonth, kyear = harms# The number of harmonics for each cycle

    # Daily cycle (period = 48 half-hours)
    for k in range(1, kday+1):
        s_col, c_col = f'DAY_SIN_{k}', f'DAY_COS_{k}'
        freqs[s_col] = np.sin(2 * np.pi * k * df['SETTLEMENT_PERIOD'] / 48)
        freqs[c_col] = np.cos(2 * np.pi * k * df['SETTLEMENT_PERIOD'] / 48)
        #fourier_cols.extend([s_col, c_col])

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
        #fourier_cols.extend([s_col, c_col])
        
    # Annual cycle (period = 365.25 days)
    for k in range(1, kyear+1):
        s_col, c_col = f'YEAR_SIN_{k}', f'YEAR_COS_{k}'
        freqs[s_col] = np.sin(2 * np.pi * k * df['DAY_OF_YEAR'] / 365.25)
        freqs[c_col] = np.cos(2 * np.pi * k * df['DAY_OF_YEAR'] / 365.25)
        #fourier_cols.extend([s_col, c_col])

    return freqs

# Load the Fourier features model
with open('../../bin/Fourier_features_model.bin', 'rb') as f_in:
    FouM = pickle.load(f_in)
    
# Load the exported ONNX file into an InferenceSession
session = ort.InferenceSession("../../bin/GD_predictor_model.onnx")

# Load the scaling parameters
means_and_stds = pd.read_json("../../bin/scaling_params.json")

# Get the input name automatically so you don't have to guess it
input_name = session.get_inputs()[0].name

# Define the app
app = FastAPI()

@app.post('/predict')
def predict(sample_input: Dict):

    sample_input = pd.DataFrame([sample_input])

    # Define the linear model input
    K = int((len(FouM.coef_) - 1)/6)
    harms = K, K, K
    Foufeat = add_fourier_features(sample_input, harms)
    Foufeat = pd.concat([Foufeat, sample_input['IS_WEEKEND']], axis=1)

    # Get the linear model prediction
    FouFeat_pred = FouM.predict(Foufeat)

    # Define the network input, with its corresponding scaling
    net_input = pd.concat([
            sample_input.drop(columns=['SETTLEMENT_PERIOD', 'DAY_OF_YEAR']),
            Foufeat[['DAY_SIN_1', 'DAY_COS_1', 'YEAR_SIN_1', 'YEAR_COS_1']]
        ], axis=1).to_numpy(dtype=np.float32)

    means = np.array([means_and_stds[c]["MEAN"] for c in means_and_stds.columns.drop(['DAY_AHEAD'])], dtype=np.float32)
    stds = np.array([means_and_stds[c]["STD"] for c in means_and_stds.columns.drop(['DAY_AHEAD'])], dtype=np.float32)
    
    net_input -= means
    net_input /= stds
    net_input = net_input.flatten()
    
    # Run ONNX inference and rescale the output
    onnx_output = session.run(
        None,  # None returns all model outputs
        {input_name: net_input}
    )[0].squeeze(-1)*means_and_stds["DAY_AHEAD"]["STD"] + means_and_stds["DAY_AHEAD"]["MEAN"]

    # Sum up the output of both models
    total = float((FouFeat_pred + onnx_output).item())

    result = {
        "Predicted gross demand for next day (in GW)": round(total, 3),
        "Relative increase from today": round(total/sample_input["GD"][0] - 1, 4)
    }

    return result