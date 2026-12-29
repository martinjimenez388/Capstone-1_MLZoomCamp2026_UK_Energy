import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, mean_pinball_loss
from tqdm import tqdm
import torch as tc
import torch.nn as nn
import pickle
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import TensorDataset, DataLoader
import sys
import os
sys.path.insert(0, '../../utils')
import function as my
import onnxruntime as ort
import json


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
    
def load_data(export_binary=False):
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
    Foufeat = add_fourier_features(df, harms)
    Foufeat = pd.concat([Foufeat, df['IS_WEEKEND']], axis=1)
    
    Foufeat_train = Foufeat[:idxsplit]
    Foufeat_val = Foufeat[idxsplit:]
    Foufeat_val.reset_index(drop=True, inplace=True)

    model = Ridge(alpha=0.5)
    model.fit(Foufeat_train, y_train)

    if export_binary:
        # Export the linear model to a binary file
        with open('../../bin/Fourier_features_model.bin', 'wb') as f_out:
            pickle.dump(model, f_out)
    
    y_pred = model.predict(Foufeat_val)
    y_pred = pd.Series(y_pred)
    y_pred.reset_index(drop=True, inplace=True)

    Residuals_train = y_train - model.predict(Foufeat_train)
    Residuals_val = y_val - y_pred

    return X_train, X_val, Foufeat_train, Foufeat_val, y_pred, Residuals_train, Residuals_val

def choose_device():
    device = tc.device('cuda' if tc.cuda.is_available() else 'cpu')
    print(f"Executing in device: {device}")
    
    if device.type == 'cpu':
      print("How many cores are you going to use?")
      num_threads = int(input())
      tc.set_num_threads(num_threads)
      tc.set_num_interop_threads(num_threads)
      print(f"Threads set to: {tc.get_num_threads()}")

    return device


def run_net_opt(X_tensor_train, Res_tensor_train, q=0.8, neuronio = [64, 64], actfun=tc.nn.Tanh, lr=1.e-3, epocas=100, patience=5, batched = False, bsize=512, dropout_prob= 0.0, device='cpu'):
    #criterion = nn.HuberLoss(delta=1.0)
    #criterion = nn.L1Loss()
    criterion = my.QuantileLoss(alpha=q)

    tc.manual_seed(0)

    # Define the network architechture
    Net = my.Rede(
        neuronio     = neuronio,# The number of units of each hidden layer
        input_       = X_tensor_train.shape[1],# Number of input units
        output_      = 1,# Number of output units
        activation   = [actfun()]*len(neuronio),# The activation function
        dropout_prob = dropout_prob
    ).to(device)
    
    opt = tc.optim.Adam(Net.parameters(), lr = lr)
    # The following option reduces the learning rate by a factor every 'patience' epochs if the loss function starts to stagnate 
    scheduler = tc.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.75, patience=patience, threshold=1e-3, threshold_mode='rel')
    
    if batched:
        train_loader = DataLoader(
        TensorDataset(X_tensor_train, Res_tensor_train),
        batch_size=bsize,
        shuffle=False
        )
        for _ in tqdm(range(epocas)):    
            Net.train()
            for xb, yb in train_loader:
                opt.zero_grad()
                pred = Net(xb).squeeze(-1)
                LOSS_data = criterion(yb, pred)
                LOSS_data.backward()
                opt.step()
        
            scheduler.step(LOSS_data.item())
            
    else:
    
        for _ in tqdm(range(epocas)):
            ####### Forward pass #######
            y_pred  = Net(X_tensor_train).squeeze(-1)
            LOSS_data =  criterion(Res_tensor_train, y_pred)
        
            ####### Backpropagation #######
            opt.zero_grad()
            LOSS_data.backward()
            opt.step()
            scheduler.step(LOSS_data.item())

    return Net

class TorchStandardScaler:
  def fit(self, x):
    self.mean = x.mean(0, keepdim=True)
    self.std = x.std(0, unbiased=False, keepdim=True)

  def transform(self, x):
    x -= self.mean
    x /= (self.std + 1e-7)
    return x
      
def main():
    device = choose_device()
    X_train, X_val, Foufeat_train, Foufeat_val, gFF_val, Residuals_train, Residuals_val = load_data(export_binary=True)
    q = 0.8 # Quantile factor for the loss function

    NN_train = pd.concat([
        X_train.drop(columns=['SETTLEMENT_PERIOD', 'DAY_OF_YEAR']),
        Foufeat_train[['DAY_SIN_1', 'DAY_COS_1', 'YEAR_SIN_1', 'YEAR_COS_1']],
        Residuals_train
    ], axis=1)

    means_and_stds = pd.DataFrame(
        [NN_train.mean(), NN_train.std()],
        index=["MEAN", "STD"],
    )

    with open("../../bin/scaling_params.json", "w") as f_out:
        json.dump(means_and_stds.to_dict(), f_out)

    # Convert time inputs into periodic variables
    X_tensor_train = tc.tensor(
        pd.concat([
            X_train.drop(columns=['SETTLEMENT_PERIOD', 'DAY_OF_YEAR']),
            Foufeat_train[['DAY_SIN_1', 'DAY_COS_1', 'YEAR_SIN_1', 'YEAR_COS_1']]
        ], axis=1).values,
    dtype=tc.float32, device=device)
    Res_tensor_train = tc.tensor(Residuals_train.values, dtype=tc.float32, device=device)
    
    X_tensor_val = tc.tensor(
        pd.concat([
            X_val.drop(columns=['SETTLEMENT_PERIOD', 'DAY_OF_YEAR']),
            Foufeat_val[['DAY_SIN_1', 'DAY_COS_1', 'YEAR_SIN_1', 'YEAR_COS_1']]
        ], axis=1).values,
    dtype=tc.float32, device=device)    
    Res_tensor_val = tc.tensor(Residuals_val.values, dtype=tc.float32, device=device)

    # Standarize variables
    scale_input = TorchStandardScaler()
    scale_input.fit(X_tensor_train)
    scale_input.transform(X_tensor_train)
    
    scale_output = TorchStandardScaler()
    scale_output.fit(Res_tensor_train)
    scale_output.transform(Res_tensor_train)
    
    scale_input.transform(X_tensor_val)

    # Optimize the network
    Net = run_net_opt(X_tensor_train, Res_tensor_train, q=q, neuronio = [64, 64], actfun=tc.nn.Tanh, lr=1.e-3, epocas=1000, patience=100, device=device)

    Net.eval()
    with tc.no_grad():
        Res_pred = (Net(X_tensor_val).squeeze(-1)).detach().cpu().numpy()
    Res_pred = (Res_pred * float(scale_output.std.item()) + float(scale_output.mean.item()))
    
    y_val = gFF_val + Residuals_val
    y_pred = gFF_val + Res_pred
    
    print(f"R2 score: {r2_score(y_val, y_pred)}")
    print(f"MAE: {mean_absolute_error(Residuals_val, Res_pred)}")
    print(f"Pinball loss: {mean_pinball_loss(Residuals_val, Res_pred, alpha=q)}")
    
    onnx_program = tc.onnx.export(Net, X_tensor_val[0,:], dynamo=True)
    onnx_program.save("../../bin/GD_predictor_model.onnx")

    # 1. Get PyTorch's output (reference)
    Net.eval()
    sample_input = X_tensor_val[2, :]  # Same shape used during export
    
    with tc.no_grad():
        pt_output = Net(sample_input).detach().cpu().numpy().squeeze(-1)
    
    # 2. Load the exported ONNX file into an InferenceSession
    session = ort.InferenceSession("../../bin/GD_predictor_model.onnx")
    
    # 3. Get the input name automatically so you don't have to guess it
    input_name = session.get_inputs()[0].name
    
    # 4. Run inference (ONNX Runtime requires a NumPy array, not a PyTorch tensor)
    onnx_output = session.run(
        None,  # None returns all model outputs
        {input_name: sample_input.detach().cpu().numpy()}
    )[0].squeeze(-1)
    
    # 5. Compare the two outputs
    print("Compare the model optimized here with the imported one.")
    print("Max abs diff:  ", np.max(np.abs(pt_output - onnx_output)))
    print("Exact match?   ", np.allclose(pt_output, onnx_output, atol=1e-5))

if __name__ == "__main__":
    main()