import os
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'

import tensorflow as tf
tf.config.experimental.enable_op_determinism() 

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import TimeSeriesSplit, ParameterGrid
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from keras.models import Sequential
from keras.layers import LSTM, Conv1D, MaxPooling1D, Flatten, Dropout, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
try:
    from IPython.display import display
except ImportError:     
    display = print
import gc
import random
import json
import joblib

print(f"TensorFlow {tf.__version__} | Keras {tf.keras.__version__ if hasattr(tf.keras, '__version__') else ''}")

seeds = [42, 43, 44]

def set_all_seeds(seed):
    """Set the seed for numpy, random and TensorFlow."""
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)
    print(f"--- Seed set to {seed} ---")

import yfinance as yf

IN_COLAB = 'google.colab' in sys.modules
USE_DRIVE = IN_COLAB      
if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')


WINDOW_SIZE = 5
ASSET_NAME  = 'CrudeOil'   # <<< 'CrudeOil' | 'Gold' | 'Microsoft' | 'NVIDIA' 

import argparse
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument('--asset', choices=['CrudeOil', 'Gold', 'Microsoft', 'NVIDIA'])
_parser.add_argument('--base-dir')
_args, _ = _parser.parse_known_args()
if _args.asset:
    ASSET_NAME = _args.asset

ASSETS = {
    'CrudeOil':  {'ticker': 'CL=F', 'target_mode': 'diff'},  
    'Gold':      {'ticker': 'GC=F', 'target_mode': 'logret'},
    'Microsoft': {'ticker': 'MSFT', 'target_mode': 'logret'},
    'NVIDIA':    {'ticker': 'NVDA', 'target_mode': 'logret'},
}
DATA_START, DATA_END = '2000-01-01', '2026-06-30'  
TICKER      = ASSETS[ASSET_NAME]['ticker']
TARGET_MODE = ASSETS[ASSET_NAME]['target_mode']

MAX_WINDOW = 15
N_VAL      = 250

BASE_DIR = ('/content/drive/MyDrive/Paper07-Complexity-Eco01' if USE_DRIVE
            else os.path.abspath('outputs'))
if _args.base_dir:
    BASE_DIR = os.path.abspath(_args.base_dir)
SCENARIO_DIR = os.path.join(BASE_DIR, ASSET_NAME, f'W{WINDOW_SIZE:02d}')
os.makedirs(SCENARIO_DIR, exist_ok=True)
print(f'--- Asset: {ASSET_NAME} ({TICKER}) | L = {WINDOW_SIZE} days, H = 1, TARGET_MODE = {TARGET_MODE} ---')
print(f'    Output folder: {SCENARIO_DIR}')

data_folder = os.path.join(BASE_DIR, ASSET_NAME, '1-RawData')
os.makedirs(data_folder, exist_ok=True)
RAW_CSV = os.path.join(data_folder, f"{ASSET_NAME}_Price.csv")

def load_stock_data(ticker, start="2000-01-01", end=None, min_rows=1000):
    df = None
    try:
        from curl_cffi import requests as curl_requests
        session = curl_requests.Session(impersonate="chrome142")
        candidate = yf.download(ticker, start=start, end=end, session=session, auto_adjust=True)
        if candidate is not None and len(candidate) > min_rows:
            df = candidate
            print(f"Downloaded '{ticker}' via curl_cffi: {len(df)} rows.")
    except Exception as e:
        print(f"curl_cffi failed ({e}), trying fallback...")
    if df is None:
        import requests
        session = requests.Session()
        session.headers['User-Agent'] = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/111.0.0.0 Safari/537.36'
        candidate = yf.download(ticker, start=start, end=end, session=session, auto_adjust=True)
        if candidate is not None and len(candidate) > min_rows:
            df = candidate
            print(f"Downloaded '{ticker}' via requests fallback: {len(df)} rows.")
    if df is None:
        raise RuntimeError(f"Could not download data for '{ticker}' with either method.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

if os.path.exists(RAW_CSV):
    df = pd.read_csv(RAW_CSV, parse_dates=['Date'])
    print(f"Read saved data: {RAW_CSV} ({len(df)} rows)")
else:
    df = load_stock_data(TICKER, start=DATA_START, end=DATA_END)
    df.to_csv(RAW_CSV)
    print(f"Downloaded and saved data to: {RAW_CSV}")
    df = df.reset_index()

df['Date'] = pd.to_datetime(df['Date'])
df = (df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'])
        .sort_values('Date').reset_index(drop=True))
print(f"Data: {df['Date'].min().date()} -> {df['Date'].max().date()}, {len(df)} sessions")
print(f"Sessions with price <= 0 (log-returns not defined): "
      f"{(df[['Open', 'High', 'Low', 'Close']] <= 0).any(axis=1).sum()}")
print(f"Sessions with Volume = 0: {(df['Volume'] == 0).sum()}")

n_splits = 5
window_size = WINDOW_SIZE
forecast_size = 1
target_col = 'Close'

close = df['Close'].values.astype(float)
prev_close = np.r_[np.nan, close[:-1]]
volume_feat = np.log1p(df['Volume'].values.astype(float))

if TARGET_MODE == 'diff':
    feature_names = ['Open-Cprev', 'High-Cprev', 'Low-Cprev', 'Close-Cprev', 'logVolume']
    X_all = np.column_stack([
        df['Open'].values  - prev_close,
        df['High'].values  - prev_close,
        df['Low'].values   - prev_close,
        close              - prev_close,
        volume_feat,
    ])
    y_all = (close - prev_close).reshape(-1, 1)
    ScalerX, ScalerY = StandardScaler, StandardScaler
elif TARGET_MODE == 'logret':
    if (df[['Open', 'High', 'Low', 'Close']].values <= 0).any():
        raise ValueError("Some prices are <= 0, so logs are undefined. Use TARGET_MODE = 'diff'.")
    log_prev = np.log(prev_close)
    feature_names = ['ln(O/Cprev)', 'ln(H/Cprev)', 'ln(L/Cprev)', 'ln(C/Cprev)', 'logVolume']
    X_all = np.column_stack([
        np.log(df['Open'].values) - log_prev,
        np.log(df['High'].values) - log_prev,
        np.log(df['Low'].values)  - log_prev,
        np.log(close)             - log_prev,
        volume_feat,
    ])
    y_all = (np.log(close) - log_prev).reshape(-1, 1)
    ScalerX, ScalerY = StandardScaler, StandardScaler
else:
    feature_names = ['Open', 'High', 'Low', 'Close', 'logVolume']
    X_all = np.column_stack([
        df['Open'].values, df['High'].values, df['Low'].values, close, volume_feat,
    ])
    y_all = close.reshape(-1, 1)
    ScalerX, ScalerY = MinMaxScaler, MinMaxScaler

FIRST_TARGET = MAX_WINDOW + 1

def make_windows(Xs, ys, target_idx, size):
    """Sample for target day t: inputs are sessions t-size .. t-1, label is ys[t]."""
    X_win = np.stack([Xs[t - size:t, :] for t in target_idx])
    return X_win, ys[target_idx]

def to_price(y_scaled_pred, sc_y, target_idx):
    """Convert scaled forecasts back to PRICES according to TARGET_MODE."""
    y_hat = sc_y.inverse_transform(np.asarray(y_scaled_pred).reshape(-1, 1))
    base = prev_close[target_idx].reshape(-1, 1)
    if TARGET_MODE == 'diff':
        return base + y_hat
    if TARGET_MODE == 'logret':
        return base * np.exp(y_hat)
    return y_hat

all_folds_windowed_data = []
all_folds_windowed_test_data = []
all_folds_scaled_data = []
all_folds_data = []
all_folds_index = []     

tscv = TimeSeriesSplit(n_splits=n_splits)
folded_data_base_dir = os.path.join(SCENARIO_DIR, '2-SlidingWindow')
os.makedirs(folded_data_base_dir, exist_ok=True)
print("--- Fold split (TimeSeriesSplit); the same target days for every window length ---\n")

for i, (train_index, test_index) in enumerate(tscv.split(df)):
    fold_dir = os.path.join(folded_data_base_dir, f'fold_{i+1}')
    os.makedirs(fold_dir, exist_ok=True)

    tr_end = train_index[-1] + 1
    val_start = tr_end - N_VAL
    train_t = np.arange(FIRST_TARGET, val_start)
    val_t = np.arange(val_start, tr_end)
    test_t = np.asarray(test_index)
    if len(train_t) < 200:
        raise ValueError(f"Fold {i+1}: only {len(train_t)} training samples left; reduce N_VAL or n_splits.")

    sc_x = ScalerX().fit(X_all[1:val_start])
    sc_y = ScalerY().fit(y_all[train_t])
    Xs = sc_x.transform(np.nan_to_num(X_all))
    ys = sc_y.transform(np.nan_to_num(y_all))

    X_train, y_train = make_windows(Xs, ys, train_t, window_size)
    X_val, y_val = make_windows(Xs, ys, val_t, window_size)
    X_test, y_test = make_windows(Xs, ys, test_t, window_size)

    df_train_actual = df.iloc[train_t]
    df_val_actual = df.iloc[val_t]
    df_test_fold = df.iloc[test_t]

    all_folds_windowed_data.append((X_train, y_train, X_val, y_val))
    all_folds_windowed_test_data.append((X_test, y_test))
    all_folds_scaled_data.append((None, None, None, None, None, None, sc_x, sc_y))
    all_folds_data.append((df_train_actual, df_val_actual, df_test_fold))
    all_folds_index.append({'train': train_t, 'val': val_t, 'test': test_t})

    np.save(os.path.join(fold_dir, 'X_train_windowed.npy'), X_train)
    np.save(os.path.join(fold_dir, 'y_train_windowed.npy'), y_train)
    np.save(os.path.join(fold_dir, 'X_val_windowed.npy'), X_val)
    np.save(os.path.join(fold_dir, 'y_val_windowed.npy'), y_val)
    np.save(os.path.join(fold_dir, 'X_test_windowed.npy'), X_test)
    np.save(os.path.join(fold_dir, 'y_test_windowed.npy'), y_test)
    df_train_actual.to_csv(os.path.join(fold_dir, 'df_train_actual.csv'), index=False)
    df_val_actual.to_csv(os.path.join(fold_dir, 'df_val_actual.csv'), index=False)
    df_test_fold.to_csv(os.path.join(fold_dir, 'df_test_fold.csv'), index=False)
    joblib.dump(sc_x, os.path.join(fold_dir, 'scaler_x.gz'))
    joblib.dump(sc_y, os.path.join(fold_dir, 'scaler_y.gz'))

    err = np.max(np.abs(to_price(y_test, sc_y, test_t).ravel() - close[test_t]))
    assert err < 1e-6 * max(1.0, np.abs(close[test_t]).max()), f"Fold {i+1}: to_price error ({err})"

    print(f"Fold {i+1}: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape} | "
          f"test {df_test_fold['Date'].iloc[0].date()} -> {df_test_fold['Date'].iloc[-1].date()}")

print(f"Input features ({len(feature_names)}): {feature_names}")

def build_hybrid_model(input_shape, output_shape, cnn_filters=64, kernel_size=2, lstm_units=50, dropout_rate=0.2, learning_rate=0.001):
    model = Sequential()
    model.add(Conv1D(filters=cnn_filters, kernel_size=kernel_size, activation='relu', input_shape=input_shape))
    model.add(MaxPooling1D(pool_size=2, padding='same'))
    model.add(LSTM(units=lstm_units, return_sequences=True))
    model.add(Dropout(dropout_rate))
    model.add(LSTM(units=lstm_units, return_sequences=True))
    model.add(Dropout(dropout_rate))
    model.add(LSTM(units=lstm_units, return_sequences=True))
    model.add(Dropout(dropout_rate))
    model.add(LSTM(units=lstm_units))
    model.add(Dropout(dropout_rate))
    model.add(Dense(output_shape))
    model.compile(loss="mse", optimizer=Adam(learning_rate=learning_rate))
    return model

def build_cnn_model(input_shape, output_shape, cnn_filters=64, kernel_size=2, dense_units=50, learning_rate=0.001):
    model = Sequential()
    model.add(Conv1D(filters=cnn_filters, kernel_size=kernel_size, activation='relu', input_shape=input_shape))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Flatten())
    model.add(Dense(dense_units, activation='relu'))
    model.add(Dense(output_shape))
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss='mean_squared_error')
    return model

def build_lstm_model(input_shape, output_shape, lstm_units=50, dropout_rate=0.2, learning_rate=0.001):
    model = Sequential()
    model.add(LSTM(units=lstm_units, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(dropout_rate))
    model.add(LSTM(units=lstm_units, return_sequences=True))
    model.add(Dropout(dropout_rate))
    model.add(LSTM(units=lstm_units, return_sequences=True))
    model.add(Dropout(dropout_rate))
    model.add(LSTM(units=lstm_units))
    model.add(Dropout(dropout_rate))
    model.add(Dense(output_shape))
    model.compile(loss="mse", optimizer=Adam(learning_rate=learning_rate))
    return model

BUILDERS = {'Hybrid': build_hybrid_model, '1D-CNN': build_cnn_model, 'LSTM': build_lstm_model}

def make_es():
    return EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

param_grid_cnn = {
    'cnn_filters': [32, 64],
    'dense_units': [30, 50],
    'kernel_size': [2, 3],
    'learning_rate': [0.001, 0.0001]
}
param_grid_lstm = {
    'lstm_units': [30, 50],
    'dropout_rate': [0.1, 0.2],
    'learning_rate': [0.001, 0.0001]
}
param_grid_hybrid = {
    'cnn_filters': [32, 64],
    'kernel_size': [2, 3],
    'lstm_units': [30, 50],
    'dropout_rate': [0.1, 0.2],
    'learning_rate': [0.001, 0.0001]
}

def perform_fold_specific_grid_search(model_type, param_grid):
    print(f"\n[Grid search] Tuning model: {model_type}...")
    best_params_per_fold = []
    for i in range(n_splits):
        X_train_f, y_train_f, X_val_f, y_val_f = all_folds_windowed_data[i]
        input_shape = (X_train_f.shape[1], X_train_f.shape[2])
        fold_best_params, fold_min_loss = None, float('inf')
        for params in ParameterGrid(param_grid):
            set_all_seeds(42)
            model = BUILDERS[model_type](input_shape, y_train_f.shape[1], **params)
            history = model.fit(X_train_f, y_train_f, epochs=30, batch_size=32,
                                validation_data=(X_val_f, y_val_f),
                                verbose=0, callbacks=[make_es()])
            val_loss = min(history.history['val_loss'])
            if val_loss < fold_min_loss:
                fold_min_loss, fold_best_params = val_loss, params
            del model, history
            tf.keras.backend.clear_session()
            gc.collect()
        best_params_per_fold.append(fold_best_params)
        print(f"    => Fold {i+1}: Best Val Loss = {fold_min_loss:.6f} | {fold_best_params}")
    return best_params_per_fold

params_path = os.path.join(SCENARIO_DIR, 'optimal_params.json')
if os.path.exists(params_path):
    with open(params_path) as f:
        p = json.load(f)
    if p.get('version') != 'v2':
        raise RuntimeError(f"File {params_path} was created by an OLD version of the code (EarlyStopping bug). "
                           "Delete this file and rerun to repeat the grid search.")
    optimal_cnn_params_list, optimal_lstm_params_list, optimal_hybrid_params_list = p['cnn'], p['lstm'], p['hybrid']
    print("Loaded optimal hyperparameters (v2) from file; grid search skipped.")
else:
    optimal_cnn_params_list = perform_fold_specific_grid_search('1D-CNN', param_grid_cnn)
    optimal_lstm_params_list = perform_fold_specific_grid_search('LSTM', param_grid_lstm)
    optimal_hybrid_params_list = perform_fold_specific_grid_search('Hybrid', param_grid_hybrid)
    with open(params_path, 'w') as f:
        json.dump({'version': 'v2', 'target_mode': TARGET_MODE,
                   'cnn': optimal_cnn_params_list, 'lstm': optimal_lstm_params_list,
                   'hybrid': optimal_hybrid_params_list}, f, indent=2)

OPTIMAL = {'Hybrid': optimal_hybrid_params_list, '1D-CNN': optimal_cnn_params_list, 'LSTM': optimal_lstm_params_list}

import time

def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    nz = y_true != 0
    if not np.any(nz):
        return np.nan
    return np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100

def calculate_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    return mse, mae, np.sqrt(mse), r2_score(y_true, y_pred), mean_absolute_percentage_error(y_true, y_pred)

def metrics_dict(m, epochs=np.nan, train_time=np.nan, n_params=np.nan):
    return {'mse': m[0], 'mae': m[1], 'rmse': m[2], 'r2': m[3], 'mape': m[4],
            'epochs': epochs, 'train_time': train_time, 'n_params': n_params}

MODEL_NAMES = ['Hybrid', '1D-CNN', 'LSTM']
all_run_metrics = {name: [] for name in MODEL_NAMES + ['Naive']}
last_histories = {}
prediction_rows = []

prediction_output_base_dir = os.path.join(SCENARIO_DIR, '4-PredicData')
training_output_base_dir = os.path.join(SCENARIO_DIR, '3-TrainingData')
os.makedirs(prediction_output_base_dir, exist_ok=True)
os.makedirs(training_output_base_dir, exist_ok=True)

def save_fold_predictions(seed_val, fold_idx, dates, y_true, naive, preds):
    """Save aligned by date: preds[name][k] is the forecast of y_true[k] on dates[k]."""
    d = os.path.join(prediction_output_base_dir, f'fold_{fold_idx+1}', f'seed_{seed_val}')
    os.makedirs(d, exist_ok=True)
    flat = lambda a: np.asarray(a).reshape(-1)
    np.save(os.path.join(d, 'dates_full.npy'), np.asarray(dates))
    np.save(os.path.join(d, 'y_true_full.npy'), flat(y_true))
    np.save(os.path.join(d, 'y_pred_naive_full.npy'), flat(naive))
    np.save(os.path.join(d, 'y_pred_hybrid_full.npy'), flat(preds['Hybrid']))
    np.save(os.path.join(d, 'y_pred_cnn_full.npy'), flat(preds['1D-CNN']))
    np.save(os.path.join(d, 'y_pred_lstm_full.npy'), flat(preds['LSTM']))

set_all_seeds(seeds[0])
_w = build_cnn_model((window_size, len(feature_names)), 1)
_w.fit(all_folds_windowed_data[0][0][:64], all_folds_windowed_data[0][1][:64], epochs=1, verbose=0)
del _w
tf.keras.backend.clear_session()

print("--- Training and evaluation over seeds and folds ---")
for seed_idx, seed_val in enumerate(seeds):
    print(f"\n===== Seed: {seed_val} =====")
    seed_dir = os.path.join(training_output_base_dir, f'seed_{seed_val}')
    for fold_idx in range(n_splits):
        set_all_seeds(seed_val)
        fold_dir = os.path.join(seed_dir, f'fold_{fold_idx+1}')
        os.makedirs(fold_dir, exist_ok=True)

        X_train_fold, y_train_fold, X_val_fold, y_val_fold = all_folds_windowed_data[fold_idx]
        X_test_fold, _ = all_folds_windowed_test_data[fold_idx]
        sc_y_fold = all_folds_scaled_data[fold_idx][-1]
        test_t = all_folds_index[fold_idx]['test']
        df_test_fold = all_folds_data[fold_idx][2]

        input_shape = (X_train_fold.shape[1], X_train_fold.shape[2])
        output_shape = y_train_fold.shape[1]

        y_true_price = close[test_t].reshape(-1, 1)
        naive_price = prev_close[test_t].reshape(-1, 1)
        preds, epochs_used = {}, {}
        for name in MODEL_NAMES:
            model = BUILDERS[name](input_shape, output_shape, **OPTIMAL[name][fold_idx])
            n_params = int(model.count_params())
            t0 = time.perf_counter()
            hist = model.fit(X_train_fold, y_train_fold, epochs=100, batch_size=32,
                             validation_data=(X_val_fold, y_val_fold),
                             verbose=0, callbacks=[make_es()])
            train_time = time.perf_counter() - t0
            preds[name] = to_price(model.predict(X_test_fold, verbose=0), sc_y_fold, test_t)
            epochs_used[name] = len(hist.history['loss'])
            all_run_metrics[name].append(metrics_dict(calculate_metrics(y_true_price, preds[name]),
                                                      epochs_used[name], train_time, n_params))
            pd.DataFrame(hist.history).to_csv(
                os.path.join(fold_dir, f'{ASSET_NAME}_{name.lower().replace("-", "")}_training_history.csv'), index=False)
            if seed_idx == len(seeds) - 1 and fold_idx == n_splits - 1:
                last_histories[name] = hist
            del model
            tf.keras.backend.clear_session()
            gc.collect()

        all_run_metrics['Naive'].append(metrics_dict(calculate_metrics(y_true_price, naive_price)))
        print(f"  Fold {fold_idx+1}: epochs " + ", ".join(f"{k}={v}" for k, v in epochs_used.items())
              + " | RMSE " + ", ".join(f"{k}={all_run_metrics[k][-1]['rmse']:.3f}" for k in MODEL_NAMES + ['Naive']))

        dates = df_test_fold['Date'].values
        save_fold_predictions(seed_val, fold_idx, dates, y_true_price, naive_price, preds)
        for k in range(len(test_t)):
            prediction_rows.append({'Date': dates[k], 'Seed': seed_val, 'Fold': fold_idx + 1,
                                    'y_true': y_true_price[k, 0], 'Naive': naive_price[k, 0],
                                    'Hybrid': preds['Hybrid'][k, 0], '1D-CNN': preds['1D-CNN'][k, 0],
                                    'LSTM': preds['LSTM'][k, 0]})
print("\n--- Training over seeds and folds completed ---")

df_predictions = pd.DataFrame(prediction_rows)
df_predictions.to_csv(os.path.join(SCENARIO_DIR, f"{ASSET_NAME}_predictions_W{WINDOW_SIZE:02d}.csv"), index=False)

pd.DataFrame([{'Seed': seeds[r // n_splits], 'Fold': r % n_splits + 1, 'Model': name,
               'n_params': all_run_metrics[name][r]['n_params'],
               'train_time_s': all_run_metrics[name][r]['train_time'],
               'epochs': all_run_metrics[name][r]['epochs']}
              for name in MODEL_NAMES for r in range(len(all_run_metrics[name]))]
             ).to_csv(os.path.join(SCENARIO_DIR, f"{ASSET_NAME}_cost_per_run_W{WINDOW_SIZE:02d}.csv"), index=False)

def summarize_metrics(run_list):
    keys = ['mse', 'mae', 'rmse', 'r2', 'mape']
    vals = {k: [d[k] for d in run_list] for k in keys}
    return {k: np.mean(v) for k, v in vals.items()}, {k: np.std(v) for k, v in vals.items()}

summary = {name: summarize_metrics(all_run_metrics[name]) for name in MODEL_NAMES + ['Naive']}
summary_multi_seed = pd.DataFrame({
    'Model': list(summary),
    'Avg RMSE': [summary[m][0]['rmse'] for m in summary], 'Std RMSE': [summary[m][1]['rmse'] for m in summary],
    'Avg MAE':  [summary[m][0]['mae'] for m in summary],  'Std MAE':  [summary[m][1]['mae'] for m in summary],
    'Avg R2':   [summary[m][0]['r2'] for m in summary],   'Std R2':   [summary[m][1]['r2'] for m in summary],
    'Avg MAPE': [summary[m][0]['mape'] for m in summary], 'Std MAPE': [summary[m][1]['mape'] for m in summary],
})
display(summary_multi_seed)
summary_multi_seed.to_csv(os.path.join(SCENARIO_DIR, f"{ASSET_NAME}_summary_W{WINDOW_SIZE:02d}.csv"), index=False)

diagnostic_rows = []
for seed_idx, seed_val in enumerate(seeds):
    for fold_idx in range(n_splits):
        run_idx = seed_idx * n_splits + fold_idx
        for model_name in MODEL_NAMES + ['Naive']:
            m = all_run_metrics[model_name][run_idx]
            diagnostic_rows.append({'Seed': seed_val, 'Fold': fold_idx + 1, 'Model': model_name,
                                    'RMSE': m['rmse'], 'MAE': m['mae'], 'R2': m['r2'], 'MAPE': m['mape'],
                                    'Epochs': m['epochs']})
df_diagnostic = pd.DataFrame(diagnostic_rows)
df_diagnostic.to_csv(os.path.join(SCENARIO_DIR, f"{ASSET_NAME}_diagnostic_per_seed_fold_W{WINDOW_SIZE:02d}.csv"), index=False)

print("\n--- Mean RMSE by FOLD (over 3 seeds) ---")
print(df_diagnostic.groupby(['Fold', 'Model'])['RMSE'].mean().unstack().round(3))
print("\n--- Epochs used (EarlyStopping check: values should DIFFER) ---")
print(df_diagnostic[df_diagnostic['Model'] != 'Naive'].groupby(['Fold', 'Model'])['Epochs'].mean().unstack())

print("\n--- Close price range in TRAIN and TEST of each fold ---")
for fold_idx in range(n_splits):
    df_train_actual, df_val_actual, df_test_fold = all_folds_data[fold_idx]
    print(f"Fold {fold_idx+1}: TRAIN {df_train_actual['Date'].min().date()} -> {df_train_actual['Date'].max().date()} "
          f"[{df_train_actual[target_col].min():.2f}, {df_train_actual[target_col].max():.2f}] | "
          f"TEST {df_test_fold['Date'].min().date()} -> {df_test_fold['Date'].max().date()} "
          f"[{df_test_fold[target_col].min():.2f}, {df_test_fold[target_col].max():.2f}]")

plot_output_dir = os.path.join(SCENARIO_DIR, '5-Result')
os.makedirs(plot_output_dir, exist_ok=True)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, name in zip(axes, MODEL_NAMES):
    h = last_histories[name].history
    ax.plot(h['loss'], label='Training Loss', linewidth=1.5)
    ax.plot(h['val_loss'], label='Validation Loss', linewidth=1.5)
    ax.set_title(f'{name} Loss (fold {n_splits}, seed {seeds[-1]})')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss (MSE, standardised data)')
    ax.legend(); ax.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(plot_output_dir, f'{ASSET_NAME}_model_loss_comparison.png'))
plt.show()

colors = {'Hybrid': '#FF7F00', '1D-CNN': '#1F77B4', 'LSTM': '#2CA02C', 'Naive': '#7F7F7F'}
folds = np.arange(1, n_splits + 1)
width = 0.2
for metric_key, ylabel in [('mape', 'MAPE (%)'), ('rmse', 'RMSE')]:   
    fig, ax = plt.subplots(figsize=(12, 7))
    for k, name in enumerate(MODEL_NAMES + ['Naive']):
        per_fold = [[all_run_metrics[name][s * n_splits + f][metric_key] for s in range(len(seeds))]
                    for f in range(n_splits)]
        ax.bar(folds + (k - 1.5) * width, [np.mean(v) for v in per_fold], width,
               yerr=[np.std(v) for v in per_fold], capsize=4, label=name,
               color=colors[name], edgecolor='black', linewidth=0.6)
    ax.set_title(f'{ylabel} by Fold (Average over {len(seeds)} seeds) — W={WINDOW_SIZE}', fontsize=15, fontweight='bold')
    ax.set_xlabel('Fold'); ax.set_ylabel(ylabel)
    ax.set_xticks(folds); ax.set_xticklabels([f'Fold {i}' for i in folds])
    ax.legend(loc='upper left'); ax.grid(axis='y', linestyle='--', alpha=0.7)
    if metric_key == 'r2':
        ax.axhline(0, color='red', linestyle='--', linewidth=1.2, alpha=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_output_dir, f'{metric_key}_by_fold.png'), dpi=150)
    plt.show()

import matplotlib.dates as mdates
import matplotlib.patches as patches

PLOT_SEED = 42
PRED_COLORS = {'Hybrid': 'purple', '1D-CNN': 'green', 'LSTM': 'orange'}

def load_fold_predictions(fold_idx, seed_val):
    d = os.path.join(prediction_output_base_dir, f'fold_{fold_idx+1}', f'seed_{seed_val}')
    if not os.path.isdir(d):
        return None
    return {
        'dates':  np.load(os.path.join(d, 'dates_full.npy'), allow_pickle=True),
        'y_true': np.load(os.path.join(d, 'y_true_full.npy')),
        'Naive':  np.load(os.path.join(d, 'y_pred_naive_full.npy')),
        'Hybrid': np.load(os.path.join(d, 'y_pred_hybrid_full.npy')),
        '1D-CNN': np.load(os.path.join(d, 'y_pred_cnn_full.npy')),
        'LSTM':   np.load(os.path.join(d, 'y_pred_lstm_full.npy')),
    }

def plot_single_model(data, name, peak_slice, title_suffix, save_dir, file_suffix):
    fig, ax1 = plt.subplots(figsize=(18, 10))
    ax1.plot(data['dates'], data['y_true'], label='True Values (t+1)', color='red', linewidth=2.5, marker='o', markersize=3, alpha=0.8)
    ax1.plot(data['dates'], data['Naive'], label='Naive Persistence (t)', color='black', linestyle='--', linewidth=1.5, alpha=0.7)
    ax1.plot(data['dates'], data[name], label=f'{name} Predictions', color=PRED_COLORS[name], linewidth=1.5)
    ax1.set_title(f'Predictions for {name} - {title_suffix}', fontsize=18, fontweight='bold')
    ax1.set_xlabel('Date', fontsize=14); ax1.set_ylabel('Price', fontsize=14)
    ax1.legend(loc='upper left', fontsize=12); ax1.grid(True, alpha=0.5)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax1.get_xticklabels(), rotation=45, ha='right')

    ax_zoom = fig.add_axes([0.4, 0.57, 0.25, 0.25])
    for key, kw in [('y_true', dict(color='red', linewidth=2.5, marker='o', markersize=3)),
                    ('Naive', dict(color='black', linestyle='--', linewidth=1.5)),
                    (name, dict(color=PRED_COLORS[name], linewidth=1.5))]:
        ax_zoom.plot(data['dates'][peak_slice], data[key][peak_slice], **kw)
    ax_zoom.set_title('Major Peak', fontsize=12, fontweight='bold')
    ax_zoom.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    plt.setp(ax_zoom.get_xticklabels(), rotation=30, ha='right')
    ax_zoom.grid(True, alpha=0.3)

    x0 = mdates.date2num(pd.Timestamp(data['dates'][peak_slice.start]))
    x1 = mdates.date2num(pd.Timestamp(data['dates'][peak_slice.stop - 1]))
    seg = np.concatenate([data[k][peak_slice] for k in ['y_true', 'Naive', name]])
    ax1.add_patch(patches.Rectangle((x0, seg.min() * 0.95), x1 - x0, seg.max() * 1.05 - seg.min() * 0.95,
                                    linewidth=2, edgecolor='darkorange', facecolor='none', linestyle='--'))
    fname = f'{name.replace(" ", "_").lower()}_model_predictions_{file_suffix}.png'
    plt.savefig(os.path.join(save_dir, fname), dpi=150, bbox_inches='tight')
    plt.show(); plt.close(fig)

def plot_all_models(data, fold_no, seed_val, save_dir):
    fig, ax = plt.subplots(figsize=(18, 9))
    ax.plot(data['dates'], data['y_true'], color='red', linewidth=2.0, alpha=0.85, label='True (t+1)')
    ax.plot(data['dates'], data['Naive'], 'k--', linewidth=1.2, alpha=0.55, label='Naive (t)')
    for name in MODEL_NAMES:
        ax.plot(data['dates'], data[name], color=PRED_COLORS[name], linewidth=1.3, alpha=0.8, label=name)
    ax.set_title(f'All models - Fold {fold_no} (seed {seed_val}) — W={WINDOW_SIZE}', fontsize=17, fontweight='bold')
    ax.set_xlabel('Date'); ax.set_ylabel('Price')
    ax.legend(loc='upper left'); ax.grid(True, alpha=0.35)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'all_models_predictions_fold{fold_no}.png'), dpi=150, bbox_inches='tight')
    plt.show(); plt.close(fig)

for i in range(n_splits):
    data = load_fold_predictions(i, PLOT_SEED)
    if data is None:
        continue
    peak_idx = int(np.argmax(data['y_true']))
    peak_slice = slice(max(0, peak_idx - 20), min(len(data['y_true']), peak_idx + 20))
    for name in MODEL_NAMES:
        plot_single_model(data, name, peak_slice, f"Fold {i+1} (seed {PLOT_SEED})", plot_output_dir, f'fold{i+1}')
    plot_all_models(data, i + 1, PLOT_SEED, plot_output_dir)

from scipy.stats import t as t_dist

ALPHA = 0.05

def dm_test(y_true, pred1, pred2, h=1, crit="MSE"):
    """DM test with the Harvey-Leybourne-Newbold (1997) correction. DM < 0 => pred1 is better."""
    y_true, pred1, pred2 = (np.asarray(a, dtype=float).ravel() for a in (y_true, pred1, pred2))
    e1, e2 = y_true - pred1, y_true - pred2
    d = (e1 ** 2 - e2 ** 2) if crit == "MSE" else (np.abs(e1) - np.abs(e2))
    n = len(d)
    d_bar = d.mean()
    gamma = [np.sum((d[k:] - d_bar) * (d[:n - k] - d_bar)) / n for k in range(h)]
    v_d = (gamma[0] + 2 * sum(gamma[1:])) / n
    if v_d <= 0:
        return 0.0, 1.0
    dm = d_bar / np.sqrt(v_d)
    dm_hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p_value = 2 * t_dist.sf(np.abs(dm_hln), df=n - 1)
    return dm_hln, p_value

def run_dm_pair(frame, name1, name2, label):
    stat, p_val = dm_test(frame['y_true'], frame[name1], frame[name2])
    winner = (name1 if stat < 0 else name2) if p_val < ALPHA else '—'
    return {'Scope': label, 'Model 1': name1, 'Model 2': name2, 'n': len(frame),
            'DM (HLN)': round(stat, 4), 'P-value': p_val,
            'P-value (display)': '<0.001' if p_val < 0.001 else f'{p_val:.4f}',
            'Winner': winner,
            'Conclusion': f'{winner} better (p<{ALPHA})' if winner != '—' else 'No significant difference'}

df_ens = df_predictions.groupby(['Fold', 'Date'], as_index=False)[['y_true', 'Naive'] + MODEL_NAMES].mean()
scopes = [('All 5 folds', df_ens), ('Fold 2–5', df_ens[df_ens['Fold'] > 1])] + \
         [(f'Fold {f}', df_ens[df_ens['Fold'] == f]) for f in range(1, n_splits + 1)]

pairs_dl = [(MODEL_NAMES[i], MODEL_NAMES[j]) for i in range(3) for j in range(i + 1, 3)]
df_dm_models = pd.DataFrame([run_dm_pair(fr, a, b, lab) for lab, fr in scopes for a, b in pairs_dl])
df_dm_naive = pd.DataFrame([run_dm_pair(fr, m, 'Naive', lab) for lab, fr in scopes for m in MODEL_NAMES])
print("PART A — DM tests between the deep learning models (seed-averaged forecasts)")
display(df_dm_models)
print("PART B — DM tests against the naive (random walk) benchmark")
display(df_dm_naive)
df_dm_models.to_csv(os.path.join(plot_output_dir, f'{ASSET_NAME}_dm_test_dl_models.csv'), index=False)
df_dm_naive.to_csv(os.path.join(plot_output_dir, f'{ASSET_NAME}_dm_test_dl_vs_naive.csv'), index=False)

df_win_matrix = (df_dm_models.assign(cnt=1).pivot_table(index='Scope', columns='Winner', values='cnt',
                                                         aggfunc='sum', fill_value=0)
                 .reindex(columns=MODEL_NAMES, fill_value=0).reindex([s for s, _ in scopes])
                 .fillna(0).astype(int))
print("Number of significant pairwise wins per model (maximum 2):")
display(df_win_matrix)
df_win_matrix.to_csv(os.path.join(plot_output_dir, f'{ASSET_NAME}_dm_test_wins.csv'))

rmse_rows = []
for lab, fr in scopes:
    row = {'Scope': lab, 'n': len(fr)}
    for name in MODEL_NAMES + ['Naive']:
        row[name] = round(float(np.sqrt(mean_squared_error(fr['y_true'], fr[name]))), 4)
    rmse_rows.append(row)
df_rmse_scope = pd.DataFrame(rmse_rows)
display(df_rmse_scope)
df_rmse_scope.to_csv(os.path.join(plot_output_dir, f'{ASSET_NAME}_rmse_ensemble_by_scope.csv'), index=False)

import statsmodels.api as sm

def plot_acf_pacf(series, title, fname):
    conf = 1.96 / np.sqrt(len(series))
    acf_v = sm.tsa.stattools.acf(series, nlags=30, fft=True)
    pacf_v = sm.tsa.stattools.pacf(series, nlags=30, method='ols')
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    for ax, vals, t in [(axes[0], acf_v, 'ACF'), (axes[1], pacf_v, 'PACF')]:
        ax.bar(np.arange(len(vals)), vals, color=['blue' if x >= 0 else 'red' for x in vals])
        ax.axhspan(-conf, conf, color='gray', alpha=0.3)
        ax.set_title(f'{t} - {title}'); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(plot_output_dir, fname)); plt.show()

plot_acf_pacf(df['Close'].values, 'Close Price', 'acf_pacf_close_price.png')
target_label = {'diff': 'ΔClose (USD)', 'logret': 'Log-return ln(Ct/Ct-1)', 'price': 'Close'}[TARGET_MODE]
plot_acf_pacf(y_all[1:].ravel(), target_label, f'acf_pacf_target_{TARGET_MODE}.png')

print("Basic plots completed.")

for m in ['Hybrid', '1D-CNN', 'LSTM']:
    dp = df_predictions[m] - df_predictions['Naive']        
    dt = df_predictions['y_true'] - df_predictions['Naive']
    acc = (np.sign(dp) == np.sign(dt)).mean()
    print(f"{m:7s} std(forecast Δ)={dp.std():.3f}  std(actual Δ)={dt.std():.3f}  direction hit={acc:.1%}")

from scipy.stats import norm

MODEL_NAMES = globals().get('MODEL_NAMES', ['Hybrid', '1D-CNN', 'LSTM'])
if 'df_predictions' not in globals():
    df_predictions = pd.read_csv(os.path.join(SCENARIO_DIR, f"{ASSET_NAME}_predictions_W{WINDOW_SIZE:02d}.csv"),
                                 parse_dates=['Date'])
    print(f"Reloaded saved forecasts: {len(df_predictions)} rows")

def price_change(pred, ref):
    """Change relative to Close(t-1), on the same scale as the model target."""
    pred, ref = np.asarray(pred, dtype=float), np.asarray(ref, dtype=float)
    return np.log(pred / ref) if TARGET_MODE == 'logret' else pred - ref

def pesaran_timmermann(actual_chg, pred_chg):
    """Pesaran-Timmermann (1992) test. H0: directional forecasts are no better than chance. Returns (statistic, one-sided p)."""
    mask = actual_chg != 0
    a, f = actual_chg[mask] > 0, pred_chg[mask] > 0
    n = len(a)
    if n < 30:
        return np.nan, np.nan
    p_hat = np.mean(a == f)
    py, px = a.mean(), f.mean()
    p_star = py * px + (1 - py) * (1 - px)
    v_hat = p_star * (1 - p_star) / n
    v_star = ((2 * py - 1) ** 2 * px * (1 - px) / n + (2 * px - 1) ** 2 * py * (1 - py) / n
              + 4 * py * px * (1 - py) * (1 - px) / n ** 2)
    if v_hat - v_star <= 0:  
        return np.nan, np.nan
    stat = (p_hat - p_star) / np.sqrt(v_hat - v_star)
    return stat, norm.sf(stat)

def eval_block(fr, name):
    y, nv, yp = (fr[c].values.astype(float) for c in ('y_true', 'Naive', name))
    mse_m, mse_n = np.mean((y - yp) ** 2), np.mean((y - nv) ** 2)
    nz = y != 0
    out = {'RMSE': np.sqrt(mse_m), 'MAE': np.mean(np.abs(y - yp)),
           'MAPE (%)': np.mean(np.abs((y[nz] - yp[nz]) / y[nz])) * 100}
    if name == 'Naive':
        return {**out, 'R2_OS (%)': 0.0, 'Theil U': 1.0, 'DA (%)': np.nan, 'Up (%)': np.nan, 'PT p': np.nan, 'Std ratio': 0.0}
    a_chg, p_chg = price_change(y, nv), price_change(yp, nv)
    m = a_chg != 0
    pt_stat, pt_p = pesaran_timmermann(a_chg, p_chg)
    return {**out,
            'R2_OS (%)': (1 - mse_m / mse_n) * 100,
            'Theil U': np.sqrt(mse_m / mse_n),
            'DA (%)': np.mean(np.sign(p_chg[m]) == np.sign(a_chg[m])) * 100,
            'Up (%)': np.mean(p_chg > 0) * 100,
            'PT p': pt_p,
            'Std ratio': np.std(p_chg) / np.std(a_chg)}

EVAL_COLS = ['RMSE', 'MAE', 'MAPE (%)', 'R2_OS (%)', 'Theil U', 'DA (%)', 'Up (%)', 'PT p', 'Std ratio']
SCOPE_ORDER = [f'Fold {f}' for f in sorted(df_predictions['Fold'].unique())] + ['Fold 2–5', 'Pooled 5 folds']

def scope_frames(frame):
    """Evaluation scopes: each fold, folds 2-5, and all folds pooled."""
    out = [(f'Fold {f}', g) for f, g in frame.groupby('Fold')]
    out += [('Fold 2–5', frame[frame['Fold'] > 1]), ('Pooled 5 folds', frame)]
    return out

rows = []
for seed_val, fr_seed in df_predictions.groupby('Seed'):
    for scope, fr in scope_frames(fr_seed):
        for name in MODEL_NAMES + ['Naive']:
            rows.append({'Scope': scope, 'Seed': seed_val, 'Model': name, **eval_block(fr, name)})
df_eval = pd.DataFrame(rows)

g = df_eval.groupby(['Scope', 'Model'])[EVAL_COLS]
df_eval_mean, df_eval_std = g.mean(), g.std(ddof=1)
order = pd.MultiIndex.from_product([SCOPE_ORDER, MODEL_NAMES + ['Naive']], names=['Scope', 'Model'])
df_eval_mean, df_eval_std = df_eval_mean.reindex(order), df_eval_std.reindex(order)

def fmt_pm(mean_df, std_df, digits):
    out = mean_df.copy().astype(object)
    for c in mean_df.columns:
        if c == 'PT p':      
            rng = df_eval.groupby(['Scope', 'Model'])['PT p'].agg(['min', 'max']).reindex(mean_df.index)
            out[c] = [('—' if np.isnan(a) else (f'{a:.3f}' if a == b else f'{a:.3f}–{b:.3f}'))
                      for a, b in zip(rng['min'], rng['max'])]
            continue
        d = digits.get(c, 3)
        out[c] = [('—' if np.isnan(m) else (f'{m:.{d}f}' if (np.isnan(s) or s == 0) else f'{m:.{d}f} ± {s:.{d}f}'))
                  for m, s in zip(mean_df[c], std_df[c])]
    return out

DIGITS = {'RMSE': 3, 'MAE': 3, 'MAPE (%)': 3, 'R2_OS (%)': 2, 'Theil U': 4, 'DA (%)': 1, 'Up (%)': 1, 'PT p': 3, 'Std ratio': 3}
df_eval_report = fmt_pm(df_eval_mean, df_eval_std, DIGITS)
unit = 'USD' if TARGET_MODE != 'logret' else 'USD (prices reconstructed from log-returns)'
print(f"RESULTS BY SCOPE — mean ± standard deviation over {df_eval['Seed'].nunique()} seeds | RMSE, MAE: {unit}")
display(df_eval_report)

df_ens = (df_predictions.groupby(['Fold', 'Date'], as_index=False)[['y_true', 'Naive'] + MODEL_NAMES].mean())
df_eval_ens = pd.DataFrame([{'Scope': scope, 'Model': name, **eval_block(fr, name)}
                            for scope, fr in scope_frames(df_ens) for name in MODEL_NAMES]
                           ).set_index(['Scope', 'Model'])
print("\nREFERENCE — seed-averaged forecasts (ensemble):")
display(df_eval_ens[['R2_OS (%)', 'Theil U', 'DA (%)', 'Up (%)', 'PT p']].round(4))

res_dir = os.path.join(SCENARIO_DIR, '5-Result')
os.makedirs(res_dir, exist_ok=True)
df_eval.to_csv(os.path.join(res_dir, f'{ASSET_NAME}_eval_per_seed_W{WINDOW_SIZE:02d}.csv'), index=False)
df_eval_mean.join(df_eval_std, rsuffix=' (std)').to_csv(
    os.path.join(res_dir, f'{ASSET_NAME}_eval_by_scope_W{WINDOW_SIZE:02d}.csv'))
df_eval_report.to_csv(os.path.join(res_dir, f'{ASSET_NAME}_eval_by_scope_report_W{WINDOW_SIZE:02d}.csv'))
df_eval_ens.to_csv(os.path.join(res_dir, f'{ASSET_NAME}_eval_ensemble_W{WINDOW_SIZE:02d}.csv'))

fold_scopes = [s for s in SCOPE_ORDER if s.startswith('Fold ') and '–' not in s]
colors = globals().get('colors', {'Hybrid': '#FF7F00', '1D-CNN': '#1F77B4', 'LSTM': '#2CA02C'})
x, width = np.arange(len(fold_scopes)), 0.25
fig, ax = plt.subplots(figsize=(12, 6))
for k, name in enumerate(MODEL_NAMES):
    ax.bar(x + (k - 1) * width,
           [df_eval_mean.loc[(s, name), 'R2_OS (%)'] for s in fold_scopes], width,
           yerr=[df_eval_std.loc[(s, name), 'R2_OS (%)'] for s in fold_scopes],
           capsize=4, label=name, color=colors[name], edgecolor='black', linewidth=0.6)
ax.axhline(0, color='black', linewidth=1)
ax.set_xticks(x); ax.set_xticklabels(fold_scopes)
ax.set_ylabel('R²_OS relative to the random walk (%)')
ax.set_title(f'{ASSET_NAME} — R²_OS by fold (mean ± standard deviation over seeds), W={WINDOW_SIZE}\n'
             '> 0: better than the random walk; < 0: worse')
ax.legend(); ax.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(res_dir, f'{ASSET_NAME}_r2os_by_fold_W{WINDOW_SIZE:02d}.png'), dpi=150)
plt.show()

from scipy.stats import t as t_dist
from statsmodels.stats.multitest import multipletests

ALPHA = 0.05

def dm_test(y_true, pred1, pred2, h=1, crit="MSE"):
    """DM test with the Harvey-Leybourne-Newbold (1997) correction."""
    y_true, pred1, pred2 = (np.asarray(a, dtype=float).ravel() for a in (y_true, pred1, pred2))
    e1, e2 = y_true - pred1, y_true - pred2
    d = (e1 ** 2 - e2 ** 2) if crit == "MSE" else (np.abs(e1) - np.abs(e2))
    n = len(d)
    d_bar = d.mean()
    gamma = [np.sum((d[k:] - d_bar) * (d[:n - k] - d_bar)) / n for k in range(h)]
    v_d = (gamma[0] + 2 * sum(gamma[1:])) / n
    if v_d <= 0:
        return 0.0, 1.0
    dm = d_bar / np.sqrt(v_d)
    dm_hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return dm_hln, 2 * t_dist.sf(np.abs(dm_hln), df=n - 1)

if 'df_ens' not in globals():
    df_ens = df_predictions.groupby(['Fold', 'Date'], as_index=False)[['y_true', 'Naive'] + MODEL_NAMES].mean()

SOURCES = [('Ensemble 3 seed', df_ens)] + \
          [(f'Seed {s}', fr) for s, fr in df_predictions.groupby('Seed')]
PAIRS = [(MODEL_NAMES[i], MODEL_NAMES[j]) for i in range(len(MODEL_NAMES)) for j in range(i + 1, len(MODEL_NAMES))] + \
        [(m, 'Naive') for m in MODEL_NAMES]
POOLED = {'Pooled 5 folds', 'Fold 2–5'}

rows = []
for src, frame in SOURCES:
    for scope, fr in scope_frames(frame):
        for m1, m2 in PAIRS:
            stat, p = dm_test(fr['y_true'], fr[m1], fr[m2])
            rows.append({'Source': src, 'Test family': 'Pooled' if scope in POOLED else 'By fold',
                         'Scope': scope, 'Model 1': m1, 'Model 2': m2, 'n': len(fr),
                         'DM (HLN)': stat, 'p raw': p})
df_dm = pd.DataFrame(rows)

df_dm['p Holm'] = np.nan
for _, idx in df_dm.groupby(['Source', 'Test family']).groups.items():
    df_dm.loc[idx, 'p Holm'] = multipletests(df_dm.loc[idx, 'p raw'], alpha=ALPHA, method='holm')[1]

def verdict(r, pcol):
    if r[pcol] >= ALPHA:
        return '—'
    return r['Model 1'] if r['DM (HLN)'] < 0 else r['Model 2']
df_dm['Winner (p raw)'] = df_dm.apply(verdict, axis=1, pcol='p raw')
df_dm['Winner (Holm)'] = df_dm.apply(verdict, axis=1, pcol='p Holm')

fmt_p = lambda p: '<0.001' if p < 0.001 else f'{p:.4f}'
show = df_dm.assign(**{'DM (HLN)': df_dm['DM (HLN)'].round(3),
                       'p raw': df_dm['p raw'].map(fmt_p), 'p Holm': df_dm['p Holm'].map(fmt_p)})
cols = ['Scope', 'Model 1', 'Model 2', 'n', 'DM (HLN)', 'p raw', 'p Holm', 'Winner (p raw)', 'Winner (Holm)']

print("A. SEED-AVERAGED ENSEMBLE — pooled scopes (main results)")
display(show[(show['Source'] == 'Ensemble 3 seed') & (show['Test family'] == 'Pooled')][cols])
print("\nB. SEED-AVERAGED ENSEMBLE — by fold (subperiod analysis)")
display(show[(show['Source'] == 'Ensemble 3 seed') & (show['Test family'] == 'By fold')][cols])

seed_dm = df_dm[df_dm['Source'] != 'Ensemble 3 seed']
n_seeds = seed_dm['Source'].nunique()
robust = (seed_dm.assign(Pair=seed_dm['Model 1'] + ' vs ' + seed_dm['Model 2'],
                         am=seed_dm['DM (HLN)'] < 0,
                         sig=seed_dm['p Holm'] < ALPHA)
          .groupby(['Scope', 'Pair'], sort=False)
          .agg(**{'DM by seed': ('DM (HLN)', lambda v: ', '.join(f'{x:+.2f}' for x in v)),
                  f'Seeds with DM < 0 (/{n_seeds})': ('am', 'sum'),
                  f'Seeds significant after Holm (/{n_seeds})': ('sig', 'sum')}))
ens_lookup = (df_dm[df_dm['Source'] == 'Ensemble 3 seed']
              .assign(Pair=lambda d: d['Model 1'] + ' vs ' + d['Model 2'])
              .set_index(['Scope', 'Pair'])['Winner (Holm)'])
robust['Ensemble winner (Holm)'] = ens_lookup.reindex(robust.index).values
robust = robust.reindex([s for s in SCOPE_ORDER if s in robust.index.get_level_values(0)], level=0)
print(f"\nC. ROBUSTNESS ACROSS {n_seeds} SEEDS — DM < 0: Model 1 better; significant: Holm p < {ALPHA}")
display(robust)

res_dir = os.path.join(SCENARIO_DIR, '5-Result')
os.makedirs(res_dir, exist_ok=True)
df_dm.to_csv(os.path.join(res_dir, f'{ASSET_NAME}_dm_holm_all_W{WINDOW_SIZE:02d}.csv'), index=False)
robust.to_csv(os.path.join(res_dir, f'{ASSET_NAME}_dm_robustness_seeds_W{WINDOW_SIZE:02d}.csv'))
print(f"\nSaved: {ASSET_NAME}_dm_holm_all_W{WINDOW_SIZE:02d}.csv, {ASSET_NAME}_dm_robustness_seeds_W{WINDOW_SIZE:02d}.csv")

cost_csv = os.path.join(SCENARIO_DIR, f"{ASSET_NAME}_cost_per_run_W{WINDOW_SIZE:02d}.csv")
if os.path.exists(cost_csv):
    df_cost = pd.read_csv(cost_csv)
else:
    print("No timing data (old training cell) -> rebuilding parameter counts only.")
    rows = []
    for fold_idx in range(n_splits):
        X_tr = all_folds_windowed_data[fold_idx][0]
        for name in MODEL_NAMES:
            m = BUILDERS[name]((X_tr.shape[1], X_tr.shape[2]), 1, **OPTIMAL[name][fold_idx])
            for s in seeds:
                rows.append({'Seed': s, 'Fold': fold_idx + 1, 'Model': name,
                             'n_params': m.count_params(), 'train_time_s': np.nan, 'epochs': np.nan})
            del m
            tf.keras.backend.clear_session()
    df_cost = pd.DataFrame(rows)

df_cost['s_per_epoch'] = df_cost['train_time_s'] / df_cost['epochs']
cost = df_cost.groupby('Model').agg(
    params_min=('n_params', 'min'), params_max=('n_params', 'max'), params_mean=('n_params', 'mean'),
    time_mean=('train_time_s', 'mean'), time_std=('train_time_s', 'std'),
    epochs_mean=('epochs', 'mean'), s_per_epoch=('s_per_epoch', 'mean')).reindex(MODEL_NAMES)

key = 'Pooled 5 folds'
cost['R2_OS (%)'] = [df_eval_mean.loc[(key, m), 'R2_OS (%)'] for m in MODEL_NAMES]
cost['R2_OS std'] = [df_eval_std.loc[(key, m), 'R2_OS (%)'] for m in MODEL_NAMES]
cost['Theil U'] = [df_eval_mean.loc[(key, m), 'Theil U'] for m in MODEL_NAMES]
base = cost.loc['1D-CNN', 'params_mean']
cost['Params relative to 1D-CNN'] = cost['params_mean'] / base

report = pd.DataFrame({
    'Parameters (min–max)': [f"{int(a):,}–{int(b):,}" for a, b in zip(cost['params_min'], cost['params_max'])],
    'Mean parameters': cost['params_mean'].round(0).astype(int).map('{:,}'.format),
    '× 1D-CNN': cost['Params relative to 1D-CNN'].round(2),
    'Fit time (s)': [('—' if np.isnan(m) else f'{m:.1f} ± {s:.1f}') for m, s in zip(cost['time_mean'], cost['time_std'])],
    'Mean epochs': cost['epochs_mean'].round(1),
    's / epoch': cost['s_per_epoch'].round(3),
    'Pooled R²_OS (%)': [f'{m:.2f} ± {s:.2f}' for m, s in zip(cost['R2_OS (%)'], cost['R2_OS std'])],
    'Pooled Theil U': cost['Theil U'].round(4),
}, index=cost.index)

gpus = tf.config.list_physical_devices('GPU')
gpu_name = (tf.config.experimental.get_device_details(gpus[0]).get('device_name', 'GPU') if gpus else 'None (CPU)')
print(f"Hardware: {gpu_name} | TensorFlow {tf.__version__} | {len(df_cost)} fits")
display(report)

res_dir = os.path.join(SCENARIO_DIR, '5-Result')
os.makedirs(res_dir, exist_ok=True)
cost.to_csv(os.path.join(res_dir, f'{ASSET_NAME}_cost_vs_accuracy_W{WINDOW_SIZE:02d}.csv'))
report.to_csv(os.path.join(res_dir, f'{ASSET_NAME}_cost_vs_accuracy_report_W{WINDOW_SIZE:02d}.csv'))
with open(os.path.join(res_dir, f'{ASSET_NAME}_environment.json'), 'w') as f:
    json.dump({'device': gpu_name, 'tensorflow': tf.__version__, 'seeds': seeds,
               'window': WINDOW_SIZE, 'target_mode': TARGET_MODE, 'n_val': N_VAL,
               'n_splits': n_splits, 'ticker': TICKER if 'TICKER' in globals() else None}, f, indent=2)
