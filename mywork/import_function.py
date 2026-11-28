import pandas as pd
import numpy as np
from numpy.random import default_rng
from random import sample
import pandas as pd
from pandas.plotting import autocorrelation_plot
import scipy.stats as st
from scipy.signal import detrend
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from pyEDM import *
import CyNLA
from scipy.stats import kendalltau
import gc
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from rpy2.robjects.packages import importr
from joblib import Parallel, delayed
detectBatch = importr('cpm').detectChangePointBatch
rdollar     = importr('base').__dict__['$']


### Parameters
E_values = range(2, 11)
theta_values = np.arange(0, 3.1, 0.1)

### Functions of preprocessing

def normalize_series(series):
    array = np.array(series) # Convert the input series to a numpy array
    scaler = StandardScaler() # StandardScaler normalizes the data to have mean 0 and variance 1
    array = scaler.fit_transform(array.reshape(-1, 1)).flatten() # returns a 1D array after normalization
    return pd.Series(array, index=series.index) # Return a pandas Series with the same index as the input series

def interpolate(df, col): #simple interpolation linéaire pour les trous de moins de 3 jours 
    """Remplace  normalize_series -> detrend_add -> df[col] = ...  :
    calendrier journalier complet -> interpolation des trous courts
    -> normalisation -> detrend  Renvoie un DataFrame ('date', col)."""
    s = df.drop_duplicates('date').set_index('date')[col].sort_index()
    full = pd.date_range(s.index.min(), s.index.max(), freq='D')
    raw = s.reindex(full)                                  # NaN = jour absent ou vide
    na = raw.isna()
    gap_len = na.groupby(na.ne(na.shift()).cumsum()).transform('sum')
    filled = raw.interpolate(limit_area='inside')
    filled[na & (gap_len > 3)] = np.nan
    return filled

def deseason_mult(serie, period_):
    series = serie.copy()  # ✅ Garde l'index original (dates)
    lenght = 365 // period_
    n = len(series)

    idx = np.arange(n)  # [0, 1, 2, ..., n-1]
    period_idx = idx // lenght  # Numéro de la saison pour chaque point
    position_idx = idx % lenght  # Position dans la saison (0 à lenght-1)
    n_season = period_idx.max() + 1

    # 1. Moyenne par saison
    period_mean = np.array([series.iloc[period_idx == _].mean() for _ in range(n_season)])

    # 2. season_index = serie / moyenne_de_la_saison
    season_index = np.array([
        series.iloc[i] / period_mean[period_idx[i]]  # ✅ i est un entier
        for i in range(n)
    ])

    # 3. Moyenne par position dans la saison
    mean_season_index = np.array([
        np.nanmean(season_index[position_idx == p])
        for p in range(lenght)
    ])

    # 4. Désaisonnalisation : serie / moyenne_de_la_position
    deseasoned = np.array([
        series.iloc[j] / mean_season_index[position_idx[j]]  # ✅ j est un entier
        for j in range(n)
    ])

    return pd.Series(deseasoned, index=series.index)  # ✅ Index original (dates)

def detrend_add(series, window_=90):
    rolling_mean = series.rolling(window=window_, center=True, min_periods=window_//2).mean()
    detrended = series - rolling_mean
    return detrended 

def deseason_add(serie, period_):
    series = serie.copy()  # ✅ Garde l'index original (dates)
    lenght = 365 // period_
    n = len(series)

    idx = np.arange(n)  # [0, 1, 2, ..., n-1] (indices numériques)
    period_idx = idx // lenght  # Numéro de la saison pour chaque point
    position_idx = idx % lenght  # Position dans la saison (0 à lenght-1)
    n_season = period_idx.max() + 1

    # 1. Moyenne par saison
    period_mean = np.array([series.iloc[period_idx == _].mean() for _ in range(n_season)])

    # 2. season_index = serie - moyenne_de_la_saison
    season_index = np.array([
        series.iloc[i] - period_mean[period_idx[i]]  # ✅ i est un entier
        for i in range(n)
    ])

    # 3. Moyenne par position dans la saison
    mean_season_index = np.array([
        np.nanmean(season_index[position_idx == p])
        for p in range(lenght)
    ])

    # 4. Désaisonnalisation : serie - moyenne_de_la_position
    deseasoned = np.array([
        series.iloc[j] - mean_season_index[position_idx[j]]  # ✅ j est un entier
        for j in range(n)
    ])

    return pd.Series(deseasoned, index=series.index)  # ✅ Index original (dates)

def detrend_mult(series, window_=90):
    rolling_mean = series.rolling(window=window_, center=True).mean()
    detrended = series / rolling_mean
    return detrended 

def filled(series):

    P = 365; # période annuelle (données journalières)

    mean = np.zeros(P)
    dayCount = np.zeros(P)
    n = len(series)
    for i in range(n) :
        if (~np.isnan(series[i])) :
            day = i % P
            mean[day] += series[i]
            dayCount[day] +=  1
    
    for day in range(P) :
        mean[day] /= max(1, dayCount[day])

    fill = series.copy()
    for i in range(n):
        if (np.isnan(series[i])) :
            day = i%P
            fill[i] = mean[day]

    return pd.Series(fill)

### Functions of EDM

def run_simplex(ts, E, lib, pred, Tp=1):
    df = pd.DataFrame({'Time': np.arange(1, len(ts) + 1), 'X': ts})
    preds = Simplex(
        dataFrame=df,
        lib=lib,
        pred=pred, 
        E=E,
        columns="X",
        target="X",
        showPlot=False, 
        Tp=Tp
    )
    # Verifying the columns exist
    if 'Observations' not in preds or 'Predictions' not in preds:
        return np.nan

    valid = ~preds['Observations'].isna() # ~preds['Observations'].isna() creates a boolean mask where True indicates valid observations
    if valid.sum() == 0:
        return np.nan

    rho = preds.loc[valid, ['Observations', 'Predictions']].corr().iloc[0, 1]
    return rho

def evaluate_dimension(ts, lib, pred, Tp=1):
    data = []
    for E in E_values:
        rho = run_simplex(ts, E, lib, pred, Tp=Tp)
        data.append({'E': E, 'rho': rho})
    return pd.DataFrame(data)

def run_smap(ts, E, lib, pred, theta_values=theta_values, Tp=1): #to avoid too long computing or error due to the fact that there is too little values or too close values in the matrix
    
    df = pd.DataFrame({'Time': np.arange(1, len(ts) + 1), 'X': ts})    
    results = []
    for theta in theta_values:
        res = SMap(
            dataFrame=df,
            lib=lib,
            pred=pred,
            E=E,
            columns="X",
            target="X",
            theta=theta,
            showPlot=False,
            Tp=Tp
        )
        # SMap may return a DataFrame or a dict-like object; handle both
        if isinstance(res, pd.DataFrame):
            preds = res
        else:
            preds = None
            try:
                preds = res.get('predictions')
            except Exception:
                preds = None

        if pd.isna(preds).all(axis=None):
            rho = np.nan
        else:
            if 'Observations' not in preds.columns or 'Predictions' not in preds.columns:
                rho = np.nan
            else:
                valid = ~preds['Observations'].isna()
                if valid.sum() == 0:
                    rho = np.nan
                else:
                    rho = preds.loc[valid, ['Observations', 'Predictions']].corr().iloc[0, 1]
        results.append({'theta': theta, 'rho': rho})
    return pd.DataFrame(results)

def find_best_E_ccm(df, col_lib, col_target, seed=42, samples=10, Tp=-1): # Tp = -1 to avoid overfitting ? (make more research on that)
    df = df.copy().reset_index(drop=True)
    if 'date' not in df.columns:
        df.insert(0, 'date', np.arange(len(df)))
    df = df[['date', col_lib, col_target]]

    results = []
    col_name = f"{col_lib}:{col_target}"
    lib_size = max(50, min(len(df) // 2, 1000))
    for E in range(2, 9):
        out = CCM(
            dataFrame=df,
            columns=col_lib,
            target=col_target,
            E=E,
            Tp=Tp,
            libSizes=str(lib_size),  # libSize min max step
            sample=samples, 
            showPlot=False, 
            seed = seed
        )

        if col_name not in out.columns:
            alt_name = f"{col_target}:{col_lib}"
            if alt_name in out.columns:
                col_name = alt_name
            else:
                raise ValueError(f"Expected column '{col_name}' not found. Got: {out.columns}")

        rho = out[col_name].iloc[-1]
        results.append((E, rho))

    return max(results, key=lambda x: x[1])[0]

def find_best_E_simplex(df, col_lib, col_target, lib, pred, Tp=1): # the difference with find_best_E_ccm is just that there is not several sample, to be used only with full data then 
    df = _normalize_pyedm_time(df)
    results = []

    for E in range(2,9):
        preds = Simplex(
            dataFrame=df,
            lib=lib,
            pred=pred,
            E=E,
            columns=col_lib,
            target=col_target,
            showPlot=False, 
            Tp=Tp
        )
        # Verifying the columns exist
        if 'Observations' not in preds or 'Predictions' not in preds:
            return np.nan

        valid = ~preds['Observations'].isna() # ~preds['Observations'].isna() creates a boolean mask where True indicates valid observations
        if valid.sum() == 0:
            return np.nan

        rho = preds.loc[valid, ['Observations', 'Predictions']].corr().iloc[0, 1]    
        results.append((E, rho))

    return max(results, key=lambda x: x[1])[0]

def run_ccm_bootstrap(df, col_lib, col_trg, E, libs, samples=10, seed=2301, Tp=0):
    df = df.copy().reset_index(drop=True)
    if 'date' not in df.columns:
        df.insert(0, 'date', np.arange(len(df)))
    df = df[['date', col_lib, col_trg]]

    out = CCM(
        dataFrame=df, columns=col_lib, target=col_trg,
        E=E, Tp=Tp, libSizes=" ".join(map(str, libs)),
        sample=samples, seed=seed,
        showPlot=False, includeData=True
    )
    return out["PredictStats1"]  # or PredictStats2, depends on the causality's direction

def summarize_trend(df_rho, col_name):
    stats = df_rho.groupby('LibSize')[col_name].quantile([0.25, 0.5, 0.75]).unstack()
    tau = {}
    for q in stats.columns:
        tau[q] = kendalltau(stats.index.astype(float), stats[q]).correlation
    return stats, tau

def final_ccm(df, col_lib, col_target, libs, Tp=0, samples=10, seed_E = 42, seed_finale = 2301, E=None):
    # pyEDM requires the first column to be a time/index column, so we keep date first.
    df_clean = df.copy().reset_index(drop=True)
    if 'date' not in df_clean.columns:
        df_clean.insert(0, 'date', np.arange(len(df_clean)))
    df_clean = df_clean[['date', col_lib, col_target]]
    if pd.isna(E):
        E_best = find_best_E_ccm(df_clean, col_lib, col_target, seed=seed_E, samples=samples) 
    else :
        E_best=E
    df_rho = run_ccm_bootstrap(df_clean, col_lib, col_target, E_best, libs, samples=samples, Tp=Tp, seed=seed_finale)
    stats, tau = summarize_trend(df_rho, "rho")
    return stats, tau

def surrogate(df, col_lib, col_target, num, libs, comparaison=None, Tp=0, seed_ccm=2301, seed_E=42, seed_surrogate=0):
    df_sur = pd.DataFrame({'date': df['date'], f'{col_lib}': df[col_lib]})

    sur = SurrogateData(df_sur, col_lib, numSurrogates=num, method='seasonal', alpha=0, smooth=0.8, seed=seed_surrogate)
    rho = []
    sur = sur.merge(df[['date', col_target]], on='date', how='outer')

    for i in range(1, num+1):
        stats, tau = final_ccm(sur, f'{col_lib}_{i}', col_target, libs=libs, Tp=Tp, seed_finale=seed_ccm, seed_E=seed_E)
        last_lib = float(libs[-1])
        rho_med = float(stats.loc[last_lib, 0.5])
        rho.append(rho_med)

    surrogate_series = pd.Series(rho)

    resume = {
        0.25: surrogate_series.quantile(0.25),
        0.5: surrogate_series.median(),
        0.75: surrogate_series.quantile(0.75)}

    pvalue = (sum(r > comparaison for r in rho) + 1) / (len(rho) + 1)
    return surrogate_series, resume, pvalue

def _ccm_rho_for_one_surrogatereverse(date_values, surrogate_values, target_values, surr_name, col_target, libs, Tp=0, seed_finale=2301, seed_E=42, samples=10):
    d = pd.DataFrame({
        'date': date_values,
        surr_name: surrogate_values,
        col_target: target_values
    }).reset_index(drop=True)

    sur = pd.DataFrame({
        'date': date_values,
        surr_name: surrogate_values
    }).reset_index(drop=True)

    temp = pd.DataFrame({
        'date': d['date'].to_numpy(),
        surr_name: sur[surr_name].to_numpy(),
        col_target: d[col_target].to_numpy()
    }).reset_index(drop=True)

    stats, tau = final_ccm(temp, surr_name, col_target, libs=libs, Tp=Tp, seed_finale=seed_finale, seed_E=seed_E, samples=samples)

    last_lib = float(libs[-1])
    rho_med = float(stats.loc[last_lib, 0.5])
    return rho_med

def surrogate_fastreverse(df, col_lib, col_target, num, libs, comparaison=None, Tp=0, maxworker=2, seed_ccm=2301, seed_E = 42, seed_surrogate=0, method='seasonal', samples=10): ## fontion écrite en coopération avec copilot pour accélerer le processus ## l'idée avec les seed d'avoir une pour faire tourner le choix de E_best puis une différent pour le ccm final mais toujours le même entre les surrogates pour avoir des résultats comparables entre eux

    """
    Version rapide et stable :
    - utilise SurrogateData
    - garde la forme de sortie de la fonction surrogate
    - évite la fragmentation de DataFrame
    """
    start_total = time.perf_counter()

    if isinstance(libs, str):
        libs = [int(x) for x in libs.split()]

    # on garde seulement les colonnes utiles, dans l'ordre attendu par SurrogateData
    d = df[['date', col_lib, col_target]].reset_index(drop=True)

    # important : la 1ère colonne est le temps, 2e la série surrogatée
    sur = SurrogateData(
        dataFrame = d[['date', col_lib]].copy(),
        columns=col_lib,
        numSurrogates=num,
        methode=method,
        alpha=0,
        seed = seed_surrogate
    )

    '''    for i in range(1, num + 1):
            surr_name = sur.columns[i]
            s = sur[surr_name].to_numpy()
            print(f'variance du surrogate {i}:',np.var(s))
        print('variance originale:', np.var(d[col_lib].to_numpy()))
    '''
    
    tasks = []
    for i in range(1, num + 1):
        surr_name = sur.columns[i]
        tasks.append((
            d['date'].to_numpy(),
            sur[surr_name].to_numpy(),
            d[col_target].to_numpy(),
            surr_name,
            col_target,
            libs,
            Tp,
            seed_ccm,
            seed_E, 
            samples
        ))

    surrogate_rhos = []

    with ProcessPoolExecutor(maxworker) as executor:
        futures = [executor.submit(_ccm_rho_for_one_surrogatereverse, *task) for task in tasks]

    for idx, fut in enumerate(as_completed(futures), start=1):
        surrogate_rhos.append(fut.result())
        if idx % 25 == 0 or idx == len(tasks):
            print(f"[surrogate_fast] processed {idx}/{len(tasks)} surrogates")

    surrogate_series = pd.Series(surrogate_rhos, name='rho')

    resume = {
        0.25: surrogate_series.quantile(0.25),
        0.5: surrogate_series.median(),
        0.75: surrogate_series.quantile(0.75),
    }

    elapsed = time.perf_counter() - start_total
    print(f"[surrogate_fast] finished in {elapsed:.2f}s")


    if pd.isna(comparaison):
        return surrogate_series, resume

    pvalue = (sum(r > comparaison for r in surrogate_rhos)) / (len(surrogate_rhos)) #j'enleve le +1 car peu de surrogate et pour tester la consistance des résultats # +1 remis :)
    return surrogate_series, resume, pvalue

def _ccm_rho_for_one_surrogate(date_values, lib_values, surrogate_values, col_lib, surr_name, libs, Tp=0, seed_finale=2301, seed_E=42, samples=10, E=None):
    d = pd.DataFrame({
        'date': date_values,
        col_lib: lib_values,
        surr_name: surrogate_values
    }).reset_index(drop=True)

    sur = pd.DataFrame({
        'date': date_values,
        surr_name: surrogate_values
    }).reset_index(drop=True)

    temp = pd.DataFrame({
        'date': d['date'].to_numpy(),
        col_lib: d[col_lib].to_numpy(),
        surr_name: sur[surr_name].to_numpy()
    }).reset_index(drop=True)

    stats, tau = final_ccm(temp, col_lib, surr_name, libs=libs, Tp=Tp, seed_finale=seed_finale, samples=samples, seed_E=seed_E, E=E)

    last_lib = float(libs[-1])
    rho_med = float(stats.loc[last_lib, 0.5])
    return rho_med

def surrogate_fast(df, col_lib, col_target, num, libs, comparaison=None, Tp=0, maxworker=2, seed_ccm=2301, seed_surrogate=0, seed_E=42, method='seasonal', samples=10, fast=False): ## the one to use !!!!!!!!!!!! FUCK IT les surrogate sont sur le target pas les lib, car on surrogate la cause et non la conséquence cf : https://ha0ye.github.io/rEDM/articles/rEDM.html#edm-examples
    """
    - utilise SurrogateData
    - garde la forme de sortie de la fonction surrogate
    - évite la fragmentation de DataFrame
    """
    start_total = time.perf_counter()

    if isinstance(libs, str):
        libs = [int(x) for x in libs.split()]

    # on garde seulement les colonnes utiles, dans l'ordre attendu par SurrogateData
    d = df[['date', col_lib, col_target]]

    # important : la 1ère colonne est le temps, 2e la série surrogatée
    sur = SurrogateData(
        dataFrame = d[['date', col_target]].copy(),
        columns=col_target,
        numSurrogates=num,
        methode=method,
        alpha=0,
        seed = seed_surrogate
    )

    '''    for i in range(1, num + 1):
            surr_name = sur.columns[i]
            s = sur[surr_name].to_numpy()
            print(f'variance du surrogate {i}:',np.var(s))
        print('variance originale:', np.var(d[col_lib].to_numpy()))
    '''
    
    tasks = []
    if fast:
        lib = f"1 {len(d)//2}"
        pred = f"{len(d)//2} {len(d)}"
        E = find_best_E_simplex(d, col_lib, col_lib, lib, pred)
    else:
        E=None

    for i in range(1, num + 1):
        surr_name = sur.columns[i]
        tasks.append((
            d['date'].to_numpy(),
            d[col_lib].to_numpy(),
            sur[surr_name].to_numpy(),
            col_lib,
            surr_name,
            libs,
            Tp,
            seed_ccm,
            seed_E,
            samples,  
            E
        ))

    surrogate_rhos = []

    with ProcessPoolExecutor(maxworker) as executor:
        futures = [executor.submit(_ccm_rho_for_one_surrogate, *task) for task in tasks]

    for idx, fut in enumerate(as_completed(futures), start=1):
        surrogate_rhos.append(fut.result())
        if idx % 25 == 0 or idx == len(tasks):
            print(f"[surrogate_fast] processed {idx}/{len(tasks)} surrogates")

    surrogate_series = pd.Series(surrogate_rhos, name='rho')

    resume = {
        0.25: surrogate_series.quantile(0.25),
        0.5: surrogate_series.median(),
        0.75: surrogate_series.quantile(0.75),
    }

    elapsed = time.perf_counter() - start_total
    print(f"[surrogate_fast] finished in {elapsed:.2f}s")


    if pd.isna(comparaison):
        return surrogate_series, resume

    pvalue = (sum(r > comparaison for r in surrogate_rhos)+1) / (len(surrogate_rhos)+1) 
    return surrogate_series, resume, pvalue

def _normalize_pyedm_time(df):
    """Ensure the date column is the first column and in ISO format expected by pyEDM."""
    if 'date' not in df.columns:
        return df.copy()

    out = df.copy()
    out['date'] = pd.to_datetime(out['date'], errors='coerce')
    out = out.sort_values('date').reset_index(drop=True)
    out['date'] = out['date'].dt.strftime('%Y-%m-%d')
    cols = ['date'] + [c for c in out.columns if c != 'date']
    return out[cols]

def simplex_prediction(df, col_lib, col_target, lib, pred, Tp=1):
    df = _normalize_pyedm_time(df)
    n = len(col_lib.split())
    if n < 2:

        #to avoid overfitting
        start_pred, end_pred = map(int, pred.split())

        split_point = 2 * end_pred // 3

        pred_E = f'{start_pred} {split_point}'
        pred_test = f'{split_point + 1} {end_pred}'

        lib_E = lib
        start_lib, end_lib = map(int, lib.split())
        lib_test = f'{start_lib} {split_point}'
        
        E_best = find_best_E_simplex(df=df, col_lib=col_lib, col_target=col_target, Tp=Tp, lib=lib_E, pred=pred_E)
        preds = Simplex(
            dataFrame=df,
            lib=lib_test,
            pred=pred_test,
            E=E_best,
            columns=col_lib,
            target=col_target,
            showPlot=False,
            Tp=Tp
        )
    else:
        E_best = n
        preds = Simplex(
            dataFrame=df,
            lib=str(lib),
            pred=str(pred),
            E=E_best,
            columns=col_lib,
            target=col_target,
            showPlot=False,
            Tp=Tp, 
            embedded=True
        )
    return preds, E_best

def find_besttheta(df, col_lib, col_target, lib, pred, E, Tp=0):
    df = _normalize_pyedm_time(df)
    results = []
    for theta in theta_values:
        res = SMap(
            dataFrame=df,
            lib=lib,
            pred=pred,
            E=E,
            columns=col_lib,
            target=col_target,
            theta=theta,
            showPlot=False, Tp=Tp, embedded=True
        )
        # SMap may return a DataFrame or a dict-like object; handle both
        if isinstance(res, pd.DataFrame):
            preds = res
        else:
            preds = None
            try:
                preds = res.get('predictions')
            except Exception:
                preds = None

        if pd.isna(preds).all(axis=None):
            rho = np.nan
        else:
            if 'Observations' not in preds.columns or 'Predictions' not in preds.columns:
                rho = np.nan
            else:
                valid = ~preds['Observations'].isna()
                if valid.sum() == 0:
                    rho = np.nan
                else:
                    rho = preds.loc[valid, ['Observations', 'Predictions']].corr().iloc[0, 1]
        results.append((theta, rho))
    return max(results, key=lambda x: x[1])[0]

def Smap_prediction(df, col_lib, col_target, lib, pred, Tp=1):

    df = _normalize_pyedm_time(df)
    n = len(col_lib.split())

    #to avoid overfitting
    start_pred, end_pred = map(int, pred.split())

    split_point = 2 * end_pred // 3

    pred_E = f'{start_pred} {split_point}'
    pred_test = f'{split_point + 1} {end_pred}'

    lib_E = lib
    start_lib, end_lib = map(int, lib.split())
    lib_test = f'{start_lib} {split_point}'
    
    if n < 2:
        E = find_best_E_simplex(df=df, col_lib=col_lib, col_target=col_target, lib=lib_E, pred=pred_E, Tp=Tp)
        theta_best = find_besttheta(df, col_lib, col_target, lib_E, pred_E, E, Tp=Tp)
        preds = SMap(datFrame=df, columns=col_lib, target=col_target, lib=lib_test, pred=pred_test, E=E, Tp=Tp, theta=theta_best)
    else:
        E = n
        theta_best = find_besttheta(df, col_lib, col_target, lib_E, pred_E, E, Tp=Tp)
        preds = SMap(dataFrame=df, columns=col_lib, target=col_target, lib=lib_test, pred=pred_test, E=E, Tp=Tp, theta=theta_best, embedded=True)
    return preds, theta_best

def filled_premium(df, col_lib, target, weighting = False):  # les col_lib ne doivent contenir aucun nan

    fill = df[target].copy()
    n = len(df[target])

    # Recherche du premier NaN dans la cible
    nan_positions = np.where(fill.isna().to_numpy())[0]
    if len(nan_positions) == 0:
        return fill

    columns = col_lib.split()
    assert not df[columns].isna().any().any(), "les col_lib ne doivent contenir aucun NaN"

    if nan_positions[0] == 0:
        print("Utilisation de filled avec mean seasonal : la cible contient un NaN dès la première ligne.")

        fill_ = filled(df[target])
        k = 0

        while k < n and pd.isna(fill.iloc[k]):
            fill.iloc[k] = fill_.iloc[k]
            k += 1

        nan_positions = np.where(fill.isna().to_numpy())[0]

        if len(nan_positions) == 0:
            return fill

    first_nan = nan_positions[0]

    # Indices EDM : ils commencent à 1
    lib = f"1 {first_nan}"
    pred = f"{first_nan + 1} {n}"

    # Utiliser les valeurs déjà remplies au début de la série
    df_work = df.copy()
    df_work[target] = fill

    E_best = find_best_E_simplex(
        df_work, col_lib, target, lib=lib, pred=pred, Tp=0
    )

    if weighting:
        # Calcul du remplissage saisonnier
        seasonal_fill = filled(df[target])

        lag = df_work.copy()
        lag['target_seasonal'] = seasonal_fill.shift(1)

        for i in range(len(columns)):
            for j in range(E_best):
                lag[f'{columns[i]}_{j}'] = df_work[columns[i]].shift(j)

        # La bibliothèque commence à la première ligne où les lags sont valides
        lib = f"{E_best} {first_nan}"

        cols = [
            column for column in lag.columns
            if column not in {"date", target, "target_seasonal"}
        ]

        # Formation des embeddings de taille exactement E_best
        # target_seasonal est obligatoirement présent dans chaque embedding

        # Formation des embeddings de taille exactement E_best
        # target_seasonal est obligatoirement présent dans chaque embedding

        embeddings_best = []

        print("E_best :", E_best)
        print("Nombre de colonnes disponibles :", len(cols))

        if E_best == 1:

            embeddings_best.append("target_seasonal")

        else:

            if E_best > len(cols):
                raise ValueError(
                    f"Impossible de construire des embeddings de taille {E_best} : "
                    f"il faut {E_best - 1} colonnes explicatives, "
                    f"mais seulement {len(cols)} sont disponibles."
                )

            for i in range(len(cols)):

                first = f'{cols[i]}'

                # Indices des colonnes sélectionnées à chaque niveau
                col = [[i], []]

                level_embeddings = [first]
                k = 1

                while k < E_best:

                    next_embeddings = []

                    for l in range(len(col[k-1])):

                        for j in range(len(cols)):

                            if j > col[k-1][l]:

                                col[k].append(j)

                                new_embedding = (
                                    level_embeddings[l] + " " + f'{cols[j]}'
                                )

                                next_embeddings.append(new_embedding)

                    level_embeddings = next_embeddings

                    k += 1
                    col.append([])

                    if len(level_embeddings) == 0:
                        break

                for embedding in level_embeddings:
                    embeddings_best.append(
                        embedding + " target_seasonal"
                    )

        print("Nombre d'embeddings générés :", len(embeddings_best))

        if len(embeddings_best) == 0:
            raise ValueError(
                "Aucun embedding généré. Vérifie E_best et les colonnes disponibles."
            )
        print("Nombre de colonnes :", len(cols))
        print("E_best :", E_best)
        print("Nombre d'embeddings :", len(embeddings_best))

        if E_best > len(cols):
            raise ValueError("E_best est supérieur au nombre de variables disponibles avec target_seasonal.")

        if len(embeddings_best) > 59:
            embeddings_best = sample(embeddings_best, 60)

        # Calcul des SMap un par un pour limiter la mémoire
        best_rho = -np.inf
        best_predictions = None
        best_embedding = None

        for embedding in embeddings_best:

            theta_best = find_besttheta(
                lag, embedding, target,
                lib=lib, pred=pred, E=E_best, Tp=0
            )

            xmap = SMap(
                dataFrame=lag,
                target=target,
                columns=embedding,
                Tp=0,
                theta=theta_best,
                E=E_best,
                embedded=True,
                lib=lib,
                pred=pred,
                knn=100
            )

            predictions = xmap['predictions']

            rho = predictions[
                ['Observations', 'Predictions']
            ].corr().iloc[0, 1]

            if pd.notna(rho) and rho > best_rho:

                best_rho = rho
                best_embedding = embedding
                best_predictions = predictions['Predictions'].to_numpy(copy=True)

            del xmap, predictions

            del embedding
            gc.collect()

        if best_predictions is None:
            raise ValueError("Aucun embedding n'a donné de rho valide.")

        print("Meilleur embedding :", best_embedding)
        print("Meilleur rho :", best_rho)

        # Remplacement des NaN par les prédictions correspondantes
        for i in range(first_nan, n):

            if pd.isna(fill.iloc[i]):

                prediction_index = i - first_nan

                if prediction_index < len(best_predictions):
                    fill.iloc[i] = best_predictions[prediction_index]*0.7 + seasonal_fill.iloc[i]*0.3

        return pd.Series(fill)

    else :
        lag = df_work.copy()

        for i in range(len(columns)):
            for j in range(E_best):
                lag[f'{columns[i]}_{j}'] = df_work[columns[i]].shift(j)

        # La bibliothèque commence à la première ligne où les lags sont valides
        lib = f"{E_best} {first_nan}"

        cols = [
            column for column in lag.columns
            if column not in {"date", target}
        ]
        # Formation des embeddings de taille exactement E_best
        embeddings_best = []

        for i in range(len(cols)):

            first = f'{cols[i]}'
            col = [[i], []]

            level_embeddings = [first]
            k = 1

            while k < E_best:

                next_embeddings = []

                for l in range(len(col[k-1])):

                    for j in range(len(cols)):

                        if j > col[k-1][l]:

                            col[k].append(j)

                            new_embedding = level_embeddings[l] + " " + f'{cols[j]}'
                            next_embeddings.append(new_embedding)

                level_embeddings = next_embeddings
                k += 1
                col.append([])


                if len(level_embeddings) == 0:
                    break

            for embedding in level_embeddings:
                embeddings_best.append(
                    embedding
                )
        
        print("Nombre d'embeddings générés :", len(embeddings_best))

        if len(embeddings_best) == 0:
            raise ValueError(
                "Aucun embedding généré. Vérifie E_best et les colonnes disponibles."
            )
        
        print("Nombre de colonnes :", len(cols))
        print("E_best :", E_best)
        print("Nombre d'embeddings :", len(embeddings_best))

        if len(embeddings_best) > 59:
            embeddings_best = sample(embeddings_best, 60)

        # Calcul des SMap un par un pour limiter la mémoire
        best_rho = -np.inf
        best_predictions = None
        best_embedding = None

        for embedding in embeddings_best:
            theta_best = find_besttheta(
                    lag, embedding, target,
                    lib=lib, pred=pred, E=E_best, Tp=0
                )
            
            xmap = SMap(
                dataFrame=lag,
                target=target,
                columns=embedding,
                Tp=0,
                theta=theta_best,
                E=E_best,
                embedded=True,
                lib=lib,
                pred=pred,
                knn = 100
            )

            predictions = xmap['predictions']

            rho = predictions[
                ['Observations', 'Predictions']
            ].corr().iloc[0, 1]

            if pd.notna(rho) and rho > best_rho:

                best_rho = rho
                best_embedding = embedding
                best_predictions = predictions['Predictions'].to_numpy(copy=True)

            del xmap, predictions

            # Libération périodique de la mémoire Python
            del embedding
            gc.collect()

        if best_predictions is None:
            raise ValueError("Aucun embedding n'a donné de rho valide.")

        print("Meilleur embedding :", best_embedding)
        print("Meilleur rho :", best_rho)

        # Remplacement des NaN par les prédictions correspondantes
        for i in range(first_nan, n):

            if pd.isna(fill.iloc[i]):

                prediction_index = i - first_nan
                if prediction_index < len(best_predictions):
                    fill.iloc[i] = best_predictions[prediction_index]

        return pd.Series(fill)

### function for NLA 

def nlaObject(df, column):
    df_nla = pd.DataFrame({'time': pd.to_datetime(df['date']), column: df[column].values})
    df_nla['time'] = (df_nla['time'] - pd.Timestamp('1970-01-01')).dt.total_seconds()
    nlaObj = CyNLA.nla(df_nla.to_numpy())
    return nlaObj, df_nla

def detectCP_allmethod(series, _cpmType = 'Student', valley_check = True):
    base   = series.values.tolist()
    if len(base) < 10: # too short for R package 'cpm'
        return np.nan
    try:
        cpmres = detectBatch( base, cpmType = _cpmType, alpha = 0.001)
    except:
        return np.nan
    if rdollar(cpmres, 'changeDetected')[0]:
        changepoint = rdollar(cpmres, 'changePoint')[0]+1
        if valley_check:    # || for NLA we would like to pulse the alarm when there is a valley shape in RMSE curve
            if series[:changepoint].mean() >= series[changepoint:].mean():
                return np.nan
            else:
                return series.index[changepoint-1][1]
        else:               # || otherwise, for CPMs, we simply report the output
            return series.index[changepoint-1][1] # minus 1 because R counts from 1 rather than 0
    else:
        return np.nan

def detectTP(df, column, lib_small, lib_large, pred, SIGMA=2.5, SKIPSTEP=10, method="SMap"):
    nlaObj, df_nla = nlaObject(df, column)
    nlares = nlaObj.run(FlowRef = pred, LargestLib = lib_large, SmallestLib = lib_small,
                            skipstep = SKIPSTEP, numThreads = 6, method = method)
    rawS, tilS, trdS = CyNLA.nla.SignalProcessing(nlares, SIGMA = SIGMA)
    trdS  = trdS.unstack()
    trdS = pd.DataFrame(trdS)
    signS = trdS.apply(np.sign)
    res = signS.apply(detectCP_allmethod).median() # mean or median?
    if pd.isna(res):
        tp = pd.Timestamp('1970-01-01')
        print('⚠️ Aucun tipping point détecté')
    else:
        boundary_index = int(round(res))
        if 0 <= boundary_index < len(df_nla):
            timestamp_seconds = df_nla.iloc[boundary_index]['time']
            tp = pd.to_datetime(timestamp_seconds, unit='s', origin='1970-01-01')
        else:
            tp = pd.Timestamp('1970-01-01')
            print(f'⚠️ Boundary index {boundary_index} hors limites (max: {len(df_nla)-1})')

    print('Tipping point :', tp)
    return tp, rawS, tilS, trdS
