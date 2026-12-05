"""Builds Paper1_R2_hpo.ipynb: hyperparameter optimisation + new models (PARC, LightGBM, local baselines) under the clean forward protocol."""
import json
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}
cells = []

cells.append(md(r"""
# Paper 1 — R2: hyperparameter optimisation and new models (clean data only)

Run with `run_hpo.bat` (same folder). Everything uses the **de-duplicated** panel and the **same test keys** as
`Paper1_R1_unified_benchmark.ipynb` (last 3 years per Mediterranean country, normally 2011–2013). The test keys are never used
for tuning.

* **Tuning** – Optuna TPE sampler + median pruner. Inner validation is rolling-origin on the training years: fit on years < v,
  predict year v, for the last three training years v = T0−3, T0−2, T0−1 (T0 = first test year). Objective = pooled RMSE of the
  model / RMSE of persistence over the three inner folds (below 1 = better than persistence).
* **Data choices are tuned too** – number of yield lags (1–3), climate covariates on/off, target (yield level or log growth
  `log y_t − log y_t−1`), shrinkage λ toward persistence for the growth target, and the training pool (Mediterranean only,
  all 101 countries for the same crop, or all countries and all 10 crops).
* **PARC** (new) – persistence-anchored residual model with cross-country pooling: predicts log growth with LightGBM or ridge,
  forecast `ŷ = y_t−1 · exp(λ·r̂)`; λ = 0 is exactly persistence.
* **Baselines** – persistence, drift, local linear trend (window tuned), damped-trend ETS, Theta, mean growth, and an
  equal-weight combination (persistence + damped ETS + PARC).
* **Final scoring** – best configuration refitted on all training years with 3 seeds, scored once on the test keys, with
  2,000-resample bootstrap intervals and split-conformal 90% intervals from the inner-fold residuals.

Studies are stored in `11_hpo_outputs/studies/optuna.db`, so an interrupted run resumes where it stopped.
"""))

cells.append(md("## 0. Setup"))
cells.append(code(r"""
import os, sys, json, time, math, platform, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

GROUPS   = [s.strip() for s in os.environ.get("HPO_GROUPS", "baselines,trees,report").split(",") if s.strip()]
MODELS   = os.environ.get("HPO_MODELS", "all")
CROPS_IN = os.environ.get("HPO_CROPS", "all")
N_TRIALS    = int(os.environ.get("HPO_TRIALS", "60"))     # tree models, SVR, PARC
N_TRIALS_NN = int(os.environ.get("HPO_TRIALS_NN", "30"))  # neural models
SEEDS    = [int(s) for s in os.environ.get("HPO_SEEDS", "17,42,1337").split(",")]
POOLS    = [s.strip() for s in os.environ.get("HPO_POOLS", "med_crop,global_crop,global_all").split(",") if s.strip()]
QUICK    = os.environ.get("HPO_QUICK", "0") == "1"
FORCE    = os.environ.get("HPO_FORCE", "0") == "1"      # recompute final predictions (studies are always resumed)
if QUICK: N_TRIALS, N_TRIALS_NN, SEEDS = 3, 2, SEEDS[:1]

here = Path.cwd()
ROOT = next((p for p in [here, *here.parents] if (p / "01_data" / "yield_df.csv").exists()), None)
if ROOT is None and os.environ.get("P1_ROOT"): ROOT = Path(os.environ["P1_ROOT"])
assert ROOT is not None and (ROOT / "01_data" / "yield_df.csv").exists(), "Run from inside Paper1_Yield_Project (or set P1_ROOT)"
DATA = ROOT / "01_data"
OUT  = ROOT / ("11_hpo_outputs_QUICK" if QUICK else "11_hpo_outputs")
for sub in ["predictions", "studies", "tables", "figures", "best_params"]: (OUT / sub).mkdir(parents=True, exist_ok=True)

MED = ["Albania", "Algeria", "Bosnia and Herzegovina", "Croatia", "Cyprus", "Egypt", "France", "Greece", "Israel", "Italy",
       "Lebanon", "Libya", "Malta", "Monaco", "Montenegro", "Morocco", "Slovenia", "Spain", "Syria", "Tunisia", "Turkey",
       "State of Palestine"]
ALL_CROPS = ["Wheat", "Maize", "Rice, paddy"]
CROPS = ALL_CROPS if CROPS_IN == "all" else [c for c in ALL_CROPS if c.lower().startswith(tuple(x.strip().lower() for x in CROPS_IN.split(",")))]
TEST_YEARS = 3
EPOCHS = 3 if QUICK else 150

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
STORAGE = "sqlite:///" + (OUT / "studies" / "optuna.db").as_posix()

def _try(name):
    try: return __import__(name)
    except Exception as e: print(f"{name} not available ({e.__class__.__name__}) -> models that need it are skipped"); return None
xgb = _try("xgboost"); lgb = _try("lightgbm"); sm = _try("statsmodels")
tf = _try("tensorflow")
if tf is not None: tf.get_logger().setLevel("ERROR")
import sklearn
ENV = dict(python=platform.python_version(), sklearn=sklearn.__version__, optuna=optuna.__version__,
           xgboost=getattr(xgb, "__version__", None), lightgbm=getattr(lgb, "__version__", None),
           statsmodels=getattr(sm, "__version__", None), tensorflow=getattr(tf, "__version__", None),
           groups=GROUPS, models=MODELS, crops=CROPS, trials=N_TRIALS, trials_nn=N_TRIALS_NN, seeds=SEEDS, pools=POOLS,
           quick=QUICK, root=str(ROOT), started=time.strftime("%Y-%m-%d %H:%M"))
print(json.dumps(ENV, indent=1))
"""))

cells.append(md("## 1. Clean panel (all 101 countries, 10 crops), features, test keys identical to R1"))
cells.append(code(r"""
raw = pd.read_csv(DATA / "yield_df.csv").drop(columns=["Unnamed: 0"], errors="ignore")
raw = raw.rename(columns={"Area": "country", "Item": "crop", "Year": "year", "hg/ha_yield": "yield",
                          "average_rain_fall_mm_per_year": "rain", "pesticides_tonnes": "pest", "avg_temp": "temp"})
KEY = ["country", "crop", "year"]
chk = raw.groupby(KEY).agg(y=("yield", "nunique"), r=("rain", "nunique"), p=("pest", "nunique"))
assert (chk <= 1).all().all(), "duplicates differ in yield/rain/pesticides"
panel = (raw.groupby(KEY, as_index=False)
            .agg(yld=("yield", "first"), rain=("rain", "first"), pest=("pest", "first"), temp=("temp", "mean"))
            .rename(columns={"yld": "yield"}).sort_values(KEY, kind="mergesort").reset_index(drop=True))
panel["med"] = panel.country.isin(MED)

g = panel.groupby(["country", "crop"])
for L in (1, 2, 3):
    panel[f"lag{L}"] = g["yield"].shift(L)
    panel[f"temp_l{L}"] = g["temp"].shift(L); panel[f"pest_l{L}"] = g["pest"].shift(L)
lg = lambda s: np.log(np.clip(s.astype(float), 1.0, None))
panel["ly"] = lg(panel["yield"])
for L in (1, 2, 3): panel[f"ly{L}"] = lg(panel[f"lag{L}"])
panel["r"]     = panel.ly - panel.ly1                         # target for the growth models
panel["g1"]    = panel.ly1 - panel.ly2                        # last year's growth
panel["g2"]    = panel.ly2 - panel.ly3
panel["dev3"]  = panel.ly1 - (panel.ly1 + panel.ly2 + panel.ly3) / 3   # level vs 3-year mean (mean reversion)
panel["dtemp"] = panel.temp - panel.temp_l1
panel["dpest"] = np.log1p(panel.pest) - np.log1p(panel.pest_l1)
panel["trend_cc"] = g["r"].transform(lambda s: s.shift(1).expanding().mean()).fillna(0.0)  # past mean growth of the series
panel["crop_id"] = panel.crop.astype("category").cat.codes
REQ = ["rain", "pest", "temp", "lag1", "lag2", "lag3"]          # same completeness rule as R1
full = panel.dropna(subset=REQ + ["temp_l1", "pest_l1"]).copy()

TEST, TRAIN, T0 = {}, {}, {}
for crop in CROPS:
    c = panel[(panel.crop == crop) & panel.med].dropna(subset=REQ)
    keys = []
    for ctry, gg in c.groupby("country"):
        yrs = sorted(gg.year.unique())
        if len(yrs) > TEST_YEARS: keys += [(ctry, y) for y in yrs[-TEST_YEARS:]]
    ks = set(keys); kk = list(zip(c.country, c.year))
    TEST[crop] = c[[k in ks for k in kk]].copy(); TRAIN[crop] = c[[k not in ks for k in kk]].copy()
    T0[crop] = int(TEST[crop].year.min())
    f = ROOT / "08_rerun_outputs" / "splits" / f"test_keys_{crop.replace(', ', '_').lower()}.csv"
    if f.exists():
        r1 = set(map(tuple, pd.read_csv(f)[["country", "year"]].values.tolist()))
        assert r1 == set(zip(TEST[crop].country, TEST[crop].year)), f"test keys differ from R1 for {crop}"
    if TRAIN[crop].year.max() >= T0[crop]: print(f"[note] {crop}: some training years >= first test year (series ending early)")
    print(f"{crop:12s}: test {len(TEST[crop])} country-years {T0[crop]}-{TEST[crop].year.max()}, train {len(TRAIN[crop])}; "
          f"inner folds = {[T0[crop] - k for k in (3, 2, 1)]}")
print("global clean pool:", len(full), "rows,", full.country.nunique(), "countries,", full.crop.nunique(), "crops")

def pool_rows(pool, crop, before):
    if pool == "med_crop": d = TRAIN[crop]
    elif pool == "global_crop": d = full[full.crop == crop]
    else: d = full
    d = d[d.year < before]
    return d.dropna(subset=["temp_l1", "pest_l1"]) if pool == "med_crop" else d

def val_rows(crop, v): return TRAIN[crop][TRAIN[crop].year == v]

def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float); e = p - y; ss = ((y - y.mean()) ** 2).sum()
    return dict(n=len(y), R2=1 - (e ** 2).sum() / ss, RMSE=np.sqrt((e ** 2).mean()), MAE=np.abs(e).mean(), MAPE=100 * np.mean(np.abs(e) / y))
"""))

cells.append(md(r"""
## 2. Search spaces and model builders

`suggest(trial, name)` returns the data configuration and the model hyperparameters. The same function rebuilds the best
configuration later through `optuna.trial.FixedTrial`, so the search space is defined in one place only.
"""))
cells.append(code(r"""
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

TREES  = ["RandomForest", "ExtraTrees", "GradientBoosting", "AdaBoost", "SVR"] + (["XGBoost"] if xgb else []) + (["LightGBM"] if lgb else []) + ["PARC"]
NEURAL = (["DNN", "LSTM", "GRU", "TCN", "TST"] if tf is not None else [])
BASE   = ["Persistence", "Drift", "LinearTrend", "MeanGrowth"] + (["DampedETS", "Theta"] if sm else [])
SEQ_MODELS = {"LSTM", "GRU", "TCN", "TST"}

def data_cfg(trial, name):
    cfg = dict(pool=trial.suggest_categorical("pool", POOLS), n_lags=trial.suggest_int("n_lags", 1, 3),
               covs=trial.suggest_categorical("covs", [True, False]))
    cfg["target"] = "growth" if name == "PARC" else trial.suggest_categorical("target", ["level", "growth"])
    cfg["lam"] = trial.suggest_float("lam", 0.0, 1.0) if cfg["target"] == "growth" else 1.0
    if name in SEQ_MODELS: cfg["lookback"] = trial.suggest_int("lookback", 2, 3)
    return cfg

def suggest(trial, name):
    cfg = data_cfg(trial, name); s = trial
    if name in ("RandomForest", "ExtraTrees"):
        hp = dict(n_estimators=s.suggest_int("n_estimators", 200, 1000, step=100),
                  max_depth=s.suggest_categorical("max_depth", [3, 5, 8, 12, 20, 0]) or None,
                  min_samples_leaf=s.suggest_int("min_samples_leaf", 1, 10),
                  max_features={"sqrt": "sqrt", "half": 0.5, "all": 1.0}[s.suggest_categorical("max_features", ["sqrt", "half", "all"])])
    elif name == "GradientBoosting":
        hp = dict(n_estimators=s.suggest_int("n_estimators", 100, 1000, step=50), learning_rate=s.suggest_float("learning_rate", 5e-3, 0.3, log=True),
                  max_depth=s.suggest_int("max_depth", 2, 6), subsample=s.suggest_float("subsample", 0.5, 1.0),
                  min_samples_leaf=s.suggest_int("min_samples_leaf", 1, 10))
    elif name == "XGBoost":
        hp = dict(n_estimators=s.suggest_int("n_estimators", 100, 1000, step=50), learning_rate=s.suggest_float("learning_rate", 5e-3, 0.3, log=True),
                  max_depth=s.suggest_int("max_depth", 2, 6), subsample=s.suggest_float("subsample", 0.5, 1.0),
                  colsample_bytree=s.suggest_float("colsample_bytree", 0.5, 1.0), min_child_weight=s.suggest_int("min_child_weight", 1, 10),
                  reg_lambda=s.suggest_float("reg_lambda", 1e-3, 10, log=True), reg_alpha=s.suggest_float("reg_alpha", 1e-3, 10, log=True))
    elif name == "LightGBM" or (name == "PARC" and s.suggest_categorical("learner", ["lightgbm", "ridge"] if lgb else ["ridge"]) == "lightgbm"):
        hp = dict(n_estimators=s.suggest_int("n_estimators", 100, 1000, step=50), learning_rate=s.suggest_float("learning_rate", 5e-3, 0.3, log=True),
                  num_leaves=s.suggest_int("num_leaves", 4, 64, log=True), min_child_samples=s.suggest_int("min_child_samples", 5, 50),
                  colsample_bytree=s.suggest_float("feature_fraction", 0.5, 1.0), subsample=s.suggest_float("bagging_fraction", 0.5, 1.0),
                  subsample_freq=1, reg_lambda=s.suggest_float("lambda_l2", 1e-3, 10, log=True))
    elif name == "PARC":   # ridge learner
        hp = dict(alpha=s.suggest_float("alpha", 1e-3, 1e3, log=True))
    elif name == "AdaBoost":
        hp = dict(n_estimators=s.suggest_int("n_estimators", 50, 500, step=50), learning_rate=s.suggest_float("learning_rate", 0.01, 1.0, log=True),
                  loss=s.suggest_categorical("loss", ["linear", "square", "exponential"]), base_depth=s.suggest_int("base_depth", 2, 6))
    elif name == "SVR":
        hp = dict(C=s.suggest_float("C", 1e-2, 1e3, log=True), epsilon=s.suggest_float("epsilon", 1e-3, 1.0, log=True),
                  kernel=s.suggest_categorical("kernel", ["rbf", "linear"]), gamma=s.suggest_float("gamma", 1e-4, 1.0, log=True))
    elif name in NEURAL:
        hp = dict(lr=s.suggest_float("lr", 1e-4, 1e-2, log=True), dropout=s.suggest_float("dropout", 0.0, 0.5),
                  batch=s.suggest_categorical("batch", [16, 32, 64]))
        if name == "DNN": hp.update(layers=s.suggest_int("layers", 1, 3), units=s.suggest_int("units", 16, 128, log=True))
        if name in ("LSTM", "GRU"): hp.update(layers=s.suggest_int("layers", 1, 2), units=s.suggest_int("units", 16, 128, log=True))
        if name == "TCN": hp.update(filters=s.suggest_int("filters", 16, 64, log=True), kernel=s.suggest_int("kernel", 2, 3), levels=s.suggest_int("levels", 1, 3))
        if name == "TST": hp.update(d_model=s.suggest_categorical("d_model", [16, 32, 64]), heads=s.suggest_int("heads", 1, 4),
                                    ff=s.suggest_categorical("ff", [32, 64, 128]), blocks=s.suggest_int("blocks", 1, 2))
    else:
        raise ValueError(name)
    return cfg, hp

def make_model(name, hp, seed):
    if name == "RandomForest": return RandomForestRegressor(random_state=seed, n_jobs=-1, **hp)
    if name == "ExtraTrees":   return ExtraTreesRegressor(random_state=seed, n_jobs=-1, **hp)
    if name == "GradientBoosting": return GradientBoostingRegressor(random_state=seed, **hp)
    if name == "XGBoost": return xgb.XGBRegressor(objective="reg:squarederror", random_state=seed, n_jobs=-1, **hp)
    if name in ("LightGBM", "PARC") and "num_leaves" in hp: return lgb.LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1, **hp)
    if name == "PARC": return make_pipeline(StandardScaler(), Ridge(**hp))
    if name == "AdaBoost":
        h = dict(hp); d = h.pop("base_depth")
        try:    return AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=d), random_state=seed, **h)
        except TypeError: return AdaBoostRegressor(base_estimator=DecisionTreeRegressor(max_depth=d), random_state=seed, **h)  # sklearn < 1.2
    if name == "SVR":
        h = dict(hp); gam = h.pop("gamma") if h["kernel"] == "rbf" else "scale"; h.pop("gamma", None)
        return TransformedTargetRegressor(make_pipeline(StandardScaler(), SVR(gamma=gam, **h)), transformer=StandardScaler())
    raise ValueError(name)

def features(cfg):
    n = cfg["n_lags"]
    if cfg["target"] == "level":
        X = [f"lag{k}" for k in range(1, n + 1)] + (["rain", "pest", "temp"] if cfg["covs"] else [])
    else:
        X = ["g1", "g2"][: n - 1] + (["dev3"] if n == 3 else []) + ["trend_cc"] + (["dtemp", "dpest", "temp"] if cfg["covs"] else [])
    if cfg["pool"] == "global_all": X = X + ["crop_id"]
    return X

def to_yield(cfg, pred, rows):
    if cfg["target"] == "level": return np.asarray(pred, float)
    return rows["lag1"].values * np.exp(cfg["lam"] * np.clip(pred, -1.0, 1.0))

def target(cfg, rows):
    return rows["yield"].values.astype(float) if cfg["target"] == "level" else rows["r"].values
"""))

cells.append(code(r"""
# ---------------------------------------------------------------- neural models (TensorFlow / Keras)
if tf is not None:
    from tensorflow.keras import layers, Model, Sequential, callbacks
    class PosEmb(layers.Layer):
        def __init__(self, L, d, **kw):
            super().__init__(**kw); self.L = L; self.emb = layers.Embedding(L, d)
        def call(self, x): return x + self.emb(tf.range(self.L))

    def build_net(name, hp, n_in, L=None):
        dr = hp["dropout"]
        if name == "DNN":
            net = Sequential([layers.Input((n_in,))])
            for i in range(hp["layers"]): net.add(layers.Dense(max(8, hp["units"] // (2 ** i)), activation="relu")); net.add(layers.Dropout(dr))
            net.add(layers.Dense(1)); return net
        i = layers.Input((L, n_in)); x = i
        if name in ("LSTM", "GRU"):
            R = layers.LSTM if name == "LSTM" else layers.GRU
            for k in range(hp["layers"]): x = R(hp["units"], return_sequences=(k < hp["layers"] - 1))(x); x = layers.Dropout(dr)(x)
        elif name == "TCN":
            for lev in range(hp["levels"]):
                h = layers.Conv1D(hp["filters"], hp["kernel"], padding="causal", dilation_rate=2 ** lev, activation="relu")(x)
                h = layers.Dropout(dr)(h)
                x = layers.Add()([layers.Conv1D(hp["filters"], 1)(x) if x.shape[-1] != hp["filters"] else x, h])
            x = layers.Lambda(lambda t: t[:, -1, :])(x)
        elif name == "TST":
            d = hp["d_model"]; x = PosEmb(L, d)(layers.Dense(d)(x))
            for _ in range(hp["blocks"]):
                a = layers.MultiHeadAttention(num_heads=hp["heads"], key_dim=max(4, d // hp["heads"]), dropout=dr)(x, x)
                x = layers.LayerNormalization()(x + a)
                f = layers.Dense(d)(layers.Dense(hp["ff"], activation="relu")(x)); x = layers.LayerNormalization()(x + layers.Dropout(dr)(f))
            x = layers.GlobalAveragePooling1D()(x)
        return Model(i, layers.Dense(1)(layers.Dense(32, activation="relu")(x)))

def seq_tensor(cfg, rows):
    # time steps = lags L..1; each step: [log yield, temp, log pesticides, rain]; covariates dropped if covs=False
    L = cfg["lookback"]; steps = []
    for k in range(L, 0, -1):
        f = [rows[f"ly{k}"].values]
        if cfg["covs"]: f += [rows[f"temp_l{k}"].values, np.log1p(rows[f"pest_l{k}"].values), rows["rain"].values]
        steps.append(np.stack(f, axis=1))
    X = np.stack(steps, axis=1)
    return np.nan_to_num(X, nan=0.0)

def fit_predict(name, cfg, hp, fit, rows, seed):
    # fit on `fit`, return predicted yield (hg/ha) for `rows`
    if name in NEURAL:
        tf.keras.utils.set_random_seed(seed)
        if name in SEQ_MODELS:
            Xf, Xr = seq_tensor(cfg, fit), seq_tensor(cfg, rows); F = Xf.shape[2]
            sx = StandardScaler().fit(Xf.reshape(-1, F)); tr = lambda X: sx.transform(X.reshape(-1, F)).reshape(X.shape)
            Xf, Xr = tr(Xf), tr(Xr)
            yf = fit["ly"].values if cfg["target"] == "level" else fit["r"].values
        else:
            cols = features(cfg); sx = StandardScaler().fit(fit[cols].values)
            Xf, Xr = sx.transform(fit[cols].values), sx.transform(rows[cols].values)
            yf = fit["ly"].values if cfg["target"] == "level" else fit["r"].values
        sy = StandardScaler().fit(yf.reshape(-1, 1)); ys = sy.transform(yf.reshape(-1, 1)).ravel()
        es = (fit.year == fit.year.max()).values                      # early stopping on the last fit year
        if es.sum() < 5 or es.all(): es = np.zeros(len(fit), bool); es[-max(5, len(fit) // 10):] = True
        net = build_net(name, hp, Xf.shape[-1], cfg.get("lookback"))
        net.compile(optimizer=tf.keras.optimizers.Adam(hp["lr"]), loss="mse")
        net.fit(Xf[~es], ys[~es], validation_data=(Xf[es], ys[es]), epochs=EPOCHS, batch_size=hp["batch"], verbose=0,
                callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)])
        p = sy.inverse_transform(net.predict(Xr, verbose=0)).ravel()
        tf.keras.backend.clear_session()
        return np.exp(p) if cfg["target"] == "level" else to_yield(cfg, p, rows)
    cols = features(cfg)
    m = make_model(name, hp, seed).fit(fit[cols].values, target(cfg, fit))
    return to_yield(cfg, m.predict(rows[cols].values), rows)
"""))

cells.append(md("## 3. Local baselines (no training across countries)"))
cells.append(code(r"""
SERIES = {k: g.set_index("year")["yield"].astype(float) for k, g in panel.groupby(["country", "crop"])}

def hist(row):  # all yields of this series before the target year
    s = SERIES[(row.country, row.crop)]; return s[s.index < row.year]

def lin_trend(h, w):
    h = h if w == 0 else h.iloc[-w:]
    if len(h) < 3: return h.iloc[-1]
    b = np.polyfit(h.index.values.astype(float), np.log(h.values), 1)
    return float(np.exp(np.polyval(b, h.index.values[-1] + 1)))

def damped_ets(h):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    if len(h) < 6: return h.iloc[-1]
    try:
        f = ExponentialSmoothing(np.log(h.values), trend="add", damped_trend=True).fit()
        return float(np.exp(f.forecast(1)[0]))
    except Exception: return h.iloc[-1]

def theta(h):
    from statsmodels.tsa.forecasting.theta import ThetaModel
    if len(h) < 6: return h.iloc[-1]
    try:
        f = ThetaModel(np.log(h.values), period=1, deseasonalize=False).fit()
        return float(np.exp(np.asarray(f.forecast(1))[0]))
    except Exception: return h.iloc[-1]

def baseline_predict(name, rows, w=5):
    if name == "Persistence": return rows.lag1.values.astype(float)
    if name == "Drift":       return (2 * rows.lag1 - rows.lag2).values.astype(float)
    if name == "MeanGrowth":  return (rows.lag1 * np.exp(rows.trend_cc)).values
    f = {"LinearTrend": lambda h: lin_trend(h, w), "DampedETS": damped_ets, "Theta": theta}[name]
    return np.array([f(hist(r)) for r in rows.itertuples()])
"""))

cells.append(md("## 4. Tuning (inner rolling-origin folds on training years only)"))
cells.append(code(r"""
def inner_folds(crop): return [T0[crop] - k for k in (3, 2, 1)]

def objective(name, crop):
    def obj(trial):
        cfg, hp = suggest(trial, name); sse_m = sse_p = 0.0
        for i, v in enumerate(inner_folds(crop)):
            fit, val = pool_rows(cfg["pool"], crop, v), val_rows(crop, v)
            if len(val) == 0 or len(fit) < 20: continue
            p = fit_predict(name, cfg, hp, fit, val, SEEDS[0])
            if not np.all(np.isfinite(p)): return 10.0
            sse_m += float(((p - val["yield"].values) ** 2).sum()); sse_p += float(((val.lag1.values - val["yield"].values) ** 2).sum())
            if sse_p <= 0: continue
            trial.report(math.sqrt(sse_m / sse_p), i)
            if trial.should_prune(): raise optuna.TrialPruned()
        return math.sqrt(sse_m / sse_p) if sse_p > 0 else 10.0
    return obj

def tune(name, crop):
    n = N_TRIALS_NN if name in NEURAL else N_TRIALS
    study = optuna.create_study(study_name=f"{name}__{crop}", storage=STORAGE, load_if_exists=True, direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=17, multivariate=True, group=True),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    done = sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for t in study.trials)
    t0 = time.time()
    if n - done > 0: study.optimize(objective(name, crop), n_trials=n - done, catch=(Exception,), gc_after_trial=True)
    ok = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not ok: print(f"  {name:16s} {crop:12s}: no completed trial"); return None
    print(f"  {name:16s} {crop:12s}: best inner ratio {study.best_value:.3f} after {len(study.trials)} trials ({time.time() - t0:.0f}s)")
    json.dump(dict(model=name, crop=crop, inner_ratio=study.best_value, params=study.best_params),
              open(OUT / "best_params" / f"{name}_{crop.replace(', ', '_').lower()}.json", "w"), indent=1)
    return study

def tune_baselines(crop):
    # only LinearTrend has a setting (window); choose it on the same inner folds
    best = None
    for w in (3, 5, 8, 10, 0):
        sse_m = sse_p = 0.0
        for v in inner_folds(crop):
            val = val_rows(crop, v); p = baseline_predict("LinearTrend", val, w)
            sse_m += ((p - val["yield"].values) ** 2).sum(); sse_p += ((val.lag1.values - val["yield"].values) ** 2).sum()
        r = math.sqrt(sse_m / sse_p)
        if best is None or r < best[1]: best = (w, r)
    json.dump(dict(model="LinearTrend", crop=crop, inner_ratio=best[1], params={"window": best[0]}),
              open(OUT / "best_params" / f"LinearTrend_{crop.replace(', ', '_').lower()}.json", "w"), indent=1)
    return best[0]
"""))

cells.append(md("## 5. Final fit on all training years, 3 seeds, scored once on the test keys"))
cells.append(code(r"""
def pred_file(name, crop, seed): return OUT / "predictions" / f"{name}_{crop.replace(', ', '_').lower()}_s{seed}.csv"

def save_pred(name, crop, seed, rows, p, q=np.nan):
    rows[["country", "year"]].assign(y_true=rows["yield"].values, y_pred=p, persistence=rows.lag1.values,
                                     lo=p * np.exp(-q), hi=p * np.exp(q)).to_csv(pred_file(name, crop, seed), index=False)

def conformal_q(name, crop, cfg, hp, alpha=0.10):
    # split-conformal half-width on the log scale from the inner-fold residuals of the chosen configuration
    res = []
    for v in inner_folds(crop):
        fit, val = pool_rows(cfg["pool"], crop, v), val_rows(crop, v)
        if len(val) == 0: continue
        p = fit_predict(name, cfg, hp, fit, val, SEEDS[0]); res += list(np.abs(np.log(val["yield"].values / np.clip(p, 1, None))))
    res = np.sort(res); n = len(res)
    return float(res[min(n - 1, int(np.ceil((n + 1) * (1 - alpha))) - 1)]) if n else np.nan

def final_fit(name, crop):
    if all(pred_file(name, crop, s).exists() for s in SEEDS) and not FORCE: return "cached"
    bp = json.load(open(OUT / "best_params" / f"{name}_{crop.replace(', ', '_').lower()}.json"))["params"]
    cfg, hp = suggest(optuna.trial.FixedTrial(bp), name)
    q = conformal_q(name, crop, cfg, hp)
    fit = pool_rows(cfg["pool"], crop, T0[crop]) if cfg["pool"] != "med_crop" else TRAIN[crop].dropna(subset=["temp_l1", "pest_l1"])
    for s in SEEDS:
        save_pred(name, crop, s, TEST[crop], fit_predict(name, cfg, hp, fit, TEST[crop], s), q)
    return "done"

def final_baseline(name, crop, w=5):
    p = baseline_predict(name, TEST[crop], w)
    for s in SEEDS: save_pred(name, crop, s, TEST[crop], p)
"""))

cells.append(md("## 6. Run the selected groups"))
cells.append(code(r"""
def selected(names): return names if MODELS == "all" else [m for m in names if m in [x.strip() for x in MODELS.split(",")]]

if "baselines" in GROUPS:
    for crop in CROPS:
        w = tune_baselines(crop); print(f"{crop}: LinearTrend window = {w or 'all years'}")
        for name in selected(BASE): final_baseline(name, crop, w)

for grp, names in (("trees", TREES), ("neural", NEURAL)):
    if grp not in GROUPS: continue
    if grp == "neural" and not NEURAL: print("tensorflow missing -> neural group skipped"); continue
    for name in selected(names):
        for crop in CROPS:
            try:
                if tune(name, crop) is not None: print(f"    final fit: {final_fit(name, crop)}")
            except Exception as e:
                print(f"  [ERROR] {name} {crop}: {e.__class__.__name__}: {e}")
"""))

cells.append(md(r"""
## 7. Optional extras: TabPFN and a zero-shot foundation model (Chronos-Bolt)

Only run when `extra` is in the groups and the packages are installed (`pip install tabpfn`, `pip install chronos-forecasting`).
Both are used without tuning. TabPFN gets the growth features of the global same-crop pool (the most recent 3,000 rows on GPU, 1,000 on CPU);
Chronos-Bolt gets each series' full history of log yield before the target year.
"""))
cells.append(code(r"""
if "extra" in GROUPS:
    try:
        from tabpfn import TabPFNRegressor
        import torch
        cap = 3000 if torch.cuda.is_available() else 1000       # TabPFN refuses large tables on CPU by default
        cfg = dict(pool="global_crop", n_lags=3, covs=True, target="growth", lam=1.0); cols = features(cfg)
        for crop in CROPS:
            fit = pool_rows("global_crop", crop, T0[crop]).sort_values("year").tail(cap)
            for s in SEEDS:
                m = TabPFNRegressor(random_state=s).fit(fit[cols].values, fit["r"].values)
                save_pred("TabPFN", crop, s, TEST[crop], to_yield(cfg, m.predict(TEST[crop][cols].values), TEST[crop]))
            print("TabPFN", crop, "done")
    except Exception as e: print("TabPFN skipped:", e)
    try:
        import torch
        from chronos import BaseChronosPipeline
        pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cuda" if torch.cuda.is_available() else "cpu")
        for crop in CROPS:
            ctx = [torch.tensor(np.log(hist(r).values), dtype=torch.float32) for r in TEST[crop].itertuples()]
            qs, mean = pipe.predict_quantiles(context=ctx, prediction_length=1, quantile_levels=[0.5])
            p = np.exp(mean.numpy().ravel())
            for s in SEEDS: save_pred("ChronosBolt", crop, s, TEST[crop], p)
            print("ChronosBolt", crop, "done")
    except Exception as e: print("Chronos skipped:", e)
"""))

cells.append(md("## 8. Report: tuned vs untuned vs persistence, bootstrap intervals, conformal coverage"))
cells.append(code(r"""
if "report" in GROUPS:
    files = sorted((OUT / "predictions").glob("*.csv"))
    P = []
    for f in files:
        stem, seed = f.stem.rsplit("_s", 1)
        crop = next((c for c in ALL_CROPS if stem.endswith(c.replace(", ", "_").lower())), None)
        if crop is None: continue
        P.append(pd.read_csv(f).assign(model=stem[: -len(crop.replace(", ", "_").lower()) - 1], crop=crop, seed=int(seed)))
    P = pd.concat(P)
    A = P.groupby(["crop", "model", "country", "year"], as_index=False).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"),
                                                                           persistence=("persistence", "first"), lo=("lo", "mean"), hi=("hi", "mean"))
    # equal-weight combination of persistence, damped ETS and PARC (when all three exist)
    for crop in A.crop.unique():
        parts = [m for m in ("Persistence", "DampedETS", "PARC") if m in set(A[A.crop == crop].model)]
        if len(parts) == 3:
            c = A[(A.crop == crop) & A.model.isin(parts)].groupby(["country", "year"], as_index=False).agg(
                y_true=("y_true", "first"), y_pred=("y_pred", "mean"), persistence=("persistence", "first"))
            A = pd.concat([A, c.assign(crop=crop, model="Combo_P+ETS+PARC", lo=np.nan, hi=np.nan)])

    untuned = {}
    u = ROOT / "08_rerun_outputs" / "tables" / "raw_vs_clean_forward.csv"
    if u.exists():
        U = pd.read_csv(u); untuned = {(r.crop, r.model): r.RMSE_ratio_vs_persistence_clean for r in U.itertuples() if hasattr(r, "RMSE_ratio_vs_persistence_clean")}
    inner = {}
    for f in (OUT / "best_params").glob("*.json"):
        j = json.load(open(f)); inner[(j["crop"], j["model"])] = (j["inner_ratio"], json.dumps(j["params"]))

    rng = np.random.default_rng(0); B = 200 if QUICK else 2000; rows = []
    for (crop, model), gdf in A.groupby(["crop", "model"]):
        gdf = gdf.reset_index(drop=True); y, p, pe = gdf.y_true.values, gdf.y_pred.values, gdf.persistence.values
        m, mp = metrics(y, p), metrics(y, pe)
        idx = rng.integers(0, len(gdf), (B, len(gdf)))
        gain = [metrics(y[b], p[b])["R2"] - metrics(y[b], pe[b])["R2"] for b in idx]
        ratio = [np.sqrt(((p[b] - y[b]) ** 2).mean() / ((pe[b] - y[b]) ** 2).mean()) for b in idx]
        cov = np.mean((y >= gdf.lo) & (y <= gdf.hi)) if gdf.lo.notna().all() else np.nan
        wid = np.mean((gdf.hi - gdf.lo) / y) * 100 if gdf.lo.notna().all() else np.nan
        rows.append(dict(crop=crop, model=model, n=len(gdf), R2=m["R2"], RMSE=m["RMSE"], MAPE=m["MAPE"],
                         ratio_vs_persistence=m["RMSE"] / mp["RMSE"], ratio_lo=np.percentile(ratio, 2.5), ratio_hi=np.percentile(ratio, 97.5),
                         gain_R2=m["R2"] - mp["R2"], gain_lo=np.percentile(gain, 2.5), gain_hi=np.percentile(gain, 97.5),
                         untuned_ratio=untuned.get((crop, model), np.nan), inner_ratio=inner.get((crop, model), (np.nan, ""))[0],
                         conformal90_coverage=cov, conformal90_width_pct=wid, best_params=inner.get((crop, model), (np.nan, ""))[1]))
    R = pd.DataFrame(rows).sort_values(["crop", "ratio_vs_persistence"])
    R.to_csv(OUT / "tables" / "hpo_results.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(R.drop(columns=["best_params"]).round(3).to_string(index=False))
    sig = R[(R.ratio_hi < 1)]
    print("\nModels whose 95% interval for the RMSE ratio lies entirely below 1 (clearly better than persistence):")
    print(sig[["crop", "model", "ratio_vs_persistence", "ratio_lo", "ratio_hi"]].round(3).to_string(index=False) if len(sig) else "  none")

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        crops = [c for c in ALL_CROPS if c in set(R.crop)]
        fig, axes = plt.subplots(1, len(crops), figsize=(4.4 * len(crops), 5), squeeze=False)
        for ax, crop in zip(axes[0], crops):
            w = R[R.crop == crop].sort_values("ratio_vs_persistence", ascending=False); yy = np.arange(len(w))
            ax.errorbar(w.ratio_vs_persistence, yy, xerr=[w.ratio_vs_persistence - w.ratio_lo, w.ratio_hi - w.ratio_vs_persistence],
                        fmt="o", color="#b71c1c", ms=4, lw=1, label="tuned (95% CI)")
            ax.scatter(w.untuned_ratio, yy, marker="x", color="#777777", s=20, label="untuned (R1)")
            ax.axvline(1, ls="--", c="k", lw=0.8); ax.set_yticks(yy); ax.set_yticklabels(w.model, fontsize=8)
            ax.set_title(crop); ax.set_xlabel("RMSE / RMSE of persistence")
        axes[0][0].legend(fontsize=8, loc="lower left"); fig.tight_layout(); fig.savefig(OUT / "figures" / "hpo_ratio.png", dpi=200)
    except Exception as e: print("figure skipped:", e)
    ENV["finished"] = time.strftime("%Y-%m-%d %H:%M"); json.dump(ENV, open(OUT / "run_manifest.json", "w"), indent=1)
"""))

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]: c["id"] = __import__("uuid").uuid4().hex[:8]
json.dump(nb, open("/home/claude/p1/rerun/Paper1_R2_hpo.ipynb", "w"), indent=1)
print("written")
