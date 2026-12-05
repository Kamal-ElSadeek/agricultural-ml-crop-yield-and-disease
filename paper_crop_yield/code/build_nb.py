"""Builds Paper1_R1_unified_benchmark.ipynb (one notebook: raw run -> audit -> clean run -> report)."""
import json

def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}

cells = []
cells.append(md(r"""
# Paper 1 — R1: unified cereal-yield benchmark (raw data first, then audit, then clean data)

One notebook for the whole Paper 1 benchmark. It runs in this order, on purpose:

1. **RAW** — the dataset *as published* (`yield_df.csv`, duplicates kept), exactly the way the literature and our earlier
   notebooks used it. Every model, one common test set per crop, predictions saved with country and year.
2. **AUDIT** — what is wrong with the data: duplicate keys and where they come from, constant rainfall, and how many
   lag features end up holding the row's own target.
3. **CLEAN** — the same models on the de-duplicated data (one row per country–crop–year), same test keys.
4. **REPORT** — tables and figures: raw vs clean, gain over persistence, bootstrap intervals, comparison with the
   July GitHub table.

Control it from `run_paper1.bat` (stages, models, quick test). Settings come from environment variables
(`P1_STAGES`, `P1_MODELS`, `P1_SEEDS`, `P1_QUICK`, `P1_FORCE`); defaults run everything.

**Common protocol (both arms):** Mediterranean countries; wheat, maize, rice (paddy); one model per crop pooled over
countries. *Forward* test set = the last 3 years of each country (same country-year keys in both arms, chosen so that
three lag years exist in the clean data). Early stopping uses the last training year of each country. Hyperparameters
are the ones in the original notebooks (BestModels, GRU), fixed, so the raw run reproduces what was done before.
A second, literature-style *random* protocol (70/30 random split of rows, no lags) is run for the tabular models.
"""))

cells.append(md("## 0. Setup"))
cells.append(code(r"""
import os, sys, json, time, hashlib, platform, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- settings (from run_paper1.bat or defaults)
STAGES  = [s.strip() for s in os.environ.get("P1_STAGES", "raw,audit,clean,report").split(",") if s.strip()]
MODELS  = os.environ.get("P1_MODELS", "all")
SEEDS   = [int(s) for s in os.environ.get("P1_SEEDS", "17,42,1337").split(",")]
QUICK   = os.environ.get("P1_QUICK", "0") == "1"      # smoke test: 1 seed, few trees/epochs, separate output folder
FORCE   = os.environ.get("P1_FORCE", "0") == "1"      # recompute even if a prediction file exists
if QUICK: SEEDS = SEEDS[:1]

# ---------------------------------------------------------------- find the project root (folder holding 01_data/yield_df.csv)
here = Path.cwd()
ROOT = next((p for p in [here, *here.parents] if (p / "01_data" / "yield_df.csv").exists()), None)
if ROOT is None and os.environ.get("P1_ROOT"): ROOT = Path(os.environ["P1_ROOT"])
assert ROOT is not None and (ROOT / "01_data" / "yield_df.csv").exists(), "Run from inside Paper1_Yield_Project (or set P1_ROOT)"
DATA = ROOT / "01_data"
OUT  = ROOT / ("08_rerun_outputs_QUICK" if QUICK else "08_rerun_outputs")
for sub in ["predictions", "metrics", "audit", "splits", "figures", "tables"]: (OUT / sub).mkdir(parents=True, exist_ok=True)

MED = ["Albania", "Algeria", "Bosnia and Herzegovina", "Croatia", "Cyprus", "Egypt", "France", "Greece", "Israel", "Italy",
       "Lebanon", "Libya", "Malta", "Monaco", "Montenegro", "Morocco", "Slovenia", "Spain", "Syria", "Tunisia", "Turkey",
       "State of Palestine"]                     # same 22 as the GRU / GNN-TST notebooks
CROPS = ["Wheat", "Maize", "Rice, paddy"]
LAGS, LOOKBACK, TEST_YEARS = 3, 3, 3
EPOCHS, BATCH = (5, 32) if QUICK else (60, 32)
N_TREES = 50 if QUICK else None                   # None = original tree counts

def sha256(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

# ---------------------------------------------------------------- optional libraries
try:
    import xgboost as xgb; HAVE_XGB = True
except Exception as e:
    HAVE_XGB = False; print("xgboost not installed -> XGBoost skipped:", e)
try:
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR"); HAVE_TF = True
except Exception as e:
    HAVE_TF = False; print("tensorflow not installed -> neural models skipped:", e)
import sklearn

ENV = dict(python=platform.python_version(), platform=platform.platform(), numpy=np.__version__, pandas=pd.__version__,
           sklearn=sklearn.__version__, xgboost=(xgb.__version__ if HAVE_XGB else None),
           tensorflow=(tf.__version__ if HAVE_TF else None), cpu=platform.processor(),
           stages=STAGES, models=MODELS, seeds=SEEDS, quick=QUICK, root=str(ROOT),
           data_sha256=sha256(DATA / "yield_df.csv"), started=time.strftime("%Y-%m-%d %H:%M"))
json.dump(ENV, open(OUT / "run_manifest.json", "w"), indent=1)
print(json.dumps(ENV, indent=1))
"""))

cells.append(md("## 1. Data: the raw arm (as published) and the clean arm (one row per country–crop–year)"))
cells.append(code(r"""
raw_all = pd.read_csv(DATA / "yield_df.csv").drop(columns=["Unnamed: 0"], errors="ignore")
raw_all = raw_all.rename(columns={"Area": "country", "Item": "crop", "Year": "year", "hg/ha_yield": "yield",
                                  "average_rain_fall_mm_per_year": "rain", "pesticides_tonnes": "pest", "avg_temp": "temp"})
med = raw_all[raw_all.country.isin(MED) & raw_all.crop.isin(CROPS)].copy()
med = med.sort_values(["country", "crop", "year"], kind="mergesort").reset_index(drop=True)   # stable: keeps file order of twins
med["row_id"] = np.arange(len(med))

KEY = ["country", "crop", "year"]
# clean arm: duplicates differ only in temperature (checked below); keep one row per key with the mean temperature
chk = med.groupby(KEY).agg(n=("yield", "size"), y_n=("yield", "nunique"), r_n=("rain", "nunique"), p_n=("pest", "nunique"))
assert (chk[["y_n", "r_n", "p_n"]] <= 1).all().all(), "duplicates differ in yield/rain/pesticides - inspect before cleaning"
clean = (med.groupby(KEY, as_index=False).agg(yield_=("yield", "first"), rain=("rain", "first"), pest=("pest", "first"),
                                              temp=("temp", "mean"), n_dupes=("yield", "size"))
            .rename(columns={"yield_": "yield"}))
ARMS = {"raw": med, "clean": clean}
for a, d in ARMS.items():
    print(f"{a:5s}: {len(d):5d} rows | " + " | ".join(f"{c}: {len(d[d.crop == c])} rows, {d[d.crop == c].country.nunique()} countries" for c in CROPS))
"""))

cells.append(md(r"""
## 2. Shared protocol: features, one test set per crop, metrics, saving

* **Lags** are built exactly as in the original notebooks: sort by country, crop, year and `groupby().shift(1..3)` on the
  table of the arm. On the raw table this means a twin row can receive its own same-year yield as lag 1 — the raw arm keeps
  that on purpose, because it is how the published and earlier results were produced.
* **Sequence models** see the previous `LOOKBACK` rows of [yield, rain, pesticides, temperature] in the same way.
* **Test keys** are fixed per crop from the clean data (last 3 years of each country that has 3 earlier years) and reused
  for every model and both arms. Training keys are all earlier years of the same countries with complete features.
* Raw-arm predictions are scored on every raw test row (as before) **and** at key level (mean prediction per country-year);
  all comparisons between arms use key level.
"""))
cells.append(code(r"""
def add_lags(d):
    d = d.sort_values(["country", "crop", "year"], kind="mergesort").copy()
    g = d.groupby(["country", "crop"])["yield"]
    for L in range(1, LAGS + 1): d[f"lag{L}"] = g.shift(L)
    return d

TAB_X = ["rain", "pest", "temp"] + [f"lag{L}" for L in range(1, LAGS + 1)]     # = BestModels: base features + yield lags 1-3
SEQ_F = ["yield", "rain", "pest", "temp"]

def make_test_keys(crop):
    c = add_lags(clean[clean.crop == crop]).dropna(subset=TAB_X)
    keys = []
    for ctry, g in c.groupby("country"):
        yrs = sorted(g.year.unique())
        if len(yrs) > TEST_YEARS: keys += [(ctry, y) for y in yrs[-TEST_YEARS:]]
    tk = pd.DataFrame(keys, columns=["country", "year"]); tk["crop"] = crop
    tr = c[~c.set_index(["country", "year"]).index.isin(list(map(tuple, tk[["country", "year"]].values)))]
    return tk, tr[["country", "year"]].assign(crop=crop)

TEST, TRAINK = {}, {}
for crop in CROPS:
    TEST[crop], TRAINK[crop] = make_test_keys(crop)
    TEST[crop].to_csv(OUT / "splits" / f"test_keys_{crop.replace(', ', '_').lower()}.csv", index=False)
    print(f"{crop:12s}: test {len(TEST[crop])} country-years ({TEST[crop].country.nunique()} countries, "
          f"{TEST[crop].year.min()}-{TEST[crop].year.max()}), train {len(TRAINK[crop])} country-years")

def keyset(df): return set(zip(df.country, df.year))

def tabular_frames(arm, crop):
    d = add_lags(ARMS[arm][ARMS[arm].crop == crop]).dropna(subset=TAB_X)
    k = list(zip(d.country, d.year))
    te, trk = keyset(TEST[crop]), keyset(TRAINK[crop])
    test = d[[x in te for x in k]].copy(); train = d[[x in trk for x in k]].copy()
    last = train.groupby("country").year.transform("max")                      # early-stopping split: last train year per country
    return train[train.year < last], train[train.year == last], train, test

def sequence_arrays(arm, crop):
    d = ARMS[arm][ARMS[arm].crop == crop].sort_values(["country", "year"], kind="mergesort").reset_index(drop=True)
    X, y, meta = [], [], []
    for ctry, g in d.groupby("country"):
        v = g[SEQ_F].to_numpy(float); t = g["yield"].to_numpy(float); yr = g["year"].to_numpy(int)
        rid = g["row_id"].to_numpy() if "row_id" in g else np.arange(len(g))
        for i in range(LOOKBACK, len(g)):
            X.append(v[i - LOOKBACK:i]); y.append(t[i]); meta.append((ctry, int(yr[i]), int(rid[i])))
    X, y = np.array(X), np.array(y); meta = pd.DataFrame(meta, columns=["country", "year", "row_id"])
    k = list(zip(meta.country, meta.year)); te, trk = keyset(TEST[crop]), keyset(TRAINK[crop])
    m_te = np.array([x in te for x in k]); m_tr = np.array([x in trk for x in k])
    last = meta[m_tr].groupby("country").year.max()
    m_val = m_tr & (meta.year.values == meta.country.map(last).values)
    return X, y, meta, m_tr & ~m_val, m_val, m_te

def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float); e = p - y
    ss = ((y - y.mean()) ** 2).sum()
    return dict(n=len(y), R2=1 - (e ** 2).sum() / ss if ss > 0 else np.nan, RMSE=np.sqrt((e ** 2).mean()),
                MAE=np.abs(e).mean(), MAPE=100 * np.mean(np.abs(e) / np.abs(y)),
                Acc10=np.mean(np.abs(e) <= 0.10 * np.abs(y)), Acc20=np.mean(np.abs(e) <= 0.20 * np.abs(y)))

def pred_path(arm, proto, model, crop, seed):
    p = OUT / "predictions" / arm / proto; p.mkdir(parents=True, exist_ok=True)
    return p / f"{model}_{crop.replace(', ', '_').lower()}_s{seed}.csv"

ROWS = []
def record(arm, proto, model, crop, seed, pred_df, secs, save=True):
    if save: pred_df.to_csv(pred_path(arm, proto, model, crop, seed), index=False)
    lvl = [("row", pred_df)]
    kd = pred_df.groupby(["country", "year"], as_index=False).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
    lvl.append(("key", kd))
    for level, x in lvl:
        ROWS.append(dict(arm=arm, protocol=proto, model=model, crop=crop, seed=seed, level=level, secs=secs, **metrics(x.y_true, x.y_pred)))
"""))

cells.append(md("## 3. Models (hyperparameters as in the original notebooks)"))
cells.append(code(r"""
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, AdaBoostRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

def nt(n): return N_TREES or n
TABULAR = {
 "RandomForest":     lambda s: RandomForestRegressor(n_estimators=nt(500), random_state=s, n_jobs=-1),
 "ExtraTrees":       lambda s: ExtraTreesRegressor(n_estimators=nt(500), random_state=s, n_jobs=-1),
 "GradientBoosting": lambda s: GradientBoostingRegressor(n_estimators=nt(200), random_state=s),
 "AdaBoost":         lambda s: AdaBoostRegressor(n_estimators=nt(200), random_state=s),
 # original SVR scaled X but not y (C=1 on yields of ~10^4-10^5 hg/ha gives a near-constant prediction); y is scaled here
 "SVR":              lambda s: TransformedTargetRegressor(make_pipeline(StandardScaler(), SVR(kernel="rbf", C=1.0, epsilon=0.1)),
                                                          transformer=StandardScaler()),
 "StackedEnsemble":  lambda s: StackingRegressor([("rf", RandomForestRegressor(n_estimators=nt(200), random_state=s)),
                                                  ("et", ExtraTreesRegressor(n_estimators=nt(200), random_state=s)),
                                                  ("gbr", GradientBoostingRegressor(n_estimators=nt(200), random_state=s))],
                                                 final_estimator=LinearRegression()),
}
if HAVE_XGB:
    TABULAR["XGBoost"] = lambda s: xgb.XGBRegressor(n_estimators=nt(300), learning_rate=0.05, max_depth=6, subsample=0.8,
                                                    colsample_bytree=0.8, objective="reg:squarederror", random_state=s, n_jobs=-1)

if HAVE_TF:
    from tensorflow.keras import layers, Model, Sequential, callbacks
    def _fit(model, Xtr, ytr, Xva, yva, seed):
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
        cb = [callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
              callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6)]
        model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=BATCH, verbose=0, callbacks=cb)
        return model
    def dnn(n_in):
        return Sequential([layers.Input((n_in,)), layers.Dense(64, activation="relu"), layers.Dropout(0.2),
                           layers.Dense(32, activation="relu"), layers.Dense(1)])
    def cnn(L, F):
        return Sequential([layers.Input((L, F)), layers.Conv1D(64, 2, activation="relu"), layers.MaxPooling1D(2),
                           layers.Flatten(), layers.Dense(32, activation="relu"), layers.Dense(1)])
    def lstm(L, F):
        return Sequential([layers.Input((L, F)), layers.LSTM(96, return_sequences=True), layers.Dropout(0.2),
                           layers.LSTM(64), layers.Dense(32, activation="relu"), layers.Dense(1)])
    def gru(L, F):
        return Sequential([layers.Input((L, F)), layers.GRU(64), layers.Dropout(0.2), layers.Dense(64, activation="relu"), layers.Dense(1)])
    def tcn(L, F):
        i = layers.Input((L, F)); x = i
        for dil in (1, 2):
            h = layers.Conv1D(64, 2, padding="causal", dilation_rate=dil, activation="relu")(x)
            x = layers.Add()([layers.Conv1D(64, 1)(x) if x.shape[-1] != 64 else x, h])
        x = layers.Lambda(lambda t: t[:, -1, :])(x)
        return Model(i, layers.Dense(1)(layers.Dense(32, activation="relu")(x)))
    class PosEmb(layers.Layer):
        def __init__(self, L, d, **kw):
            super().__init__(**kw); self.L = L; self.emb = layers.Embedding(L, d)
        def call(self, x): return x + self.emb(tf.range(self.L))
    def tst(L, F, n_country=0):
        i = layers.Input((L, F)); x = PosEmb(L, 32)(layers.Dense(32)(i))
        a = layers.MultiHeadAttention(num_heads=2, key_dim=16)(x, x); x = layers.LayerNormalization()(x + a)
        f = layers.Dense(64, activation="relu")(x); f = layers.Dense(32)(f); x = layers.LayerNormalization()(x + f)
        x = layers.GlobalAveragePooling1D()(x); ins = [i]
        if n_country:
            c = layers.Input((1,), dtype="int32"); ins.append(c)
            x = layers.Concatenate()([x, layers.Flatten()(layers.Embedding(n_country, 8)(c))])
        return Model(ins, layers.Dense(1)(layers.Dense(32, activation="relu")(x)))
    SEQ = {"CNN": cnn, "LSTM": lstm, "GRU": gru, "TCN": tcn, "TST": tst, "TST_Country": "tst_country"}
    NEURAL_TAB = {"DNN": dnn}
else:
    SEQ, NEURAL_TAB = {}, {}

ALL_MODELS = ["Persistence", "Drift", *TABULAR, *NEURAL_TAB, *SEQ]
RUN = ALL_MODELS if MODELS == "all" else [m.strip() for m in MODELS.split(",")]
print("models to run:", RUN)
"""))

cells.append(code(r"""
COUNTRY_ID = {c: i for i, c in enumerate(sorted(MED))}

def run_model(arm, model, crop, seed):
    path = pred_path(arm, "forward", model, crop, seed)
    if path.exists() and not FORCE:
        p = pd.read_csv(path); record(arm, "forward", model, crop, seed, p, np.nan, save=False); return "cached"
    t0 = time.time()
    if model in ("Persistence", "Drift"):                       # always from the clean table: previous *year*, not previous row
        _, _, _, te = tabular_frames("clean", crop)
        yp = te.lag1 if model == "Persistence" else 2 * te.lag1 - te.lag2
        base = te[["country", "year", "yield"]].assign(y_pred=yp.values)
        rows = tabular_frames(arm, crop)[3][["country", "year", "yield"] + (["row_id"] if arm == "raw" else [])]
        p = rows.merge(base[["country", "year", "y_pred"]], on=["country", "year"]).rename(columns={"yield": "y_true"})
    elif model in TABULAR or model in NEURAL_TAB:
        fit, val, train, te = tabular_frames(arm, crop)
        if model in TABULAR:
            m = TABULAR[model](seed).fit(train[TAB_X].values, train["yield"].values); yp = m.predict(te[TAB_X].values)
        else:
            tf.keras.utils.set_random_seed(seed)
            sx, sy = StandardScaler().fit(fit[TAB_X]), StandardScaler().fit(fit[["yield"]])
            net = _fit(NEURAL_TAB[model](len(TAB_X)), sx.transform(fit[TAB_X]), sy.transform(fit[["yield"]]).ravel(),
                       sx.transform(val[TAB_X]), sy.transform(val[["yield"]]).ravel(), seed)
            yp = sy.inverse_transform(net.predict(sx.transform(te[TAB_X]), verbose=0)).ravel()
        cols = ["country", "year", "yield"] + (["row_id"] if arm == "raw" else [])
        p = te[cols].rename(columns={"yield": "y_true"}).assign(y_pred=yp)
    else:
        tf.keras.utils.set_random_seed(seed)
        X, y, meta, mtr, mva, mte = sequence_arrays(arm, crop)
        F = X.shape[2]; sx = StandardScaler().fit(X[mtr].reshape(-1, F)); sy = StandardScaler().fit(y[mtr].reshape(-1, 1))
        Xs = sx.transform(X.reshape(-1, F)).reshape(X.shape); ys = sy.transform(y.reshape(-1, 1)).ravel()
        if model == "TST_Country":
            cid = meta.country.map(COUNTRY_ID).values.reshape(-1, 1)
            net = _fit(tst(LOOKBACK, F, len(COUNTRY_ID)), [Xs[mtr], cid[mtr]], ys[mtr], [Xs[mva], cid[mva]], ys[mva], seed)
            yp = net.predict([Xs[mte], cid[mte]], verbose=0)
        else:
            net = _fit(SEQ[model](LOOKBACK, F), Xs[mtr], ys[mtr], Xs[mva], ys[mva], seed); yp = net.predict(Xs[mte], verbose=0)
        p = meta[mte].assign(y_true=y[mte], y_pred=sy.inverse_transform(yp.reshape(-1, 1)).ravel())
        if arm != "raw": p = p.drop(columns="row_id")
    p.insert(0, "crop", crop); p.insert(0, "model", model); p.insert(0, "arm", arm)
    record(arm, "forward", model, crop, seed, p, time.time() - t0); return f"{time.time() - t0:.1f}s"

def run_random(arm, model, crop, seed):                       # literature-style: random 70/30 rows, no lags
    path = pred_path(arm, "random", model, crop, seed)
    if path.exists() and not FORCE:
        record(arm, "random", model, crop, seed, pd.read_csv(path), np.nan, save=False); return
    from sklearn.model_selection import train_test_split
    d = ARMS[arm][ARMS[arm].crop == crop].copy()
    X = pd.get_dummies(d[["country", "year", "rain", "pest", "temp"]], columns=["country"]).astype(float)
    itr, ite = train_test_split(np.arange(len(d)), test_size=0.3, random_state=seed)
    t0 = time.time(); m = TABULAR[model](seed).fit(X.iloc[itr], d["yield"].iloc[itr]); yp = m.predict(X.iloc[ite])
    p = d.iloc[ite][["country", "year", "yield"]].rename(columns={"yield": "y_true"}).assign(y_pred=yp)
    record(arm, "random", model, crop, seed, p, time.time() - t0)

def run_arm(arm):
    for crop in CROPS:
        for model in RUN:
            seeds = [SEEDS[0]] if model in ("Persistence", "Drift") else SEEDS
            for s in seeds:
                try:
                    msg = run_model(arm, model, crop, s)
                    if model in TABULAR: run_random(arm, model, crop, s)
                    print(f"[{arm}] {crop:12s} {model:16s} seed {s}: {msg}")
                except Exception as e:
                    print(f"[{arm}] {crop:12s} {model:16s} seed {s}: FAILED - {type(e).__name__}: {e}")
    pd.DataFrame(ROWS).to_csv(OUT / "metrics" / "metrics_all_runs.csv", index=False)
"""))

cells.append(md("## 4. RAW — the dataset as published"))
cells.append(code(r"""
if "raw" in STAGES:
    t0 = time.time(); run_arm("raw"); print(f"raw arm done in {(time.time() - t0) / 60:.1f} min")
else:
    print("raw stage skipped")
"""))

cells.append(md(r"""
## 5. AUDIT — what is in the data

Run after the raw results, so the raw numbers are fixed before the data are examined.
"""))
cells.append(code(r"""
if "audit" in STAGES:
    A = {}
    full = raw_all.copy(); dk = full.duplicated(["country", "crop", "year"], keep=False)
    A["full_rows"] = len(full); A["full_unique_keys"] = int(full.drop_duplicates(["country", "crop", "year"]).shape[0])
    A["full_rows_on_duplicated_key"] = int(dk.sum())
    g = full[dk].groupby(["country", "crop", "year"])
    A["keys_with_duplicates"] = int(g.ngroups)
    for col in ["yield", "rain", "pest", "temp"]: A[f"dup_keys_where_{col}_differs"] = int((g[col].nunique() > 1).sum())
    rain_var = full.groupby("country").rain.nunique()
    A["countries_with_constant_rain"] = int((rain_var == 1).sum()); A["countries"] = int(full.country.nunique())
    # where the duplicates come from: several temperature records per country-year in temp.csv
    if (DATA / "temp.csv").exists():
        t = pd.read_csv(DATA / "temp.csv"); per = t.groupby(["country", "year"]).size()
        A["temp_csv_country_years_with_more_than_one_record"] = int((per > 1).sum()); A["temp_csv_max_records_per_country_year"] = int(per.max())
    # lag leak in the raw Mediterranean table: lag1 taken from a same-year twin
    for crop in CROPS:
        d = add_lags(med[med.crop == crop]); prev_year = d.groupby("country").year.shift(1)
        A[f"leak_rows_{crop}"] = int((prev_year == d.year).sum()); A[f"rows_{crop}"] = len(d)
        te = keyset(TEST[crop]); A[f"raw_test_rows_{crop}"] = int(sum((c, y) in te for c, y in zip(d.country, d.year)))
    json.dump(A, open(OUT / "audit" / "audit_summary.json", "w"), indent=1)
    for k, v in A.items(): print(f"{k:50s} {v}")
    ex = full[(full.country.isin(["Egypt"]) & (full.crop == "Wheat") & full.year.between(2004, 2006)) |
              ((full.country == "Spain") & (full.crop == "Maize") & (full.year == 2010))]
    ex2 = add_lags(ex)[["country", "crop", "year", "yield", "rain", "pest", "temp", "lag1"]]
    ex2.to_csv(OUT / "audit" / "duplicate_examples.csv", index=False); print(); print(ex2.to_string(index=False))
else:
    print("audit stage skipped")
"""))

cells.append(md("## 6. CLEAN — one row per country–crop–year, same models, same test keys"))
cells.append(code(r"""
if "clean" in STAGES:
    t0 = time.time(); run_arm("clean"); print(f"clean arm done in {(time.time() - t0) / 60:.1f} min")
else:
    print("clean stage skipped")
"""))

cells.append(md("## 7. REPORT — tables, persistence gain, bootstrap intervals, comparison with the July table"))
cells.append(code(r"""
if "report" in STAGES:
    # rebuild metrics from every prediction file on disk (so the report also works after partial or resumed runs)
    ROWS.clear()
    for f in sorted((OUT / "predictions").rglob("*.csv")):
        arm, proto = f.parent.parent.name, f.parent.name
        stem = f.stem; seed = int(stem.rsplit("_s", 1)[1]); rest = stem.rsplit("_s", 1)[0]
        crop = next(c for c in CROPS if rest.endswith(c.replace(", ", "_").lower()))
        model = rest[: -len(crop.replace(", ", "_").lower()) - 1]
        record(arm, proto, model, crop, seed, pd.read_csv(f), np.nan, save=False)
    M = pd.DataFrame(ROWS); M.to_csv(OUT / "metrics" / "metrics_all_runs.csv", index=False)

    agg = (M.groupby(["arm", "protocol", "level", "crop", "model"])
             .agg(seeds=("seed", "nunique"), n=("n", "first"), R2=("R2", "mean"), R2_sd=("R2", "std"), RMSE=("RMSE", "mean"),
                  MAE=("MAE", "mean"), MAPE=("MAPE", "mean"), Acc10=("Acc10", "mean")).reset_index())
    agg.to_csv(OUT / "tables" / "summary_by_model.csv", index=False)

    # key level, forward protocol: raw vs clean side by side, with skill over persistence (RMSE ratio < 1 = better)
    K = agg[(agg.level == "key") & (agg.protocol == "forward")]
    W = K.pivot_table(index=["crop", "model"], columns="arm", values=["R2", "RMSE", "MAPE"]).reset_index()
    W.columns = ["_".join([c for c in col if c]) for col in W.columns]
    for arm in ["raw", "clean"]:
        if f"RMSE_{arm}" in W:
            pers = W[W.model == "Persistence"].set_index("crop")[f"RMSE_{arm}"]
            W[f"RMSE_ratio_vs_persistence_{arm}"] = W[f"RMSE_{arm}"] / W.crop.map(pers)
    W.sort_values(["crop", "R2_clean" if "R2_clean" in W else "R2_raw"], ascending=[True, False]).to_csv(OUT / "tables" / "raw_vs_clean_forward.csv", index=False)
    print(W.round(3).to_string(index=False))

    # bootstrap 95% CI (resample test country-years) on the seed-averaged key-level predictions, clean arm
    rng = np.random.default_rng(0); B = 200 if QUICK else 2000; ci = []
    for crop in CROPS:
        pfiles = sorted((OUT / "predictions" / "clean" / "forward").glob(f"*_{crop.replace(', ', '_').lower()}_s*.csv"))
        if not pfiles: continue
        P = pd.concat([pd.read_csv(f) for f in pfiles]).groupby(["model", "country", "year"], as_index=False).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
        keys = P[["country", "year"]].drop_duplicates().reset_index(drop=True); idx = rng.integers(0, len(keys), (B, len(keys)))
        pers = P[P.model == "Persistence"].set_index(["country", "year"])
        for model, g in P.groupby("model"):
            g = g.set_index(["country", "year"]).loc[pd.MultiIndex.from_frame(keys)]
            pe = pers.loc[pd.MultiIndex.from_frame(keys)] if len(pers) else None
            r2, gain = [], []
            for b in idx:
                yt, yp = g.y_true.values[b], g.y_pred.values[b]; r2.append(metrics(yt, yp)["R2"])
                if pe is not None: gain.append(r2[-1] - metrics(yt, pe.y_pred.values[b])["R2"])
            ci.append(dict(crop=crop, model=model, R2=metrics(g.y_true, g.y_pred)["R2"], R2_lo=np.percentile(r2, 2.5), R2_hi=np.percentile(r2, 97.5),
                           gain_vs_persistence=(np.mean(gain) if gain else np.nan),
                           gain_lo=(np.percentile(gain, 2.5) if gain else np.nan), gain_hi=(np.percentile(gain, 97.5) if gain else np.nan)))
    CI = pd.DataFrame(ci); CI.to_csv(OUT / "tables" / "clean_forward_bootstrap_ci.csv", index=False)
    print(CI.round(3).to_string(index=False))

    # July GitHub table for comparison (raw arm reproduces that setting)
    legacy = ROOT / "04_results" / "master_model_comparison_GITHUB_jul2026.csv"
    if legacy.exists():
        L = pd.read_csv(legacy)[["Crop", "Architecture", "n_test", "R2"]].rename(columns={"Crop": "crop", "Architecture": "model", "R2": "R2_july"})
        L["model"] = L.model.replace({"TST_Improved": "TST_Country"})   # GNN_TST and Hybrid_TCN_TFT are not re-run here
        J = L.merge(K[K.arm == "raw"][["crop", "model", "R2"]].rename(columns={"R2": "R2_raw_rerun"}), on=["crop", "model"], how="left")
        J.to_csv(OUT / "tables" / "july_vs_raw_rerun.csv", index=False); print(J.round(3).to_string(index=False))

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
        for ax, crop in zip(axes, CROPS):
            w = W[W.crop == crop].sort_values("R2_clean" if "R2_clean" in W else "R2_raw")
            y = np.arange(len(w))
            if "R2_raw" in w: ax.barh(y + 0.2, w.R2_raw.clip(lower=0), 0.4, label="raw (as published)", color="#bbbbbb")
            if "R2_clean" in w: ax.barh(y - 0.2, w.R2_clean.clip(lower=0), 0.4, label="clean (de-duplicated)", color="#2e7d32")
            ax.set_yticks(y); ax.set_yticklabels(w.model, fontsize=8); ax.set_title(crop); ax.set_xlim(0.5, 1.0); ax.set_xlabel("R² (key level)")
        axes[0].legend(fontsize=8, loc="lower right"); fig.tight_layout(); fig.savefig(OUT / "figures" / "raw_vs_clean_r2.png", dpi=200)
    except Exception as e:
        print("figure skipped:", e)
    ENV["finished"] = time.strftime("%Y-%m-%d %H:%M"); json.dump(ENV, open(OUT / "run_manifest.json", "w"), indent=1)
else:
    print("report stage skipped")
"""))

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("/home/claude/p1/rerun/Paper1_R1_unified_benchmark.ipynb", "w"), indent=1)
print("written")
