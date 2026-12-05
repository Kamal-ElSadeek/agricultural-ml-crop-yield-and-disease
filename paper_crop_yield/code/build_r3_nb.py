"""Builds Paper2_R3_revision.ipynb: the reruns asked for in Prof. Habib's v3 review of the crop-yield paper.

Stages (all on the same Mediterranean test keys as R1/R2):
  A  audit checks (#7, #8, limitation numbers)          minutes
  B  untuned benchmark with calendar-year lags + GNN-TST and TCN-TFT re-implemented (#8, #14)   ~1-2 h
  C  hyperparameter optimisation with calendar-year lags, incl. GNN-TST and TCN-TFT (#8, tuning)  ~1 day
  D  rolling-origin evaluation, one-year-ahead origins 2007-2013 (#11)                 ~3-5 h
  E  report: point estimates, key-level and country-level (cluster) bootstrap (#9, #10), ANSWERS.md
"""
import json, uuid

def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}
cells = []

cells.append(md(r"""
# Paper 2 (crop yield) — R3: reruns for the v3 review

Run with `run_paper2_r3.bat` (same folder). The bat starts this notebook in a second, minimised window and shows
`12_r3_outputs/STATUS.md` every 60 s. Everything is resumable: finished prediction files and Optuna trials are kept.

| Stage | What | Review item |
|---|---|---|
| A | Audit checks: gaps in the series, row-shift vs calendar-year lags, the temperature source file, test-period volatility | #7, #8, limitation |
| B | Untuned benchmark on clean data **with calendar-year lags**; GNN+TST and hybrid TCN–TFT re-implemented (both arms) | #8, #14 |
| C | Hyperparameter optimisation with calendar-year lags (all models, incl. GNN+TST and TCN–TFT) | #8, tuning |
| D | Rolling-origin evaluation: one-year-ahead origins 2007–2013 | #11 |
| E | Report: point estimates (not bootstrap means), key-level and country-level bootstrap, ANSWERS.md | #9, #10 |

**Why calendar-year lags.** The published table has no 2003 rows. A lag built by shifting rows gives every 2004 row the
2002 yield as "last year", and lags 2–3 of 2005–2006 skip a year in the same way. Here every lag is looked up by
calendar year: `lag_k(t) = yield(t − k)`; a missing year gives a missing lag, and rows without the lags a model needs
are not used. The test keys (2011–2013) are unaffected; training loses the rows of 2004–2006.

**Why origins 2007–2013 for the rolling evaluation.** With calendar-year lags, 2005 and 2006 have no lag 2 or lag 3
(2003 is missing), so the first origin where every model can forecast is 2007.
"""))

cells.append(md("## 0. Setup, status file and log"))
cells.append(code(r"""
import os, sys, json, time, math, platform, warnings, traceback
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

STAGES = [s.strip().upper() for s in os.environ.get("P2R3_STAGES", "A,B,C,D,E").split(",") if s.strip()]
QUICK  = os.environ.get("P2R3_QUICK", "0") == "1"
FORCE  = os.environ.get("P2R3_FORCE", "0") == "1"
SEEDS  = [int(s) for s in os.environ.get("P2R3_SEEDS", "17,42,1337").split(",")]
N_TRIALS    = int(os.environ.get("P2R3_TRIALS", "60"))
N_TRIALS_NN = int(os.environ.get("P2R3_TRIALS_NN", "30"))
B_BOOT = 2000
if QUICK: SEEDS, N_TRIALS, N_TRIALS_NN, B_BOOT = SEEDS[:1], 3, 2, 200

# keep Windows awake while this notebook runs (no admin rights needed; the display may still turn off).
# Closing the lid can still put the laptop to sleep if Windows is set to "sleep on lid close".
if os.name == "nt":
    try:
        import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    except Exception as e: print("could not block sleep:", e)
ATTEMPT = os.environ.get("P2R3_ATTEMPT", "1")

here = Path.cwd()
ROOT = next((p for p in [here, *here.parents] if (p / "01_data" / "yield_df.csv").exists()), None)
if ROOT is None and os.environ.get("P2_ROOT"): ROOT = Path(os.environ["P2_ROOT"])
assert ROOT is not None and (ROOT / "01_data" / "yield_df.csv").exists(), "Run from inside the yield project folder (or set P2_ROOT)"
DATA = ROOT / "01_data"
OUT = ROOT / ("12_r3_outputs_QUICK" if QUICK else "12_r3_outputs")
for sub in ["A_audit", "B_benchmark/predictions", "C_hpo/predictions", "C_hpo/best_params", "C_hpo/studies",
            "D_rolling/predictions", "E_report", "logs", "_status"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)

LOG = OUT / "logs" / time.strftime("run_%Y%m%d_%H%M.log")
T_START = time.time()
STATE = {"stage": "-", "item": "-", "done": {}, "total": {}, "errors": [], "notes": []}

def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f: f.write(time.strftime("[%H:%M:%S] ") + s + "\n")

def status(stage=None, item=None, done=None, total=None):
    if stage: STATE["stage"] = stage
    if item: STATE["item"] = item
    if done is not None: STATE["done"][STATE["stage"]] = done
    if total is not None: STATE["total"][STATE["stage"]] = total
    el = (time.time() - T_START) / 3600
    lines = ["# Paper 2 R3 - status", "", f"updated {time.strftime('%Y-%m-%d %H:%M')}  |  this attempt running {el:.1f} h (attempt {ATTEMPT})  |  stages requested: {','.join(STAGES)}",
             "", f"**now:** stage {STATE['stage']}  -  {STATE['item']}", "", "| stage | done / total |", "|---|---|"]
    for s in "ABCDE":
        if s in STATE["total"]: lines.append(f"| {s} | {STATE['done'].get(s, 0)} / {STATE['total'][s]} |")
    if STATE["errors"]: lines += ["", "**errors (the run continues):**"] + [f"- {e}" for e in STATE["errors"][-10:]]
    (OUT / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

def atomic_csv(df, path, **kw):
    # write to a temporary file and rename, so a crash never leaves a half-written prediction file that looks finished
    tmp = Path(str(path) + ".tmp"); df.to_csv(tmp, index=False, **kw); os.replace(tmp, path)

def stop_requested():
    return (OUT / "_status" / "stop.txt").exists()

def _try(name):
    try: return __import__(name)
    except Exception as e: log(f"{name} not available ({e.__class__.__name__}) -> models that need it are skipped"); return None
xgb = _try("xgboost"); lgb = _try("lightgbm"); sm = _try("statsmodels"); optuna = _try("optuna")
tf = _try("tensorflow")
if tf is not None: tf.get_logger().setLevel("ERROR")
if optuna is not None: optuna.logging.set_verbosity(optuna.logging.WARNING)
import sklearn
ENV = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
           xgboost=getattr(xgb, "__version__", None), lightgbm=getattr(lgb, "__version__", None),
           statsmodels=getattr(sm, "__version__", None), optuna=getattr(optuna, "__version__", None),
           tensorflow=getattr(tf, "__version__", None), platform=platform.platform(), stages=STAGES, quick=QUICK,
           seeds=SEEDS, trials=N_TRIALS, trials_nn=N_TRIALS_NN, root=str(ROOT), started=time.strftime("%Y-%m-%d %H:%M"))
json.dump(ENV, open(OUT / "run_manifest.json", "w"), indent=1)
log(f"===== notebook start, attempt {ATTEMPT} (finished work is reused) =====")
log(json.dumps(ENV))
status("setup", "loading data")
"""))

cells.append(md(r"""
## 1. Data: clean panel (all countries, calendar-year lags), raw Mediterranean table (row lags, as published), test keys

`cal(df, col, k)` looks a value up at year t − k of the same series. The raw arm keeps the row shift on purpose: it is how the
published and the earlier (July 2026) results were produced.
"""))
cells.append(code(r"""
raw_all = pd.read_csv(DATA / "yield_df.csv").drop(columns=["Unnamed: 0"], errors="ignore")
raw_all = raw_all.rename(columns={"Area": "country", "Item": "crop", "Year": "year", "hg/ha_yield": "yield",
                                  "average_rain_fall_mm_per_year": "rain", "pesticides_tonnes": "pest", "avg_temp": "temp"})
KEY = ["country", "crop", "year"]
MED = ["Albania", "Algeria", "Bosnia and Herzegovina", "Croatia", "Cyprus", "Egypt", "France", "Greece", "Israel", "Italy",
       "Lebanon", "Libya", "Malta", "Monaco", "Montenegro", "Morocco", "Slovenia", "Spain", "Syria", "Tunisia", "Turkey",
       "State of Palestine"]
CROPS = ["Wheat", "Maize", "Rice, paddy"]
def slug(crop): return crop.replace(", ", "_").lower()
TEST_YEARS, LOOKBACK = 3, 3

chk = raw_all.groupby(KEY).agg(y=("yield", "nunique"), r=("rain", "nunique"), p=("pest", "nunique"))
assert (chk <= 1).all().all(), "duplicates differ in yield/rain/pesticides"
panel = (raw_all.groupby(KEY, as_index=False)
         .agg(yld=("yield", "first"), rain=("rain", "first"), pest=("pest", "first"), temp=("temp", "mean"))
         .rename(columns={"yld": "yield"}).sort_values(KEY, kind="mergesort").reset_index(drop=True))
panel["med"] = panel.country.isin(MED)

_IDX = panel.set_index(KEY)
def cal(df, col, k):
    # value of `col` in the same series at calendar year t - k (NaN if that year is missing)
    src = _IDX[col]
    return src.reindex(pd.MultiIndex.from_arrays([df.country.values, df.crop.values, df.year.values - k])).values

for k in (1, 2, 3):
    panel[f"lag{k}"] = cal(panel, "yield", k)
    panel[f"temp_l{k}"] = cal(panel, "temp", k)
    panel[f"pest_l{k}"] = cal(panel, "pest", k)
    panel[f"rowlag{k}"] = panel.groupby(["country", "crop"])["yield"].shift(k)       # the old row shift, kept for the audit
lg = lambda s: np.log(np.clip(np.asarray(s, float), 1.0, None))
panel["ly"] = lg(panel["yield"])
for k in (1, 2, 3): panel[f"ly{k}"] = np.where(panel[f"lag{k}"].notna(), lg(panel[f"lag{k}"].fillna(1.0)), np.nan)
panel["r"] = panel.ly - panel.ly1
panel["g1"] = panel.ly1 - panel.ly2
panel["g2"] = panel.ly2 - panel.ly3
panel["dev3"] = panel.ly1 - (panel.ly1 + panel.ly2 + panel.ly3) / 3
panel["dtemp"] = panel.temp - panel.temp_l1
panel["dpest"] = np.log1p(panel.pest) - np.log1p(panel.pest_l1)
panel["trend_cc"] = (panel.groupby(["country", "crop"])["r"]
                     .transform(lambda s: s.shift(1).expanding().mean())).fillna(0.0)     # mean of all earlier growth values
panel["crop_id"] = panel.crop.astype("category").cat.codes
REQ = ["rain", "pest", "temp", "lag1", "lag2", "lag3"]
full = panel.dropna(subset=REQ + ["temp_l1", "pest_l1"]).copy()

# raw Mediterranean table exactly as published (row-shift lags) - used only in stage B for the raw arm
med_raw = raw_all[raw_all.country.isin(MED) & raw_all.crop.isin(CROPS)].sort_values(KEY, kind="mergesort").reset_index(drop=True)
med_raw["row_id"] = np.arange(len(med_raw))

TEST, TRAIN, T0 = {}, {}, {}
for crop in CROPS:
    c = panel[(panel.crop == crop) & panel.med].dropna(subset=REQ)
    keys = []
    for ctry, g in c.groupby("country"):
        yrs = sorted(g.year.unique())
        if len(yrs) > TEST_YEARS: keys += [(ctry, y) for y in yrs[-TEST_YEARS:]]
    ks = set(keys); kk = list(zip(c.country, c.year))
    TEST[crop] = c[[k in ks for k in kk]].copy(); TRAIN[crop] = c[[k not in ks for k in kk]].copy()
    T0[crop] = int(TEST[crop].year.min())
    f = ROOT / "08_rerun_outputs" / "splits" / f"test_keys_{slug(crop)}.csv"
    if f.exists():
        r1 = set(map(tuple, pd.read_csv(f)[["country", "year"]].values.tolist()))
        same = r1 == set(zip(TEST[crop].country, TEST[crop].year))
        log(f"{crop}: test keys identical to R1: {same}")
        if not same: STATE["notes"].append(f"{crop}: test keys differ from R1 (calendar-year lags)")
    log(f"{crop:12s}: test {len(TEST[crop])} country-years {T0[crop]}-{TEST[crop].year.max()}, train {len(TRAIN[crop])} rows "
        f"(years {TRAIN[crop].year.min()}-{TRAIN[crop].year.max()})")
log("global clean pool:", len(full), "rows,", full.country.nunique(), "countries,", full.crop.nunique(), "crops")

def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float); e = p - y; ss = ((y - y.mean()) ** 2).sum()
    return dict(n=len(y), R2=(1 - (e ** 2).sum() / ss) if ss > 0 else np.nan, RMSE=float(np.sqrt((e ** 2).mean())),
                MAE=float(np.abs(e).mean()), MAPE=float(100 * np.mean(np.abs(e) / np.abs(y))))
"""))

cells.append(md(r"""
## 2. Stage A — audit checks

* gaps in every series (the missing 2003 and any other gap), and how many rows the row shift gives a lag from the wrong year;
* the review's numbers: copies per key, the temperature source file, rows left after dropping exact duplicate rows;
* test-period volatility for the limitation: mean absolute year-on-year change (consecutive years only), 2011–2013 vs 1991–2010;
* the temperature file: years covered, records per country-year, and an example country-year with several records.
"""))
cells.append(code(r"""
def stage_A():
    status("A", "audit checks", 0, 1)
    A = {}
    d = raw_all
    k = d.groupby(KEY).size()
    A["rows"] = len(d); A["unique_keys"] = int(len(k)); A["keys_with_copies"] = int((k > 1).sum())
    A["extra_copies"] = int(len(d) - len(k)); A["max_copies"] = int(k.max()); A["max_copies_key"] = list(map(str, k.idxmax()))
    A["exact_duplicate_rows_removed_by_drop_duplicates"] = int(len(d) - len(d.drop_duplicates()))
    A["rows_after_drop_duplicates"] = int(len(d.drop_duplicates()))
    A["years_present"] = sorted(map(int, d.year.unique()))
    A["years_missing_1990_2013"] = [y for y in range(1990, 2014) if y not in set(d.year)]
    A["countries_with_constant_rain"] = int((d.groupby("country").rain.nunique() == 1).sum())
    A["country_years_where_pesticides_differ_between_crops"] = int((d.groupby(["country", "year"]).pest.nunique() > 1).sum())
    rf = DATA / "rainfall.csv"
    if rf.exists():
        r = pd.read_csv(rf); r.columns = [c.strip() for c in r.columns]
        A["rainfall_csv_years"] = sorted(map(int, pd.to_numeric(r["Year"], errors="coerce").dropna().unique()))
    tfile = DATA / "temp.csv"
    if tfile.exists():
        t = pd.read_csv(tfile); per = t.groupby(["country", "year"]).size()
        A["temp_csv_years"] = [int(t.year.min()), int(t.year.max())]; A["temp_csv_countries"] = int(t.country.nunique())
        A["temp_csv_country_years_gt1_all"] = int((per > 1).sum()); A["temp_csv_max_records_all"] = int(per.max())
        p2 = per[(per.index.get_level_values(1) >= 1990) & (per.index.get_level_values(1) <= 2013)]
        A["temp_csv_country_years_gt1_1990_2013"] = int((p2 > 1).sum()); A["temp_csv_max_records_1990_2013"] = int(p2.max())
        A["temp_csv_example_max_1990_2013"] = list(map(str, p2.idxmax()))
        eg = t[(t.country == "Egypt") & (t.year == 2005)]
        A["temp_csv_egypt_2005_values"] = eg.avg_temp.round(2).tolist()
    # gaps and the row-shift lag error
    u = panel.sort_values(KEY)
    prev = u.groupby(["country", "crop"]).year.shift(1)
    gap = u[prev.notna() & (u.year - prev > 1)]
    A["series_gaps_total"] = int(len(gap))
    A["series_gaps_2004_after_2002"] = int(((gap.year == 2004) & (prev[gap.index] == 2002)).sum())
    A["series_gaps_other"] = gap[~((gap.year == 2004) & (prev[gap.index] == 2002))][KEY].assign(prev_year=prev[gap.index]).astype(str).values.tolist()
    m = u[u.country.isin(MED) & u.crop.isin(CROPS)]
    for crop in CROPS:
        mc = m[m.crop == crop]
        A[f"med_{slug(crop)}_rows_lag1_from_wrong_year_rowshift"] = int((mc.rowlag1.notna() & mc.lag1.isna()).sum())
        diff = np.zeros(len(mc), bool)
        for k in (1, 2, 3): diff |= (mc[f"rowlag{k}"].fillna(-1).values != mc[f"lag{k}"].fillna(-1).values)
        A[f"med_{slug(crop)}_rows_any_lag_differs_rowshift"] = int(diff.sum())
        A[f"med_{slug(crop)}_training_rows_lost_calendar_lags"] = int((mc.dropna(subset=["rowlag1", "rowlag2", "rowlag3"]).shape[0]) - mc.dropna(subset=["lag1", "lag2", "lag3"]).shape[0])
    # volatility of the clean Mediterranean series (consecutive years only)
    v = m.copy(); v["ch_pct"] = (v["yield"] / v["lag1"] - 1).abs() * 100; v["ch_log"] = np.log(v["yield"] / v["lag1"]).abs() * 100
    rows = []
    for crop in CROPS:
        z = v[(v.crop == crop) & v.lag1.notna()]
        for per_name, (a, b) in {"1991-2010": (1991, 2010), "2011-2013 (test)": (2011, 2013), "2007-2013 (rolling)": (2007, 2013)}.items():
            w = z[z.year.between(a, b)]
            rows.append(dict(crop=crop, period=per_name, n=len(w), mean_abs_pct_change=w.ch_pct.mean(), median_abs_pct_change=w.ch_pct.median(),
                             mean_abs_log_change_x100=w.ch_log.mean()))
    V = pd.DataFrame(rows); V.to_csv(OUT / "A_audit" / "volatility_by_period.csv", index=False)
    json.dump(A, open(OUT / "A_audit" / "audit_r3.json", "w"), indent=1, default=str)
    for kk, vv in A.items(): log(f"  {kk}: {vv}")
    log(V.round(2).to_string(index=False))
    status("A", "audit done", 1, 1)
"""))

cells.append(md(r"""
## 3. Models shared by stages B–D

* The R1 models with their fixed (untuned) settings: tree ensembles, SVR (scaled target), stacked ensemble, XGBoost, DNN,
  1-D CNN, LSTM, GRU, TCN, TST and TST with a country embedding.
* **GNN+TST (re-implemented)** — the July design: a transformer encoder on the yield/covariate sequence plus a one-step graph
  convolution over learned country embeddings, concatenated before the output head. In the July notebook the adjacency was a
  matrix of ones; after symmetric normalisation every country receives the *same* graph vector, so the graph branch carried
  no country information. `GNN_TST_July` keeps that graph (faithful re-run); `GNN_TST` uses a 3-nearest-neighbour graph of the
  capitals (great-circle distance, self-loops, symmetric normalisation), so neighbouring countries share information.
* **TCN–TFT (re-implemented)** — the July hybrid: causal dilated TCN blocks with residuals and layer normalisation, learned
  positional encoding, transformer encoder blocks, last time step, dense head, L2 1e-4.
"""))
cells.append(code(r"""
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, AdaBoostRegressor, StackingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

N_TREES = 50 if QUICK else None
def nt(n): return N_TREES or n
TABULAR = {
 "RandomForest":     lambda s: RandomForestRegressor(n_estimators=nt(500), random_state=s, n_jobs=-1),
 "ExtraTrees":       lambda s: ExtraTreesRegressor(n_estimators=nt(500), random_state=s, n_jobs=-1),
 "GradientBoosting": lambda s: GradientBoostingRegressor(n_estimators=nt(200), random_state=s),
 "AdaBoost":         lambda s: AdaBoostRegressor(n_estimators=nt(200), random_state=s),
 "SVR":              lambda s: TransformedTargetRegressor(make_pipeline(StandardScaler(), SVR(kernel="rbf", C=1.0, epsilon=0.1)),
                                                          transformer=StandardScaler()),
 "StackedEnsemble":  lambda s: StackingRegressor([("rf", RandomForestRegressor(n_estimators=nt(200), random_state=s)),
                                                  ("et", ExtraTreesRegressor(n_estimators=nt(200), random_state=s)),
                                                  ("gbr", GradientBoostingRegressor(n_estimators=nt(200), random_state=s))],
                                                 final_estimator=LinearRegression()),
}
if xgb is not None:
    TABULAR["XGBoost"] = lambda s: xgb.XGBRegressor(n_estimators=nt(300), learning_rate=0.05, max_depth=6, subsample=0.8,
                                                    colsample_bytree=0.8, objective="reg:squarederror", random_state=s, n_jobs=-1)
TAB_X = ["rain", "pest", "temp", "lag1", "lag2", "lag3"]
EPOCHS = 5 if QUICK else 60

# ---------------------------------------------------------------- country graph for GNN_TST
CAPITALS = {"Albania": (41.33, 19.82), "Algeria": (36.75, 3.06), "Bosnia and Herzegovina": (43.86, 18.41), "Croatia": (45.81, 15.98),
            "Cyprus": (35.17, 33.36), "Egypt": (30.04, 31.24), "France": (48.86, 2.35), "Greece": (37.98, 23.73), "Israel": (31.77, 35.21),
            "Italy": (41.90, 12.50), "Lebanon": (33.89, 35.50), "Libya": (32.89, 13.19), "Malta": (35.90, 14.51), "Monaco": (43.74, 7.42),
            "Montenegro": (42.44, 19.26), "Morocco": (34.02, -6.84), "Slovenia": (46.06, 14.51), "Spain": (40.42, -3.70),
            "Syria": (33.51, 36.29), "Tunisia": (36.81, 10.18), "Turkey": (39.93, 32.86), "State of Palestine": (31.90, 35.20)}
CID = {c: i for i, c in enumerate(MED)}
def graph(kind, k=3):
    n = len(MED)
    if kind == "complete": A = np.ones((n, n), "float32")
    else:
        lat = np.radians([CAPITALS[c][0] for c in MED]); lon = np.radians([CAPITALS[c][1] for c in MED])
        dl = lat[:, None] - lat[None, :]; dn = lon[:, None] - lon[None, :]
        D = 2 * np.arcsin(np.sqrt(np.sin(dl / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dn / 2) ** 2))
        A = np.eye(n, dtype="float32")
        for i in range(n):
            for j in np.argsort(D[i])[1:k + 1]: A[i, j] = A[j, i] = 1.0
    dinv = 1.0 / np.sqrt(A.sum(1))
    return (A * dinv[:, None] * dinv[None, :]).astype("float32")

if tf is not None:
    from tensorflow.keras import layers, Model, Sequential, callbacks, regularizers
    def _fit(model, Xtr, ytr, Xva, yva, epochs=None, batch=32, lr=1e-3, patience=12):
        model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mse")
        cb = [callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
              callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(3, patience // 2))]
        model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs or EPOCHS, batch_size=batch, verbose=0, callbacks=cb)
        return model
    class PosEmb(layers.Layer):
        def __init__(self, L, d, **kw):
            super().__init__(**kw); self.L = L; self.emb = layers.Embedding(L, d)
        def call(self, x): return x + self.emb(tf.range(self.L))
    class GraphBranch(layers.Layer):
        # one-step graph convolution over learned node embeddings (as in the July notebook): relu(A_hat H0 W)[country]
        def __init__(self, A_hat, dim=16, **kw):
            super().__init__(**kw); self.A = tf.constant(A_hat); self.n = A_hat.shape[0]; self.dim = dim
        def build(self, s):
            self.H0 = self.add_weight(name="H0", shape=(self.n, self.dim), initializer="glorot_uniform")
            self.W = self.add_weight(name="W", shape=(self.dim, self.dim), initializer="glorot_uniform")
        def call(self, cid):
            H1 = tf.nn.relu(tf.matmul(tf.matmul(self.A, self.H0), self.W))
            return tf.gather(H1, tf.reshape(tf.cast(cid, tf.int32), [-1]))

    def net_dnn(n_in):
        return Sequential([layers.Input((n_in,)), layers.Dense(64, activation="relu"), layers.Dropout(0.2),
                           layers.Dense(32, activation="relu"), layers.Dense(1)])
    def net_cnn(L, F):
        return Sequential([layers.Input((L, F)), layers.Conv1D(64, 2, activation="relu"), layers.MaxPooling1D(2),
                           layers.Flatten(), layers.Dense(32, activation="relu"), layers.Dense(1)])
    def net_lstm(L, F):
        return Sequential([layers.Input((L, F)), layers.LSTM(96, return_sequences=True), layers.Dropout(0.2),
                           layers.LSTM(64), layers.Dense(32, activation="relu"), layers.Dense(1)])
    def net_gru(L, F):
        return Sequential([layers.Input((L, F)), layers.GRU(64), layers.Dropout(0.2), layers.Dense(64, activation="relu"), layers.Dense(1)])
    def net_tcn(L, F):
        i = layers.Input((L, F)); x = i
        for dil in (1, 2):
            h = layers.Conv1D(64, 2, padding="causal", dilation_rate=dil, activation="relu")(x)
            x = layers.Add()([layers.Conv1D(64, 1)(x) if x.shape[-1] != 64 else x, h])
        x = layers.Lambda(lambda t: t[:, -1, :])(x)
        return Model(i, layers.Dense(1)(layers.Dense(32, activation="relu")(x)))
    def net_tst(L, F, n_country=0):
        i = layers.Input((L, F)); x = PosEmb(L, 32)(layers.Dense(32)(i))
        a = layers.MultiHeadAttention(num_heads=2, key_dim=16)(x, x); x = layers.LayerNormalization()(x + a)
        f = layers.Dense(64, activation="relu")(x); f = layers.Dense(32)(f); x = layers.LayerNormalization()(x + f)
        x = layers.GlobalAveragePooling1D()(x); ins = [i]
        if n_country:
            c = layers.Input((1,), dtype="int32"); ins.append(c)
            x = layers.Concatenate()([x, layers.Flatten()(layers.Embedding(n_country, 8)(c))])
        return Model(ins, layers.Dense(1)(layers.Dense(32, activation="relu")(x)))
    def net_gnn_tst(L, F, A_hat, d_model=64, heads=4, ff=96, blocks=2, dropout=0.2, dense=64, gdim=16):
        l2 = regularizers.l2(1e-4)
        s = layers.Input((L, F)); c = layers.Input((1,), dtype="int32")
        x = PosEmb(L, d_model)(layers.Dense(d_model, kernel_regularizer=l2)(s))
        for _ in range(blocks):
            a = layers.Dropout(dropout)(layers.MultiHeadAttention(num_heads=heads, key_dim=d_model)(x, x))
            x = layers.LayerNormalization(epsilon=1e-6)(x + a)
            f = layers.Dense(d_model, kernel_regularizer=l2)(layers.Dense(ff, activation="relu", kernel_regularizer=l2)(x))
            x = layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(dropout)(f))
        h = layers.Concatenate()([layers.GlobalAveragePooling1D()(x), GraphBranch(A_hat, gdim)(c)])
        h = layers.Dropout(dropout)(layers.Dense(dense, activation="relu", kernel_regularizer=l2)(h))
        return Model([s, c], layers.Dense(1, kernel_regularizer=l2)(h))
    def net_tcn_tft(L, F, blocks=2, filters=64, kernel=3, dropout=0.2, heads=4, ff=64, tblocks=2, dense=64):
        l2 = regularizers.l2(1e-4)
        i = layers.Input((L, F)); x = i
        for b in range(blocks):
            res = x
            for _ in range(2):
                x = layers.Dropout(dropout)(layers.Activation("relu")(
                    layers.Conv1D(filters, kernel, padding="causal", dilation_rate=2 ** b, kernel_regularizer=l2)(x)))
            if res.shape[-1] != filters: res = layers.Conv1D(filters, 1, padding="same", kernel_regularizer=l2)(res)
            x = layers.LayerNormalization(epsilon=1e-6)(layers.Add()([res, x]))
        x = PosEmb(L, filters)(x)
        for _ in range(tblocks):
            a = layers.Dropout(dropout)(layers.MultiHeadAttention(num_heads=heads, key_dim=filters)(x, x))
            a = layers.LayerNormalization(epsilon=1e-6)(x + a)
            f = layers.Dropout(dropout)(layers.Dense(filters, kernel_regularizer=l2)(layers.Dense(ff, activation="relu", kernel_regularizer=l2)(a)))
            x = layers.LayerNormalization(epsilon=1e-6)(a + f)
        x = layers.Lambda(lambda t: t[:, -1, :])(x)
        return Model(i, layers.Dense(1, kernel_regularizer=l2)(layers.Dense(dense, activation="relu", kernel_regularizer=l2)(x)))
    SEQ_NETS = {"CNN": net_cnn, "LSTM": net_lstm, "GRU": net_gru, "TCN": net_tcn, "TST": net_tst, "TCN_TFT": net_tcn_tft}
    COUNTRY_NETS = {"TST_Country", "GNN_TST", "GNN_TST_July"}
else:
    SEQ_NETS, COUNTRY_NETS = {}, set()
"""))

cells.append(md(r"""
## 4. Stage B — untuned benchmark on clean data with calendar-year lags; GNN+TST and TCN–TFT in both arms

Same models, settings, seeds and test keys as R1. Clean arm: every model (tabular rows and sequence windows built from
calendar-year lags). Raw arm (as published, row-shift lags, duplicates kept): only the three re-implemented networks, so that
Table VII can compare them with the July results; the other raw-arm predictions of R1 are reused.
"""))
cells.append(code(r"""
B_DIR = OUT / "B_benchmark" / "predictions"
B_MODELS = ["Persistence", "Drift"] + list(TABULAR) + (["DNN"] if tf is not None else []) + list(SEQ_NETS) + \
           (["TST_Country", "GNN_TST", "GNN_TST_July"] if tf is not None else [])
B_RAW_MODELS = [m for m in ["GNN_TST_July", "GNN_TST", "TCN_TFT"] if tf is not None]

def clean_frames(crop):
    tr, te = TRAIN[crop], TEST[crop]
    last = tr.groupby("country").year.transform("max")
    return tr[tr.year < last], tr[tr.year == last], tr, te

def seq_clean(rows, L=LOOKBACK):
    # steps t-L .. t-1, each [yield, rain, pesticides, temperature] of that calendar year
    steps = []
    for k in range(L, 0, -1):
        steps.append(np.stack([rows[f"lag{k}"].values, rows["rain"].values, rows[f"pest_l{k}"].values, rows[f"temp_l{k}"].values], 1))
    return np.stack(steps, 1).astype(float)

def seq_raw(crop, L=LOOKBACK):
    # as R1: windows over the previous L *rows* of the published table (duplicates kept)
    d = med_raw[med_raw.crop == crop].sort_values(["country", "year"], kind="mergesort").reset_index(drop=True)
    X, y, meta = [], [], []
    for ctry, g in d.groupby("country"):
        v = g[["yield", "rain", "pest", "temp"]].to_numpy(float); t = g["yield"].to_numpy(float); yr = g.year.to_numpy(int); rid = g.row_id.to_numpy()
        for i in range(L, len(g)):
            X.append(v[i - L:i]); y.append(t[i]); meta.append((ctry, int(yr[i]), int(rid[i])))
    X, y = np.array(X), np.array(y); meta = pd.DataFrame(meta, columns=["country", "year", "row_id"])
    te = set(zip(TEST[crop].country, TEST[crop].year)); tr = set(zip(TRAIN[crop].country, TRAIN[crop].year))
    k = list(zip(meta.country, meta.year)); m_te = np.array([x in te for x in k]); m_tr = np.array([x in tr for x in k])
    last = meta[m_tr].groupby("country").year.max(); m_va = m_tr & (meta.year.values == meta.country.map(last).values)
    return X, y, meta, m_tr & ~m_va, m_va, m_te

def build_country_net(model, L, F):
    if model == "TST_Country": return net_tst(L, F, len(MED))
    return net_gnn_tst(L, F, graph("complete" if model == "GNN_TST_July" else "knn"))

def b_path(arm, model, crop, seed): return B_DIR / arm / f"{model}_{slug(crop)}_s{seed}.csv"

def run_b(arm, model, crop, seed):
    p = b_path(arm, model, crop, seed); p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and not FORCE: return "cached"
    t0 = time.time()
    if arm == "clean":
        fit, val, train, te = clean_frames(crop)
        out = te[["country", "year"]].assign(y_true=te["yield"].values)
        if model in ("Persistence", "Drift"):
            yp = te.lag1.values if model == "Persistence" else (2 * te.lag1 - te.lag2).values
        elif model in TABULAR:
            yp = TABULAR[model](seed).fit(train[TAB_X].values, train["yield"].values).predict(te[TAB_X].values)
        elif model == "DNN":
            tf.keras.utils.set_random_seed(seed)
            sx, sy = StandardScaler().fit(fit[TAB_X]), StandardScaler().fit(fit[["yield"]])
            net = _fit(net_dnn(len(TAB_X)), sx.transform(fit[TAB_X]), sy.transform(fit[["yield"]]).ravel(),
                       sx.transform(val[TAB_X]), sy.transform(val[["yield"]]).ravel())
            yp = sy.inverse_transform(net.predict(sx.transform(te[TAB_X]), verbose=0)).ravel()
        else:
            tf.keras.utils.set_random_seed(seed)
            Xf, Xv, Xt = seq_clean(fit), seq_clean(val), seq_clean(te); F = Xf.shape[2]
            sx = StandardScaler().fit(Xf.reshape(-1, F)); tr_ = lambda X: sx.transform(X.reshape(-1, F)).reshape(X.shape)
            sy = StandardScaler().fit(fit[["yield"]]); yf, yv = sy.transform(fit[["yield"]]).ravel(), sy.transform(val[["yield"]]).ravel()
            if model in COUNTRY_NETS:
                cf, cv, ct = [d_.country.map(CID).values.reshape(-1, 1) for d_ in (fit, val, te)]
                net = _fit(build_country_net(model, LOOKBACK, F), [tr_(Xf), cf], yf, [tr_(Xv), cv], yv)
                yp = net.predict([tr_(Xt), ct], verbose=0)
            else:
                net = _fit(SEQ_NETS[model](LOOKBACK, F), tr_(Xf), yf, tr_(Xv), yv); yp = net.predict(tr_(Xt), verbose=0)
            yp = sy.inverse_transform(np.asarray(yp).reshape(-1, 1)).ravel(); tf.keras.backend.clear_session()
        out = out.assign(y_pred=yp)
    else:
        tf.keras.utils.set_random_seed(seed)
        X, y, meta, mtr, mva, mte = seq_raw(crop); F = X.shape[2]
        sx = StandardScaler().fit(X[mtr].reshape(-1, F)); sy = StandardScaler().fit(y[mtr].reshape(-1, 1))
        Xs = sx.transform(X.reshape(-1, F)).reshape(X.shape); ys = sy.transform(y.reshape(-1, 1)).ravel()
        if model in COUNTRY_NETS:
            cid = meta.country.map(CID).values.reshape(-1, 1)
            net = _fit(build_country_net(model, LOOKBACK, F), [Xs[mtr], cid[mtr]], ys[mtr], [Xs[mva], cid[mva]], ys[mva])
            yp = net.predict([Xs[mte], cid[mte]], verbose=0)
        else:
            net = _fit(SEQ_NETS[model](LOOKBACK, F), Xs[mtr], ys[mtr], Xs[mva], ys[mva]); yp = net.predict(Xs[mte], verbose=0)
        out = meta[mte].assign(y_true=y[mte], y_pred=sy.inverse_transform(np.asarray(yp).reshape(-1, 1)).ravel())
        tf.keras.backend.clear_session()
    out.insert(0, "crop", crop); out.insert(0, "model", model); atomic_csv(out, p)
    return f"{time.time() - t0:.0f}s"

def stage_B():
    jobs = [("clean", m, c, s) for c in CROPS for m in B_MODELS for s in (SEEDS[:1] if m in ("Persistence", "Drift") else SEEDS)]
    jobs += [("raw", m, c, s) for c in CROPS for m in B_RAW_MODELS for s in SEEDS]
    status("B", "untuned benchmark", 0, len(jobs))
    for i, (arm, m, c, s) in enumerate(jobs):
        if stop_requested(): log(f"[{'B'}] stop requested - leaving the stage"); return
        status(item=f"{arm} {m} {c} seed {s}")
        try: log(f"[B] {arm:5s} {c:12s} {m:16s} s{s}: {run_b(arm, m, c, s)}")
        except Exception as e:
            STATE["errors"].append(f"B {arm} {m} {c} s{s}: {e.__class__.__name__}: {e}"); log(traceback.format_exc())
        status(done=i + 1)
"""))

cells.append(md(r"""
## 5. Stage C — hyperparameter optimisation with calendar-year lags

Same design as R2 (Optuna TPE + median pruning; inner rolling-origin folds on the last three training years; objective =
pooled RMSE / RMSE of persistence; data choices tuned with the model; best configuration refitted on all training years with
three seeds and scored once on the test keys; split-conformal 90% intervals). Changes: calendar-year lags everywhere, a new
study file, and two more neural models (GNN_TST with the 3-nearest-neighbour graph — Mediterranean pool only, because the graph
covers those countries — and TCN_TFT).
"""))
cells.append(code(r"""
C_DIR = OUT / "C_hpo"
STORAGE = "sqlite:///" + (C_DIR / "studies" / "optuna_r3.db").as_posix()
POOLS = ["med_crop", "global_crop", "global_all"]
TREES = ["RandomForest", "ExtraTrees", "GradientBoosting", "AdaBoost", "SVR"] + (["XGBoost"] if xgb else []) + (["LightGBM"] if lgb else []) + ["PARC"]
NEURAL = (["DNN", "LSTM", "GRU", "TCN", "TST", "TCN_TFT", "GNN_TST"] if tf is not None else [])
BASE = ["Persistence", "Drift", "LinearTrend", "MeanGrowth"] + (["DampedETS", "Theta"] if sm else [])
SEQ_MODELS = {"LSTM", "GRU", "TCN", "TST", "TCN_TFT", "GNN_TST"}
EPOCHS_HPO = 3 if QUICK else 150

def pool_rows(pool, crop, before):
    if pool == "med_crop": d = TRAIN[crop]
    elif pool == "global_crop": d = full[full.crop == crop]
    else: d = full
    d = d[d.year < before]
    return d.dropna(subset=["temp_l1", "pest_l1"])

def val_rows(crop, v): return TRAIN[crop][TRAIN[crop].year == v]

def data_cfg(trial, name):
    cfg = dict(pool=trial.suggest_categorical("pool", ["med_crop"] if name == "GNN_TST" else POOLS),
               n_lags=trial.suggest_int("n_lags", 1, 3), covs=trial.suggest_categorical("covs", [True, False]))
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
    elif name == "PARC":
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
        if name == "TCN_TFT": hp.update(tcn_blocks=s.suggest_int("tcn_blocks", 1, 2), filters=s.suggest_categorical("filters", [32, 64]),
                                        kernel=s.suggest_int("kernel", 2, 3), heads=s.suggest_categorical("heads", [2, 4]),
                                        ff=s.suggest_categorical("ff", [32, 64]), tblocks=s.suggest_int("tblocks", 1, 2),
                                        dense=s.suggest_categorical("dense", [32, 64]))
        if name == "GNN_TST": hp.update(d_model=s.suggest_categorical("d_model", [32, 64]), heads=s.suggest_categorical("heads", [2, 4]),
                                        ff=s.suggest_categorical("ff", [64, 96, 128]), blocks=s.suggest_int("blocks", 1, 2),
                                        dense=s.suggest_categorical("dense", [32, 64]), gdim=s.suggest_categorical("gdim", [8, 16, 32]))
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
        h = dict(hp); dpt = h.pop("base_depth")
        try:    return AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=dpt), random_state=seed, **h)
        except TypeError: return AdaBoostRegressor(base_estimator=DecisionTreeRegressor(max_depth=dpt), random_state=seed, **h)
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

def target(cfg, rows): return rows["yield"].values.astype(float) if cfg["target"] == "level" else rows["r"].values

def build_hpo_net(name, hp, n_in, L=None):
    dr = hp["dropout"]
    if name == "DNN":
        net = Sequential([layers.Input((n_in,))])
        for i in range(hp["layers"]): net.add(layers.Dense(max(8, hp["units"] // (2 ** i)), activation="relu")); net.add(layers.Dropout(dr))
        net.add(layers.Dense(1)); return net
    if name == "TCN_TFT":
        return net_tcn_tft(L, n_in, blocks=hp["tcn_blocks"], filters=hp["filters"], kernel=hp["kernel"], dropout=dr, heads=hp["heads"],
                           ff=hp["ff"], tblocks=hp["tblocks"], dense=hp["dense"])
    if name == "GNN_TST":
        return net_gnn_tst(L, n_in, graph("knn"), d_model=hp["d_model"], heads=hp["heads"], ff=hp["ff"], blocks=hp["blocks"],
                           dropout=dr, dense=hp["dense"], gdim=hp["gdim"])
    i = layers.Input((L, n_in)); x = i
    if name in ("LSTM", "GRU"):
        R = layers.LSTM if name == "LSTM" else layers.GRU
        for k in range(hp["layers"]): x = R(hp["units"], return_sequences=(k < hp["layers"] - 1))(x); x = layers.Dropout(dr)(x)
    elif name == "TCN":
        for lev in range(hp["levels"]):
            h = layers.Dropout(dr)(layers.Conv1D(hp["filters"], hp["kernel"], padding="causal", dilation_rate=2 ** lev, activation="relu")(x))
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
    L = cfg["lookback"]; steps = []
    for k in range(L, 0, -1):
        f = [rows[f"ly{k}"].values]
        if cfg["covs"]: f += [rows[f"temp_l{k}"].values, np.log1p(rows[f"pest_l{k}"].values), rows["rain"].values]
        steps.append(np.stack(f, axis=1))
    return np.nan_to_num(np.stack(steps, axis=1).astype(float), nan=0.0)

def fit_predict(name, cfg, hp, fit, rows, seed):
    if name in NEURAL:
        tf.keras.utils.set_random_seed(seed)
        if name in SEQ_MODELS:
            Xf, Xr = seq_tensor(cfg, fit), seq_tensor(cfg, rows); F = Xf.shape[2]
            sx = StandardScaler().fit(Xf.reshape(-1, F)); tr_ = lambda X: sx.transform(X.reshape(-1, F)).reshape(X.shape)
            Xf, Xr = tr_(Xf), tr_(Xr)
        else:
            cols = features(cfg); sx = StandardScaler().fit(fit[cols].values)
            Xf, Xr = sx.transform(fit[cols].values), sx.transform(rows[cols].values)
        yf = fit["ly"].values if cfg["target"] == "level" else fit["r"].values
        sy = StandardScaler().fit(yf.reshape(-1, 1)); ys = sy.transform(yf.reshape(-1, 1)).ravel()
        es = (fit.year == fit.year.max()).values
        if es.sum() < 5 or es.all(): es = np.zeros(len(fit), bool); es[-max(5, len(fit) // 10):] = True
        net = build_hpo_net(name, hp, Xf.shape[-1], cfg.get("lookback"))
        if name == "GNN_TST":
            cf, cr = fit.country.map(CID).values.reshape(-1, 1), rows.country.map(CID).values.reshape(-1, 1)
            trX, vaX, prX = [Xf[~es], cf[~es]], [Xf[es], cf[es]], [Xr, cr]
        else:
            trX, vaX, prX = Xf[~es], Xf[es], Xr
        net.compile(optimizer=tf.keras.optimizers.Adam(hp["lr"]), loss="mse")
        net.fit(trX, ys[~es], validation_data=(vaX, ys[es]), epochs=EPOCHS_HPO, batch_size=hp["batch"], verbose=0,
                callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)])
        p = sy.inverse_transform(net.predict(prX, verbose=0)).ravel(); tf.keras.backend.clear_session()
        return np.exp(p) if cfg["target"] == "level" else to_yield(cfg, p, rows)
    cols = features(cfg)
    m = make_model(name, hp, seed).fit(fit[cols].values, target(cfg, fit))
    return to_yield(cfg, m.predict(rows[cols].values), rows)

SERIES = {k: g.set_index("year")["yield"].astype(float) for k, g in panel.groupby(["country", "crop"])}
def hist(row):
    s = SERIES[(row.country, row.crop)]; return s[s.index < row.year]
def lin_trend(h, w):
    h = h if w == 0 else h.iloc[-w:]
    if len(h) < 3: return h.iloc[-1]
    b = np.polyfit(h.index.values.astype(float), np.log(h.values), 1)
    return float(np.exp(np.polyval(b, h.index.values[-1] + 1)))
def damped_ets(h):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    if len(h) < 6: return h.iloc[-1]
    try: return float(np.exp(ExponentialSmoothing(np.log(h.values), trend="add", damped_trend=True).fit().forecast(1)[0]))
    except Exception: return h.iloc[-1]
def theta(h):
    from statsmodels.tsa.forecasting.theta import ThetaModel
    if len(h) < 6: return h.iloc[-1]
    try: return float(np.exp(np.asarray(ThetaModel(np.log(h.values), period=1, deseasonalize=False).fit().forecast(1))[0]))
    except Exception: return h.iloc[-1]
def baseline_predict(name, rows, w=5):
    if name == "Persistence": return rows.lag1.values.astype(float)
    if name == "Drift":       return (2 * rows.lag1 - rows.lag2).values.astype(float)
    if name == "MeanGrowth":  return (rows.lag1 * np.exp(rows.trend_cc)).values
    f = {"LinearTrend": lambda h: lin_trend(h, w), "DampedETS": damped_ets, "Theta": theta}[name]
    return np.array([f(hist(r)) for r in rows.itertuples()])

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

def bp_file(name, crop): return C_DIR / "best_params" / f"{name}_{slug(crop)}.json"
def c_pred(name, crop, seed): return C_DIR / "predictions" / f"{name}_{slug(crop)}_s{seed}.csv"

def tune(name, crop):
    n = N_TRIALS_NN if name in NEURAL else N_TRIALS
    study = optuna.create_study(study_name=f"{name}__{crop}", storage=STORAGE, load_if_exists=True, direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=17, multivariate=True, group=True),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    done = sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for t in study.trials)
    beat = lambda st, t: status(item=f"tuning {name} {crop}: trial {len(st.trials)}/{n}")     # heartbeat for the monitor
    if n - done > 0: study.optimize(objective(name, crop), n_trials=n - done, catch=(Exception,), gc_after_trial=True, callbacks=[beat])
    ok = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not ok: raise RuntimeError("no completed trial")
    json.dump(dict(model=name, crop=crop, inner_ratio=study.best_value, n_trials=len(study.trials), params=study.best_params),
              open(bp_file(name, crop), "w"), indent=1)
    return study.best_value

def save_pred(path, rows, p, q=np.nan):
    atomic_csv(rows[["country", "year"]].assign(y_true=rows["yield"].values, y_pred=p, persistence=rows.lag1.values,
                                                lo=p * np.exp(-q), hi=p * np.exp(q)), path)

def conformal_q(name, crop, cfg, hp, alpha=0.10):
    res = []
    for v in inner_folds(crop):
        fit, val = pool_rows(cfg["pool"], crop, v), val_rows(crop, v)
        if len(val) == 0: continue
        p = fit_predict(name, cfg, hp, fit, val, SEEDS[0]); res += list(np.abs(np.log(val["yield"].values / np.clip(p, 1, None))))
    res = np.sort(res); n = len(res)
    return float(res[min(n - 1, int(np.ceil((n + 1) * (1 - alpha))) - 1)]) if n else np.nan

def best_cfg(name, crop):
    bp = json.load(open(bp_file(name, crop)))["params"]
    return suggest(optuna.trial.FixedTrial(bp), name)

def final_fit(name, crop):
    if all(c_pred(name, crop, s).exists() for s in SEEDS) and not FORCE: return "cached"
    cfg, hp = best_cfg(name, crop); q = conformal_q(name, crop, cfg, hp)
    fit = pool_rows(cfg["pool"], crop, T0[crop])
    for s in SEEDS: save_pred(c_pred(name, crop, s), TEST[crop], fit_predict(name, cfg, hp, fit, TEST[crop], s), q)
    return "done"

def tune_window(crop):
    best = None
    for w in (3, 5, 8, 10, 0):
        sse_m = sse_p = 0.0
        for v in inner_folds(crop):
            val = val_rows(crop, v); p = baseline_predict("LinearTrend", val, w)
            sse_m += ((p - val["yield"].values) ** 2).sum(); sse_p += ((val.lag1.values - val["yield"].values) ** 2).sum()
        r = math.sqrt(sse_m / sse_p)
        if best is None or r < best[1]: best = (w, r)
    json.dump(dict(model="LinearTrend", crop=crop, inner_ratio=best[1], params={"window": best[0]}), open(bp_file("LinearTrend", crop), "w"), indent=1)
    return best[0]

def stage_C():
    if optuna is None: STATE["errors"].append("C skipped: optuna missing"); return
    jobs = [("base", c, None) for c in CROPS] + [("tune", c, m) for m in TREES + NEURAL for c in CROPS]
    status("C", "hyperparameter optimisation", 0, len(jobs))
    for i, (kind, crop, name) in enumerate(jobs):
        if stop_requested(): log(f"[{'C'}] stop requested - leaving the stage"); return
        status(item=f"{kind} {name or 'baselines'} {crop}")
        try:
            if kind == "base":
                w = tune_window(crop)
                for b in BASE:
                    p = baseline_predict(b, TEST[crop], w)
                    for s in SEEDS: save_pred(c_pred(b, crop, s), TEST[crop], p)
                log(f"[C] baselines {crop}: LinearTrend window {w or 'all'}")
            else:
                t0 = time.time(); r = tune(name, crop); msg = final_fit(name, crop)
                log(f"[C] {name:16s} {crop:12s}: inner ratio {r:.3f}, final {msg} ({time.time() - t0:.0f}s)")
        except Exception as e:
            STATE["errors"].append(f"C {name} {crop}: {e.__class__.__name__}: {e}"); log(traceback.format_exc())
        status(done=i + 1)
"""))

cells.append(md(r"""
## 6. Stage D — rolling-origin evaluation (one-year-ahead origins 2007–2013)

For each origin year v, every model is fitted on the years before v and forecasts year v for every Mediterranean country with
complete lags. No test year is ever seen in fitting. Models: the six baselines; the R1 models with their fixed settings (trees,
SVR, XGBoost; DNN, LSTM and TCN with seed 17 only, to keep the run time down); and the tuned configurations of stage C for the
non-neural models and PARC, with their hyperparameters held fixed. The tuned settings were chosen on inner folds 2008–2010,
so the report also gives the result over the origins that were never used for tuning (2007, 2011–2013).
"""))
cells.append(code(r"""
D_DIR = OUT / "D_rolling" / "predictions"
ORIGINS = list(range(2007, 2014))
D_UNTUNED = [m for m in ["RandomForest", "ExtraTrees", "GradientBoosting", "AdaBoost", "SVR", "XGBoost"] if m in TABULAR]
D_UNTUNED_NN = [m for m in ["DNN", "LSTM", "TCN"] if tf is not None]
D_TUNED = [m for m in ["RandomForest", "ExtraTrees", "GradientBoosting", "AdaBoost", "SVR", "XGBoost", "LightGBM", "PARC"] if m in TREES]

def med_rows(crop): return panel[(panel.crop == crop) & panel.med].dropna(subset=REQ + ["temp_l1", "pest_l1"])

def d_predict(model, crop, v, seeds):
    M = med_rows(crop); fit, ev = M[M.year < v], M[M.year == v]
    if len(ev) == 0: return None
    if model.startswith("tuned_"):
        name = model[6:]; cfg, hp = best_cfg(name, crop); pool = pool_rows(cfg["pool"], crop, v) if cfg["pool"] != "med_crop" else fit
        P = np.mean([fit_predict(name, cfg, hp, pool, ev, s) for s in seeds], axis=0)
    elif model in BASE:
        w = json.load(open(bp_file("LinearTrend", crop)))["params"]["window"] if bp_file("LinearTrend", crop).exists() else 5
        P = baseline_predict(model, ev, w)
    elif model in TABULAR:
        P = np.mean([TABULAR[model](s).fit(fit[TAB_X].values, fit["yield"].values).predict(ev[TAB_X].values) for s in seeds], axis=0)
    else:
        last = fit.groupby("country").year.transform("max"); f_, va = fit[fit.year < last], fit[fit.year == last]
        preds = []
        for s in seeds:
            tf.keras.utils.set_random_seed(s)
            if model == "DNN":
                sx, sy = StandardScaler().fit(f_[TAB_X]), StandardScaler().fit(f_[["yield"]])
                net = _fit(net_dnn(len(TAB_X)), sx.transform(f_[TAB_X]), sy.transform(f_[["yield"]]).ravel(), sx.transform(va[TAB_X]), sy.transform(va[["yield"]]).ravel())
                preds.append(sy.inverse_transform(net.predict(sx.transform(ev[TAB_X]), verbose=0)).ravel())
            else:
                Xf, Xv, Xe = seq_clean(f_), seq_clean(va), seq_clean(ev); F = Xf.shape[2]
                sx = StandardScaler().fit(Xf.reshape(-1, F)); tr_ = lambda X: sx.transform(X.reshape(-1, F)).reshape(X.shape)
                sy = StandardScaler().fit(f_[["yield"]])
                net = _fit(SEQ_NETS[model](LOOKBACK, F), tr_(Xf), sy.transform(f_[["yield"]]).ravel(), tr_(Xv), sy.transform(va[["yield"]]).ravel())
                preds.append(sy.inverse_transform(net.predict(tr_(Xe), verbose=0).reshape(-1, 1)).ravel())
            tf.keras.backend.clear_session()
        P = np.mean(preds, axis=0)
    return ev[["country", "year"]].assign(origin=v, y_true=ev["yield"].values, y_pred=P, persistence=ev.lag1.values)

def stage_D():
    models = BASE + D_UNTUNED + D_UNTUNED_NN + [f"tuned_{m}" for m in D_TUNED]
    jobs = [(m, c) for c in CROPS for m in models]
    status("D", "rolling origin", 0, len(jobs))
    for i, (m, c) in enumerate(jobs):
        if stop_requested(): log(f"[{'D'}] stop requested - leaving the stage"); return
        p = D_DIR / f"{m}_{slug(c)}.csv"; status(item=f"{m} {c}")
        if p.exists() and not FORCE: status(done=i + 1); continue
        try:
            if m.startswith("tuned_") and not bp_file(m[6:], c).exists(): raise RuntimeError("no stage-C best parameters yet")
            seeds = SEEDS[:1] if m in D_UNTUNED_NN else SEEDS
            t0 = time.time(); parts = [d_predict(m, c, v, seeds) for v in ORIGINS]
            atomic_csv(pd.concat([x for x in parts if x is not None]).assign(model=m, crop=c), p)
            log(f"[D] {m:22s} {c:12s}: {time.time() - t0:.0f}s")
        except Exception as e:
            STATE["errors"].append(f"D {m} {c}: {e.__class__.__name__}: {e}"); log(traceback.format_exc())
        status(done=i + 1)
"""))

cells.append(md(r"""
## 7. Stage E — report

* **Point estimates** come from the seed-averaged predictions (not from bootstrap means, which caused the mismatch between the
  v2 text and Table VI). The mean of the three per-seed R² values is reported beside it.
* **Two intervals** for the gain in R² over persistence and the RMSE ratio: resampling test country-years (as before) and
  resampling **whole countries** with all their test years (cluster bootstrap), 2,000 resamples each, percentile intervals.
* Tables go to `12_r3_outputs/E_report/`, a short summary of every review item to `ANSWERS.md`.
"""))
cells.append(code(r"""
E_DIR = OUT / "E_report"
def r2(y, p):
    ss = ((y - y.mean()) ** 2).sum(); return 1 - ((p - y) ** 2).sum() / ss if ss > 0 else np.nan

def boot(df, B=None, seed=0):
    # df: country, y, p, pe  ->  point gain/ratio and key-level + country-level percentile intervals
    B = B or B_BOOT; y, p, pe = df.y.values.astype(float), df.p.values.astype(float), df.pe.values.astype(float)
    out = dict(n=len(df), countries=df.country.nunique(), R2=r2(y, p), R2_persistence=r2(y, pe), gain=r2(y, p) - r2(y, pe),
               ratio=float(np.sqrt(((p - y) ** 2).mean() / ((pe - y) ** 2).mean())), MAPE=float(100 * np.mean(np.abs(p - y) / y)))
    rng = np.random.default_rng(seed)
    units = {"key": [np.array([i]) for i in range(len(df))], "country": list(df.groupby("country").indices.values())}
    for lab, U in units.items():
        g, rt = [], []
        for _ in range(B):
            idx = np.concatenate([U[j] for j in rng.integers(0, len(U), len(U))])
            yy, pp, ee = y[idx], p[idx], pe[idx]
            if ((ee - yy) ** 2).sum() == 0: continue
            g.append(r2(yy, pp) - r2(yy, ee)); rt.append(np.sqrt(((pp - yy) ** 2).mean() / ((ee - yy) ** 2).mean()))
        out[f"gain_lo_{lab}"], out[f"gain_hi_{lab}"] = np.nanpercentile(g, 2.5), np.nanpercentile(g, 97.5)
        out[f"ratio_lo_{lab}"], out[f"ratio_hi_{lab}"] = np.nanpercentile(rt, 2.5), np.nanpercentile(rt, 97.5)
        out[f"gain_bootmean_{lab}"] = float(np.nanmean(g))
    return out

def read_preds(folder, pattern="*.csv"):
    P = []
    for f in sorted(Path(folder).glob(pattern)):
        stem = f.stem
        if "_s" not in stem: continue
        rest, seed = stem.rsplit("_s", 1)
        crop = next((c for c in CROPS if rest.endswith(slug(c))), None)
        if crop is None or not seed.isdigit(): continue
        d = pd.read_csv(f); d["model"] = rest[: -len(slug(crop)) - 1]; d["crop"] = crop; d["seed"] = int(seed); P.append(d)
    return pd.concat(P, ignore_index=True) if P else pd.DataFrame()

def key_level(P):
    # raw arm: mean over the copies of a country-year, per seed
    return P.groupby(["crop", "model", "seed", "country", "year"], as_index=False).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))

def table_from(P, pers_source=None):
    rows = []
    if P.empty: return pd.DataFrame()
    seedR2 = P.groupby(["crop", "model", "seed"]).apply(lambda g: r2(g.y_true.values, g.y_pred.values)).groupby(["crop", "model"]).mean()
    A = P.groupby(["crop", "model", "country", "year"], as_index=False).agg(y=("y_true", "first"), p=("y_pred", "mean"))
    for crop in A.crop.unique():
        src = pers_source if pers_source is not None else A
        pe = src[(src.crop == crop) & (src.model == "Persistence")].set_index(["country", "year"]).p
        for model, g in A[A.crop == crop].groupby("model"):
            g = g.set_index(["country", "year"]).join(pe.rename("pe"), how="inner").reset_index()
            if len(g) == 0: continue
            o = boot(g); o.update(crop=crop, model=model, R2_mean_of_seeds=seedR2.get((crop, model), np.nan)); rows.append(o)
    T = pd.DataFrame(rows)
    first = ["crop", "model", "n", "countries", "R2", "R2_mean_of_seeds", "R2_persistence", "gain", "gain_lo_key", "gain_hi_key",
             "gain_lo_country", "gain_hi_country", "ratio", "ratio_lo_key", "ratio_hi_key", "ratio_lo_country", "ratio_hi_country", "MAPE"]
    return T[first + [c for c in T.columns if c not in first]].sort_values(["crop", "ratio"])

def stage_E():
    status("E", "report", 0, 4); ANS = {}
    A = json.load(open(OUT / "A_audit" / "audit_r3.json")) if (OUT / "A_audit" / "audit_r3.json").exists() else {}
    if A:
        ANS["#7 / audit"] = (f"{A['rows']} rows, {A['unique_keys']} keys, {A['extra_copies']} extra copies (max {A['max_copies']} for {A['max_copies_key']}); "
                             f"drop_duplicates removes {A['exact_duplicate_rows_removed_by_drop_duplicates']} rows. Missing years 1990-2013: {A['years_missing_1990_2013']}. "
                             f"temp.csv: years {A.get('temp_csv_years')}, {A.get('temp_csv_country_years_gt1_1990_2013')} country-years with >1 record in 1990-2013 "
                             f"(max {A.get('temp_csv_max_records_1990_2013')}), {A.get('temp_csv_country_years_gt1_all')} over the full span. "
                             f"Series gaps: {A['series_gaps_2004_after_2002']} series jump 2002->2004; other gaps: {len(A['series_gaps_other'])}.")
    V = OUT / "A_audit" / "volatility_by_period.csv"
    if V.exists():
        v = pd.read_csv(V); ANS["limitation / volatility"] = "; ".join(f"{r.crop} {r.period}: {r.mean_abs_pct_change:.1f}%" for r in v.itertuples())
    status(done=1)
    # ---- B: untuned benchmark with calendar-year lags
    PB = read_preds(B_DIR / "clean")
    if not PB.empty:
        TB = table_from(PB); TB.to_csv(E_DIR / "B_clean_calendar_lags.csv", index=False)
        old = read_preds(ROOT / "08_rerun_outputs" / "predictions" / "clean" / "forward")
        if not old.empty:
            TO = table_from(old)[["crop", "model", "R2", "ratio"]].rename(columns={"R2": "R2_rowshift_R1", "ratio": "ratio_rowshift_R1"})
            TB = TB.merge(TO, on=["crop", "model"], how="left"); TB["R2_change_calendar_minus_rowshift"] = TB.R2 - TB.R2_rowshift_R1
            TB.to_csv(E_DIR / "B_clean_calendar_lags.csv", index=False)
        d = TB.R2_change_calendar_minus_rowshift.abs() if "R2_change_calendar_minus_rowshift" in TB else pd.Series(dtype=float)
        ANS["#8 lags"] = (f"Clean arm rerun with calendar-year lags. Largest change in R2 vs the row-shift R1 run: {d.max():.3f}. "
                          "Models whose country-level 95% interval for the R2 gain excludes 0 (better than persistence): "
                          + (", ".join(f"{r.model} ({r.crop})" for r in TB[(TB.gain_lo_country > 0)].itertuples()) or "none") + ".")
        ANS["#9 cluster bootstrap"] = "Key-level vs country-level intervals in E_report/B_clean_calendar_lags.csv (gain_lo/hi_key vs _country)."
        best = TB[TB.model != "Persistence"].sort_values("gain", ascending=False).groupby("crop").head(2)
        ANS["#10 point gains"] = "; ".join(f"{r.crop} {r.model}: point {r.gain:+.3f} (bootstrap mean {r.gain_bootmean_key:+.3f}), R2 {r.R2:.3f} / mean of seeds {r.R2_mean_of_seeds:.3f}" for r in best.itertuples())
        st = TB[TB.model == "StackedEnsemble"]
        if len(st): ANS["#10 stacked"] = "; ".join(f"{r.crop}: gain {r.gain:+.3f} (seed-averaged predictions); R2 mean of seeds {r.R2_mean_of_seeds:.3f} vs persistence {r.R2_persistence:.3f}" for r in st.itertuples())
    PR = read_preds(B_DIR / "raw")
    if not PR.empty:
        TR = table_from(key_level(PR), pers_source=(PB.groupby(["crop", "model", "country", "year"], as_index=False)
                                                    .agg(y=("y_true", "first"), p=("y_pred", "mean")) if not PB.empty else None))
        TR.to_csv(E_DIR / "B_raw_reimplemented.csv", index=False)
        jl = ROOT / "04_results" / "master_model_comparison_GITHUB_jul2026.csv"
        if jl.exists():
            J = pd.read_csv(jl); ANS["#14 july table models"] = ", ".join(sorted(J.Architecture.astype(str).unique()))
        ANS["#14 re-implemented (raw arm, key level)"] = "; ".join(f"{r.model} {r.crop}: R2 {r.R2:.3f}" for r in TR.itertuples())
    status(done=2)
    # ---- C: tuned
    PC = read_preds(C_DIR / "predictions")
    if not PC.empty:
        TC = table_from(PC)
        inner = {}
        for f in (C_DIR / "best_params").glob("*.json"):
            j = json.load(open(f)); inner[(j["crop"], j["model"])] = (j["inner_ratio"], json.dumps(j["params"]))
        TC["inner_ratio"] = [inner.get((r.crop, r.model), (np.nan, ""))[0] for r in TC.itertuples()]
        TC["best_params"] = [inner.get((r.crop, r.model), (np.nan, ""))[1] for r in TC.itertuples()]
        cov = PC.groupby(["crop", "model"]).apply(lambda g: np.mean((g.y_true >= g.lo) & (g.y_true <= g.hi)) if g.lo.notna().all() else np.nan)
        TC["conformal90_coverage"] = [cov.get((r.crop, r.model), np.nan) for r in TC.itertuples()]
        if not PB.empty:
            ut = TB.set_index(["crop", "model"]).ratio; TC["untuned_ratio"] = [ut.get((r.crop, r.model), np.nan) for r in TC.itertuples()]
        TC.to_csv(E_DIR / "C_tuned.csv", index=False)
        ANS["tuning"] = "Better than persistence (country-level ratio interval below 1): " + (
            ", ".join(f"{r.model} ({r.crop}, ratio {r.ratio:.2f} [{r.ratio_lo_country:.2f}, {r.ratio_hi_country:.2f}])" for r in TC[TC.ratio_hi_country < 1].itertuples()) or "none")
    status(done=3)
    # ---- D: rolling origin
    files = sorted(D_DIR.glob("*.csv"))
    if files:
        PD_ = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        rows = []
        for (crop, model), g in PD_.groupby(["crop", "model"]):
            g = g.rename(columns={"y_true": "y", "y_pred": "p", "persistence": "pe"})
            for subset, sel in {"all origins": g.origin.isin(ORIGINS), "not used in tuning (2007, 2011-13)": ~g.origin.isin([2008, 2009, 2010])}.items():
                o = boot(g[sel].reset_index(drop=True)); o.update(crop=crop, model=model, origins=subset); rows.append(o)
        TD = pd.DataFrame(rows).sort_values(["origins", "crop", "ratio"]); TD.to_csv(E_DIR / "D_rolling_origin.csv", index=False)
        per = PD_.groupby(["crop", "model", "origin"]).apply(lambda g: np.sqrt(((g.y_pred - g.y_true) ** 2).mean() / ((g.persistence - g.y_true) ** 2).mean()))
        per.unstack("origin").to_csv(E_DIR / "D_ratio_by_origin.csv")
        allo = TD[TD.origins == "all origins"]
        ANS["#11 rolling origin"] = "Ratio < 1 with country-level interval below 1 over origins 2007-2013: " + (
            ", ".join(f"{r.model} ({r.crop}, {r.ratio:.2f} [{r.ratio_lo_country:.2f}, {r.ratio_hi_country:.2f}])" for r in allo[allo.ratio_hi_country < 1].itertuples()) or "none")
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=False)
            for ax, crop in zip(axes, CROPS):
                w = allo[allo.crop == crop].sort_values("ratio", ascending=False); yy = np.arange(len(w))
                ax.errorbar(w.ratio, yy, xerr=[w.ratio - w.ratio_lo_country, w.ratio_hi_country - w.ratio], fmt="o", ms=4, color="#b71c1c")
                ax.axvline(1, ls="--", c="k", lw=0.8); ax.set_yticks(yy); ax.set_yticklabels(w.model, fontsize=7); ax.set_title(crop)
                ax.set_xlabel("RMSE / RMSE of persistence, origins 2007-2013")
            fig.tight_layout(); fig.savefig(E_DIR / "D_rolling_origin.png", dpi=200)
        except Exception as e: log("figure skipped:", e)
    status(done=4)
    lines = ["# Paper 2 R3 - answers to the review items", "", f"generated {time.strftime('%Y-%m-%d %H:%M')}", ""]
    for k, v in ANS.items(): lines += [f"**{k}** {v}", ""]
    if STATE["notes"]: lines += ["## Notes", ""] + [f"- {e}" for e in STATE["notes"]] + [""]
    if STATE["errors"]: lines += ["## Errors", ""] + [f"- {e}" for e in STATE["errors"]]
    (OUT / "ANSWERS.md").write_text("\n".join(lines), encoding="utf-8")
    log("\n".join(lines))
"""))

cells.append(md("## 8. Run the requested stages (each stage resumes; the report is rebuilt after every stage)"))
cells.append(code(r"""
def report_safe():
    try: stage_E()
    except Exception as e: STATE["errors"].append(f"E: {e.__class__.__name__}: {e}"); log(traceback.format_exc())

RUNNERS = {"A": stage_A, "B": stage_B, "C": stage_C, "D": stage_D}
for st in [s for s in "ABCD" if s in STAGES]:
    if stop_requested(): break
    t0 = time.time(); log(f"===== stage {st} =====")
    try: RUNNERS[st]()
    except Exception as e: STATE["errors"].append(f"stage {st}: {e.__class__.__name__}: {e}"); log(traceback.format_exc())
    log(f"===== stage {st} finished in {(time.time() - t0) / 60:.1f} min =====")
    report_safe()
if "E" in STAGES and not [s for s in "ABCD" if s in STAGES]: report_safe()
if stop_requested():
    status("stopped", "stopped on request - start the bat and choose 2 to continue")
    raise RuntimeError("stopped on request (stop.txt); finished work is kept")
status("finished", "all requested stages done")
ENV["finished"] = time.strftime("%Y-%m-%d %H:%M"); json.dump(ENV, open(OUT / "run_manifest.json", "w"), indent=1)
if set("ABCD") <= set(STAGES): (OUT / "_status" / "finished.txt").write_text(time.strftime("%Y-%m-%d %H:%M") + "\n")
log("FINISHED. Errors: " + (str(len(STATE["errors"])) if STATE["errors"] else "none"))
"""))

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]: c["id"] = uuid.uuid4().hex[:8]
json.dump(nb, open("/home/claude/p2/Paper2_R3_revision.ipynb", "w"), indent=1)
print("written", len(cells), "cells")
