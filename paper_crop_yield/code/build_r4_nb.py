"""Builds Paper1_R4_tuning_methods.ipynb: do the tuning methods used in the yield literature find a model that beats
persistence (or damped trend) on the Mediterranean test keys?

Stages
  A  tune 7 models x 3 crops with 9 search methods (same space, same budget, same folds, same objective)   ~1-1.5 days
  L  long budget: TPE, GP-BO, DE, CMA-ES to 300 evaluations for the best model per crop, test score at 30..300   ~0.5 day
  B  rolling origin 2007-2013 for the best model of every method (selected on inner validation)         ~2-4 h
  C  report: every method x model vs persistence and vs damped trend, both bootstrap levels, SUMMARY.md
"""
import json, uuid

def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}
cells = []

cells.append(md(r"""
# Paper 1 (crop yield) — R4: do other tuning methods beat persistence?

Run with `run_paper1_r4.bat` (same folder). Output: `13_r4_outputs/` (`13_r4_outputs_QUICK/` for the quick test).
Everything resumes: finished evaluations, Optuna studies and prediction files are kept.

**Question.** The yield literature tunes with grid search, random search, Gaussian-process Bayesian optimisation, TPE
(Optuna), Hyperband-style successive halving, genetic algorithms, particle swarm, differential evolution and CMA-ES, and finds
no consistent winner. None of those studies compares the tuned model with persistence. Here every method gets the **same**
models, search space, data choices, inner folds, objective and budget, so only the search method changes.

| Item | Setting (identical for all methods) |
|---|---|
| Data | clean table, calendar-year lags (as in R3), Mediterranean test keys 2011–2013 |
| Models | RandomForest, ExtraTrees, GradientBoosting, XGBoost, LightGBM, SVR, PARC |
| Space | the R3 search space (model hyperparameters + lags, covariates, level/growth target with λ, training pool) |
| Inner folds | fit on years before v, predict v, for v = T0−3, T0−2, T0−1 (2008–2010) |
| Objective | pooled RMSE / RMSE of persistence over the three folds |
| Budget | 60 evaluations (grid: 48 points; successive halving: 180 fold-fits, the cost of 60 evaluations) |
| Final model | best inner configuration refitted on all training years, 3 seeds, scored once on the test keys |
| Long budget (stage L) | TPE, GP-BO, DE and CMA-ES continue to 300 evaluations for the model with the lowest inner ratio per crop; the best configuration after 30, 60, 100, 150, 200 and 300 evaluations is scored on the test keys |

| Method | Implementation |
|---|---|
| Grid | fixed grid of 48 points per model (6 data settings × 8 model settings) |
| Random | Optuna `RandomSampler` |
| TPE | Optuna `TPESampler(multivariate=True)`, no pruning |
| GP-BO | Gaussian-process Bayesian optimisation: Matérn-5/2 kernel, expected improvement, 10 Latin-hypercube start points (scikit-learn GP) |
| Hyperband | random sampling + Optuna `HyperbandPruner` over the three folds, same compute as 60 evaluations |
| GA | genetic algorithm: Optuna `NSGAIISampler` with one objective, population 10 |
| PSO | particle swarm, 10 particles × 6 iterations (w 0.7, c1 = c2 = 1.5) |
| DE | differential evolution DE/rand/1/bin, population 10, F 0.8, CR 0.9 |
| CMA-ES | `cmaes.CMA` on the unit cube, population 10 |

GP-BO, PSO, DE and CMA-ES search a unit cube: every hyperparameter is a coordinate in [0, 1] that is mapped to its range
(log scale where the space is log) or to a category. **Why 60 and 300.** 60 is the budget of the main tuning (R2/R3) and is at or above the budgets in yield papers (10, 16, 30 and 50). In R3, 18 of the 24 tree/kernel/PARC searches found their best configuration after trial 40, so 60 has not converged; stage L checks whether five times more search changes the comparison with persistence. The report also reads the R3 results (untuned defaults and TPE with
median pruning) when `12_r3_outputs` is present.
"""))

cells.append(md("## 0. Setup, status file and log"))
cells.append(code(r"""
import os, sys, json, time, math, platform, warnings, traceback, hashlib, itertools
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

STAGES  = [s.strip().upper() for s in os.environ.get("P2R4_STAGES", "A,L,B,C").split(",") if s.strip()]
QUICK   = os.environ.get("P2R4_QUICK", "0") == "1"
FORCE   = os.environ.get("P2R4_FORCE", "0") == "1"
SEEDS   = [int(s) for s in os.environ.get("P2R4_SEEDS", "17,42,1337").split(",")]
N_EVAL  = int(os.environ.get("P2R4_EVALS", "60"))
ALL_METHODS = ["Grid", "Random", "TPE", "GP-BO", "Hyperband", "GA", "PSO", "DE", "CMA-ES"]
METHODS = [m.strip() for m in os.environ.get("P2R4_METHODS", ",".join(ALL_METHODS)).split(",") if m.strip()]
L_EVALS = int(os.environ.get("P2R4_LONG", "300"))
L_METHODS = ["TPE", "GP-BO", "DE", "CMA-ES"]
CHECKPOINTS = [30, 60, 100, 150, 200, 300]
B_BOOT = 2000
if QUICK: SEEDS, N_EVAL, L_EVALS, CHECKPOINTS, B_BOOT = SEEDS[:1], 6, 12, [3, 6, 12], 200
CHECKPOINTS = [k for k in CHECKPOINTS if k <= L_EVALS]

if os.name == "nt":   # keep Windows awake while the notebook runs
    try:
        import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception as e: print("could not block sleep:", e)
ATTEMPT = os.environ.get("P2R4_ATTEMPT", "1")

here = Path.cwd()
ROOT = next((p for p in [here, *here.parents] if (p / "01_data" / "yield_df.csv").exists()), None)
if ROOT is None and os.environ.get("P2_ROOT"): ROOT = Path(os.environ["P2_ROOT"])
assert ROOT is not None and (ROOT / "01_data" / "yield_df.csv").exists(), "Run from inside the yield project folder (or set P2_ROOT)"
DATA = ROOT / "01_data"
OUT = ROOT / ("13_r4_outputs_QUICK" if QUICK else "13_r4_outputs")
R3 = ROOT / "12_r3_outputs"
for sub in ["A_tuning/evals", "A_tuning/best", "A_tuning/predictions/_baselines", "A_tuning/studies", "L_budget/predictions", "L_budget/best", "B_rolling", "C_report", "logs", "_status"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)

LOG = OUT / "logs" / time.strftime("run_%Y%m%d_%H%M.log")
T_START = time.time()
STATE = {"stage": "-", "item": "-", "done": {}, "total": {}, "errors": [], "notes": []}

def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f: f.write(time.strftime("[%H:%M:%S] ") + s + "\n")

def status(stage=None, item=None, done=None, total=None):
    if stage: STATE["stage"] = stage
    if item: STATE["item"] = item
    if done is not None: STATE["done"][STATE["stage"]] = done
    if total is not None: STATE["total"][STATE["stage"]] = total
    el = (time.time() - T_START) / 3600
    lines = ["# Paper 1 R4 - status", "", f"updated {time.strftime('%Y-%m-%d %H:%M')}  |  this attempt running {el:.1f} h (attempt {ATTEMPT})"
             f"  |  stages: {','.join(STAGES)}  |  methods: {','.join(METHODS)}", "", f"**now:** stage {STATE['stage']}  -  {STATE['item']}", "",
             "| stage | done / total |", "|---|---|"]
    for s in "ALBC":
        if s in STATE["total"]: lines.append(f"| {s} | {STATE['done'].get(s, 0)} / {STATE['total'][s]} |")
    if STATE["errors"]: lines += ["", "**errors (the run continues):**"] + [f"- {e}" for e in STATE["errors"][-10:]]
    (OUT / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

def atomic_csv(df, path, **kw):
    tmp = Path(str(path) + ".tmp"); df.to_csv(tmp, index=False, **kw); os.replace(tmp, path)

def stop_requested(): return (OUT / "_status" / "stop.txt").exists()

def _try(name):
    try: return __import__(name)
    except Exception as e: log(f"{name} not available ({e.__class__.__name__})"); return None
xgb = _try("xgboost"); lgb = _try("lightgbm"); sm = _try("statsmodels"); optuna = _try("optuna"); cmaes = _try("cmaes")
if optuna is not None: optuna.logging.set_verbosity(optuna.logging.WARNING)
if optuna is None:
    METHODS = [m for m in METHODS if m not in ("Random", "TPE", "Hyperband", "GA")]; log("optuna missing: Random, TPE, Hyperband, GA skipped")
if cmaes is None and "CMA-ES" in METHODS:
    METHODS.remove("CMA-ES"); STATE["notes"].append("CMA-ES skipped: package cmaes not installed (pip install cmaes)")
import sklearn
ENV = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
           xgboost=getattr(xgb, "__version__", None), lightgbm=getattr(lgb, "__version__", None), optuna=getattr(optuna, "__version__", None),
           cmaes=getattr(cmaes, "__version__", None), statsmodels=getattr(sm, "__version__", None), platform=platform.platform(),
           stages=STAGES, methods=METHODS, quick=QUICK, seeds=SEEDS, evals=N_EVAL, long_evals=L_EVALS, checkpoints=CHECKPOINTS, root=str(ROOT), started=time.strftime("%Y-%m-%d %H:%M"))
json.dump(ENV, open(OUT / "run_manifest.json", "w"), indent=1)
log(f"===== notebook start, attempt {ATTEMPT} (finished work is reused) ====="); log(json.dumps(ENV))
status("setup", "loading data")
"""))

cells.append(md("## 1. Data (identical to R3: clean panel, calendar-year lags, same test keys)"))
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
TEST_YEARS = 3

chk = raw_all.groupby(KEY).agg(y=("yield", "nunique"), r=("rain", "nunique"), p=("pest", "nunique"))
assert (chk <= 1).all().all(), "duplicates differ in yield/rain/pesticides"
panel = (raw_all.groupby(KEY, as_index=False)
         .agg(yld=("yield", "first"), rain=("rain", "first"), pest=("pest", "first"), temp=("temp", "mean"))
         .rename(columns={"yld": "yield"}).sort_values(KEY, kind="mergesort").reset_index(drop=True))
panel["med"] = panel.country.isin(MED)
_IDX = panel.set_index(KEY)
def cal(df, col, k):
    return _IDX[col].reindex(pd.MultiIndex.from_arrays([df.country.values, df.crop.values, df.year.values - k])).values
for k in (1, 2, 3):
    panel[f"lag{k}"] = cal(panel, "yield", k); panel[f"temp_l{k}"] = cal(panel, "temp", k); panel[f"pest_l{k}"] = cal(panel, "pest", k)
lg = lambda s: np.log(np.clip(np.asarray(s, float), 1.0, None))
panel["ly"] = lg(panel["yield"])
for k in (1, 2, 3): panel[f"ly{k}"] = np.where(panel[f"lag{k}"].notna(), lg(panel[f"lag{k}"].fillna(1.0)), np.nan)
panel["r"] = panel.ly - panel.ly1; panel["g1"] = panel.ly1 - panel.ly2; panel["g2"] = panel.ly2 - panel.ly3
panel["dev3"] = panel.ly1 - (panel.ly1 + panel.ly2 + panel.ly3) / 3
panel["dtemp"] = panel.temp - panel.temp_l1; panel["dpest"] = np.log1p(panel.pest) - np.log1p(panel.pest_l1)
panel["trend_cc"] = (panel.groupby(["country", "crop"])["r"].transform(lambda s: s.shift(1).expanding().mean())).fillna(0.0)
panel["crop_id"] = panel.crop.astype("category").cat.codes
REQ = ["rain", "pest", "temp", "lag1", "lag2", "lag3"]
full = panel.dropna(subset=REQ + ["temp_l1", "pest_l1"]).copy()

TEST, TRAIN, T0 = {}, {}, {}
for crop in CROPS:
    c = panel[(panel.crop == crop) & panel.med].dropna(subset=REQ)
    keys = []
    for ctry, g in c.groupby("country"):
        yrs = sorted(g.year.unique())
        if len(yrs) > TEST_YEARS: keys += [(ctry, y) for y in yrs[-TEST_YEARS:]]
    ks = set(keys); kk = list(zip(c.country, c.year))
    TEST[crop] = c[[k in ks for k in kk]].copy(); TRAIN[crop] = c[[k not in ks for k in kk]].copy(); T0[crop] = int(TEST[crop].year.min())
    log(f"{crop:12s}: test {len(TEST[crop])} country-years {T0[crop]}-{TEST[crop].year.max()}, train {len(TRAIN[crop])} rows")
"""))

cells.append(md(r"""
## 2. Models, search space and objective (copied from R3 stage C, tree/kernel models and PARC only)
"""))
cells.append(code(r"""
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

POOLS = ["med_crop", "global_crop", "global_all"]
MODELS = ["RandomForest", "ExtraTrees", "GradientBoosting"] + (["XGBoost"] if xgb else []) + (["LightGBM"] if lgb else []) + ["SVR", "PARC"]

def pool_rows(pool, crop, before):
    d = TRAIN[crop] if pool == "med_crop" else (full[full.crop == crop] if pool == "global_crop" else full)
    return d[d.year < before].dropna(subset=["temp_l1", "pest_l1"])
def val_rows(crop, v): return TRAIN[crop][TRAIN[crop].year == v]

def suggest(trial, name):
    s = trial
    cfg = dict(pool=s.suggest_categorical("pool", POOLS), n_lags=s.suggest_int("n_lags", 1, 3), covs=s.suggest_categorical("covs", [True, False]))
    cfg["target"] = "growth" if name == "PARC" else s.suggest_categorical("target", ["level", "growth"])
    cfg["lam"] = s.suggest_float("lam", 0.0, 1.0) if cfg["target"] == "growth" else 1.0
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
    elif name == "SVR":
        hp = dict(C=s.suggest_float("C", 1e-2, 1e3, log=True), epsilon=s.suggest_float("epsilon", 1e-3, 1.0, log=True),
                  kernel=s.suggest_categorical("kernel", ["rbf", "linear"]), gamma=s.suggest_float("gamma", 1e-4, 1.0, log=True))
    else:
        raise ValueError(name)
    return cfg, hp

def make_model(name, hp, seed):
    hp = dict(hp)
    if QUICK and "n_estimators" in hp: hp["n_estimators"] = min(50, hp["n_estimators"])
    if name == "RandomForest": return RandomForestRegressor(random_state=seed, n_jobs=-1, **hp)
    if name == "ExtraTrees":   return ExtraTreesRegressor(random_state=seed, n_jobs=-1, **hp)
    if name == "GradientBoosting": return GradientBoostingRegressor(random_state=seed, **hp)
    if name == "XGBoost": return xgb.XGBRegressor(objective="reg:squarederror", random_state=seed, n_jobs=-1, **hp)
    if name in ("LightGBM", "PARC") and "num_leaves" in hp: return lgb.LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1, **hp)
    if name == "PARC": return make_pipeline(StandardScaler(), Ridge(**hp))
    if name == "SVR":
        gam = hp.pop("gamma") if hp["kernel"] == "rbf" else "scale"; hp.pop("gamma", None)
        return TransformedTargetRegressor(make_pipeline(StandardScaler(), SVR(gamma=gam, **hp)), transformer=StandardScaler())
    raise ValueError(name)

def features(cfg):
    n = cfg["n_lags"]
    if cfg["target"] == "level":
        X = [f"lag{k}" for k in range(1, n + 1)] + (["rain", "pest", "temp"] if cfg["covs"] else [])
    else:
        X = ["g1", "g2"][: n - 1] + (["dev3"] if n == 3 else []) + ["trend_cc"] + (["dtemp", "dpest", "temp"] if cfg["covs"] else [])
    return X + (["crop_id"] if cfg["pool"] == "global_all" else [])

def to_yield(cfg, pred, rows):
    if cfg["target"] == "level": return np.asarray(pred, float)
    return rows["lag1"].values * np.exp(cfg["lam"] * np.clip(pred, -1.0, 1.0))

def fit_predict(name, cfg, hp, fit, rows, seed):
    cols = features(cfg)
    y = fit["yield"].values.astype(float) if cfg["target"] == "level" else fit["r"].values
    m = make_model(name, hp, seed).fit(fit[cols].values, y)
    return to_yield(cfg, m.predict(rows[cols].values), rows)

def inner_folds(crop): return [T0[crop] - k for k in (3, 2, 1)]

def evaluate(name, crop, cfg, hp, trial=None):
    # pooled RMSE / RMSE of persistence over the inner folds (lower is better; 1 = persistence)
    sse_m = sse_p = 0.0
    for i, v in enumerate(inner_folds(crop)):
        fit, val = pool_rows(cfg["pool"], crop, v), val_rows(crop, v)
        if len(val) == 0 or len(fit) < 20: continue
        p = fit_predict(name, cfg, hp, fit, val, SEEDS[0])
        if not np.all(np.isfinite(p)): return 10.0
        sse_m += float(((p - val["yield"].values) ** 2).sum()); sse_p += float(((val.lag1.values - val["yield"].values) ** 2).sum())
        if trial is not None and sse_p > 0:
            trial.report(math.sqrt(sse_m / sse_p), i)
            if trial.should_prune(): raise optuna.TrialPruned()
    return math.sqrt(sse_m / sse_p) if sse_p > 0 else 10.0

# ---- baselines (persistence, damped trend, Theta) on the test keys and the rolling origins
SERIES = {k: g.set_index("year")["yield"].astype(float) for k, g in panel.groupby(["country", "crop"])}
def hist(row):
    s = SERIES[(row.country, row.crop)]; return s[s.index < row.year]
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
def baseline_predict(name, rows):
    if name == "Persistence": return rows.lag1.values.astype(float)
    f = {"DampedETS": damped_ets, "Theta": theta}[name]
    return np.array([f(hist(r)) for r in rows.itertuples()])
BASE = ["Persistence"] + (["DampedETS", "Theta"] if sm else [])
"""))

cells.append(md(r"""
## 3. The nine search methods

All methods call the same `evaluate`. A finished evaluation is written to `A_tuning/evals/<method>__<model>__<crop>.jsonl`
the moment it ends, so a restart never repeats it (the unit-cube methods are deterministic and replay their own sequence
from that file; the Optuna methods continue from `A_tuning/studies/optuna_r4.db`).
"""))
cells.append(code(r"""
STORAGE = "sqlite:///" + (OUT / "A_tuning" / "studies" / "optuna_r4.db").as_posix()

class UnitTrial:
    # maps a point of the unit cube to the search space: u[name] in [0,1] -> value (log scale where the space is log)
    def __init__(self, u, rng=None): self.u, self.rng, self.params = dict(u), rng or np.random.default_rng(0), {}
    def _x(self, n):
        if n not in self.u: self.u[n] = float(self.rng.random())
        return min(max(float(self.u[n]), 0.0), 1.0)
    def suggest_float(self, n, low, high, log=False, step=None):
        x = self._x(n); v = math.exp(math.log(low) + x * (math.log(high) - math.log(low))) if log else low + x * (high - low)
        self.params[n] = v; return v
    def suggest_int(self, n, low, high, step=1, log=False):
        x = self._x(n)
        if log: v = int(round(math.exp(math.log(low) + x * (math.log(high) - math.log(low)))))
        else: k = (high - low) // step; v = low + step * min(int(x * (k + 1)), k)
        v = max(low, min(high, v)); self.params[n] = v; return v
    def suggest_categorical(self, n, choices):
        x = self._x(n); v = choices[min(int(x * len(choices)), len(choices) - 1)]; self.params[n] = v; return v

def dims(name):
    # every parameter name the space can ask for (the union over all branches), in a fixed order
    rng, names = np.random.default_rng(0), set()
    for _ in range(400):
        t = UnitTrial({}, rng); suggest(t, name); names |= set(t.params)
    return sorted(names)

def ev_file(method, name, crop): return OUT / "A_tuning" / "evals" / f"{method}__{name}__{slug(crop)}.jsonl"
def load_evals(method, name, crop):
    f = ev_file(method, name, crop)
    return [json.loads(l) for l in open(f, encoding="utf-8")] if f.exists() else []
def add_eval(method, name, crop, rec):
    with open(ev_file(method, name, crop), "a", encoding="utf-8") as f: f.write(json.dumps(rec, default=str) + "\n")

class Budget(Exception): pass

def cube_objective(method, name, crop, D, cache, counter, budget):
    def f(x):
        x = np.clip(np.asarray(x, float), 0.0, 1.0); key = hashlib.md5(np.round(x, 6).tobytes()).hexdigest()
        if key in cache: return cache[key]
        if counter[0] >= budget: raise Budget()
        t = UnitTrial(dict(zip(D, x))); cfg, hp = suggest(t, name); t0 = time.time()
        try: val = evaluate(name, crop, cfg, hp)
        except Exception as e: val = 10.0; log(f"   eval failed ({e.__class__.__name__}: {e})")
        cache[key] = val; counter[0] += 1
        add_eval(method, name, crop, dict(key=key, value=val, params=t.params, sec=round(time.time() - t0, 1)))
        status(item=f"{STATE['stage']} {method} {name} {crop}: evaluation {counter[0]}/{budget}, best {min(cache.values()):.3f}")
        return val
    return f

def lhs(n, d, rng):
    return (np.argsort(rng.random((d, n)), axis=1).T + rng.random((n, d))) / n

def run_gpbo(f, d, seed, budget):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
    from scipy.stats import norm
    rng = np.random.default_rng(seed); X, Y = [], []; n0 = min(10, budget)
    for x in lhs(n0, d, rng): X.append(x); Y.append(f(x))
    while True:
        y = np.log(np.minimum(np.array(Y), 5.0))
        gp = GaussianProcessRegressor(ConstantKernel(1.0) * Matern(length_scale=np.full(d, 0.3), length_scale_bounds=(1e-2, 1e1), nu=2.5)
                                      + WhiteKernel(1e-3, (1e-6, 1e-1)), normalize_y=True, n_restarts_optimizer=2, random_state=seed).fit(np.array(X), y)
        best = X[int(np.argmin(y))]
        C = np.vstack([rng.random((3000, d)), np.clip(best + rng.normal(0, 0.08, (1000, d)), 0, 1)])
        mu, sd = gp.predict(C, return_std=True); sd = np.maximum(sd, 1e-9); z = (y.min() - mu) / sd
        x = C[int(np.argmax((y.min() - mu) * norm.cdf(z) + sd * norm.pdf(z)))]
        X.append(x); Y.append(f(x))

def run_pso(f, d, seed, budget, n=10):
    rng = np.random.default_rng(seed); P = lhs(n, d, rng); V = rng.normal(0, 0.1, (n, d))
    pb = P.copy(); pv = np.array([f(p) for p in P]); g = pb[int(np.argmin(pv))].copy()
    while True:
        r1, r2 = rng.random((n, d)), rng.random((n, d))
        V = np.clip(0.7 * V + 1.5 * r1 * (pb - P) + 1.5 * r2 * (g - P), -0.25, 0.25); P = np.clip(P + V, 0, 1)
        for i in range(n):
            v = f(P[i])
            if v < pv[i]: pv[i], pb[i] = v, P[i].copy()
        g = pb[int(np.argmin(pv))].copy()

def run_de(f, d, seed, budget, n=10, F=0.8, CR=0.9):
    rng = np.random.default_rng(seed); P = lhs(n, d, rng); V = np.array([f(p) for p in P])
    while True:
        for i in range(n):
            a, b, c = P[rng.choice([j for j in range(n) if j != i], 3, replace=False)]
            m = np.clip(a + F * (b - c), 0, 1); cross = rng.random(d) < CR; cross[rng.integers(d)] = True
            t = np.where(cross, m, P[i]); v = f(t)
            if v <= V[i]: P[i], V[i] = t, v

def run_cma(f, d, seed, budget):
    opt = cmaes.CMA(mean=np.full(d, 0.5), sigma=0.3, bounds=np.array([[0.0, 1.0]] * d), seed=seed, population_size=10)
    while True:
        sol = []
        for _ in range(opt.population_size):
            x = opt.ask(); sol.append((x, f(x)))
        opt.tell(sol)

def grid_points(name):
    data = []
    for pool in POOLS:
        if name == "PARC":
            for covs, lam in itertools.product([True, False], [0.5, 1.0]): data.append(dict(pool=pool, n_lags=3, covs=covs, lam=lam))
        else:
            data += [dict(pool=pool, n_lags=3, covs=True, target="level"), dict(pool=pool, n_lags=3, covs=True, target="growth", lam=1.0)]
    G = {"RandomForest": [dict(n_estimators=500, max_depth=d, min_samples_leaf=l, max_features=f) for d in (5, 0) for l in (1, 5) for f in ("half", "all")],
         "GradientBoosting": [dict(n_estimators=n, learning_rate=r, max_depth=d, subsample=0.8, min_samples_leaf=1) for n in (200, 500) for r in (0.03, 0.1) for d in (2, 4)],
         "XGBoost": [dict(n_estimators=n, learning_rate=r, max_depth=d, subsample=0.8, colsample_bytree=0.8, min_child_weight=1, reg_lambda=1.0, reg_alpha=1e-3)
                     for n in (300, 800) for r in (0.03, 0.1) for d in (3, 6)],
         "LightGBM": [dict(n_estimators=n, learning_rate=r, num_leaves=l, min_child_samples=20, feature_fraction=0.8, bagging_fraction=0.8, lambda_l2=1e-3)
                      for n in (300, 800) for r in (0.03, 0.1) for l in (8, 31)],
         "SVR": [dict(kernel="rbf", C=c, gamma=g, epsilon=0.05) for c in (0.1, 1.0, 10.0, 100.0) for g in (0.01, 0.1)],
         "PARC": [dict(learner="ridge", alpha=a) for a in (0.1, 10.0)] +
                 [dict(learner="lightgbm", n_estimators=300, learning_rate=0.05, num_leaves=l, min_child_samples=20, feature_fraction=0.8,
                       bagging_fraction=0.8, lambda_l2=1e-3) for l in (8, 31)]}
    G["ExtraTrees"] = G["RandomForest"]
    pts = [dict(**a, **b) for a in data for b in G[name]]
    return pts[:N_EVAL] if QUICK else pts

def run_grid(method, name, crop, cache):
    for i, p in enumerate(grid_points(name)):
        key = str(i)
        if key in cache: continue
        cfg, hp = suggest(optuna.trial.FixedTrial(p) if optuna else UnitTrial({}), name); t0 = time.time()
        try: val = evaluate(name, crop, cfg, hp)
        except Exception as e: val = 10.0; log(f"   grid point {i} failed: {e}")
        cache[key] = val; add_eval(method, name, crop, dict(key=key, value=val, params=p, sec=round(time.time() - t0, 1)))
        status(item=f"A {method} {name} {crop}: grid point {len(cache)}/{len(grid_points(name))}, best {min(cache.values()):.3f}")

def run_optuna(method, name, crop, budget):
    sampler = {"Random": lambda: optuna.samplers.RandomSampler(seed=17),
               "TPE": lambda: optuna.samplers.TPESampler(seed=17, multivariate=True, group=True),
               "Hyperband": lambda: optuna.samplers.RandomSampler(seed=17),
               "GA": lambda: optuna.samplers.NSGAIISampler(seed=17, population_size=10)}[method]()
    pruner = optuna.pruners.HyperbandPruner(min_resource=1, max_resource=3, reduction_factor=3) if method == "Hyperband" else optuna.pruners.NopPruner()
    study = optuna.create_study(study_name=f"{method}__{name}__{crop}", storage=STORAGE, load_if_exists=True, direction="minimize",
                                sampler=sampler, pruner=pruner)
    def cost(st):   # evaluations used; for Hyperband, fold-fits / 3
        fin = [t for t in st.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)]
        return sum(max(1, len(t.intermediate_values)) for t in fin) / 3.0 if method == "Hyperband" else len(fin)
    def obj(trial):
        cfg, hp = suggest(trial, name); t0 = time.time()
        val = evaluate(name, crop, cfg, hp, trial if method == "Hyperband" else None)
        add_eval(method, name, crop, dict(key=trial.number, value=val, params=trial.params, sec=round(time.time() - t0, 1)))
        return val
    while cost(study) < budget:
        if stop_requested(): return
        if len(study.trials) > 3 * budget + 10: log(f"   {method} {name} {crop}: too many failed trials - stopping this search"); break
        study.optimize(obj, n_trials=1, catch=(Exception,), gc_after_trial=True)
        ok = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        status(item=f"{STATE['stage']} {method} {name} {crop}: {cost(study):.0f}/{budget} evaluations, best {min(t.value for t in ok) if ok else float('nan'):.3f}")
    return study

def best_file(method, name, crop): return OUT / "A_tuning" / "best" / f"{method}__{name}__{slug(crop)}.json"
def pred_file(method, name, crop, seed): return OUT / "A_tuning" / "predictions" / method / f"{name}_{slug(crop)}_s{seed}.csv"

def search(method, name, crop, budget=None):
    # runs (or continues) a search up to `budget` evaluations; returns the best of the FIRST `budget` evaluations
    budget = budget or N_EVAL; seed = 17
    if method in ("Random", "TPE", "Hyperband", "GA"):
        st = run_optuna(method, name, crop, budget)
        if st is None: return None
        ok = [t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if method != "Hyperband": ok = sorted(ok, key=lambda t: t.number)[:budget]
        if not ok: raise RuntimeError("no completed trial")
        b = min(ok, key=lambda t: t.value); return dict(value=b.value, params=b.params, n=len(ok))
    cache = {str(r["key"]): r["value"] for r in load_evals(method, name, crop)}
    if method == "Grid":
        run_grid(method, name, crop, cache)
    else:
        D = dims(name); counter = [len(cache)]; f = cube_objective(method, name, crop, D, cache, counter, budget)
        try: {"GP-BO": run_gpbo, "PSO": run_pso, "DE": run_de, "CMA-ES": run_cma}[method](f, len(D), seed, budget)
        except Budget: pass
    recs = load_evals(method, name, crop)[:budget]
    b = min(recs, key=lambda r: r["value"]); return dict(value=b["value"], params=b["params"], n=len(recs))

def final_fit(method, name, crop, best):
    if all(pred_file(method, name, crop, s).exists() for s in SEEDS) and not FORCE: return "cached"
    cfg, hp = suggest(optuna.trial.FixedTrial(best["params"]) if optuna else UnitTrial({}), name)
    fit = pool_rows(cfg["pool"], crop, T0[crop]); rows = TEST[crop]
    for s in SEEDS:
        pred_file(method, name, crop, s).parent.mkdir(parents=True, exist_ok=True)
        p = fit_predict(name, cfg, hp, fit, rows, s)
        atomic_csv(rows[["country", "year"]].assign(y_true=rows["yield"].values, y_pred=p, persistence=rows.lag1.values), pred_file(method, name, crop, s))
    return "done"
"""))

cells.append(md("## 4. Stage A — tune every model with every method, refit the best, score once on the test keys"))
cells.append(code(r"""
def stage_A():
    for crop in CROPS:   # baselines on the test keys
        for b in BASE:
            f = OUT / "A_tuning" / "predictions" / "_baselines" / f"{b}_{slug(crop)}_s0.csv"
            if f.exists() and not FORCE: continue
            rows = TEST[crop]
            atomic_csv(rows[["country", "year"]].assign(y_true=rows["yield"].values, y_pred=baseline_predict(b, rows), persistence=rows.lag1.values), f)
    jobs = [(m, n, c) for m in METHODS for n in MODELS for c in CROPS]
    status("A", "tuning", 0, len(jobs))
    for i, (method, name, crop) in enumerate(jobs):
        if stop_requested(): log("[A] stop requested - leaving the stage"); return
        try:
            bf = best_file(method, name, crop)
            if bf.exists() and not FORCE: best = json.load(open(bf))
            else:
                t0 = time.time(); best = search(method, name, crop)
                if best is None: return
                best.update(method=method, model=name, crop=crop, seconds=round(time.time() - t0))
                json.dump(best, open(bf, "w"), indent=1, default=str)
                log(f"[A] {method:9s} {name:16s} {crop:12s}: inner ratio {best['value']:.3f} after {best['n']} evaluations ({best['seconds']} s)")
            final_fit(method, name, crop, best)
        except Exception as e:
            STATE["errors"].append(f"A {method} {name} {crop}: {e.__class__.__name__}: {e}"); log(traceback.format_exc())
        status(done=i + 1)
"""))

cells.append(md(r"""
## 4b. Stage L — long budget (does more search change the answer?)

For each crop, the model with the lowest inner ratio over all stage-A results is searched further with TPE, GP-BO, DE and
CMA-ES up to 300 evaluations (the first 60 are the stage-A evaluations: the unit-cube methods replay them from their files and
the TPE study continues). After 30, 60, 100, 150, 200 and 300 evaluations, the best configuration so far is refitted on all
training years (3 seeds) and scored on the test keys.
"""))
cells.append(code(r"""
L_DIR = OUT / "L_budget"
def overall_selected(crop):
    B = [json.load(open(f)) for f in (OUT / "A_tuning" / "best").glob(f"*__{slug(crop)}.json")]
    B = [b for b in B if b.get("method") in METHODS]
    return min(B, key=lambda b: b["value"]) if B else None

def l_pred(method, k, name, crop, seed): return L_DIR / "predictions" / f"{method}_k{k}" / f"{name}_{slug(crop)}_s{seed}.csv"

def stage_L():
    jobs = [(m, c) for c in CROPS for m in L_METHODS if m in METHODS]
    status("L", "long budget", 0, len(jobs))
    for i, (method, crop) in enumerate(jobs):
        if stop_requested(): log("[L] stop requested - leaving the stage"); return
        try:
            sel = overall_selected(crop)
            if sel is None: raise RuntimeError("no stage-A result for this crop yet")
            name = sel["model"]; t0 = time.time()
            if search(method, name, crop, budget=L_EVALS) is None: return
            recs = load_evals(method, name, crop)[:L_EVALS]; prev = None
            for k in CHECKPOINTS:
                if len(recs) < k: log(f"[L] {method} {crop}: only {len(recs)} evaluations, checkpoint {k} skipped"); break
                b = min(recs[:k], key=lambda r: r["value"])
                json.dump(dict(method=method, model=name, crop=crop, k=k, value=b["value"], params=b["params"]),
                          open(L_DIR / "best" / f"{method}__{slug(crop)}__k{k}.json", "w"), indent=1, default=str)
                if all(l_pred(method, k, name, crop, s).exists() for s in SEEDS) and not FORCE: prev = (b["params"], k); continue
                for s in SEEDS:
                    f = l_pred(method, k, name, crop, s); f.parent.mkdir(parents=True, exist_ok=True)
                    if prev is not None and prev[0] == b["params"] and l_pred(method, prev[1], name, crop, s).exists():
                        atomic_csv(pd.read_csv(l_pred(method, prev[1], name, crop, s)), f); continue
                    cfg, hp = suggest(optuna.trial.FixedTrial(b["params"]), name); rows = TEST[crop]
                    p = fit_predict(name, cfg, hp, pool_rows(cfg["pool"], crop, T0[crop]), rows, s)
                    atomic_csv(rows[["country", "year"]].assign(y_true=rows["yield"].values, y_pred=p, persistence=rows.lag1.values), f)
                prev = (b["params"], k)
            log(f"[L] {method:7s} {name:16s} {crop:12s}: best inner {min(r['value'] for r in recs):.3f} after {len(recs)} evaluations ({time.time() - t0:.0f} s)")
        except Exception as e:
            STATE["errors"].append(f"L {method} {crop}: {e.__class__.__name__}: {e}"); log(traceback.format_exc())
        status(done=i + 1)
"""))

cells.append(md(r"""
## 5. Stage B — rolling origin for the best model of every method

For each method and crop, the model with the lowest **inner** ratio (no test information) is refitted at every one-year-ahead
origin 2007–2013 with its selected hyperparameters (3 seeds), as in R3 stage D. Persistence, damped trend and Theta are
computed on the same rows. Hyperparameters were chosen on 2008–2010, so the report also gives the origins not used for tuning.
"""))
cells.append(code(r"""
ORIGINS = list(range(2007, 2014))
def med_rows(crop): return panel[(panel.crop == crop) & panel.med].dropna(subset=REQ + ["temp_l1", "pest_l1"])

def selected(method, crop):
    B = [json.load(open(best_file(method, n, crop))) for n in MODELS if best_file(method, n, crop).exists()]
    return min(B, key=lambda b: b["value"]) if B else None

def stage_B():
    jobs = [("_base", c) for c in CROPS] + [(m, c) for m in METHODS for c in CROPS]
    status("B", "rolling origin", 0, len(jobs))
    for i, (method, crop) in enumerate(jobs):
        if stop_requested(): log("[B] stop requested - leaving the stage"); return
        f = OUT / "B_rolling" / f"{method}_{slug(crop)}.csv"
        if f.exists() and not FORCE: status(done=i + 1); continue
        try:
            M = med_rows(crop); parts = []
            if method == "_base":
                for v in ORIGINS:
                    ev = M[M.year == v]
                    for b in BASE: parts.append(ev[["country", "year"]].assign(origin=v, model=b, y_true=ev["yield"].values, y_pred=baseline_predict(b, ev), persistence=ev.lag1.values))
            else:
                b = selected(method, crop)
                if b is None: raise RuntimeError("no stage-A result yet")
                cfg, hp = suggest(optuna.trial.FixedTrial(b["params"]), b["model"])
                for v in ORIGINS:
                    fit, ev = M[M.year < v], M[M.year == v]
                    if len(ev) == 0: continue
                    pool = fit if cfg["pool"] == "med_crop" else pool_rows(cfg["pool"], crop, v)
                    P = np.mean([fit_predict(b["model"], cfg, hp, pool, ev, s) for s in SEEDS], axis=0)
                    parts.append(ev[["country", "year"]].assign(origin=v, model=f"{method}:{b['model']}", y_true=ev["yield"].values, y_pred=P, persistence=ev.lag1.values))
            atomic_csv(pd.concat(parts).assign(crop=crop), f); log(f"[B] {method} {crop} done")
        except Exception as e:
            STATE["errors"].append(f"B {method} {crop}: {e.__class__.__name__}: {e}"); log(traceback.format_exc())
        status(done=i + 1)
"""))

cells.append(md(r"""
## 6. Stage C — report

* every method × model × crop: R², RMSE ratio to persistence and to damped trend, each with country-year and country (cluster)
  bootstrap intervals (2,000 resamples, percentile); point estimates from seed-averaged predictions;
* **selected best** per method and crop (lowest inner ratio across models — no test information) and **overall selected best**
  per crop (lowest inner ratio across all methods and models);
* **oracle best** per crop (lowest *test* ratio across all 63 combinations) — optimistic, because it is chosen on the test set;
* counts of combinations that beat persistence / damped trend with both intervals below 1;
* rolling origin for the selected best of each method; reference rows from R3 (untuned defaults, TPE with median pruning).
"""))
cells.append(code(r"""
C_DIR = OUT / "C_report"
def r2(y, p):
    ss = ((y - y.mean()) ** 2).sum(); return 1 - ((p - y) ** 2).sum() / ss if ss > 0 else np.nan

def boot(df, B=None, seed=0):
    B = B or B_BOOT; y, p, pe = df.y.values.astype(float), df.p.values.astype(float), df.pe.values.astype(float)
    o = dict(n=len(df), R2=r2(y, p), ratio=float(np.sqrt(((p - y) ** 2).mean() / ((pe - y) ** 2).mean())), MAPE=float(100 * np.mean(np.abs(p - y) / y)))
    rng = np.random.default_rng(seed)
    for lab, U in {"key": [np.array([i]) for i in range(len(df))], "country": list(df.groupby("country").indices.values())}.items():
        rt = []
        for _ in range(B):
            idx = np.concatenate([U[j] for j in rng.integers(0, len(U), len(U))])
            den = ((pe[idx] - y[idx]) ** 2).mean()
            if den > 0: rt.append(np.sqrt(((p[idx] - y[idx]) ** 2).mean() / den))
        o[f"lo_{lab}"], o[f"hi_{lab}"] = np.percentile(rt, 2.5), np.percentile(rt, 97.5)
    o["beats_both"] = bool(o["hi_key"] < 1 and o["hi_country"] < 1); o["worse_both"] = bool(o["lo_key"] > 1 and o["lo_country"] > 1)
    return o

def read_dir(folder):
    P = []
    for f in sorted(Path(folder).glob("*.csv")):
        rest, seed = f.stem.rsplit("_s", 1)
        crop = next((c for c in CROPS if rest.endswith(slug(c))), None)
        if crop is None: continue
        d = pd.read_csv(f); d["model"] = rest[: -len(slug(crop)) - 1]; d["crop"] = crop; P.append(d)
    if not P: return pd.DataFrame()
    return pd.concat(P).groupby(["crop", "model", "country", "year"], as_index=False).agg(y=("y_true", "first"), p=("y_pred", "mean"))

def compare(A, refs, label):
    rows = []
    for (crop, model), g in A.groupby(["crop", "model"]):
        g = g.merge(refs[crop], on=["country", "year"], how="inner")
        for ref in [c for c in g.columns if c.startswith("ref_")]:
            o = boot(g.rename(columns={ref: "pe"})[["country", "y", "p", "pe"]]); o.update(source=label, crop=crop, model=model, vs=ref[4:]); rows.append(o)
    return rows

def mdt(df, index=True):
    try: return df.to_markdown(index=index)
    except Exception: return df.to_string(index=index)

def stage_C():
    status("C", "report", 0, 3)
    BA = read_dir(OUT / "A_tuning" / "predictions" / "_baselines")
    if BA.empty: log("[C] no baselines yet"); return
    refs = {c: BA[(BA.crop == c)].pivot_table(index=["country", "year"], columns="model", values="p").add_prefix("ref_").reset_index() for c in CROPS}
    for c in refs: refs[c] = refs[c][["country", "year"] + [x for x in ("ref_Persistence", "ref_DampedETS") if x in refs[c]]]
    rows = compare(BA[BA.model != "Persistence"], refs, "baseline")
    inner = {}
    for f in (OUT / "A_tuning" / "best").glob("*.json"):
        b = json.load(open(f)); inner[(b["method"], b["model"], b["crop"])] = b
    for method in ALL_METHODS:
        A = read_dir(OUT / "A_tuning" / "predictions" / method)
        if not A.empty: rows += compare(A, refs, method)
    for label, sub in [("R3 untuned (defaults)", R3 / "B_benchmark" / "predictions" / "clean"), ("R3 TPE + median pruning", R3 / "C_hpo" / "predictions")]:
        if sub.exists():
            A = read_dir(sub); A = A[A.model.isin(MODELS)]
            if not A.empty: rows += compare(A, refs, label)
    T = pd.DataFrame(rows)
    T["inner_ratio"] = [inner.get((r.source, r.model, r.crop), {}).get("value", np.nan) for r in T.itertuples()]
    atomic_csv(T, C_DIR / "R4_all.csv"); status(done=1)

    tp = T[T.vs == "Persistence"]; td = T[T.vs == "DampedETS"]
    lines = ["# Paper 1 R4 - do other tuning methods beat persistence?", "", f"generated {time.strftime('%Y-%m-%d %H:%M')}", "",
             "Ratio = RMSE / RMSE of the reference on the test keys 2011-2013; below 1 is better. 'both' = the country-year and the country",
             "bootstrap intervals both lie below 1. DT = damped trend (uses only the yield series).", ""]
    for crop in CROPS:
        P = tp[(tp.crop == crop) & tp.source.isin(ALL_METHODS)]
        if P.empty: continue
        mat = P.pivot_table(index="model", columns="source", values="ratio").reindex(columns=[m for m in ALL_METHODS if m in P.source.unique()])
        sig = P.pivot_table(index="model", columns="source", values="beats_both", aggfunc="max").reindex_like(mat)
        s_ = mat.round(3).astype(str); txt = s_.mask(sig.fillna(False).astype(bool), s_ + "*")
        atomic_csv(mat.reset_index(), C_DIR / f"R4_ratio_matrix_{slug(crop)}.csv")
        dtr = tp[(tp.crop == crop) & (tp.source == "baseline") & (tp.model == "DampedETS")]
        lines += [f"## {crop}", "", f"damped trend vs persistence: {dtr.ratio.iloc[0]:.3f} [{dtr.lo_country.iloc[0]:.2f}, {dtr.hi_country.iloc[0]:.2f}]" if len(dtr) else "", "",
                  "Test ratio to persistence (* = both intervals below 1):", "", mdt(txt), ""]
        nb = int(P.beats_both.sum()); D = td[(td.crop == crop) & td.source.isin(ALL_METHODS)]
        lines += [f"- combinations that beat persistence (both intervals): {nb} of {len(P)}",
                  f"- combinations that beat damped trend (both intervals): {int(D.beats_both.sum())} of {len(D)}"]
        sel = []
        for m in ALL_METHODS:
            S = P[P.source == m]
            if S.empty or S.inner_ratio.isna().all(): continue
            s = S.loc[S.inner_ratio.idxmin()]; d = D[(D.source == m) & (D.model == s.model)]
            sel.append(dict(method=m, model=s.model, inner=s.inner_ratio, ratio=s.ratio, lo_key=s.lo_key, hi_key=s.hi_key, lo_country=s.lo_country,
                            hi_country=s.hi_country, beats_persistence=s.beats_both, ratio_vs_DT=d.ratio.iloc[0] if len(d) else np.nan,
                            beats_DT=bool(d.beats_both.iloc[0]) if len(d) else False))
        S = pd.DataFrame(sel)
        if len(S):
            atomic_csv(S.assign(crop=crop), C_DIR / f"R4_selected_best_{slug(crop)}.csv")
            o = S.loc[S.inner.idxmin()]; orc = P.loc[P.ratio.idxmin()]
            lines += ["", "Selected best per method (lowest inner ratio across models):", "", mdt(S.round(3), index=False), "",
                      f"- **overall selected best** (lowest inner ratio of all): {o.method} {o.model}, test ratio {o.ratio:.3f} "
                      f"[{o.lo_key:.2f}, {o.hi_key:.2f}] / [{o.lo_country:.2f}, {o.hi_country:.2f}] -> beats persistence: {bool(o.beats_persistence)}; "
                      f"vs damped trend {o.ratio_vs_DT:.3f}, beats DT: {bool(o.beats_DT)}",
                      f"- oracle best (chosen on the test set, optimistic): {orc.source} {orc.model}, test ratio {orc.ratio:.3f} "
                      f"[{orc.lo_key:.2f}, {orc.hi_key:.2f}] / [{orc.lo_country:.2f}, {orc.hi_country:.2f}]", ""]
        ref = tp[(tp.crop == crop) & tp.source.str.startswith("R3")]
        if len(ref):
            lines += ["R3 reference (same models):", "", ref.pivot_table(index="model", columns="source", values="ratio").round(3).to_string(), ""]
    status(done=2)
    # ---- rolling origin
    files = sorted((OUT / "B_rolling").glob("*.csv"))
    if files:
        R = pd.concat([pd.read_csv(f) for f in files], ignore_index=True); rows = []
        for crop in CROPS:
            Rc = R[R.crop == crop]; dt = Rc[Rc.model == "DampedETS"][["country", "year", "y_pred"]].rename(columns={"y_pred": "dt"})
            for model, g in Rc.groupby("model"):
                g = g.merge(dt, on=["country", "year"], how="left")
                for subset, sel in {"all origins": g.origin.isin(ORIGINS), "not used in tuning (2007, 2011-13)": ~g.origin.isin([2008, 2009, 2010])}.items():
                    h = g[sel].rename(columns={"y_true": "y", "y_pred": "p"})
                    o = boot(h.rename(columns={"persistence": "pe"})[["country", "y", "p", "pe"]]); o.update(crop=crop, model=model, origins=subset, vs="Persistence"); rows.append(o)
                    if model != "DampedETS" and h.dt.notna().all():
                        o = boot(h.rename(columns={"dt": "pe"})[["country", "y", "p", "pe"]]); o.update(crop=crop, model=model, origins=subset, vs="DampedETS"); rows.append(o)
        TR = pd.DataFrame(rows); atomic_csv(TR, C_DIR / "R4_rolling.csv")
        lines += ["## Rolling origin 2007-2013 (selected best of each method)", ""]
        for (crop, subset), g in TR[TR.vs == "Persistence"].groupby(["crop", "origins"]):
            lines += [f"**{crop}, {subset}:** " + "; ".join(f"{r.model} {r.ratio:.2f}{'*' if r.beats_both else ''}" for r in g.sort_values("ratio").itertuples()), ""]
    # ---- long budget
    lrows = []
    for f in sorted((OUT / "L_budget" / "best").glob("*.json")):
        j = json.load(open(f)); P = []
        for s in SEEDS:
            q = OUT / "L_budget" / "predictions" / f"{j['method']}_k{j['k']}" / f"{j['model']}_{slug(j['crop'])}_s{s}.csv"
            if q.exists(): P.append(pd.read_csv(q))
        if not P: continue
        A = pd.concat(P).groupby(["country", "year"], as_index=False).agg(y=("y_true", "first"), p=("y_pred", "mean"))
        A = A.merge(refs[j["crop"]], on=["country", "year"], how="inner")
        for ref in [c for c in A.columns if c.startswith("ref_")]:
            o = boot(A.rename(columns={ref: "pe"})[["country", "y", "p", "pe"]])
            o.update(crop=j["crop"], model=j["model"], method=j["method"], k=j["k"], inner=j["value"], vs=ref[4:]); lrows.append(o)
    if lrows:
        TL = pd.DataFrame(lrows).sort_values(["crop", "method", "k", "vs"]); atomic_csv(TL, C_DIR / "R4_long_budget.csv")
        lines += ["## Long budget: best configuration after k evaluations (inner ratio -> test ratio to persistence; * = both intervals below 1)", ""]
        for (crop, method), g in TL[TL.vs == "Persistence"].groupby(["crop", "method"]):
            d = TL[(TL.vs == "DampedETS") & (TL.crop == crop) & (TL.method == method)].set_index("k")
            lines += [f"**{crop}, {method} ({g.model.iloc[0]}):** " + "; ".join(
                f"k={r.k}: {r.inner:.3f} -> {r.ratio:.3f}{'*' if r.beats_both else ''} (vs DT {d.ratio.get(r.k, np.nan):.3f}{'*' if d.beats_both.get(r.k, False) else ''})"
                for r in g.sort_values("k").itertuples()), ""]
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
            for ax, crop in zip(axes, CROPS):
                g = TL[(TL.vs == "Persistence") & (TL.crop == crop)]
                for method, h in g.groupby("method"):
                    h = h.sort_values("k"); ln = ax.plot(h.k, h.ratio, "o-", label=f"{method} test")
                    ax.plot(h.k, h.inner, "--", color=ln[0].get_color(), alpha=0.6, label=f"{method} inner")
                ax.axhline(1, color="k", ls="--", lw=0.8)
                dtr = tp[(tp.crop == crop) & (tp.source == "baseline") & (tp.model == "DampedETS")]
                if len(dtr): ax.axhline(dtr.ratio.iloc[0], color="#d62728", ls=":", lw=1)
                ax.set_xscale("log"); ax.set_xlabel("evaluations"); ax.set_ylabel("RMSE / persistence"); ax.set_title(crop)
            axes[0].legend(fontsize=6, ncol=2); fig.tight_layout(); fig.savefig(C_DIR / "R4_long_budget.png", dpi=200)
        except Exception as e: log("budget figure skipped:", e)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
        for ax, crop in zip(axes, CROPS):
            P = tp[(tp.crop == crop) & tp.source.isin(ALL_METHODS)]
            xs = [m for m in ALL_METHODS if m in P.source.unique()]
            for j, model in enumerate(MODELS):
                q = P[P.model == model].set_index("source").reindex(xs)
                ax.scatter(np.arange(len(xs)) + (j - 3) * 0.07, q.ratio, s=14, label=model)
            ax.axhline(1, color="k", ls="--", lw=0.8)
            dtr = tp[(tp.crop == crop) & (tp.source == "baseline") & (tp.model == "DampedETS")]
            if len(dtr): ax.axhline(dtr.ratio.iloc[0], color="#d62728", ls=":", lw=1)
            ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs, rotation=45, fontsize=8); ax.set_title(crop); ax.set_ylabel("test RMSE / persistence")
        axes[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(C_DIR / "R4_ratio_by_method.png", dpi=200)
    except Exception as e: log("figure skipped:", e)
    if STATE["notes"]: lines += ["## Notes", ""] + [f"- {e}" for e in STATE["notes"]]
    if STATE["errors"]: lines += ["## Errors", ""] + [f"- {e}" for e in STATE["errors"]]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8"); log("\n".join(lines)); status(done=3)
"""))

cells.append(md("## 7. Run the requested stages (each stage resumes; the report is rebuilt after every stage)"))
cells.append(code(r"""
def report_safe():
    try: stage_C()
    except Exception as e: STATE["errors"].append(f"C: {e.__class__.__name__}: {e}"); log(traceback.format_exc())

for st in [s for s in "ALB" if s in STAGES]:
    if stop_requested(): break
    t0 = time.time(); log(f"===== stage {st} =====")
    try: {"A": stage_A, "L": stage_L, "B": stage_B}[st]()
    except Exception as e: STATE["errors"].append(f"stage {st}: {e.__class__.__name__}: {e}"); log(traceback.format_exc())
    log(f"===== stage {st} finished in {(time.time() - t0) / 60:.1f} min ====="); report_safe()
if "C" in STAGES and not [s for s in "ALB" if s in STAGES]: report_safe()
if stop_requested():
    status("stopped", "stopped on request - start the bat and choose 2 to continue")
    raise RuntimeError("stopped on request (stop.txt); finished work is kept")
status("finished", "all requested stages done")
ENV["finished"] = time.strftime("%Y-%m-%d %H:%M"); json.dump(ENV, open(OUT / "run_manifest.json", "w"), indent=1)
if set("ALB") <= set(STAGES) and set(METHODS) == set(ALL_METHODS): (OUT / "_status" / "finished.txt").write_text(time.strftime("%Y-%m-%d %H:%M") + "\n")
log("FINISHED. Errors: " + (str(len(STATE["errors"])) if STATE["errors"] else "none"))
"""))

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]: c["id"] = uuid.uuid4().hex[:8]
json.dump(nb, open("/home/claude/p2/Paper1_R4_tuning_methods.ipynb", "w"), indent=1)
print("written", len(cells), "cells")
