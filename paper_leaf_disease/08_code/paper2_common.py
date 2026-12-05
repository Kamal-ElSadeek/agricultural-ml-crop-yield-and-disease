"""Shared code for the Paper 2 revision runs (R9-R12).

Put this file in C:\\Users\\AUC\\Documents\\Kamal\\codeAgri (next to the notebooks) and run the notebooks
in the 'agri' env (TF 2.10, scikit-learn 1.3, numpy 1.23). Every notebook imports it, so a fix here
applies to all of them.

Conventions
- Row order is the row order of the existing fold files (folds_<dataset>.csv). Every prediction file
  stores `idx` = row numbers in that order, exactly like the R3 notebooks, so A and B predictions can
  be matched image by image.
- Pipeline A's protocol is reproduced exactly: cv2 load -> RGB -> resize 224 (INTER_LINEAR) -> 3x3
  Gaussian blur -> (rice only) 7 augmented copies of each TRAINING image with rng(seed*100 + fold).
"""
from pathlib import Path
import hashlib, json, time, gc, platform, sys

import numpy as np
import pandas as pd
import cv2

# ----------------------------------------------------------------------------- paths
PROJECT_ROOT = Path(r"C:\Users\AUC\Documents\Kamal\codeAgri")
DATA_ROOT = PROJECT_ROOT / "data"
OUT_A, OUT_R7 = PROJECT_ROOT / "outputs", PROJECT_ROOT / "outputs_r7"
OUT_R3, OUT_R3F = PROJECT_ROOT / "outputs_r3b", PROJECT_ROOT / "outputs_r3b_frozen"
OUT_R9, OUT_R10 = PROJECT_ROOT / "outputs_r9", PROJECT_ROOT / "outputs_r10"
OUT_R11, OUT_R12 = PROJECT_ROOT / "outputs_r11", PROJECT_ROOT / "outputs_r12"
CLAHE_ROOT = DATA_ROOT / "_clahe"

DATASETS = {   # name: (image root, fold file)
    "rice":     (DATA_ROOT / "rice_leaf", OUT_A / "folds_rice.csv"),
    "apple":    (DATA_ROOT / "apple",     OUT_A / "folds_apple.csv"),
    "tomato":   (DATA_ROOT / "tomato",    OUT_A / "folds_tomato.csv"),
    "cassava":  (DATA_ROOT / "cassava",   OUT_R7 / "folds_cassava.csv"),
    "plantdoc": (DATA_ROOT / "plantdoc",  OUT_R7 / "folds_plantdoc.csv"),
}
SEEDS, N_SPLITS = [17, 42, 1337], 5
AUGMENTED = {"rice"}          # A augments only datasets <= 1,000 images
N_AUG = 7
DHASH_T = 5                   # threshold used for the published folds

# ----------------------------------------------------------------------------- environment
def environment():
    import sklearn, scipy
    env = dict(python=sys.version.split()[0], platform=platform.platform(), numpy=np.__version__,
               pandas=pd.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__,
               opencv=cv2.__version__)
    try:
        import tensorflow as tf
        gpu_memory_growth()
        env["tensorflow"] = tf.__version__
        env["gpus"] = [d.name for d in tf.config.list_physical_devices("GPU")]
        try:
            from tensorflow.python.platform import build_info as bi
            env["cuda"] = bi.build_info.get("cuda_version"); env["cudnn"] = bi.build_info.get("cudnn_version")
        except Exception:
            pass
        try:
            det = tf.config.experimental.get_device_details(tf.config.list_physical_devices("GPU")[0])
            env["gpu_name"] = det.get("device_name")
        except Exception:
            pass
    except ImportError:
        pass
    env["cpu"] = platform.processor()
    return env

def gpu_memory_growth():
    """Allocate GPU memory as needed. Must run before the GPU is first used; harmless afterwards."""
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError:
            pass        # GPU already initialised in this process - keep going

# ----------------------------------------------------------------------------- folds / manifest
def load_folds(name):
    root, fpath = DATASETS[name]
    fd = pd.read_csv(fpath)
    fd["abs_path"] = [str(root / p) for p in fd["path"]]
    fd["clahe_path"] = [str((CLAHE_ROOT / name / p).with_suffix(".png")) for p in fd["path"]]
    return fd, root

def classes_of(fd):
    return np.array(sorted(fd["cls"].unique()))

def labels_of(fd):
    return np.searchsorted(classes_of(fd), fd["cls"].values)

def split(fd, seed, fold):
    col = fd[f"test_fold_s{seed}"].values
    return np.where(col != fold)[0], np.where(col == fold)[0]

def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

# ----------------------------------------------------------------------------- images
def read_rgb(path, size):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"unreadable image: {path}")
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (size, size))

def preprocess_one(img, pre):
    if pre == "blur":
        return cv2.GaussianBlur(img, (3, 3), 0)
    return img            # "none" and "clahe" (CLAHE is already in the source png)

def augment_once(img, rng):
    """Pipeline A's augmentation (identical random draws; centre follows the image size)."""
    s = img.shape[0]
    if rng.random() < 0.5: img = np.fliplr(img)
    if rng.random() < 0.3: img = np.flipud(img)
    ang = rng.uniform(-20, 20); zoom = rng.uniform(0.9, 1.1)
    M = cv2.getRotationMatrix2D((s / 2, s / 2), ang, zoom)
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (s, s), borderMode=cv2.BORDER_REFLECT)
    return np.clip(img.astype(np.float32) * rng.uniform(0.85, 1.15), 0, 255).astype(np.uint8)

def augment_copies(X, seed, n_aug=N_AUG):
    """Copy-major order, as in Pipeline A: returns (n_aug*len(X), ...) and the parent position."""
    rng = np.random.default_rng(seed)
    out = [np.stack([augment_once(im, rng) for im in X]) for _ in range(n_aug)]
    return np.concatenate(out), np.tile(np.arange(len(X)), n_aug)

def clahe_copy(src, dst):
    dst = Path(dst)
    if dst.exists(): return True
    img = cv2.imread(str(src))
    if img is None: return False
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB); lab[:, :, 0] = cl.apply(lab[:, :, 0])
    dst.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(dst.with_suffix(".png")), cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))

# ----------------------------------------------------------------------------- duplicates
_POPCNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

def dhash_u64(img_rgb, hash_size=8):
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (hash_size + 1, hash_size))
    bits = np.packbits(g[:, 1:] > g[:, :-1])
    return np.frombuffer(bits.tobytes(), dtype=">u8")[0]

def pairs_within(hashes_u64, max_d, chunk=1024, cap=5_000_000):
    """All pairs (i<j) with Hamming distance <= max_d, plus a histogram of distances 0..max_d."""
    h = np.asarray(hashes_u64, dtype=np.uint64); n = len(h)
    view = h.view(np.uint8).reshape(n, 8)
    I, J, D, hist, capped = [], [], [], np.zeros(max_d + 1, dtype=np.int64), False
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d = _POPCNT[view[s:e, None, :] ^ view[None, :, :]].sum(axis=2, dtype=np.int32)
        ii, jj = np.where(d <= max_d); ii = ii + s
        k = ii < jj; ii, jj = ii[k], jj[k]; dd = d[ii - s, jj]
        hist += np.bincount(dd, minlength=max_d + 1)[:max_d + 1]
        if not capped:
            I.append(ii); J.append(jj); D.append(dd)
            if sum(map(len, I)) > cap: capped = True
        print(f"   dHash scan {e}/{n}", end="\r", flush=True)
    print()
    cat = lambda L, t: np.concatenate(L).astype(t) if L else np.zeros(0, t)
    return cat(I, np.int64), cat(J, np.int64), cat(D, np.int16), hist, capped

def union_groups(n, pairs):
    parent = np.arange(n)
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb: parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)])

# ----------------------------------------------------------------------------- frozen features
FEATURE_CONFIGS = {
    # name: backbones, input size, preprocessing ("blur" | "none" | "clahe")
    "A3_224_blur":   dict(backbones=["MobileNetV2", "EfficientNetB0", "DenseNet121"], size=224, pre="blur"),
    "A3_224_none":   dict(backbones=["MobileNetV2", "EfficientNetB0", "DenseNet121"], size=224, pre="none"),
    "CNX_224_blur":  dict(backbones=["ConvNeXtBase"], size=224, pre="blur"),
    "CNX_384_blur":  dict(backbones=["ConvNeXtBase"], size=384, pre="blur"),
    "CNX_384_clahe": dict(backbones=["ConvNeXtBase"], size=384, pre="clahe"),
}
_NETS = {}

def backbone(name, size):
    from tensorflow.keras import applications as KA
    key = (name, size)
    if key not in _NETS:
        ctor, prep = {"MobileNetV2": (KA.MobileNetV2, KA.mobilenet_v2.preprocess_input),
                      "EfficientNetB0": (KA.EfficientNetB0, KA.efficientnet.preprocess_input),
                      "DenseNet121": (KA.DenseNet121, KA.densenet.preprocess_input),
                      "ConvNeXtBase": (KA.ConvNeXtBase, KA.convnext.preprocess_input)}[name]
        _NETS[key] = (ctor(weights="imagenet", include_top=False, input_shape=(size, size, 3),
                           pooling="avg"), prep)
    return _NETS[key]

def embed(X, cfg, batch=None):
    """X: uint8 (n, s, s, 3) already preprocessed. Returns concatenated features (float32)."""
    feats = []
    for b in cfg["backbones"]:
        net, prep = backbone(b, cfg["size"])
        bs = batch or (64 if b != "ConvNeXtBase" else (32 if cfg["size"] <= 224 else 16))   # 64 x 384 px ran out of GPU memory
        out = []
        for i in range(0, len(X), bs):      # one small batch on the GPU at a time (whole-array predict
            xb = prep(X[i:i + bs].astype(np.float32))   # copied ~1 GB to the GPU and failed)
            out.append(np.asarray(net(xb, training=False), dtype=np.float32))
        feats.append(np.concatenate(out))
    return np.concatenate(feats, axis=1).astype(np.float32)

def load_preprocessed(fd, rows, cfg):
    col = "clahe_path" if cfg["pre"] == "clahe" else "abs_path"
    return np.stack([preprocess_one(read_rgb(fd[col].iat[i], cfg["size"]), cfg["pre"]) for i in rows])

def extract_dataset(name, fd, cfg_name, cache_dir, chunk=512):
    """Features for every row of the fold file, cached. Returns (F, timing dict)."""
    cfg = FEATURE_CONFIGS[cfg_name]
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    fpath, tpath = cache_dir / f"{name}__{cfg_name}.npy", cache_dir / f"{name}__{cfg_name}__time.json"
    if fpath.exists() and tpath.exists():
        return np.load(fpath), json.loads(tpath.read_text())
    t_load = t_net = 0.0; parts = []
    backbone(cfg["backbones"][0], cfg["size"])                 # build the model outside the timer
    for s in range(0, len(fd), chunk):
        rows = np.arange(s, min(s + chunk, len(fd)))
        t0 = time.perf_counter(); X = load_preprocessed(fd, rows, cfg); t1 = time.perf_counter()
        parts.append(embed(X, cfg)); t2 = time.perf_counter()
        t_load += t1 - t0; t_net += t2 - t1
        print(f"   {name} {cfg_name}: {rows[-1] + 1}/{len(fd)}", end="\r", flush=True)
    F = np.concatenate(parts)
    timing = dict(dataset=name, config=cfg_name, n_images=len(fd), load_preprocess_s=t_load,
                  network_s=t_net, images_per_s=len(fd) / max(t_net, 1e-9))
    np.save(fpath, F); tpath.write_text(json.dumps(timing))
    print(f"   {name} {cfg_name}: {len(fd)} images, load+pre {t_load:.0f}s, network {t_net:.0f}s     ")
    return F, timing

# ----------------------------------------------------------------------------- heads
def make_head(spec, seed):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.ensemble import RandomForestClassifier
    k = spec["kind"]
    if k == "logreg":
        clf = LogisticRegression(C=spec["C"], class_weight=spec.get("cw"), max_iter=3000, random_state=seed)
    elif k == "knn":
        clf = KNeighborsClassifier(n_neighbors=5, weights="distance", metric="cosine")
    elif k == "rf":
        clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, random_state=seed, n_jobs=1)
    else:
        raise ValueError(k)
    return make_pipeline(StandardScaler(), clf)

def spec_name(spec):
    return "|".join(f"{k}={v}" for k, v in sorted(spec.items()))

def full_proba(model, X, n_classes):
    """predict_proba padded to all classes (a fold may miss a rare class in training)."""
    p = model.predict_proba(X); out = np.zeros((len(X), n_classes), dtype=np.float32)
    out[:, model.classes_] = p
    return out

def metrics(y, pred):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average="macro", zero_division=0))

# ----------------------------------------------------------------------------- statistics
def corrected_ttest(d, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test on J paired differences d_j.
    t = mean(d) / sqrt((1/J + n_test/n_train) * s_d^2), df = J - 1."""
    from scipy import stats
    d = np.asarray(d, dtype=float); J = len(d)
    var = d.var(ddof=1) * (1 / J + n_test / n_train)
    se = np.sqrt(var); t = d.mean() / se if se > 0 else np.inf * np.sign(d.mean())
    p = 2 * stats.t.sf(abs(t), df=J - 1); half = stats.t.ppf(0.975, J - 1) * se
    return dict(mean=d.mean(), ci_lo=d.mean() - half, ci_hi=d.mean() + half, t=t, df=J - 1, p=p, J=J)

def holm(pvals):
    p = np.asarray(pvals, dtype=float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(run, 1.0)
    return adj

def wilson(k, n, z=1.959964):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h

def cluster_bootstrap_mean(values, groups, n_boot=10_000, seed=0):
    """95% percentile CI of the mean of per-image values, resampling duplicate groups."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"v": values, "g": groups}).groupby("g")["v"].agg(["sum", "count"])
    s, c = df["sum"].values, df["count"].values; G = len(df)
    idx = rng.integers(0, G, size=(n_boot, G))
    boots = s[idx].sum(1) / c[idx].sum(1)
    return np.percentile(boots, [2.5, 97.5])

def save_pred(path, idx, y, prob, classes):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, idx=idx, y=y, prob=prob.astype(np.float16), classes=classes)

def append_csv(path, rows):
    """Append rows, keeping one header: if new columns appear, the file is rewritten with all of them
    (the first version wrote rows with a different number of fields under the old header)."""
    path = Path(path); df = pd.DataFrame(rows if isinstance(rows, list) else [rows])
    if not path.exists():
        df.to_csv(path, index=False); return
    head = list(pd.read_csv(path, nrows=0).columns)
    if set(df.columns) <= set(head):
        df.reindex(columns=head).to_csv(path, mode="a", header=False, index=False)
    else:
        pd.concat([pd.read_csv(path), df], ignore_index=True).to_csv(path, index=False)

def repair_csv(path, extra_schemas):
    """Fix a results file whose rows have more fields than its header. extra_schemas maps a field count
    to the column names those rows were written with. Returns True if the file was rewritten."""
    import csv
    path = Path(path)
    if not path.exists(): return False
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    head = rows[0]
    if all(len(r) == len(head) for r in rows[1:] if r): return False
    recs = []
    for r in rows[1:]:
        if not r: continue
        cols = head if len(r) == len(head) else extra_schemas[len(r)]
        recs.append(dict(zip(cols, r)))
    path.with_suffix(".csv.bak").write_bytes(path.read_bytes())
    pd.DataFrame(recs).to_csv(path, index=False)
    print(f"repaired {path.name}: {len(recs)} rows (backup: {path.name}.bak)")
    return True

# ----------------------------------------------------------------------------- Pipeline B (R3 code)
B_CFG = dict(img_size=384, batch_size=16, epochs_phase1=25, lr_phase1=1e-4, patience_phase1=7,
             epochs_phase2a=20, lr_phase2a=1e-5, patience_phase2a=7, epochs_phase2b=10, lr_phase2b=5e-6,
             patience_phase2b=6, unfreeze_top=30, inner_val_fraction=0.10, mixed_precision=True)

def b_setup():
    """Mixed precision + the Keras 2.10 ConvNeXt LayerScale dtype fix used in R3."""
    import tensorflow as tf
    gpu_memory_growth()
    if B_CFG["mixed_precision"]:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        from keras.applications import convnext as _cnx
        _cnx.LayerScale.call = lambda self, x: x * tf.cast(self.gamma, x.dtype)

def b_dataset(paths, labels, train, seed=0):
    import tensorflow as tf
    S = B_CFG["img_size"]
    def prep(path, label):
        img = tf.image.decode_png(tf.io.read_file(path), channels=3)
        img = tf.image.resize(img, [S, S]); img.set_shape([S, S, 3])
        return tf.keras.applications.convnext.preprocess_input(img), label
    def aug(img, label):
        img = tf.image.random_flip_left_right(img); img = tf.image.random_flip_up_down(img)
        img = tf.image.random_brightness(img, max_delta=0.2); img = tf.image.random_contrast(img, 0.8, 1.2)
        img = tf.image.random_saturation(img, 0.8, 1.2)
        c = tf.cast(tf.cast(S, tf.float32) * tf.random.uniform([], 0.85, 1.0), tf.int32)
        img = tf.image.random_crop(img, size=[c, c, 3])
        return tf.image.resize(img, [S, S]), label
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if train: ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE)
    if train: ds = ds.map(aug, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(B_CFG["batch_size"]).prefetch(tf.data.AUTOTUNE)

def b_train_eval(fd, tr, te, seed, frozen):
    """R3's three-phase ConvNeXt-B training; frozen=True keeps the backbone frozen in every phase."""
    import tensorflow as tf
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.utils.class_weight import compute_class_weight
    S = B_CFG["img_size"]; classes = classes_of(fd); y = labels_of(fd)
    tf.keras.utils.set_random_seed(seed)
    k = max(2, round(1 / B_CFG["inner_val_fraction"]))
    a, b = next(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(
        np.zeros(len(tr)), y[tr], fd["group"].values[tr]))
    fit, val = tr[a], tr[b]
    assert not set(fd.group.values[fit]) & set(fd.group.values[val])
    assert not set(fd.group.values[tr]) & set(fd.group.values[te])
    P = fd["clahe_path"].values
    ds_fit, ds_val, ds_te = b_dataset(P[fit], y[fit], True, seed), b_dataset(P[val], y[val], False), \
        b_dataset(P[te], y[te], False)
    present = np.unique(y[fit])
    cw = dict(zip(present, compute_class_weight("balanced", classes=present, y=y[fit])))

    base = tf.keras.applications.ConvNeXtBase(include_top=False, weights="imagenet", input_shape=(S, S, 3))
    base.trainable = False
    inp = tf.keras.Input((S, S, 3)); x = base(inp, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x); x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x); x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x); x = tf.keras.layers.Dense(len(classes))(x)
    model = tf.keras.Model(inp, tf.keras.layers.Activation("softmax", dtype="float32")(x))
    ntr = lambda: int(sum(np.prod(v.shape) for v in model.trainable_weights))

    def phase(ep, lr, pat, clip, lr_pat):
        opt = tf.keras.optimizers.Adam(lr, clipnorm=1.0) if clip else tf.keras.optimizers.Adam(lr)
        model.compile(optimizer=opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        h = model.fit(ds_fit, validation_data=ds_val, epochs=ep, class_weight=cw, verbose=2, callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=pat,
                                             restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=lr_pat, min_lr=1e-7)])
        return len(h.history["loss"])

    C = B_CFG; t0 = time.perf_counter(); eps, n_tr = [], []
    n_tr.append(ntr()); eps.append(phase(C["epochs_phase1"], C["lr_phase1"], C["patience_phase1"], False, 4))
    base.trainable = True
    for layer in base.layers[:-C["unfreeze_top"]]: layer.trainable = False
    if frozen: base.trainable = False
    n_tr.append(ntr()); eps.append(phase(C["epochs_phase2a"], C["lr_phase2a"], C["patience_phase2a"], True, 4))
    for layer in base.layers: layer.trainable = True
    if frozen: base.trainable = False
    n_tr.append(ntr()); eps.append(phase(C["epochs_phase2b"], C["lr_phase2b"], C["patience_phase2b"], True, 3))
    train_s = time.perf_counter() - t0
    t0 = time.perf_counter(); prob = model.predict(ds_te, verbose=0); infer_s = time.perf_counter() - t0
    model = base = None; tf.keras.backend.clear_session(); gc.collect()
    return prob, dict(train_s=train_s, infer_ms_per_image=1000 * infer_s / len(te), n_fit=len(fit), n_val=len(val),
                      epochs=eps, trainable=n_tr)
