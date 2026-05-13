import os
import random
import time
import numpy as np
from floris import FlorisModel
from multiprocessing import Pool, cpu_count

WINDSPEED_RANGE = (3.0, 11.0)
TI_RANGE        = (0.0, 0.15)
YAW_RANGE       = (-30.0, 30.0)
HUB_HEIGHT      = 90.0
DATA_YAML       = "data.yaml"
N_SAMPLES       = 5000
N_WORKERS       = cpu_count()

TRAIN_RATIO = 0.8   # 80% train
VAL_RATIO   = 0.1   # 10% val  (used during training for model selection)
TEST_RATIO  = 0.1   # 10% test (held out — only touched in train_best.py)


# Top-level worker — must be outside __main__ for multiprocessing pickle
def _sample_worker(args):
    idx, windspeed, ti, yaw = args

    fm = FlorisModel(DATA_YAML)
    fm.set(
        wind_directions        = [-90.0],
        wind_speeds            = [float(windspeed)],
        turbulence_intensities = [float(ti)],
        layout_x               = [0.0],
        layout_y               = [0.0],
        yaw_angles             = np.array([[float(yaw)]]),
    )
    fm.run()

    plane    = fm.calculate_horizontal_plane(height=HUB_HEIGHT)
    df       = plane.df
    x_unique = np.unique(df["x1"].values)
    y_unique = np.unique(df["x2"].values)
    nx = len(x_unique)
    ny = len(y_unique)

    u_grid = df["u"].values.reshape(ny, nx).astype(np.float32)
    v_grid = df["v"].values.reshape(ny, nx).astype(np.float32)

    # Velocity deficits: how much the turbine slows/deflects the flow
    # u_deficit = U_inf - u,  v_deficit = 0 - v  (freestream v = 0)
    u_deficit = (windspeed - u_grid).astype(np.float32)
    v_deficit = (0.0       - v_grid).astype(np.float32)

    return idx, windspeed, ti, yaw, u_grid, v_grid, u_deficit, v_deficit, x_unique, y_unique


def _progress_callback(result):
    # Called in the main process each time a worker finishes — used for progress printing
    _progress_callback.done += 1
    done  = _progress_callback.done
    total = _progress_callback.total
    if done % 50 == 0 or done == total:
        elapsed = time.time() - _progress_callback.t0
        rate    = done / elapsed
        eta     = (total - done) / rate if rate > 0 else 0
        print(f"  [{done}/{total}]  elapsed {elapsed:.0f}s  ETA {eta:.0f}s")


def build_dataset(n_samples=N_SAMPLES, seed=0):
    random.seed(seed)
    np.random.seed(seed)

    windspeeds = [random.uniform(*WINDSPEED_RANGE) for _ in range(n_samples)]
    tis        = [random.uniform(*TI_RANGE)        for _ in range(n_samples)]
    yaws       = [random.uniform(*YAW_RANGE)       for _ in range(n_samples)]
    args       = [(i, windspeeds[i], tis[i], yaws[i]) for i in range(n_samples)]

    _progress_callback.done  = 0
    _progress_callback.total = n_samples
    _progress_callback.t0    = time.time()

    print(f"Generating {n_samples} samples using {N_WORKERS} workers ...")
    with Pool(N_WORKERS) as pool:
        results = [pool.apply_async(_sample_worker, (a,), callback=_progress_callback) for a in args]
        results = [r.get() for r in results]

    results.sort(key=lambda r: r[0])

    inputs    = np.array([[r[1], r[2], r[3]] for r in results], dtype=np.float32)  # (N, 3)
    u_abs     = np.stack([r[4] for r in results]).astype(np.float32)               # (N, ny, nx)
    v_abs     = np.stack([r[5] for r in results]).astype(np.float32)
    u_deficit = np.stack([r[6] for r in results]).astype(np.float32)
    v_deficit = np.stack([r[7] for r in results]).astype(np.float32)
    u_inf     = inputs[:, 0].copy()
    x_unique  = results[0][8]
    y_unique  = results[0][9]

    total_time = time.time() - _progress_callback.t0
    print(f"Done in {total_time:.1f}s. Grid: {len(y_unique)} x {len(x_unique)}")
    return inputs, u_abs, v_abs, u_deficit, v_deficit, u_inf, x_unique, y_unique


def split_and_normalise(inputs, u_abs, v_abs, u_deficit, v_deficit, u_inf,
                        train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, seed=0):
    np.random.seed(seed)
    N   = inputs.shape[0]
    idx = np.random.permutation(N)

    n_train = int(train_ratio * N)
    n_val   = int(val_ratio   * N)
    # Remaining samples go to test
    tr  = idx[:n_train]
    val = idx[n_train:n_train + n_val]
    te  = idx[n_train + n_val:]

    print(f"Split: {len(tr)} train | {len(val)} val | {len(te)} test")

    # Stack into 2-channel field tensors: ch0=u, ch1=v
    fields    = np.stack([u_deficit, v_deficit], axis=1)  # (N, 2, ny, nx)
    u_abs_all = np.stack([u_abs,     v_abs],     axis=1)  # (N, 2, ny, nx)

    fields_tr,  fields_val,  fields_te  = fields[tr],    fields[val],    fields[te]
    inputs_tr,  inputs_val,  inputs_te  = inputs[tr],    inputs[val],    inputs[te]
    u_abs_tr,   u_abs_val,   u_abs_te   = u_abs_all[tr], u_abs_all[val], u_abs_all[te]
    u_inf_tr,   u_inf_val,   u_inf_te   = u_inf[tr],     u_inf[val],     u_inf[te]

    # Normalise using training set stats only
    inp_mean = inputs_tr.mean(axis=0)
    inp_std  = inputs_tr.std(axis=0) + 1e-8

    fld_mean = fields_tr.mean(axis=(0, 2, 3), keepdims=True)  # (1, 2, 1, 1)
    fld_std  = fields_tr.std( axis=(0, 2, 3), keepdims=True) + 1e-8

    def norm_inp(x): return (x - inp_mean) / inp_std
    def norm_fld(f): return (f - fld_mean) / fld_std

    return dict(
        # Normalised (what the model sees)
        inputs_tr  = norm_inp(inputs_tr),   fields_tr  = norm_fld(fields_tr),
        inputs_val = norm_inp(inputs_val),  fields_val = norm_fld(fields_val),
        inputs_te  = norm_inp(inputs_te),   fields_te  = norm_fld(fields_te),
        # Raw physical (for plots and reconstruction)
        inputs_tr_raw  = inputs_tr,   inputs_val_raw = inputs_val,  inputs_te_raw = inputs_te,
        u_abs_tr       = u_abs_tr,    u_abs_val      = u_abs_val,   u_abs_te      = u_abs_te,
        u_inf_tr       = u_inf_tr,    u_inf_val      = u_inf_val,   u_inf_te      = u_inf_te,
        # Normalisation stats (needed to invert at inference)
        inp_mean = inp_mean,  inp_std = inp_std,
        fld_mean = fld_mean,  fld_std = fld_std,
    )


if __name__ == "__main__":
    inputs, u_abs, v_abs, u_deficit, v_deficit, u_inf, x, y = build_dataset(n_samples=N_SAMPLES, seed=0)
    split = split_and_normalise(inputs, u_abs, v_abs, u_deficit, v_deficit, u_inf)

    print(f"inputs_tr shape : {split['inputs_tr'].shape}")
    print(f"fields_tr shape : {split['fields_tr'].shape}")

    os.makedirs("data", exist_ok=True)
    np.savez_compressed(
        "data/wake_dataset.npz",
        x = x, y = y,
        **{k: v for k, v in split.items()},
    )
    print("Saved -> data/wake_dataset.npz")