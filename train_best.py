import os
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import torch
from torch.utils.data import DataLoader

from hparam_search import CondDecoder, WakeDataset, train_model, device

FINAL_EPOCHS = 150
PLOTS_DIR    = "plots"
CKPT_DIR     = "checkpoints"
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(CKPT_DIR,  exist_ok=True)


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_final_curve(train_l, val_l, val_rmse_u, val_rmse_v, val_rmse_vec):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    ep = range(1, len(train_l) + 1)

    axes[0].plot(ep, train_l, label="Train MSE (norm)", color="steelblue")
    axes[0].plot(ep, val_l,   label="Val MSE (norm)",   color="crimson", linestyle="--")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("MSE (normalised deficit)")
    axes[0].set_title("Training Loss"); axes[0].set_yscale("log")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(ep, val_rmse_u, label="RMSE u (m/s)", color="steelblue")
    axes[1].plot(ep, val_rmse_v, label="RMSE v (m/s)", color="crimson", linestyle="--")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("RMSE (m/s)")
    axes[1].set_title("Val RMSE per channel"); axes[1].set_yscale("log")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    axes[2].plot(ep, val_rmse_vec, label="RMSE vec (m/s)", color="darkorange")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("RMSE (m/s)")
    axes[2].set_title("Val RMSE — sqrt(mean(du²+dv²))"); axes[2].set_yscale("log")
    axes[2].legend(); axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "final_training_curve.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"Saved -> {path}")


def plot_field_comparison(u_true_abs, v_true_abs, u_pred_abs, v_pred_abs,
                           u_true_def, v_true_def, u_pred_def, v_pred_def,
                           x, y, windspeed, ti, yaw, case_idx):
    # 4 rows (u_deficit, v_deficit, u_abs, v_abs) x 3 cols (true, pred, error)
    fig = plt.figure(figsize=(14, 10))
    gs  = GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.35)
    fig.suptitle(f"Case {case_idx}  —  U∞={windspeed:.1f} m/s,  TI={ti:.3f},  yaw={yaw:.1f}°",
                 fontsize=12, fontweight="bold")

    rows = [
        ("u deficit [m/s]", u_true_def, u_pred_def),
        ("v deficit [m/s]", v_true_def, v_pred_def),
        ("u abs [m/s]",     u_true_abs, u_pred_abs),
        ("v abs [m/s]",     v_true_abs, v_pred_abs),
    ]

    for row_i, (label, true_f, pred_f) in enumerate(rows):
        err  = pred_f - true_f
        vmin = min(true_f.min(), pred_f.min())
        vmax = max(true_f.max(), pred_f.max())
        emax = np.abs(err).max()
        ext  = [x.min(), x.max(), y.min(), y.max()]

        ax_t = fig.add_subplot(gs[row_i, 0])
        ax_p = fig.add_subplot(gs[row_i, 1])
        ax_e = fig.add_subplot(gs[row_i, 2])

        im_t = ax_t.imshow(true_f, origin="lower", vmin=vmin, vmax=vmax, extent=ext, aspect="auto")
        im_p = ax_p.imshow(pred_f, origin="lower", vmin=vmin, vmax=vmax, extent=ext, aspect="auto")
        im_e = ax_e.imshow(err,    origin="lower", vmin=-emax, vmax=emax, cmap="RdBu_r", extent=ext, aspect="auto")

        for ax, im, ttl in [(ax_t, im_t, f"{label} — true"),
                             (ax_p, im_p, f"{label} — pred"),
                             (ax_e, im_e, f"{label} — error")]:
            ax.set_title(ttl, fontsize=9)
            ax.set_xlabel("x [m]", fontsize=8); ax.set_ylabel("y [m]", fontsize=8)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    path = os.path.join(PLOTS_DIR, f"field_comparison_case{case_idx:03d}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved -> {path}")


def plot_scatter(true_abs, pred_abs):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, ch, label in [(axes[0], 0, "u [m/s]"), (axes[1], 1, "v [m/s]")]:
        true_flat = true_abs[:, ch].ravel()
        pred_flat = pred_abs[:, ch].ravel()
        idx = np.random.choice(len(true_flat), size=min(40000, len(true_flat)), replace=False)
        ax.scatter(true_flat[idx], pred_flat[idx], s=0.5, alpha=0.3, color="steelblue")
        lims = [min(true_flat.min(), pred_flat.min()), max(true_flat.max(), pred_flat.max())]
        ax.plot(lims, lims, "r--", lw=1.5, label="y = x")
        r2 = float(1 - np.var(pred_flat - true_flat) / (np.var(true_flat) + 1e-12))
        ax.set_title(f"{label}  —  R² = {r2:.4f}")
        ax.set_xlabel("True"); ax.set_ylabel("Predicted")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "test_scatter_abs.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"Saved -> {path}")


def compute_metrics(true_u, pred_u, true_v, pred_v):
    du      = pred_u - true_u
    dv      = pred_v - true_v
    rmse_vec = float(np.sqrt(np.mean(du ** 2 + dv ** 2)))  # vector RMSE — matches Romero et al.
    rmse_u   = float(np.sqrt(np.mean(du ** 2)))
    rmse_v   = float(np.sqrt(np.mean(dv ** 2)))
    mae_u    = float(np.mean(np.abs(du)))
    mae_v    = float(np.mean(np.abs(dv)))
    r2_u     = float(1 - np.var(du) / (np.var(true_u) + 1e-12))
    r2_v     = float(1 - np.var(dv) / (np.var(true_v) + 1e-12))
    return dict(rmse_vec=rmse_vec, rmse_u=rmse_u, rmse_v=rmse_v,
                mae_u=mae_u, mae_v=mae_v, r2_u=r2_u, r2_v=r2_v)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading data ...")
    raw = np.load("data/wake_dataset.npz")

    data = dict(
        inputs_tr  = raw["inputs_tr"],   fields_tr  = raw["fields_tr"],
        inputs_val = raw["inputs_val"],  fields_val = raw["fields_val"],
        inputs_te  = raw["inputs_te"],   fields_te  = raw["fields_te"],
        fld_mean   = raw["fld_mean"],    fld_std    = raw["fld_std"],
    )
    x             = raw["x"]
    y             = raw["y"]
    u_abs_te      = raw["u_abs_te"]       # (N_te, 2, ny, nx) — held-out test set absolute fields
    u_inf_te      = raw["u_inf_te"]       # (N_te,) freestream speed
    inputs_te_raw = raw["inputs_te_raw"]  # (N_te, 3) physical [windspeed, ti, yaw]
    fld_mean      = raw["fld_mean"]
    fld_std       = raw["fld_std"]

    print(f"Train: {data['inputs_tr'].shape[0]}  |  Val: {data['inputs_val'].shape[0]}  |  Test (held out): {data['inputs_te'].shape[0]}")

    with open(os.path.join(CKPT_DIR, "best_config.json")) as f:
        best_config = json.load(f)
    best_config["epochs"] = FINAL_EPOCHS
    print(f"\nFinal config:\n{json.dumps(best_config, indent=2)}\n")

    print(f"Training final model for {FINAL_EPOCHS} epochs ...")
    t0     = time.time()
    result = train_model(best_config, data, verbose=True)
    print(f"\nFinished in {(time.time()-t0)/60:.1f}min  |  best val MSE = {result['best_val_mse']:.6f}  |  {result['n_params']:,} params")

    torch.save(result["best_state"], os.path.join(CKPT_DIR, "final_model.pt"))
    plot_final_curve(result["train_losses"], result["val_losses"],
                     result["val_rmse_u"], result["val_rmse_v"], result["val_rmse_vec"])

    # Reload best weights for inference on held-out test set
    ny = data["fields_tr"].shape[2]
    nx = data["fields_tr"].shape[3]
    model = CondDecoder(
        ny=ny, nx=nx,
        hidden_dim  = best_config["hidden_dim"],
        latent_dim  = best_config["latent_dim"],
        base_ch     = best_config["base_ch"],
        n_fc_layers = best_config["n_fc_layers"],
        dropout     = best_config["dropout"],
    ).to(device)
    model.load_state_dict(result["best_state"])
    model.eval()

    print("\nEvaluating on held-out test set ...")
    test_ld = DataLoader(WakeDataset(data["inputs_te"], data["fields_te"]), batch_size=32, shuffle=False)
    pred_norm_list = []
    with torch.no_grad():
        for xb, _ in test_ld:
            pred_norm_list.append(model(xb.to(device)).cpu().numpy())
    pred_norm = np.concatenate(pred_norm_list, axis=0)   # (N_te, 2, ny, nx) normalised deficit
    true_norm = data["fields_te"]

    # Unnormalise deficit to physical units
    pred_deficit = pred_norm * fld_std + fld_mean
    true_deficit = true_norm * fld_std + fld_mean

    # Reconstruct absolute fields: u = U_inf - u_deficit,  v = 0 - v_deficit
    U_inf      = u_inf_te[:, None, None, None]
    freestream = np.concatenate([U_inf, np.zeros_like(U_inf)], axis=1)
    pred_abs   = freestream - pred_deficit
    true_abs   = u_abs_te

    m_def = compute_metrics(true_deficit[:, 0], pred_deficit[:, 0],
                            true_deficit[:, 1], pred_deficit[:, 1])
    m_abs = compute_metrics(true_abs[:, 0], pred_abs[:, 0],
                            true_abs[:, 1], pred_abs[:, 1])

    # Field comparison plots for first 5 held-out test cases
    for k in range(min(5, len(true_abs))):
        windspeed_k, ti_k, yaw_k = inputs_te_raw[k]
        plot_field_comparison(
            u_true_abs=true_abs[k, 0],     v_true_abs=true_abs[k, 1],
            u_pred_abs=pred_abs[k, 0],     v_pred_abs=pred_abs[k, 1],
            u_true_def=true_deficit[k, 0], v_true_def=true_deficit[k, 1],
            u_pred_def=pred_deficit[k, 0], v_pred_def=pred_deficit[k, 1],
            x=x, y=y, windspeed=windspeed_k, ti=ti_k, yaw=yaw_k, case_idx=k,
        )

    plot_scatter(true_abs, pred_abs)

    print("\n" + "=" * 60)
    print("TEST SET RESULTS (held-out, never seen during training or search)")
    print("DEFICIT FIELDS (m/s)")
    print(f"  RMSE vector : {m_def['rmse_vec']:.4f}")
    print(f"  RMSE u      : {m_def['rmse_u']:.4f}   MAE u : {m_def['mae_u']:.4f}   R² u : {m_def['r2_u']:.4f}")
    print(f"  RMSE v      : {m_def['rmse_v']:.4f}   MAE v : {m_def['mae_v']:.4f}   R² v : {m_def['r2_v']:.4f}")
    print("ABSOLUTE FIELDS (m/s)")
    print(f"  RMSE vector : {m_abs['rmse_vec']:.4f}")
    print(f"  RMSE u      : {m_abs['rmse_u']:.4f}   MAE u : {m_abs['mae_u']:.4f}   R² u : {m_abs['r2_u']:.4f}")
    print(f"  RMSE v      : {m_abs['rmse_v']:.4f}   MAE v : {m_abs['mae_v']:.4f}   R² v : {m_abs['r2_v']:.4f}")
    print(f"Parameters    : {result['n_params']:,}")
    print("=" * 60)