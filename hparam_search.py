import os
import json
import time
import itertools
import numpy as np
import matplotlib.pyplot as plt
from copy import deepcopy

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

torch.manual_seed(42)
np.random.seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


# ── Dataset ───────────────────────────────────────────────────────────────────

class WakeDataset(Dataset):
    def __init__(self, inputs_norm, fields_norm):
        self.inputs = torch.from_numpy(inputs_norm.astype(np.float32))
        self.fields = torch.from_numpy(fields_norm.astype(np.float32))

    def __len__(self):
        return self.inputs.shape[0]

    def __getitem__(self, idx):
        return self.inputs[idx], self.fields[idx]


# ── Model ─────────────────────────────────────────────────────────────────────

class CondDecoder(nn.Module):
    # Maps 3 scalars (windspeed, TI, yaw) -> (2, ny, nx) normalised deficit field
    def __init__(self, ny, nx, hidden_dim=128, latent_dim=64, base_ch=32, n_fc_layers=2, dropout=0.0):
        super().__init__()
        assert ny % 4 == 0 and nx % 4 == 0, "ny and nx must be divisible by 4"
        self.ny0     = ny // 4
        self.nx0     = nx // 4
        self.base_ch = base_ch

        # FC block: 3 -> hidden_dim (x n_fc_layers) -> latent_dim -> base_ch * ny0 * nx0
        fc_layers = []
        in_dim = 3
        for i in range(n_fc_layers):
            out_dim = hidden_dim if i < n_fc_layers - 1 else latent_dim
            fc_layers += [nn.Linear(in_dim, out_dim), nn.ReLU()]
            if dropout > 0:
                fc_layers.append(nn.Dropout(dropout))
            in_dim = out_dim
        fc_layers += [nn.Linear(latent_dim, base_ch * self.ny0 * self.nx0), nn.ReLU()]
        self.fc = nn.Sequential(*fc_layers)

        # Conv block: two x2 upsamplings -> (2, ny, nx)
        # No final activation — deficit fields can be negative
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(base_ch,      base_ch,       4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(         base_ch,      base_ch // 2,  3, padding=1),           nn.ReLU(),
            nn.ConvTranspose2d(base_ch // 2, base_ch // 2,  4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(         base_ch // 2, 2,             3, padding=1),
        )

    def forward(self, x):
        B = x.shape[0]
        h = self.fc(x)
        h = h.view(B, self.base_ch, self.ny0, self.nx0)
        return self.dec(h)                          # (B, 2, ny, nx)


# ── Metrics ───────────────────────────────────────────────────────────────────

def physical_rmse(pred_norm, true_norm, fld_mean, fld_std):
    # Unnormalise to physical deficit (m/s)
    pred_phys = pred_norm * fld_std + fld_mean
    true_phys = true_norm * fld_std + fld_mean
    du = pred_phys[:, 0] - true_phys[:, 0]
    dv = pred_phys[:, 1] - true_phys[:, 1]
    rmse_u   = float(np.sqrt(np.mean(du ** 2)))
    rmse_v   = float(np.sqrt(np.mean(dv ** 2)))
    rmse_vec = float(np.sqrt(np.mean(du ** 2 + dv ** 2)))  # vector norm — RMS of pointwise speed error
    return rmse_u, rmse_v, rmse_vec


# ── Training function ─────────────────────────────────────────────────────────

def train_model(config, data, verbose=True, cfg_idx=None, n_configs=None, t_search_start=None):
    ny = data["fields_tr"].shape[2]
    nx = data["fields_tr"].shape[3]

    model = CondDecoder(
        ny          = ny,
        nx          = nx,
        hidden_dim  = config["hidden_dim"],
        latent_dim  = config["latent_dim"],
        base_ch     = config["base_ch"],
        n_fc_layers = config["n_fc_layers"],
        dropout     = config["dropout"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Training uses train split; val split used for model selection
    # Test split is held out — never seen here
    train_ds = WakeDataset(data["inputs_tr"],  data["fields_tr"])
    val_ds   = WakeDataset(data["inputs_val"], data["fields_val"])
    train_ld = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True,  drop_last=False)
    val_ld   = DataLoader(val_ds,   batch_size=config["batch_size"], shuffle=False, drop_last=False)

    loss_fn   = nn.MSELoss()
    opt       = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config.get("weight_decay", 0.0))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config["epochs"])

    fld_mean = data["fld_mean"]
    fld_std  = data["fld_std"]

    train_losses = []
    val_losses   = []
    val_rmse_u   = []
    val_rmse_v   = []
    val_rmse_vec = []
    best_val     = float("inf")
    best_state   = None
    t_cfg_start  = time.time()

    for ep in range(1, config["epochs"] + 1):
        # Train
        model.train()
        t_total, t_n = 0.0, 0
        for xb, yb in train_ld:
            xb, yb = xb.to(device), yb.to(device)
            loss   = loss_fn(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            t_total += loss.item() * xb.size(0)
            t_n     += xb.size(0)
        scheduler.step()

        # Validate
        model.eval()
        v_total, v_n       = 0.0, 0
        all_pred, all_true = [], []
        with torch.no_grad():
            for xb, yb in val_ld:
                xb, yb = xb.to(device), yb.to(device)
                pred   = model(xb)
                v_total += loss_fn(pred, yb).item() * xb.size(0)
                v_n     += xb.size(0)
                all_pred.append(pred.cpu().numpy())
                all_true.append(yb.cpu().numpy())

        tr_mse = t_total / t_n
        va_mse = v_total / v_n
        train_losses.append(tr_mse)
        val_losses.append(va_mse)

        pred_np = np.concatenate(all_pred, axis=0)
        true_np = np.concatenate(all_true, axis=0)
        rmse_u, rmse_v, rmse_vec = physical_rmse(pred_np, true_np, fld_mean, fld_std)
        val_rmse_u.append(rmse_u)
        val_rmse_v.append(rmse_v)
        val_rmse_vec.append(rmse_vec)

        if va_mse < best_val:
            best_val   = va_mse
            best_state = deepcopy(model.state_dict())

        if verbose:
            elapsed_cfg    = time.time() - t_cfg_start
            eta_cfg        = elapsed_cfg / ep * (config["epochs"] - ep)
            progress_str   = f"  ep {ep:3d}/{config['epochs']} | train {tr_mse:.5f} | val {va_mse:.5f} | RMSE u {rmse_u:.4f} v {rmse_v:.4f} vec {rmse_vec:.4f} m/s | cfg ETA {eta_cfg:.0f}s"

            # Overall search progress if we have that info
            if cfg_idx is not None and t_search_start is not None:
                elapsed_total = time.time() - t_search_start
                # Estimate based on configs done + fraction of current config
                frac_done     = (cfg_idx + ep / config["epochs"]) / n_configs
                eta_total     = elapsed_total / max(frac_done, 1e-6) * (1 - frac_done)
                progress_str += f" | overall ETA {eta_total/60:.1f}min"

            print(progress_str)

    best_ep = int(np.argmin(val_losses))
    return dict(
        config            = config,
        train_losses      = train_losses,
        val_losses        = val_losses,
        val_rmse_u        = val_rmse_u,
        val_rmse_v        = val_rmse_v,
        val_rmse_vec      = val_rmse_vec,
        best_val_mse      = best_val,
        best_val_rmse_u   = val_rmse_u[best_ep],
        best_val_rmse_v   = val_rmse_v[best_ep],
        best_val_rmse_vec = val_rmse_vec[best_ep],
        best_state        = best_state,
        n_params          = n_params,
    )


# ── Hyperparameter grid ───────────────────────────────────────────────────────
# 24 random configs x 50 epochs ~ 15-18 hrs on local GPU

HPARAM_GRID = {
    "hidden_dim"  : [64, 128],
    "latent_dim"  : [32, 64, 128],
    "base_ch"     : [32, 64],
    "n_fc_layers" : [2, 3],
    "dropout"     : [0.0, 0.1],
    "lr"          : [1e-3, 5e-4, 1e-4],
    "batch_size"  : [16, 32, 64],
    "weight_decay": [0.0],
    "epochs"      : [50],
}

N_SEARCH = 24

def sample_configs(grid, n, seed=42):
    np.random.seed(seed)
    keys       = list(grid.keys())
    values     = list(grid.values())
    all_combos = list(itertools.product(*values))
    np.random.shuffle(all_combos)
    return [dict(zip(keys, c)) for c in all_combos[:n]]


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_all_curves(results, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    best_val = min(r["best_val_mse"] for r in results)
    n        = len(results)
    cmap     = plt.cm.tab20
    colors   = [cmap(i / max(n - 1, 1)) for i in range(n)]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax_tr, ax_val, ax_ruv, ax_rvec = axes[0,0], axes[0,1], axes[1,0], axes[1,1]

    for i, res in enumerate(results):
        ep   = range(1, len(res["train_losses"]) + 1)
        best = res["best_val_mse"] == best_val
        lw   = 2.5 if best else 0.8
        alph = 1.0 if best else 0.35
        lbl  = f"cfg {i} ★" if best else f"cfg {i}"
        ax_tr.plot(ep,   res["train_losses"], color=colors[i], lw=lw, alpha=alph, label=lbl)
        ax_val.plot(ep,  res["val_losses"],   color=colors[i], lw=lw, alpha=alph, label=lbl)
        ax_ruv.plot(ep,  res["val_rmse_u"],   color=colors[i], lw=lw, alpha=alph, linestyle="-",  label=f"{lbl} u")
        ax_ruv.plot(ep,  res["val_rmse_v"],   color=colors[i], lw=lw, alpha=alph, linestyle="--", label=f"{lbl} v")
        ax_rvec.plot(ep, res["val_rmse_vec"], color=colors[i], lw=lw, alpha=alph, label=lbl)

    ax_tr.set_title("Train MSE (normalised deficit)");          ax_tr.set_ylabel("MSE")
    ax_val.set_title("Val MSE (normalised deficit)");           ax_val.set_ylabel("MSE")
    ax_ruv.set_title("Val RMSE u (—) and v (--) (m/s)");       ax_ruv.set_ylabel("RMSE (m/s)")
    ax_rvec.set_title("Val RMSE vector sqrt(du²+dv²) (m/s)");  ax_rvec.set_ylabel("RMSE (m/s)")

    for ax in axes.flat:
        ax.set_xlabel("Epoch"); ax.set_yscale("log"); ax.grid(True, alpha=0.3)
    ax_val.legend(loc="upper right", fontsize=7, ncol=2)

    plt.tight_layout()
    path = os.path.join(save_dir, "hparam_search_curves.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"Saved -> {path}")


def plot_val_bar(results, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    for ax, key, label in [
        (axes[0], "best_val_rmse_u",   "Best Val RMSE u (m/s)"),
        (axes[1], "best_val_rmse_v",   "Best Val RMSE v (m/s)"),
        (axes[2], "best_val_rmse_vec", "Best Val RMSE vector (m/s)"),
    ]:
        vals   = [r[key] for r in results]
        best_i = int(np.argmin(vals))
        colors = ["steelblue"] * len(vals)
        colors[best_i] = "crimson"
        bars = ax.bar(range(len(results)), vals, color=colors, edgecolor="none")
        ax.set_xlabel("Config index"); ax.set_ylabel(label)
        ax.set_yscale("log"); ax.grid(axis="y", alpha=0.3)
        b = bars[best_i]
        ax.text(b.get_x() + b.get_width() / 2, vals[best_i] * 1.05,
                f"{vals[best_i]:.4f}", ha="center", va="bottom", fontsize=8, color="crimson")

    plt.suptitle("Hyperparameter Search — Best Val RMSE by Config", fontweight="bold")
    plt.tight_layout()
    path = os.path.join(save_dir, "hparam_val_bar.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"Saved -> {path}")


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
    print(f"Train: {data['inputs_tr'].shape[0]}  |  Val: {data['inputs_val'].shape[0]}  |  Test (held out): {data['inputs_te'].shape[0]}  |  Field: {data['fields_tr'].shape[1:]}")

    configs = sample_configs(HPARAM_GRID, n=N_SEARCH)
    print(f"\nRunning {N_SEARCH} configs x {configs[0]['epochs']} epochs ...\n")

    os.makedirs("checkpoints", exist_ok=True)
    summary_path = "checkpoints/search_summary.json"

    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)
        completed = {s["idx"] for s in summary}
        print(f"Resuming — {len(completed)}/{N_SEARCH} configs already done\n")
    else:
        summary   = []
        completed = set()

    best_so_far_mse = min((s["best_val_mse"] for s in summary), default=float("inf"))
    t_search_start  = time.time()

    for i, cfg in enumerate(configs):
        if i in completed:
            continue

        elapsed_search = time.time() - t_search_start
        print(f"── Config {i+1}/{N_SEARCH}  (search elapsed: {elapsed_search/60:.1f}min)")
        print(f"   {cfg}")

        res = train_model(cfg, data, verbose=True, cfg_idx=i, n_configs=N_SEARCH, t_search_start=t_search_start)

        cfg_time = sum(  # approximate from loss list length
            (time.time() - t_search_start - elapsed_search) / max(len(res["train_losses"]), 1)
        for _ in [None])
        print(f"\n   ✓ best val MSE = {res['best_val_mse']:.6f}  |  RMSE u {res['best_val_rmse_u']:.4f}  v {res['best_val_rmse_v']:.4f}  vec {res['best_val_rmse_vec']:.4f} m/s  |  {res['n_params']:,} params\n")

        summary.append({
            "idx"             : i,
            "config"          : res["config"],
            "best_val_mse"    : res["best_val_mse"],
            "best_val_rmse_u" : res["best_val_rmse_u"],
            "best_val_rmse_v" : res["best_val_rmse_v"],
            "best_val_rmse_vec": res["best_val_rmse_vec"],
            "n_params"        : res["n_params"],
            "train_losses"    : res["train_losses"],
            "val_losses"      : res["val_losses"],
            "val_rmse_u"      : res["val_rmse_u"],
            "val_rmse_v"      : res["val_rmse_v"],
            "val_rmse_vec"    : res["val_rmse_vec"],
        })
        with open(summary_path, "w") as f:
            json.dump(summary, f)

        if res["best_val_mse"] < best_so_far_mse:
            best_so_far_mse = res["best_val_mse"]
            torch.save(res["best_state"], "checkpoints/best_search_weights.pt")
            with open("checkpoints/best_config.json", "w") as f:
                json.dump(res["config"], f, indent=2)
            print(f"   *** New best! Val MSE {best_so_far_mse:.6f} — weights saved ***\n")

    total_time = time.time() - t_search_start
    print(f"\nSearch complete in {total_time/3600:.2f}hrs")

    best_entry = min(summary, key=lambda s: s["best_val_mse"])
    print("=" * 60)
    print(f"Best config (idx {best_entry['idx']}):  val MSE = {best_entry['best_val_mse']:.6f}  |  RMSE vec = {best_entry['best_val_rmse_vec']:.4f} m/s")
    print(json.dumps(best_entry["config"], indent=2))
    print("=" * 60)

    plot_all_curves([
        {k: s[k] for k in ["train_losses", "val_losses", "val_rmse_u", "val_rmse_v", "val_rmse_vec", "best_val_mse"]}
        for s in summary
    ])
    plot_val_bar([
        {k: s[k] for k in ["best_val_mse", "best_val_rmse_u", "best_val_rmse_v", "best_val_rmse_vec"]}
        for s in summary
    ])

    print("Saved -> checkpoints/best_config.json")
    print("Saved -> checkpoints/best_search_weights.pt")
    print("Saved -> checkpoints/search_summary.json")