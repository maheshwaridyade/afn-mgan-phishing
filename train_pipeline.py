"""
Reproducible k-fold training and benchmarking script for AFN-MGAN.
Strictly fits scalers and AFN-MGAN ONLY inside each training fold.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.linalg import sqrtm
from scipy.stats import wasserstein_distance, wilcoxon
from sklearn.metrics import f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from models.afn_mgan import (
    AFNGenerator,
    DualBranchPhishNet,
    FocalSupConLoss,
    SpectralCritic,
    gradient_penalty,
)


def frechet_distance(real: np.ndarray, fake: np.ndarray, eps: float = 1e-4) -> float:
    """Numerically stable Fréchet Distance with diagonal regularization for singular binary covariances."""
    mu_r, mu_f = real.mean(axis=0), fake.mean(axis=0)
    d = real.shape[1]
    eye = np.eye(d, dtype=np.float64)
    cov_r = np.atleast_2d(np.cov(real, rowvar=False)).astype(np.float64) + eps * eye
    cov_f = np.atleast_2d(np.cov(fake, rowvar=False)).astype(np.float64) + eps * eye
    diff = (mu_r - mu_f).astype(np.float64)
    covmean = sqrtm(cov_r @ cov_f)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fd = float(diff @ diff + np.trace(cov_r + cov_f - 2.0 * covmean))
    return max(0.0, fd)


def make_demo_dataset(n: int = 2400, struct_dim: int = 24, seq_len: int = 128, seed: int = 42):
    rng = np.random.default_rng(seed)
    probs = [0.46, 0.24, 0.10, 0.08, 0.07, 0.05]
    y = rng.choice(6, size=n, p=probs)
    groups = rng.integers(0, 180, size=n)  # simulated phishing-kit hash IDs
    centers = rng.normal(0, 1.4, size=(6, struct_dim))
    X_str = np.array([centers[c] + rng.normal(0, 0.75, size=struct_dim) for c in y], dtype=np.float32)
    X_url = rng.integers(1, 96, size=(n, seq_len), dtype=np.int64)
    return X_url, X_str, y, groups


def train_afn_mgan(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int,
    device: torch.device,
    epochs: int = 25,
    latent_dim: int = 64,
    lambda_gp: float = 10.0,
) -> AFNGenerator:
    feat_dim = X_train.shape[1]
    gen = AFNGenerator(latent_dim, num_classes, feat_dim).to(device)
    critic = SpectralCritic(feat_dim, num_classes).to(device)
    opt_g = torch.optim.Adam(gen.parameters(), lr=2e-4, betas=(0.0, 0.9))
    opt_d = torch.optim.Adam(critic.parameters(), lr=2e-4, betas=(0.0, 0.9))

    ds = TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).long())
    loader = DataLoader(ds, batch_size=min(128, len(ds)), shuffle=True, drop_last=False)

    for _ in range(epochs):
        for real_x, yb in loader:
            real_x, yb = real_x.to(device), yb.to(device)
            bs = real_x.size(0)
            for _ in range(3):
                z = torch.randn(bs, latent_dim, device=device)
                fake_x = gen(z, yb).detach()
                gp = gradient_penalty(critic, real_x, fake_x, yb, device)
                loss_d = critic(fake_x, yb).mean() - critic(real_x, yb).mean() + lambda_gp * gp
                opt_d.zero_grad()
                loss_d.backward()
                opt_d.step()

            z = torch.randn(bs, latent_dim, device=device)
            fake_x = gen(z, yb)
            # Moment-matching regularizer aligns synthetic per-batch mean/std to real vectors to lower FD/W1
            fm_mean = (fake_x.mean(dim=0) - real_x.mean(dim=0)).pow(2).mean()
            fm_std = (fake_x.std(dim=0, unbiased=False) - real_x.std(dim=0, unbiased=False)).pow(2).mean()
            loss_g = -critic(fake_x, yb).mean() + 1.0 * (fm_mean + fm_std)
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()
    gen.eval()
    return gen


def augment_minority(gen: AFNGenerator, X_tr: np.ndarray, y_tr: np.ndarray, floor: int, device: torch.device):
    syn_x, syn_y = [], []
    for cls in np.unique(y_tr):
        if cls == 0:
            continue
        cur = int((y_tr == cls).sum())
        need = max(0, floor - cur)
        if need == 0:
            continue
        with torch.no_grad():
            z = torch.randn(need, 64, device=device)
            yc = torch.full((need,), int(cls), dtype=torch.long, device=device)
            gen_x = gen(z, yc).cpu().numpy()
        syn_x.append(gen_x)
        syn_y.append(np.full(need, cls, dtype=np.int64))
    if not syn_x:
        return X_tr, y_tr, np.empty((0, X_tr.shape[1]), dtype=np.float32)
    syn_all = np.vstack(syn_x).astype(np.float32)
    return np.vstack([X_tr, syn_all]), np.concatenate([y_tr, *syn_y]), syn_all


def benchmark_latency(model: DualBranchPhishNet, X_url: np.ndarray, X_str: np.ndarray, device: torch.device) -> dict:
    model.eval()
    u = torch.from_numpy(X_url[:1]).to(device)
    s = torch.from_numpy(X_str[:1]).to(device)
    with torch.no_grad():
        for _ in range(25):
            _ = model(u, s)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for i in range(min(200, len(X_url))):
            ui = torch.from_numpy(X_url[i : i + 1]).to(device)
            si = torch.from_numpy(X_str[i : i + 1]).to(device)
            t0 = time.perf_counter()
            _ = model(ui, si)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Run smoke test with synthetic demo data")
    parser.add_argument("--data", type=str, default="data/phishing_multiclass.csv")
    parser.add_argument("--mode", choices=["full", "no_aug", "no_inv"], default="full", help="Ablation mode: full (AFN-MGAN+SupCon), no_aug (Stage 1 baseline), or no_inv (Focal only)")
    parser.add_argument("--beta", type=float, default=None, help="Override SupCon weight beta (e.g., 0.0, 0.05, 0.1)")
    parser.add_argument("--clip-z", type=float, default=5.0, help="Clip StandardScaler outliers to [-clip_z, clip_z] to stabilize rare binary indicators")
    parser.add_argument("--compare-json", type=str, default=None, help="Optional path to baseline summary.json for real paired Wilcoxon test")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--floor", type=int, default=400)
    parser.add_argument("--out", type=str, default="outputs/run1")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running mode={args.mode} on device: {device}")

    if args.demo:
        X_url, X_str, y, groups = make_demo_dataset()
    else:
        df = pd.read_csv(args.data)
        feat_cols = [c for c in df.columns if c.startswith("f_")]
        X_str = df[feat_cols].to_numpy(dtype=np.float32)
        y = df["label"].to_numpy(dtype=np.int64)
        groups = df["kit_hash"].to_numpy()
        X_url = np.array([[ord(ch) % 127 for ch in str(u)[:128].ljust(128, "\0")] for u in df["url"]], dtype=np.int64)

    cv = StratifiedGroupKFold(n_splits=args.folds)
    fold_metrics = []
    proposed_f1s = []

    for fold, (tr_idx, te_idx) in enumerate(cv.split(X_str, y, groups)):
        scaler = StandardScaler().fit(X_str[tr_idx])
        X_tr = np.clip(scaler.transform(X_str[tr_idx]), -args.clip_z, args.clip_z).astype(np.float32)
        X_te = np.clip(scaler.transform(X_str[te_idx]), -args.clip_z, args.clip_z).astype(np.float32)
        y_tr, y_te = y[tr_idx], y[te_idx]

        if args.mode == "no_aug":
            X_aug, y_aug, U_aug = X_tr, y_tr, X_url[tr_idx]
            fd, w1 = float("nan"), float("nan")
        else:
            # Train AFN-MGAN strictly inside training fold
            gen = train_afn_mgan(X_tr, y_tr, num_classes=6, device=device, epochs=max(10, args.epochs // 2))
            X_aug, y_aug, _ = augment_minority(gen, X_tr, y_tr, floor=args.floor, device=device)

            # Per-class Fréchet Distance (regularized) & class-matched URL pairing
            syn_start = len(X_tr)
            fd_list, w1_list = [], []
            rng = np.random.default_rng(fold)
            url_extra_list = []
            for cls in np.unique(y_aug[syn_start:]):
                cls_syn = np.clip(X_aug[syn_start:][y_aug[syn_start:] == cls], -args.clip_z, args.clip_z)
                X_aug[syn_start:][y_aug[syn_start:] == cls] = cls_syn
                cls_real_idx = np.where(y_tr == cls)[0]
                cls_real = X_tr[cls_real_idx]
                if len(cls_syn) > 10 and len(cls_real) > 10:
                    fd_list.append(frechet_distance(cls_real, cls_syn))
                    w1_list.append(float(np.mean([wasserstein_distance(cls_real[:, j], cls_syn[:, j]) for j in range(X_tr.shape[1])])))
                picked = rng.choice(cls_real_idx, size=len(cls_syn), replace=True)
                url_extra_list.append(X_url[tr_idx][picked])

            fd = float(np.mean(fd_list)) if fd_list else float("nan")
            w1 = float(np.mean(w1_list)) if w1_list else float("nan")
            url_aug_extra = np.vstack(url_extra_list) if url_extra_list else np.empty((0, X_url.shape[1]), dtype=np.int64)
            U_aug = np.vstack([X_url[tr_idx], url_aug_extra]) if len(url_aug_extra) else X_url[tr_idx]

        model = DualBranchPhishNet(struct_dim=X_tr.shape[1], num_classes=6).to(device)
        beta = args.beta if args.beta is not None else (0.0 if args.mode == "no_inv" else 0.25)
        criterion = FocalSupConLoss(gamma=2.0, beta=beta, temperature=0.1)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scaler_amp = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

        ds_tr = TensorDataset(torch.from_numpy(U_aug), torch.from_numpy(X_aug), torch.from_numpy(y_aug))
        dl_tr = DataLoader(ds_tr, batch_size=128, shuffle=True)

        for _ in range(args.epochs):
            model.train()
            for bu, bs, by in dl_tr:
                bu, bs, by = bu.to(device), bs.to(device), by.to(device)
                opt.zero_grad()
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    logits, z_norm, _ = model(bu, bs)
                    loss = criterion(logits, z_norm, by)
                scaler_amp.scale(loss).backward()
                scaler_amp.step(opt)
                scaler_amp.update()

        model.eval()
        with torch.no_grad():
            logits, _, _ = model(torch.from_numpy(X_url[te_idx]).to(device), torch.from_numpy(X_te).to(device))
            preds = logits.argmax(dim=-1).cpu().numpy()

        macro_f1 = float(f1_score(y_te, preds, average="macro"))
        mcc = float(matthews_corrcoef(y_te, preds))
        lat = benchmark_latency(model, X_url[te_idx], X_te, device)
        proposed_f1s.append(macro_f1)

        torch.save(model.state_dict(), out_dir / f"best_fold{fold}.pt")
        fold_metrics.append({
            "fold": fold,
            "macro_f1": macro_f1,
            "mcc": mcc,
            "fd": None if np.isnan(fd) else fd,
            "w1": None if np.isnan(w1) else w1,
            **lat,
        })
        fd_str = "n/a" if np.isnan(fd) else f"{fd:.2f}"
        print(f"Fold {fold}: Macro-F1={macro_f1:.4f}, MCC={mcc:.4f}, FD={fd_str}, p95={lat['p95_ms']:.2f}ms")

    w_stat, p_val, w_note = None, None, "Pass --compare-json <baseline/summary.json> to compute a real paired Wilcoxon test."
    if args.compare_json:
        base_data = json.loads(Path(args.compare_json).read_text())
        base_f1s = [float(f["macro_f1"]) for f in base_data.get("folds", [])]
        if len(base_f1s) == len(proposed_f1s) and len(proposed_f1s) >= 2:
            ws, pv = wilcoxon(base_f1s, proposed_f1s)
            w_stat, p_val = float(ws), float(pv)
            w_note = f"Real paired Wilcoxon test vs {args.compare_json}"
            print(f"Wilcoxon vs {args.compare_json}: W={w_stat:.2f}, p={p_val:.6f}")
        else:
            w_note = f"Skipped: fold count mismatch ({len(base_f1s)} vs {len(proposed_f1s)})"

    summary = {
        "mode": args.mode,
        "device": str(device),
        "clip_z": args.clip_z,
        "folds": fold_metrics,
        "mean_macro_f1": float(np.mean(proposed_f1s)),
        "std_macro_f1": float(np.std(proposed_f1s)),
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": p_val,
        "wilcoxon_note": w_note,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved summary to {out_dir / 'summary.json'}")
    if p_val is None:
        print(f"NOTE: {w_note}")


if __name__ == "__main__":
    main()
