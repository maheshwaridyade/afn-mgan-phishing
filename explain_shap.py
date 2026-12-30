"""
Generates publication-ready multi-class SHAP attributions on REAL held-out test folds.
Maps all 24 structural features from build_dataset.py to readable names and exports
per-family top-5 indicators plus mean lexical gate weights alpha.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from models.afn_mgan import DualBranchPhishNet

CLASS_NAMES = [
    "Benign Baseline",
    "Credential Harvesting",
    "Spear-Phishing",
    "Clone Phishing",
    "QR-Code / Quishing",
    "AiTM Proxy",
]

FEATURE_NAMES = [
    "url_len", "host_len", "path_len", "query_len", "url_entropy", "subdomain_entropy",
    "digit_ratio", "special_ratio", "num_subdomains", "has_ip", "has_https", "has_puny",
    "has_at", "has_shortener", "has_b64_token", "brand_hits", "cred_hits", "qr_hits",
    "aitm_hits", "has_pwd_field", "has_ext_form", "has_hidden", "num_redirects", "dom_ratio",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default=None, help="Path to data/phishing_multiclass.csv for real held-out SHAP")
    parser.add_argument("--fold", type=int, default=5, help="Fold index matching checkpoint")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--clip-z", type=float, default=5.0)
    parser.add_argument("--per-class", type=int, default=12, help="Real held-out samples evaluated per class")
    parser.add_argument("--nsamples", type=int, default=160)
    parser.add_argument("--struct-dim", type=int, default=24)
    parser.add_argument("--out", default="outputs/xai_report.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualBranchPhishNet(struct_dim=args.struct_dim, num_classes=6).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()

    rng = np.random.default_rng(42)
    source = "real_held_out"

    if args.data:
        df = pd.read_csv(args.data)
        feat_cols = [c for c in df.columns if c.startswith("f_")]
        X_str = df[feat_cols].to_numpy(dtype=np.float32)
        y = df["label"].to_numpy(dtype=np.int64)
        groups = df["kit_hash"].to_numpy()
        X_url = np.array([[ord(ch) % 127 for ch in str(u)[:128].ljust(128, "\0")] for u in df["url"]], dtype=np.int64)

        cv = StratifiedGroupKFold(n_splits=args.folds)
        tr_idx, te_idx = list(cv.split(X_str, y, groups))[args.fold]
        scaler = StandardScaler().fit(X_str[tr_idx])
        X_tr = np.clip(scaler.transform(X_str[tr_idx]), -args.clip_z, args.clip_z).astype(np.float32)
        X_te = np.clip(scaler.transform(X_str[te_idx]), -args.clip_z, args.clip_z).astype(np.float32)
        y_te = y[te_idx]
        U_te = X_url[te_idx]

        # Stratified real background (4 per class from training fold)
        bg_indices = []
        for c in range(6):
            idx_c = np.where(y[tr_idx] == c)[0]
            if len(idx_c):
                bg_indices.extend(rng.choice(idx_c, size=min(4, len(idx_c)), replace=False).tolist())
        bg_struct = X_tr[bg_indices]

        # Stratified real held-out evaluation samples (paired with each sample's TRUE URL tokens)
        eval_indices = []
        for c in range(6):
            idx_c = np.where(y_te == c)[0]
            if len(idx_c):
                eval_indices.extend(rng.choice(idx_c, size=min(args.per_class, len(idx_c)), replace=False).tolist())
        test_struct = X_te[eval_indices]
        test_urls = U_te[eval_indices]
        test_labels = y_te[eval_indices]
    else:
        print("WARNING: --data not provided; running on random Gaussian probes (NOT publishable).")
        source = "synthetic_gaussian_probe"
        bg_struct = rng.normal(0, 1, size=(20, args.struct_dim)).astype(np.float32)
        test_struct = rng.normal(0, 1, size=(10, args.struct_dim)).astype(np.float32)
        test_urls = np.zeros((10, 128), dtype=np.int64)
        test_labels = np.zeros(10, dtype=np.int64)

    # Measure mean lexical gate weight alpha per class on the real evaluation subset
    with torch.no_grad():
        logits_all, _, alpha_all = model(
            torch.from_numpy(test_urls).to(device),
            torch.from_numpy(test_struct).to(device),
        )
        probs_all = torch.softmax(logits_all, dim=-1).cpu().numpy()
        alpha_np = alpha_all.cpu().numpy()

    # Mean URL context embedding via per-sample KernelSHAP using each sample's actual URL string
    per_sample_shap = np.zeros((len(test_struct), args.struct_dim, 6), dtype=np.float64)
    for i in range(len(test_struct)):
        u_row = torch.from_numpy(test_urls[i : i + 1]).to(device)

        def predict_fn(arr: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                s = torch.from_numpy(arr.astype(np.float32)).to(device)
                u = u_row.expand(s.size(0), -1)
                logits, _, _ = model(u, s)
                return torch.softmax(logits, dim=-1).cpu().numpy()

        explainer = shap.KernelExplainer(predict_fn, bg_struct)
        sv = explainer.shap_values(test_struct[i : i + 1], nsamples=args.nsamples, silent=True)
        for c in range(6):
            arr = sv[c] if isinstance(sv, list) else sv[:, :, c]
            per_sample_shap[i, :, c] = arr[0]

    names = FEATURE_NAMES[: args.struct_dim]
    mean_abs_shap = np.abs(per_sample_shap).mean(axis=0)  # [F, 6]
    top_features = {}
    mean_gate_alpha = {}

    for c in range(6):
        c_mask = test_labels == c
        class_shap = np.abs(per_sample_shap[c_mask, :, c]).mean(axis=0) if c_mask.any() else mean_abs_shap[:, c]
        order = np.argsort(class_shap)[::-1][:5]
        top_features[CLASS_NAMES[c]] = [
            {"feature": names[j], "mean_abs_shap": round(float(class_shap[j]), 5)} for j in order
        ]
        mean_gate_alpha[CLASS_NAMES[c]] = round(float(alpha_np[c_mask].mean()), 4) if c_mask.any() else None

    report = {
        "source": source,
        "checkpoint": args.checkpoint,
        "fold": args.fold,
        "evaluated_samples": int(len(test_struct)),
        "classes": 6,
        "features": args.struct_dim,
        "feature_names": names,
        "mean_lexical_gate_alpha": mean_gate_alpha,
        "top_features_per_class": top_features,
        "mean_abs_shap": [mean_abs_shap[:, c].round(5).tolist() for c in range(6)],
        "mean_eval_accuracy": round(float((probs_all.argmax(axis=-1) == test_labels).mean()), 4) if args.data else None,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"Exported {source} multi-class SHAP report ({len(test_struct)} samples) to {args.out}")
    for cname, items in top_features.items():
        summary = ", ".join(f"{it['feature']} ({it['mean_abs_shap']:.4f})" for it in items[:3])
        print(f"  {cname} [alpha={mean_gate_alpha[cname]}]: {summary}")


if __name__ == "__main__":
    main()
