# AFN-MGAN: Explainable Real-Time Zero-Day Phishing Detection

Reference PyTorch implementation for:

> **An Explainable Modified Generative Adversarial Network with Adaptive Feature Normalization for Real-Time Zero-Day Phishing Detection**
>
> **Authors:**
> - **Maheshwari Antosh Dyade** (Corresponding Author — `maheshwari.dyade@gmail.com`, [ORCID: 0009-0001-0842-1905](https://orcid.org/0009-0001-0842-1905))
>   - *Department of Computer Science and Engineering, Mansarovar Global University, Bilkishganj, Dist. Sehore, Madhya Pradesh, India*
>   - *Shri Vithal Education & Research Institute College of Engineering, Pandharpur, Maharashtra, India*
> - **Dr. Sai Prasad Potharaju** ([ORCID: 0000-0002-7511-6855](https://orcid.org/0000-0002-7511-6855))
>   - *Department of Computer Science and Engineering, Symbiosis Institute of Technology, Symbiosis International (Deemed University), Pune, Maharashtra, India*

---

## Code Availability Statement

The source code, preprocessing scripts, model definitions, evaluation pipeline, explainability script, and real-time inference server used to produce the results reported in the manuscript are publicly released in this repository (release tag `v1.0.0`). Raw third-party phishing URLs, intermediate audit sheets, and trained binary model weights (`*.pt`) are intentionally excluded via `.gitignore` to respect third-party redistribution terms and prevent hosting live malicious links; exact SHA-256 checksums and reproducible dataset-building commands are provided below.

- **Repository:** `https://github.com/maheshwaridyade/afn-mgan-phishing` (release tag `v1.0.0`)
- **Target Environment:** Red Hat Enterprise Linux (RHEL 8/9), Python 3.11, PyTorch with NVIDIA CUDA 12.1/12.4
- **Dataset Manifest SHA-256 (`data/phishing_multiclass_clean.csv`):** `28e9cc3fa1fe278933495fc23c3f8fc5127d213d01a7cc3cb56829cb628fc70d`
- **Double-Blind Review Note:** If submitting to a double-anonymized journal (e.g., *Computers & Security*), share an anonymized link or upload this archive without author identifiers during peer review, then link the live tagged GitHub URL in the camera-ready version.

---

## Working Status

| Component | File | Status | Verification Summary |
| :--- | :--- | :--- | :--- |
| Environment Setup | `setup_rhel_gpu.sh` | Verified | Tested on RHEL 8/9 with Python 3.11 + NVIDIA CUDA GPU |
| Dataset Builder | `build_dataset.py` | Verified | Alphanumeric word-boundary regexes; outputs 24 features, `kit_hash`, and SHA-256 manifest |
| Core Architecture | `models/afn_mgan.py` | Verified | Class-conditioned AFN generator, spectrally normalized WGAN-GP critic, gated 1D-CNN + BiGRU |
| 10-Fold Training Pipeline | `train_pipeline.py` | Verified | Completed 10-fold `StratifiedGroupKFold` CUDA runs with moment matching, `FD_c`, `W1`, Wilcoxon, and latency logging |
| Explainability (SHAP) | `explain_shap.py` | Verified | Evaluated on 72 held-out Fold 5 URLs (`weights_only=True`), outputs named top features and gate `alpha_lex` |
| Real-Time API Server | `realtime_infer.py` | Verified | FastAPI endpoint (`/predict`) logging per-request inference latency in milliseconds |

---

## Repository Structure

```text
afn-mgan-phishing/
├── models/
│   └── afn_mgan.py        # AFNGenerator, SpectralCritic, DualBranchDetector, Focal+SupCon
├── build_dataset.py       # Word-boundary 6-class dataset builder + SHA-256 manifest
├── train_pipeline.py      # 10-fold kit-grouped CV, WGAN-GP + moment matching, Wilcoxon & latency
├── explain_shap.py        # Held-out multi-class KernelSHAP attribution & gate weight reporter
├── realtime_infer.py      # FastAPI real-time inference server
├── setup_rhel_gpu.sh      # Automated RHEL 8/9 CUDA + venv installer
├── requirements.txt       # Python package pins
├── .gitignore             # Excludes raw CSVs, audit files, outputs/, checkpoints/, and .env
└── README.md              # Documentation, results, and GitHub publishing instructions
```

---

## Dataset Specification & Integrity Manifest

The cleaned benchmark (`data/phishing_multiclass_clean.csv`) combines the **PhiUSIIL Phishing URL Dataset** with 300 live captures from the **OpenPhish** public feed, deduplicated into **120,820 rows** with **24 lexical, DOM, and host-structure features** and a structural campaign grouping key (`kit_hash`). Enforcing strict alphanumeric word-boundary regexes (`(?<![a-z0-9])token(?![a-z0-9])`) eliminated naive substring false positives (such as `doc` inside benign words and `qr` inside random IPFS hashes), reducing spurious Quishing labels by **86.7%** (`2,189 -> 291`).

| Label | Threat Family | Row Count | Share | Notes |
| :---: | :--- | ---: | ---: | :--- |
| `0` | Benign Baseline (C0) | 20,000 | 16.55% | Legitimate baseline sample |
| `1` | Credential Harvesting (C1) | 99,486 | 82.34% | Majority phishing class |
| `2` | Spear-Phishing (C2) | 585 | 0.48% | Punycode/homoglyph or encoded recipient token cues |
| `3` | Clone Phishing (C3) | 134 | 0.11% | Minority class (imbalance ratio max:min = **742.43:1**) |
| `4` | QR-Code / Quishing (C4) | 291 | 0.24% | Cleaned via word-boundary QR/invoice/shortener rules |
| `5` | AiTM Proxy (C5) | 324 | 0.27% | OAuth/relay/session/token indicator rules |
| **Total** | **6 Classes** | **120,820** | **100.00%** | **SHA-256:** `28e9cc3fa1fe278933495fc23c3f8fc5127d213d01a7cc3cb56829cb628fc70d` |

> **Methodological Note:** Public phishing feeds provide binary labels only. Multi-class assignments (`C1–C5`) are derived from reproducible weak-supervision indicator rules and are disclosed transparently as such in the manuscript.

---

## Quick Start & Reproducible Execution (RHEL 8/9 + NVIDIA GPU)

```bash
# 1. Setup virtual environment and PyTorch with CUDA support
chmod +x setup_rhel_gpu.sh
./setup_rhel_gpu.sh
source .venv/bin/activate

# 2. Fast synthetic smoke test (no external dataset required)
python train_pipeline.py --demo --epochs 5 --folds 3 --out outputs/demo

# 3. Build the clean word-boundary 6-class dataset + SHA-256 manifest
python build_dataset.py \
  --phiusiil data/PhiUSIIL_Phishing_URL_Dataset.csv \
  --fetch-openphish \
  --out data/phishing_multiclass_clean.csv

# 4. Run matched unaugmented baseline (10 kit-grouped folds)
python train_pipeline.py \
  --data data/phishing_multiclass_clean.csv \
  --mode no_aug --epochs 60 --folds 10 \
  --out outputs/clean_no_aug

# 5. Run proposed AFN-MGAN + Moment Matching (beta=0.0) & paired Wilcoxon test
python train_pipeline.py \
  --data data/phishing_multiclass_clean.csv \
  --mode full --beta 0.0 --epochs 60 --folds 10 --floor 4000 \
  --compare-json outputs/clean_no_aug/summary.json \
  --out outputs/clean_fm_beta0

# 6. Run held-out multi-class KernelSHAP attribution on Fold 5 (72 real URLs)
python explain_shap.py \
  --checkpoint outputs/clean_fm_beta0/best_fold5.pt \
  --data data/phishing_multiclass_clean.csv \
  --fold 5 --folds 10 \
  --out outputs/clean_xai_report.json

# 7. Launch real-time inference API server
uvicorn realtime_infer:app --host 0.0.0.0 --port 8080
```

---

## Verified Benchmark Results (10-Fold CUDA `StratifiedGroupKFold`)

### A. Cross-Run Ablation Summary

| Dataset Version | Run / Configuration | Mean Macro-F1 (%) | Mean MCC | Mean `FD_c` | Mean `W1` | Latency `p95` (ms) | Paired Wilcoxon vs. Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Pre-cleanup (`IR = 230.3:1`) | `no_aug` (baseline) | 90.52 ± 2.93 | 0.9736 | — | — | 5.57 | — |
| Pre-cleanup (`IR = 230.3:1`) | `full` (No MM, `beta=0.25`) | 90.22 ± 2.71 | 0.9744 | 65.79 | 1.373 | — | `W=25.0, p=0.8457` |
| Pre-cleanup (`IR = 230.3:1`) | `no_inv` (No MM, `beta=0.0`) | 91.13 ± 2.19 | 0.9758 | 65.68 | — | 5.32 | — |
| Pre-cleanup (`IR = 230.3:1`) | `fm_beta005` (MM, `beta=0.05`) | 90.96 ± 2.47 | 0.9761 | 48.94 | — | 1.01 | `W=27.0, p=1.0000` |
| Pre-cleanup (`IR = 230.3:1`) | `fm_beta0` (MM, `beta=0.0`) | 91.94 ± 1.91 | 0.9762 | 47.72 | 1.059 | 1.03 | `W=12.0, p=0.1309` |
| **Cleaned regex (`IR = 742.43:1`)** | **`clean_fm_beta0` (Proposed, MM, `beta=0.0`)** | **90.62 ± 3.46** *(91.67% Folds 1–9)* | **0.9802** | **64.71** | **1.245** | **0.96** | **`W=13.0, p=0.1602`** *(vs. `clean_no_aug`)* |

*Note: Two-sided paired Wilcoxon signed-rank tests are reported candidly without claiming significance where `p >= 0.05`.*

### B. Per-Fold Results — Cleaned Proposed Run (`outputs/clean_fm_beta0`)

| Fold | Macro-F1 | MCC | `FD_c` | `W1` | `p50` (ms) | `p95` (ms) | `p99` (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 0.8116 | 0.9620 | 55.44 | 1.155 | 0.89 | 1.18 | 1.21 |
| 1 | 0.9088 | 0.9728 | 57.18 | 1.192 | 1.08 | 1.10 | 1.11 |
| 2 | 0.8943 | 0.9689 | 70.20 | 1.308 | 0.88 | 0.90 | 0.91 |
| 3 | 0.9300 | 0.9811 | 71.73 | 1.240 | 1.08 | 1.10 | 1.11 |
| 4 | 0.9412 | 0.9838 | 51.01 | 1.109 | 0.85 | 0.87 | 0.87 |
| 5 | 0.9250 | 0.9787 | 60.39 | 1.173 | 0.87 | 0.88 | 0.89 |
| 6 | 0.8950 | 0.9876 | 66.71 | 1.329 | 0.87 | 0.88 | 0.89 |
| 7 | 0.9278 | 0.9837 | 72.74 | 1.351 | 0.87 | 0.90 | 0.90 |
| 8 | 0.9142 | 0.9932 | 66.56 | 1.303 | 0.85 | 0.88 | 0.89 |
| 9 | 0.9144 | 0.9904 | 75.14 | 1.296 | 0.84 | 0.87 | 0.88 |
| **Mean** | **0.9062 ± 0.0346** | **0.9802** | **64.71** | **1.245** | **0.91** | **0.96** | **0.97** |

### C. Held-Out KernelSHAP Summary (`outputs/clean_xai_report.json`, Fold 5, `n = 72`, 91.67% Balanced Eval Acc.)

| Attack Family | Mean Lexical Gate `alpha_lex` | Top-3 Features (`mean |SHAP|`) |
| :--- | :---: | :--- |
| Benign Baseline (C0) | `0.4990` | `has_puny` (0.0421), `has_https` (0.0259), `qr_hits` (0.0163) |
| Credential Harvesting (C1) | `0.2973` | `qr_hits` (0.1601), `brand_hits` (0.0856), `has_puny` (0.0806) |
| Spear-Phishing (C2) | `0.3336` | `has_b64_token` (0.5747), `has_puny` (0.1766), `qr_hits` (0.0554) |
| Clone Phishing (C3) | `0.3341` | `brand_hits` (0.2470), `dom_ratio` (0.0484), `qr_hits` (0.0394) |
| QR-Code / Quishing (C4) | `0.2575` | `qr_hits` (0.6851), `has_shortener` (0.0734), `num_redirects` (0.0607) |
| AiTM Proxy (C5) | `0.3075` | `aitm_hits` (0.5316), `has_pwd_field` (0.3651), `qr_hits` (0.0327) |

---

## Citation

If you use this codebase in your research, please cite:

```bibtex
@article{dyade2026afnmgan,
  title   = {An Explainable Modified Generative Adversarial Network with Adaptive Feature Normalization for Real-Time Zero-Day Phishing Detection},
  author  = {Dyade, Maheshwari Antosh and Potharaju, Sai Prasad},
  year    = {2026},
  note    = {Manuscript submitted for peer review. Code release v1.0.0}
}
```

## Ethics & Safety Notice

All malicious URLs are handled strictly offline in defanged form for defensive cybersecurity research. No live credential collection or active exploitation scripts are included in this repository.

## License

Released under the **MIT License** for academic and defensive research use.
