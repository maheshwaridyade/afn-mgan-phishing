"""
build_dataset.py — Option A Multi-Class Dataset Builder for AFN-MGAN
===================================================================
Builds data/phishing_multiclass.csv with:
  - url        : raw URL string
  - label      : 0=Benign, 1=Credential, 2=Spear-Phish, 3=Clone, 4=Quishing, 5=AiTM Proxy
  - kit_hash   : structural/campaign hash (TLSH if installed, else SHA-1 skeleton) to stop leakage
  - f_0..f_23  : 24 normalized/numeric lexical, DOM & host-structure features
Also writes data/dataset_manifest.json with class counts, imbalance ratio, and SHA-256 checksum.

IMPORTANT (SCIE Rigor):
  Public CSVs (e.g., PhiUSIIL) only provide binary labels (benign vs. phishing).
  This script maps phishing samples to classes 1–5 using explicit, reproducible
  indicator rules (documented in the manifest). Disclose this weak-supervision step
  in Section 4.1 and manually audit a stratified sample (e.g., n=500, report Cohen's kappa).

Usage:
  python build_dataset.py --phiusiil data/PhiUSIIL_Phishing_URL_Dataset.csv --out data/phishing_multiclass.csv
  python build_dataset.py --phishtank data/verified_online.csv --benign data/benign_urls.csv --out data/phishing_multiclass.csv
  python build_dataset.py --fetch-openphish --phiusiil data/PhiUSIIL_Phishing_URL_Dataset.csv --out data/phishing_multiclass.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

try:
    import tlsh  # optional: pip install py-tlsh
except ImportError:
    tlsh = None

SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rebrand.ly", "shorturl.at", "qr.ae", "q-r.click"}
BRAND_TOKENS = {"microsoft", "office", "office365", "outlook", "apple", "icloud", "paypal", "amazon", "google", "facebook", "netflix", "dhl", "fedex", "chase", "bank", "wellsfargo", "adobe", "dropbox", "docusign", "zoom", "linkedin"}
CRED_TOKENS = {"login", "signin", "sign-in", "auth", "verify", "password", "account", "webscr", "update", "confirm", "secure", "portal", "sso", "oauth", "oauth2"}
QR_TOKENS = {"qr", "qrcode", "scan", "invoice", "pdf", "doc", "mfa-qr", "verify-qr"}
AITM_TOKENS = {"oauth2", "common", "saml", "adfs", "session", "token", "proxy", "relay", "gateway", "login.microsoftonline"}


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    total = len(text)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def extract_24_features(url: str, row: dict) -> list[float]:
    u = str(url or "").strip()
    parsed = urlparse(u if "://" in u else f"http://{u}")
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    parts = [p for p in host.split(".") if p]
    subdomain = ".".join(parts[:-2]) if len(parts) > 2 else ""

    url_len = len(u)
    host_len = len(host)
    path_len = len(path)
    query_len = len(query)
    digits = sum(c.isdigit() for c in u)
    specials = sum(not c.isalnum() for c in u)
    has_ip = 1.0 if re.match(r"^(\d{1,3}\.){3}\d{1,3}$", host) else 0.0
    has_https = 1.0 if u.lower().startswith("https://") else 0.0
    has_puny = 1.0 if ("xn--" in host or any(ord(c) > 127 for c in u)) else 0.0
    has_at = 1.0 if "@" in u else 0.0
    has_shortener = 1.0 if host in SHORTENERS else 0.0
    has_b64_token = 1.0 if re.search(r"=[A-Za-z0-9+/=%_-]{12,}", u) else 0.0
    u_low = u.lower()
    brand_hits = sum(1 for b in BRAND_TOKENS if re.search(rf"(?<![a-z0-9]){re.escape(b)}(?![a-z0-9])", host + "/" + path.lower()))
    cred_hits = sum(1 for t in CRED_TOKENS if re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", u_low))
    qr_hits = sum(1 for t in QR_TOKENS if re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", u_low))
    aitm_hits = sum(1 for t in AITM_TOKENS if re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", u_low))

    # Reuse rich DOM/host features when available (e.g., PhiUSIIL), else safe defaults
    num_subdomains = float(row.get("NoOfSubDomain", max(0, len(parts) - 2)))
    has_pwd_field = float(row.get("HasPasswordField", 1 if cred_hits > 0 else 0))
    has_ext_form = float(row.get("HasExternalFormSubmit", 1 if row.get("HasSubmitButton", 0) and has_ip else 0))
    has_hidden = float(row.get("HasHiddenFields", 0))
    num_redirects = float(row.get("NoOfURLRedirect", 1 if has_shortener else 0))
    num_ext_refs = float(row.get("NoOfExternalRef", 0))
    num_self_refs = float(row.get("NoOfSelfRef", 1))
    dom_ratio = float(num_ext_refs) / float(num_ext_refs + num_self_refs + 1.0)
    url_sim = float(row.get("URLSimilarityIndex", 50.0)) / 100.0

    return [
        float(url_len),
        float(host_len),
        float(path_len),
        float(query_len),
        shannon_entropy(u),
        shannon_entropy(subdomain),
        float(digits) / max(1, url_len),
        float(specials) / max(1, url_len),
        num_subdomains,
        has_ip,
        has_https,
        has_puny,
        has_at,
        has_shortener,
        has_b64_token,
        float(brand_hits),
        float(cred_hits),
        float(qr_hits),
        float(aitm_hits),
        has_pwd_field,
        has_ext_form,
        has_hidden,
        min(10.0, num_redirects),
        min(1.0, max(0.0, dom_ratio + 0.25 * (1.0 - url_sim))),
    ]


def compute_kit_hash(url: str, label: int, feats: list[float]) -> str:
    parsed = urlparse(str(url) if "://" in str(url) else f"http://{url}")
    skeleton = f"{label}|{(parsed.path or '/').split('/')[1:3]}|{int(feats[19])}|{int(feats[20])}|{round(feats[4], 1)}"
    if tlsh is not None:
        raw = (skeleton * 8).encode("utf-8", errors="ignore")
        h = tlsh.hash(raw)
        if h and h != "TNULL":
            return h[:16]
    return hashlib.sha1(skeleton.encode("utf-8", errors="ignore")).hexdigest()[:12]


def assign_multiclass_label(url: str, is_phishing: int, feats: list[float], row: dict) -> int:
    if is_phishing == 0:
        return 0  # Benign Baseline

    # Unpack key indicators from extract_24_features
    sub_ent = feats[5]
    has_puny = feats[11] > 0.5
    has_shortener = feats[13] > 0.5
    has_b64 = feats[14] > 0.5
    brand_hits = feats[15]
    cred_hits = feats[16]
    qr_hits = feats[17]
    aitm_hits = feats[18]
    has_pwd = feats[19] > 0.5
    has_ext_form = feats[20] > 0.5
    redirects = feats[22]
    url_sim = float(row.get("URLSimilarityIndex", 50.0))

    # Explicit, reproducible taxonomy mapping (document & audit sample in Section 4.1)
    if (aitm_hits >= 1 and (has_pwd or "oauth" in url.lower() or "saml" in url.lower() or "token" in url.lower())):
        return 5  # AiTM Proxy
    if (has_shortener and (redirects >= 1 or qr_hits >= 1)) or qr_hits >= 1:
        return 4  # QR-Code / Quishing
    if has_puny or (has_b64 and ("@" in url or "user" in url.lower() or "u=" in url.lower() or "email" in url.lower())):
        return 2  # Spear-Phishing
    if brand_hits >= 1 and (url_sim >= 65.0 or (has_ext_form and not has_pwd)):
        return 3  # Clone Phishing
    if has_pwd or cred_hits >= 1 or sub_ent >= 3.2:
        return 1  # Credential Harvesting
    return 1  # Default fallback for verified phishing without specialized indicators


def load_phiusiil(path: Path) -> list[dict]:
    df = pd.read_csv(path)
    # PhiUSIIL convention: label=1 is LEGITIMATE, label=0 is PHISHING!
    url_col = next((c for c in ["URL", "url"] if c in df.columns), None)
    lbl_col = next((c for c in ["label", "Label", "CLASS_LABEL"] if c in df.columns), None)
    if not url_col or not lbl_col:
        raise ValueError(f"Expected URL and label columns in {path}. Found: {list(df.columns)[:12]}")

    records = []
    for rec in df.to_dict(orient="records"):
        raw_lbl = int(rec[lbl_col])
        # Verify PhiUSIIL inversion: filename containing 'phiusiil' uses 1=legitimate, 0=phishing
        is_phish = (1 - raw_lbl) if "phiusiil" in path.name.lower() else raw_lbl
        records.append({"url": str(rec[url_col]), "is_phishing": 1 if is_phish != 0 else 0, "meta": rec})
    return records


def fetch_openphish(limit: int = 500) -> list[dict]:
    print("Fetching active phishing URLs from OpenPhish public feed...")
    req = urllib.request.Request("https://openphish.com/feed.txt", headers={"User-Agent": "AFN-MGAN-Research/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        lines = [line.decode("utf-8", errors="ignore").strip() for line in resp.readlines()]
    urls = [u for u in lines if u.startswith("http")][:limit]
    print(f"Fetched {len(urls)} OpenPhish URLs.")
    return [{"url": u, "is_phishing": 1, "meta": {}} for u in urls]


def load_simple_feed(path: Path, is_phishing: int) -> list[dict]:
    df = pd.read_csv(path)
    url_col = next((c for c in ["url", "URL", "domain", "Domain"] if c in df.columns), df.columns[0])
    return [{"url": str(u), "is_phishing": is_phishing, "meta": {}} for u in df[url_col].dropna().tolist()]


def main():
    parser = argparse.ArgumentParser(description="Build data/phishing_multiclass.csv for AFN-MGAN")
    parser.add_argument("--phiusiil", type=str, default=None, help="Path to PhiUSIIL_Phishing_URL_Dataset.csv")
    parser.add_argument("--phishtank", type=str, default=None, help="Path to PhishTank verified_online.csv")
    parser.add_argument("--benign", type=str, default=None, help="Path to benign full-URL CSV")
    parser.add_argument("--fetch-openphish", action="store_true", help="Pull latest public OpenPhish feed")
    parser.add_argument("--max-benign", type=int, default=20000, help="Cap benign rows to keep training fast")
    parser.add_argument("--out", type=str, default="data/phishing_multiclass.csv")
    args = parser.parse_args()

    records: list[dict] = []
    if args.phiusiil:
        records.extend(load_phiusiil(Path(args.phiusiil)))
    if args.phishtank:
        records.extend(load_simple_feed(Path(args.phishtank), is_phishing=1))
    if args.benign:
        records.extend(load_simple_feed(Path(args.benign), is_phishing=0))
    if args.fetch_openphish:
        records.extend(fetch_openphish())

    if not records:
        raise SystemExit(
            "No input source provided. Pass --phiusiil <csv>, --phishtank <csv>, --benign <csv>, or --fetch-openphish."
        )

    # Deduplicate by URL and cap benign count if requested
    seen = set()
    rows = []
    benign_count = 0
    for item in records:
        u = item["url"].strip()
        if not u or u in seen:
            continue
        seen.add(u)
        feats = extract_24_features(u, item["meta"])
        label = assign_multiclass_label(u, item["is_phishing"], feats, item["meta"])
        if label == 0:
            if benign_count >= args.max_benign:
                continue
            benign_count += 1
        kit_hash = compute_kit_hash(u, label, feats)
        row = {"url": u, "label": label, "kit_hash": kit_hash}
        for i, val in enumerate(feats):
            row[f"f_{i}"] = round(float(val), 6)
        rows.append(row)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, index=False)

    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    counts = {int(k): int(v) for k, v in out_df["label"].value_counts().sort_index().items()}
    ratio = round(max(counts.values()) / max(1, min(counts.values())), 2)
    manifest = {
        "output_file": str(out_path),
        "total_rows": int(len(out_df)),
        "feature_columns": 24,
        "class_counts": counts,
        "imbalance_ratio_max_min": ratio,
        "sha256": sha256,
        "note": "Verify weak-supervision multi-class labels on a stratified human-audited subset before SCIE submission.",
    }
    manifest_path = out_path.with_name("dataset_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Saved {len(out_df)} rows to {out_path}")
    print(f"Class distribution: {counts} (IR={ratio}:1)")
    print(f"SHA-256 manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
