"""
Real-Time Zero-Day Phishing Inference API (FastAPI + PyTorch GPU/CPU).
Launch: uvicorn realtime_infer:app --host 0.0.0.0 --port 8080
"""
import time
from typing import List

import torch
from fastapi import FastAPI
from pydantic import BaseModel

from models.afn_mgan import DualBranchPhishNet

CLASS_NAMES = [
    "Benign Baseline",
    "Credential Harvesting",
    "Spear-Phishing",
    "Clone Phishing",
    "QR-Code / Quishing",
    "AiTM Proxy",
]

app = FastAPI(title="AFN-MGAN Real-Time Phishing Detector")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DualBranchPhishNet(struct_dim=24, num_classes=6).to(device).eval()


class InferenceRequest(BaseModel):
    url: str
    structural_features: List[float]  # 24 normalized DOM/TLS indicators


@app.post("/predict")
def predict(req: InferenceRequest):
    t0 = time.perf_counter()
    ids = [ord(c) % 127 for c in req.url[:128].ljust(128, "\0")]
    padded = (req.structural_features + [0.0] * 24)[:24]
    u = torch.tensor([ids], dtype=torch.long, device=device)
    s = torch.tensor([padded], dtype=torch.float32, device=device)

    with torch.no_grad():
        logits, _, alpha = model(u, s)
        probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()

    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    pred_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    return {
        "predicted_class": CLASS_NAMES[pred_idx],
        "confidence": round(probs[pred_idx], 4),
        "probabilities": {CLASS_NAMES[i]: round(p, 4) for i, p in enumerate(probs)},
        "lexical_gate_alpha": round(float(alpha.item()), 4),
        "latency_ms": round(latency_ms, 3),
    }
