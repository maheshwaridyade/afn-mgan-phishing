"""
AFN-MGAN: Modified Generative Adversarial Network with Adaptive Feature Normalization
for Real-Time Multi-Class Zero-Day Phishing Detection.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class AdaptiveFeatureNorm(nn.Module):
    """
    Class-conditioned Adaptive Feature Normalization (AFN):
        AFN(h, y) = gamma(y) * ((h - mu_h) / sqrt(var_h + eps)) + beta(y)
    Aligns intermediate feature moments dynamically to the target threat family y,
    preventing dominant majority classes from suppressing rare zero-day modes.
    """

    def __init__(self, num_features: int, num_classes: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.gamma_emb = nn.Embedding(num_classes, num_features)
        self.beta_emb = nn.Embedding(num_classes, num_features)
        nn.init.ones_(self.gamma_emb.weight)
        nn.init.zeros_(self.beta_emb.weight)

    def forward(self, h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        mean = h.mean(dim=-1, keepdim=True)
        var = h.var(dim=-1, keepdim=True, unbiased=False)
        h_norm = (h - mean) / torch.sqrt(var + self.eps)
        gamma = self.gamma_emb(y)
        beta = self.beta_emb(y)
        return gamma * h_norm + beta


class AFNGenerator(nn.Module):
    """Conditional Generator modulated by Adaptive Feature Normalization."""

    def __init__(
        self,
        latent_dim: int,
        num_classes: int,
        feature_dim: int,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, 32)
        in_dim = latent_dim + 32

        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.afn1 = AdaptiveFeatureNorm(hidden_dim, num_classes)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.afn2 = AdaptiveFeatureNorm(hidden_dim * 2, num_classes)
        self.out = nn.Linear(hidden_dim * 2, feature_dim)

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        c = self.label_emb(y)
        h = torch.cat([z, c], dim=-1)
        h = F.leaky_relu(self.afn1(self.fc1(h), y), 0.2)
        h = F.leaky_relu(self.afn2(self.fc2(h), y), 0.2)
        return self.out(h)


class SpectralCritic(nn.Module):
    """Wasserstein Critic with Spectral Normalization for 1-Lipschitz stability."""

    def __init__(self, feature_dim: int, num_classes: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, 32)
        in_dim = feature_dim + 32
        self.net = nn.Sequential(
            spectral_norm(nn.Linear(in_dim, hidden_dim * 2)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.15),
            spectral_norm(nn.Linear(hidden_dim * 2, hidden_dim)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Linear(hidden_dim, 1)),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = torch.cat([x, self.label_emb(y)], dim=-1)
        return self.net(h).squeeze(-1)


def gradient_penalty(
    critic: SpectralCritic,
    real_x: torch.Tensor,
    fake_x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    alpha = torch.rand(real_x.size(0), 1, device=device)
    interpolated = (alpha * real_x + (1.0 - alpha) * fake_x).requires_grad_(True)
    d_interp = critic(interpolated, y)
    grads = torch.autograd.grad(
        outputs=d_interp,
        inputs=interpolated,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    norm = grads.view(grads.size(0), -1).norm(2, dim=1)
    return ((norm - 1.0) ** 2).mean()


class DualBranchPhishNet(nn.Module):
    """
    Real-Time Dual-Branch Hybrid Backbone:
      - Branch A: Multi-scale 1D-CNN over character-encoded URL tokens
      - Branch B: BiGRU + projection over DOM/TLS structural vectors
      - Fusion: Learned sigmoid cross-modal gate alpha
    """

    def __init__(
        self,
        vocab_size: int = 128,
        embed_dim: int = 48,
        struct_dim: int = 24,
        hidden_dim: int = 128,
        num_classes: int = 6,
    ) -> None:
        super().__init__()
        self.char_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv3 = nn.Conv1d(embed_dim, 64, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(embed_dim, 64, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(embed_dim, 64, kernel_size=7, padding=3)
        self.lex_proj = nn.Linear(192, hidden_dim)

        self.str_proj = nn.Linear(struct_dim, hidden_dim)
        self.bigru = nn.GRU(hidden_dim, hidden_dim // 2, batch_first=True, bidirectional=True)

        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def encode(self, url_ids: torch.Tensor, struct_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Branch A: Lexical
        e = self.char_emb(url_ids).transpose(1, 2)
        c3 = F.relu(self.conv3(e)).amax(dim=-1)
        c5 = F.relu(self.conv5(e)).amax(dim=-1)
        c7 = F.relu(self.conv7(e)).amax(dim=-1)
        h_lex = F.relu(self.lex_proj(torch.cat([c3, c5, c7], dim=-1)))

        # Branch B: Structural DOM/TLS
        s = F.relu(self.str_proj(struct_x)).unsqueeze(1)
        h_str, _ = self.bigru(s)
        h_str = h_str.squeeze(1)

        # Cross-modal gated fusion
        alpha = torch.sigmoid(self.gate(torch.cat([h_lex, h_str], dim=-1)))
        z = self.norm(alpha * h_lex + (1.0 - alpha) * h_str)
        return z, alpha.mean(dim=-1)

    def forward(self, url_ids: torch.Tensor, struct_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z, alpha_mean = self.encode(url_ids, struct_x)
        logits = self.classifier(z)
        return logits, F.normalize(z, dim=-1), alpha_mean


class FocalSupConLoss(nn.Module):
    """Joint Focal Cross-Entropy + Supervised Contrastive Loss for kit invariance."""

    def __init__(self, gamma: float = 2.0, beta: float = 0.25, temperature: float = 0.1) -> None:
        super().__init__()
        self.gamma = gamma
        self.beta = beta
        self.tau = temperature

    def forward(self, logits: torch.Tensor, z_norm: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, y, reduction="none")
        pt = torch.exp(-ce)
        focal = (((1.0 - pt) ** self.gamma) * ce).mean()

        if z_norm.size(0) < 2 or self.beta <= 0:
            return focal

        sim = torch.matmul(z_norm, z_norm.T) / self.tau
        mask_self = torch.eye(z_norm.size(0), device=z_norm.device, dtype=torch.bool)
        sim = sim.masked_fill(mask_self, -1e4)
        log_prob = F.log_softmax(sim, dim=-1)

        labels = y.contiguous().view(-1, 1)
        pos_mask = (labels == labels.T) & (~mask_self)
        pos_count = pos_mask.sum(dim=-1).clamp(min=1)
        supcon = -(pos_mask * log_prob).sum(dim=-1) / pos_count
        return focal + self.beta * supcon.mean()
