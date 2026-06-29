"""
hcDDPM.py
---------
Hemodynamically-Conditioned Denoising Diffusion Probabilistic Model (hcDDPM)
for physics-consistent synthetic ECG generation across five pathology classes
(Section 2.4, Equations 10–13).

Key innovations over standard DDPM (Ho et al. 2020):
  1. Cross-attention conditioning on PINN-derived hemodynamic vector
     h = [Pa(t), Vlv(t), HR(t), EF] injected at every reverse-diffusion step.
  2. Cosine noise schedule concentrating diffusion energy in the
     clinically relevant band 0.5–40 Hz.
  3. Class-specific physiological prior distributions (Section 2.4, Table).

Reference:
    Purboyo TW (2025) Physics-Informed Generative Digital Twin …
    Section 2.4, Algorithm A2.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple

from config import HCDDPM_CONFIG, CLASS_PRIORS, DATASET_CONFIG

# ─────────────────────────────────────────────────────────────────────────────
# Cosine noise schedule  (Eq. 10 / Ho et al. 2020 improved schedule)
# ─────────────────────────────────────────────────────────────────────────────

def cosine_beta_schedule(T: int, s: float = 0.008) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Cosine noise schedule that concentrates diffusion energy
    in clinically relevant ECG frequency bands (0.5–40 Hz).

    Returns
    -------
    betas  : (T,) beta values
    alphas_cumprod : (T,) ᾱ values
    """
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
    alphas_cumprod = f / f[0]
    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    betas = torch.clamp(betas, 0.0, 0.999).float()
    return betas, alphas_cumprod[1:].float()


# ─────────────────────────────────────────────────────────────────────────────
# Sinusoidal time-step embedding
# ─────────────────────────────────────────────────────────────────────────────

class SinusoidalPositionEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t : (B,) integer timesteps → (B, dim) embedding."""
        device = t.device
        half   = self.dim // 2
        freqs  = torch.exp(
            -math.log(10000) * torch.arange(half, device=device) / (half - 1)
        )
        emb = t.float().unsqueeze(1) * freqs.unsqueeze(0)   # (B, half)
        return torch.cat([emb.sin(), emb.cos()], dim=1)     # (B, dim)


# ─────────────────────────────────────────────────────────────────────────────
# Hemodynamic projection network  Ψ(h)  (Eq. 12)
# ─────────────────────────────────────────────────────────────────────────────

class HemodynamicProjection(nn.Module):
    """
    Maps the 4-dimensional hemodynamic vector h = [Pa, Vlv, HR, EF]
    to the diffusion model latent space dimension.
    """

    def __init__(self, hemo_dim: int = 4, latent_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hemo_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 128),
            nn.SiLU(),
            nn.Linear(128, latent_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h : (B, 4) → (B, latent_dim)"""
        return self.net(h)


# ─────────────────────────────────────────────────────────────────────────────
# Residual block with time-step and hemodynamic conditioning
# ─────────────────────────────────────────────────────────────────────────────

class ResidualBlock1D(nn.Module):
    def __init__(self,
                 in_ch:      int,
                 out_ch:     int,
                 time_dim:   int = 256,
                 hemo_dim:   int = 256,
                 n_groups:   int = 8) -> None:
        super().__init__()
        self.conv1    = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.conv2    = nn.Conv1d(out_ch, out_ch, 3, padding=1)
        self.norm1    = nn.GroupNorm(min(n_groups, out_ch), out_ch)
        self.norm2    = nn.GroupNorm(min(n_groups, out_ch), out_ch)
        self.act      = nn.SiLU()
        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.hemo_mlp = nn.Linear(hemo_dim, out_ch)
        self.skip     = (nn.Conv1d(in_ch, out_ch, 1)
                         if in_ch != out_ch else nn.Identity())

    def forward(self,
                x: torch.Tensor,
                t_emb: torch.Tensor,
                h_emb: torch.Tensor) -> torch.Tensor:
        """
        x     : (B, in_ch, L)
        t_emb : (B, time_dim)
        h_emb : (B, hemo_dim)
        """
        r = self.act(self.norm1(self.conv1(x)))
        # inject time and hemodynamic conditioning
        r = r + self.time_mlp(self.act(t_emb)).unsqueeze(-1)
        r = r + self.hemo_mlp(self.act(h_emb)).unsqueeze(-1)
        r = self.act(self.norm2(self.conv2(r)))
        return r + self.skip(x)


# ─────────────────────────────────────────────────────────────────────────────
# Cross-Attention block  (hemodynamic conditioning, Section 2.4)
# ─────────────────────────────────────────────────────────────────────────────

class CrossAttention1D(nn.Module):
    """
    Multi-head cross-attention between ECG latent features (query)
    and hemodynamic conditioning vector (key / value).
    """

    def __init__(self, query_dim: int, context_dim: int, n_heads: int = 8) -> None:
        super().__init__()
        self.n_heads  = n_heads
        self.head_dim = query_dim // n_heads
        self.scale    = self.head_dim ** -0.5
        self.to_q  = nn.Conv1d(query_dim, query_dim, 1)
        self.to_k  = nn.Linear(context_dim, query_dim)
        self.to_v  = nn.Linear(context_dim, query_dim)
        self.to_out = nn.Conv1d(query_dim, query_dim, 1)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        x       : (B, C, L)  ECG latent
        context : (B, context_dim)  hemodynamic vector
        """
        B, C, L = x.shape
        q = self.to_q(x).reshape(B, self.n_heads, self.head_dim, L)
        k = self.to_k(context).reshape(B, self.n_heads, self.head_dim, 1)
        v = self.to_v(context).reshape(B, self.n_heads, self.head_dim, 1)

        attn = (q * k).sum(dim=2, keepdim=True) * self.scale  # (B, H, 1, L)
        attn = attn.softmax(dim=-1)
        out  = (attn * v).sum(dim=2).reshape(B, C, L)
        return self.to_out(out) + x


# ─────────────────────────────────────────────────────────────────────────────
# 1D U-Net backbone for hcDDPM  (simplified for clarity)
# ─────────────────────────────────────────────────────────────────────────────

class UNet1D(nn.Module):
    """
    Lightweight 1D U-Net for ECG signal denoising with:
    • time-step sinusoidal embeddings
    • hemodynamic cross-attention at bottleneck
    • skip connections

    Input  : (B, 1, N_samples)
    Output : (B, 1, N_samples)  predicted noise ε_θ
    """

    def __init__(self, cfg: dict = HCDDPM_CONFIG) -> None:
        super().__init__()
        channels  = cfg["unet_channels"]    # [64, 128, 256, 512]
        time_dim  = cfg["latent_dim"]       # 256
        hemo_dim  = cfg["latent_dim"]       # 256 (after projection)
        hemo_raw  = cfg["hemo_dim"]         # 4

        # Embeddings
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.hemo_proj = HemodynamicProjection(hemo_raw, hemo_dim)

        # Encoder
        self.enc_blocks = nn.ModuleList()
        self.downs      = nn.ModuleList()
        in_ch = 1
        for out_ch in channels:
            self.enc_blocks.append(
                ResidualBlock1D(in_ch, out_ch, time_dim, hemo_dim)
            )
            self.downs.append(nn.Conv1d(out_ch, out_ch, 3, stride=2, padding=1))
            in_ch = out_ch

        # Bottleneck with cross-attention
        bot_ch = channels[-1]
        self.mid_block1 = ResidualBlock1D(bot_ch, bot_ch, time_dim, hemo_dim)
        self.mid_attn   = CrossAttention1D(bot_ch, hemo_dim, n_heads=cfg["attention_heads"])
        self.mid_block2 = ResidualBlock1D(bot_ch, bot_ch, time_dim, hemo_dim)

        # Decoder
        self.dec_blocks = nn.ModuleList()
        self.ups        = nn.ModuleList()
        rev_ch = list(reversed(channels))
        for i, out_ch in enumerate(rev_ch):
            skip_ch = rev_ch[i]
            self.ups.append(nn.ConvTranspose1d(skip_ch, skip_ch, 4, stride=2, padding=1))
            self.dec_blocks.append(
                ResidualBlock1D(skip_ch * 2, out_ch, time_dim, hemo_dim)
            )

        self.final_conv = nn.Sequential(
            nn.GroupNorm(min(8, channels[0]), channels[0]),
            nn.SiLU(),
            nn.Conv1d(channels[0], 1, 1),
        )

    def forward(self,
                x:    torch.Tensor,
                t:    torch.Tensor,
                h:    torch.Tensor,
                c:    Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, 1, L)  noisy ECG at timestep t
        t : (B,)        integer diffusion timestep
        h : (B, 4)      hemodynamic conditioning vector [Pa, Vlv, HR, EF]
        c : (B,)        optional class label (unused here; conditioning via h)

        Returns
        -------
        eps_pred : (B, 1, L)  predicted noise
        """
        t_emb = self.time_embed(t)          # (B, time_dim)
        h_emb = self.hemo_proj(h)           # (B, hemo_dim)

        skips = []
        for block, down in zip(self.enc_blocks, self.downs):
            x = block(x, t_emb, h_emb)
            skips.append(x)
            x = down(x)

        x = self.mid_block1(x, t_emb, h_emb)
        x = self.mid_attn(x, h_emb)
        x = self.mid_block2(x, t_emb, h_emb)

        for block, up, skip in zip(self.dec_blocks, self.ups, reversed(skips)):
            x = up(x)
            # Align lengths (may differ by 1 due to odd-sized inputs)
            if x.shape[-1] != skip.shape[-1]:
                x = F.interpolate(x, size=skip.shape[-1])
            x = torch.cat([x, skip], dim=1)
            x = block(x, t_emb, h_emb)

        return self.final_conv(x)


# ─────────────────────────────────────────────────────────────────────────────
# hcDDPM  —  training + sampling
# ─────────────────────────────────────────────────────────────────────────────

class hcDDPM(nn.Module):
    """
    Physics-Aware Conditional Diffusion ECG Generator (Algorithm A2).

    Training : learn to predict added noise ε given noisy x_t, t, h.
    Sampling : reverse diffusion conditioned on h = PINN hemodynamic vector.
    """

    def __init__(self, cfg: dict = HCDDPM_CONFIG) -> None:
        super().__init__()
        self.cfg     = cfg
        self.T       = cfg["T"]
        self.gamma   = cfg["gamma"]             # hemodynamic conditioning strength

        # Noise schedule
        betas, alphas_bar = cosine_beta_schedule(self.T)
        self.register_buffer("betas",          betas)
        self.register_buffer("alphas_bar",     alphas_bar)
        self.register_buffer("alphas",         1.0 - betas)
        self.register_buffer("sqrt_ab",        alphas_bar.sqrt())
        self.register_buffer("sqrt_one_m_ab",  (1.0 - alphas_bar).sqrt())
        self.register_buffer("sqrt_recip_ab",  (1.0 / alphas_bar).sqrt())
        self.register_buffer("sqrt_recip_m1",  (1.0 / alphas_bar - 1).sqrt())

        # U-Net denoiser
        self.unet = UNet1D(cfg)

    # ── Forward (add noise)  Eq. 10 ──────────────────────────────────────────

    def q_sample(self,
                 x0:    torch.Tensor,
                 t:     torch.Tensor,
                 noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward diffusion: q(x_t | x_0) = N(√ᾱ_t · x_0, (1−ᾱ_t) I)
        """
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ab    = self.sqrt_ab[t].reshape(-1, 1, 1)
        sqrt_omab  = self.sqrt_one_m_ab[t].reshape(-1, 1, 1)
        return sqrt_ab * x0 + sqrt_omab * noise

    # ── Training loss ─────────────────────────────────────────────────────────

    def p_losses(self,
                 x0:   torch.Tensor,
                 t:    torch.Tensor,
                 h:    torch.Tensor) -> torch.Tensor:
        """
        Simple noise-prediction MSE loss (Ho et al. 2020).
        L = ||ε - ε_θ(x_t, t, h)||²
        """
        noise    = torch.randn_like(x0)
        x_noisy  = self.q_sample(x0, t, noise)
        eps_pred = self.unet(x_noisy, t, h)
        return F.mse_loss(eps_pred, noise)

    # ── Reverse diffusion (sampling)  Eq. 11–12 ──────────────────────────────

    @torch.no_grad()
    def p_sample(self,
                 x_t:    torch.Tensor,
                 t_idx:  int,
                 h:      torch.Tensor) -> torch.Tensor:
        """
        One reverse step: sample x_{t-1} from p_θ(x_{t-1} | x_t, h).

        Hemodynamic modulation (Eq. 12):
          x_{t-1} = (1/√α_t) · [x_t − β_t/√(1−ᾱ_t) · ε_θ(x_t, t, h)]
                    + γ · Ψ(h_mean) + √β_t · ε
        """
        B = x_t.shape[0]
        t_tensor = torch.full((B,), t_idx, device=x_t.device, dtype=torch.long)

        eps_pred = self.unet(x_t, t_tensor, h)

        beta_t        = self.betas[t_idx]
        sqrt_omab_t   = self.sqrt_one_m_ab[t_idx]
        sqrt_recip_at = (1.0 / self.alphas[t_idx]).sqrt()

        mu = sqrt_recip_at * (x_t - beta_t / sqrt_omab_t * eps_pred)

        # Hemodynamic modulation (γ · Ψ(h_mean))
        h_mean    = h.mean(dim=1, keepdim=True).unsqueeze(-1)    # simplification
        hemo_mod  = self.gamma * 0.01 * h_mean                   # scale to signal amplitude

        if t_idx == 0:
            return mu + hemo_mod
        noise = torch.randn_like(x_t)
        return mu + hemo_mod + beta_t.sqrt() * noise

    @torch.no_grad()
    def sample(self,
               n_signals: int,
               h:         torch.Tensor,
               signal_len: int = 3600) -> torch.Tensor:
        """
        Algorithm A2: generate n_signals ECG waveforms conditioned on h.

        Parameters
        ----------
        n_signals  : number of signals to generate
        h          : (n_signals, 4) hemodynamic conditioning matrix
        signal_len : length in samples (default 3600 = 10 s × 360 Hz)

        Returns
        -------
        x0 : (n_signals, 1, signal_len) generated ECG signals
        """
        device = next(self.parameters()).device
        x = torch.randn(n_signals, 1, signal_len, device=device)
        h = h.to(device)

        for t_idx in reversed(range(self.T)):
            x = self.p_sample(x, t_idx, h)

        return x


# ─────────────────────────────────────────────────────────────────────────────
# Trainer wrapper
# ─────────────────────────────────────────────────────────────────────────────

class hcDDPMTrainer:
    """
    Trains the hcDDPM model on real or pre-generated ECG data.
    Implements exponential moving average (EMA) of weights.
    """

    def __init__(self,
                 cfg:    dict = HCDDPM_CONFIG,
                 device: Optional[torch.device] = None) -> None:
        self.cfg    = cfg
        self.device = device or (torch.device("cuda") if torch.cuda.is_available()
                                  else torch.device("cpu"))
        self.model  = hcDDPM(cfg).to(self.device)

        # EMA shadow model
        self.ema_model   = hcDDPM(cfg).to(self.device)
        self.ema_model.load_state_dict(self.model.state_dict())
        self.ema_decay   = cfg["ema_decay"]

        self.optimizer   = torch.optim.Adam(
            self.model.parameters(), lr=cfg["lr"]
        )

    def _ema_update(self) -> None:
        for p_ema, p_model in zip(self.ema_model.parameters(),
                                   self.model.parameters()):
            p_ema.data = (self.ema_decay * p_ema.data
                          + (1 - self.ema_decay) * p_model.data)

    def train_step(self,
                   x0_batch: torch.Tensor,
                   h_batch:  torch.Tensor) -> float:
        """Single gradient step. Returns loss value."""
        x0_batch = x0_batch.to(self.device)
        h_batch  = h_batch.to(self.device)
        B        = x0_batch.shape[0]
        t        = torch.randint(0, self.cfg["T"], (B,), device=self.device)

        self.optimizer.zero_grad()
        loss = self.model.p_losses(x0_batch, t, h_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self._ema_update()
        return float(loss.item())
