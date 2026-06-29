"""
pinn_windkessel.py
------------------
Hybrid Physics-Informed Neural Network (PINN) with a four-compartment
Windkessel hemodynamic model (Equations 1–9, Section 2.1).

The PINN surrogate f_θ(t) learns to simultaneously satisfy:
  • ODE residuals of the four-compartment Windkessel system (L_PDE)
  • Boundary-condition data fidelity (L_data)

Total loss:  L = L_data + λ · L_PDE     (Eq. 5)

Architecture: 6-layer fully-connected network with SIREN
(sinusoidal) activation functions, 128 neurons per layer.

Reference:
    Purboyo TW (2025) Physics-Informed Generative Digital Twin …
    Section 2.1, Equations 1–9.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Optional, Tuple

from config import PINN_CONFIG

# ─────────────────────────────────────────────────────────────────────────────
# SIREN activation and layer
# ─────────────────────────────────────────────────────────────────────────────

class SirenLayer(nn.Module):
    """
    Single SIREN layer: Linear → sin(ω₀ · x).

    First-layer initialization follows the scheme of Sitzmann et al. (2020)
    to ensure rich frequency coverage from the start of training.
    """

    def __init__(self,
                 in_features:  int,
                 out_features: int,
                 omega_0:      float = 30.0,
                 is_first:     bool  = False) -> None:
        super().__init__()
        self.omega_0   = omega_0
        self.is_first  = is_first
        self.linear    = nn.Linear(in_features, out_features)
        self._init_weights(in_features)

    def _init_weights(self, in_features: int) -> None:
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / in_features
            else:
                bound = np.sqrt(6.0 / in_features) / self.omega_0
            self.linear.weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


# ─────────────────────────────────────────────────────────────────────────────
# PINN Network  f_θ(t) → [Pa, Pv, Vlv, HR]
# ─────────────────────────────────────────────────────────────────────────────

class PINNWindkessel(nn.Module):
    """
    6-layer SIREN network mapping scalar time t → haemodynamic state vector.

    Outputs
    -------
    Pa  : arterial pressure  [mmHg]
    Pv  : venous pressure    [mmHg]
    Vlv : LV volume          [mL]
    HR  : heart rate         [bpm]
    """

    def __init__(self, cfg: dict = PINN_CONFIG) -> None:
        super().__init__()
        n_layers     = cfg["n_layers"]       # 6
        h            = cfg["hidden_size"]    # 128
        omega        = cfg["siren_omega"]    # 30.0

        layers = [SirenLayer(1, h, omega_0=omega, is_first=True)]
        for _ in range(n_layers - 2):
            layers.append(SirenLayer(h, h, omega_0=omega, is_first=False))
        # Final linear layer (no sine) → 4 state variables
        layers.append(nn.Linear(h, 4))
        self.net = nn.Sequential(*layers)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        t : (N, 1) tensor of time points in [0, 60] s

        Returns
        -------
        state : (N, 4) tensor  [Pa, Pv, Vlv, HR]
        """
        return self.net(t)


# ─────────────────────────────────────────────────────────────────────────────
# Windkessel ODE right-hand side  F(state, θ_phys)  (Equations 1–4)
# ─────────────────────────────────────────────────────────────────────────────

def windkessel_rhs(state:      torch.Tensor,
                   t:          torch.Tensor,
                   phys_params: Dict[str, float]) -> torch.Tensor:
    """
    Compute F(state) = [dPa/dt, dPv/dt, dVlv/dt, dHR/dt] (Eqs. 1–4).

    Parameters
    ----------
    state       : (N, 4)  [Pa, Pv, Vlv, HR]
    t           : (N, 1)  time tensor (for elastance computation)
    phys_params : dict of {Rs, Ca, Cv, Emax, Emin, Vd, kb, kd, Tc, HR0, Pset}

    Returns
    -------
    dstate : (N, 4)
    """
    Rs   = phys_params["Rs"]
    Ca   = phys_params["Ca"]
    Cv   = phys_params["Cv"]
    Emax = phys_params["Emax"]
    Emin = phys_params["Emin"]
    Vd   = phys_params["Vd"]
    kb   = phys_params["kb"]
    kd   = phys_params.get("kd", 0.12)
    Tc   = phys_params.get("Tc", 5.0)
    HR0  = phys_params.get("HR0", 70.0)
    Pset = phys_params.get("Pset", 90.0)
    Rp   = phys_params.get("Rp", 0.05)    # peripheral resistance

    Pa   = state[:, 0:1]
    Pv   = state[:, 1:2]
    Vlv  = state[:, 2:3]
    HR   = state[:, 3:4]

    # Cardiac output and venous return
    Qout = (Pa - Pv) / Rs
    SV   = _stroke_volume(Vlv, Pa, Emax, Emin, Vd, Rp)
    HR_clamped = torch.clamp(HR, 30.0, 220.0)
    Qin  = Pv / (Cv * Rp)              # simplified venous return

    # dPa/dt   (Eq. 1)
    dPa = (1.0 / Ca) * (Qout - (Pa - Pv) / Rs)

    # dPv/dt   (Eq. 2)
    dPv = (1.0 / Cv) * ((Pa - Pv) / Rs - Qin)

    # dVlv/dt  (Eq. 3)
    dVlv = Qin - SV * (HR_clamped / 60.0)

    # HR target with derivative baroreceptor term (Eq. 9)
    HRtarget = HR0 + kb * (Pset - Pa) + kd * dPa
    # dHR/dt   (Eq. 4)
    dHR = (1.0 / Tc) * (HRtarget - HR)

    return torch.cat([dPa, dPv, dVlv, dHR], dim=1)


def _stroke_volume(Vlv: torch.Tensor,
                   Pa:  torch.Tensor,
                   Emax: float,
                   Emin: float,
                   Vd:   float,
                   Rp:   float) -> torch.Tensor:
    """Frank-Starling stroke volume (Eq. 8)."""
    # Simplified: SV = (Vlv - Vd) * Emax / (Emax + Rp)
    # Using mean elastance as approximation of systolic Elv
    Elv = 0.5 * (Emax + Emin)
    return torch.clamp((Vlv - Vd) * Elv / (Elv + Rp), min=0.0)


# ─────────────────────────────────────────────────────────────────────────────
# PINN Trainer
# ─────────────────────────────────────────────────────────────────────────────

class PINNTrainer:
    """
    Trains the PINNWindkessel model using composite loss (Eq. 5–6).

    Algorithm A1 implementation (ESM_1).
    """

    def __init__(self,
                 cfg:         dict = PINN_CONFIG,
                 device:      Optional[torch.device] = None) -> None:
        self.cfg    = cfg
        self.device = device or (torch.device("cuda") if torch.cuda.is_available()
                                  else torch.device("cpu"))
        self.model  = PINNWindkessel(cfg).to(self.device)
        self.lambda_pde   = cfg["lambda_pde"]
        self.n_colloc     = cfg["n_collocation"]
        self.t_start      = cfg["t_start"]
        self.t_end        = cfg["t_end"]
        self.phys_params  = cfg["params_healthy"]   # default healthy

        # Optimizer + cosine-annealing schedule
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg["lr"])
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=cfg["n_epochs"]
        )

        # Boundary condition data (initial state for healthy config)
        self._init_boundary_data()

    def _init_boundary_data(self) -> None:
        """Create small set of boundary / initial conditions."""
        params = self.phys_params
        # t=0 boundary: known initial haemodynamic state
        t_bc  = torch.tensor([[0.0]], dtype=torch.float32, device=self.device)
        # Approximate steady-state initial values
        state_bc = torch.tensor([[
            93.6,    # Pa0  mmHg
            6.8,     # Pv0  mmHg
            128.4,   # Vlv0 mL
            71.4,    # HR0  bpm
        ]], dtype=torch.float32, device=self.device)
        self.t_bc    = t_bc
        self.state_bc = state_bc

    def _collocation_points(self) -> torch.Tensor:
        """Sample N_c uniform interior collocation points."""
        t = (torch.rand(self.n_colloc, 1, device=self.device)
             * (self.t_end - self.t_start) + self.t_start)
        t.requires_grad_(True)
        return t

    def _pde_loss(self, t_col: torch.Tensor) -> torch.Tensor:
        """
        L_PDE = (1/N_c) Σ ||f_θ'(t_k) - F(f_θ(t_k), θ_phys)||²  (Eq. 6)
        """
        state_pred = self.model(t_col)                       # (N_c, 4)

        # Compute time-derivatives via autograd
        grads = []
        for i in range(4):
            g = torch.autograd.grad(
                state_pred[:, i].sum(),
                t_col,
                create_graph=True,
                retain_graph=True,
            )[0]
            grads.append(g)
        dstate_dt = torch.cat(grads, dim=1)                  # (N_c, 4)

        # ODE right-hand side
        F = windkessel_rhs(state_pred, t_col, self.phys_params)

        residual = dstate_dt - F
        return (residual ** 2).mean()

    def _data_loss(self) -> torch.Tensor:
        """L_data = MSE between predictions and boundary conditions."""
        pred = self.model(self.t_bc)
        return nn.functional.mse_loss(pred, self.state_bc)

    def train(self, phys_params: Optional[dict] = None,
              verbose: bool = True) -> Dict[str, list]:
        """
        Execute Algorithm A1: PINN-Windkessel Training.

        Parameters
        ----------
        phys_params : override default physiological parameters

        Returns
        -------
        history : {"loss_total", "loss_data", "loss_pde"}
        """
        if phys_params is not None:
            self.phys_params = phys_params
            self._init_boundary_data()

        history = {"loss_total": [], "loss_data": [], "loss_pde": []}
        n_epochs = self.cfg["n_epochs"]

        for epoch in range(1, n_epochs + 1):
            self.optimizer.zero_grad()

            t_col  = self._collocation_points()
            l_data = self._data_loss()
            l_pde  = self._pde_loss(t_col)
            l_tot  = l_data + self.lambda_pde * l_pde

            l_tot.backward()
            self.optimizer.step()
            self.scheduler.step()

            history["loss_total"].append(l_tot.item())
            history["loss_data"].append(l_data.item())
            history["loss_pde"].append(l_pde.item())

            if verbose and (epoch % 5000 == 0 or epoch == 1):
                print(f"  Epoch {epoch:>6}/{n_epochs} | "
                      f"L_tot={l_tot.item():.6f}  "
                      f"L_data={l_data.item():.6f}  "
                      f"L_PDE={l_pde.item():.6f}")

        return history

    def simulate(self, t_eval: np.ndarray) -> np.ndarray:
        """
        Evaluate the trained PINN surrogate on a time grid.

        Parameters
        ----------
        t_eval : (M,) numpy array of time points [s]

        Returns
        -------
        state  : (M, 4) numpy array  [Pa, Pv, Vlv, HR]
        """
        self.model.eval()
        with torch.no_grad():
            t_tensor = torch.tensor(t_eval.reshape(-1, 1),
                                    dtype=torch.float32, device=self.device)
            state = self.model(t_tensor).cpu().numpy()
        return state

    def hemodynamic_vector(self, t_eval: np.ndarray) -> np.ndarray:
        """
        Compute the hemodynamic conditioning vector
        h = [Pa(t), Vlv(t), HR(t), EF] used by the hcDDPM (Section 2.4).

        EF is estimated from PINN-simulated LV volume extrema.
        """
        state = self.simulate(t_eval)           # (M, 4)
        Pa  = state[:, 0]
        Vlv = state[:, 2]
        HR  = state[:, 3]

        # Ejection fraction: EF = (EDV - ESV) / EDV
        EDV = float(np.max(Vlv))
        ESV = float(np.min(Vlv))
        EF  = (EDV - ESV) / max(EDV, 1e-6)

        h = np.column_stack([Pa, Vlv, HR, np.full_like(Pa, EF)])  # (M, 4)
        return h.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Runge-Kutta 4 solver (baseline comparison, NOT used in PIGDT)
# ─────────────────────────────────────────────────────────────────────────────

def rk4_windkessel(phys_params: dict,
                   t_eval:      np.ndarray) -> np.ndarray:
    """
    Fourth-order Runge-Kutta solver for the Windkessel ODE system.
    Used only as the ablation baseline ("Replace PINN with RK4").

    Returns
    -------
    state : (M, 4) numpy array [Pa, Pv, Vlv, HR]
    """
    from scipy.integrate import solve_ivp

    Rs   = phys_params["Rs"]
    Ca   = phys_params["Ca"]
    Cv   = phys_params["Cv"]
    Emax = phys_params["Emax"]
    Emin = phys_params["Emin"]
    Vd   = phys_params["Vd"]
    kb   = phys_params["kb"]
    kd   = phys_params.get("kd", 0.12)
    Tc   = phys_params.get("Tc", 5.0)
    HR0  = phys_params.get("HR0", 70.0)
    Pset = phys_params.get("Pset", 90.0)
    Rp   = phys_params.get("Rp", 0.05)

    def rhs(t, y):
        Pa, Pv, Vlv, HR = y
        Qout  = (Pa - Pv) / Rs
        Elv   = 0.5 * (Emax + Emin)
        SV    = max((Vlv - Vd) * Elv / (Elv + Rp), 0.0)
        Qin   = Pv / (Cv * Rp)
        dPa   = (1.0 / Ca) * (Qout - (Pa - Pv) / Rs)
        dPv   = (1.0 / Cv) * ((Pa - Pv) / Rs - Qin)
        dVlv  = Qin - SV * (max(HR, 30) / 60.0)
        HRtgt = HR0 + kb * (Pset - Pa) + kd * dPa
        dHR   = (1.0 / Tc) * (HRtgt - HR)
        return [dPa, dPv, dVlv, dHR]

    y0 = [93.6, 6.8, 128.4, 71.4]
    sol = solve_ivp(rhs, [t_eval[0], t_eval[-1]], y0,
                    method="RK45", t_eval=t_eval, rtol=1e-6, atol=1e-8)
    return sol.y.T   # (M, 4)
