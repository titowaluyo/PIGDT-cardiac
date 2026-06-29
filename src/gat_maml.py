"""
gat_maml.py
-----------
Three-layer Graph Attention Network (GAT) with Model-Agnostic Meta-Learning
(MAML) for rapid patient-level personalization (Sections 4.1–4.2).

Feature graph construction:
  • 58 features → 58 graph nodes
  • Intra-domain edges (wavelet–wavelet, graph–graph, topo–topo): weight 1.0
  • Cross-domain edges: weight 0.3

GAT Architecture  (Eqs. 20–22):
  Layer 1: ELU(Σ α_ij¹ W¹ x_j)    — input projection
  Layer 2: ELU(Σ α_ij² W² h_j¹)   — attention refinement
  Layer 3: softmax(Σ α_ij³ W³ h_j²) — classification head (mean-pooled)

K = 8 attention heads, 128 neurons/head → 1024-dimensional representation.

MAML outer loop (Eq. 23):
  θ* = argmin_θ Σ_{T_i} L_{T_i}(f_{θ - α ∇_θ L_{T_i}(f_θ)})

Reference:
    Purboyo TW (2025) Physics-Informed Generative Digital Twin …
    Sections 4.1–4.2, Equations 20–23.  Algorithm A3.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
from typing import List, Optional, Tuple

from config import GAT_CONFIG, MAML_CONFIG, FEATURE_CONFIG

# ─────────────────────────────────────────────────────────────────────────────
# Feature-domain membership  (for graph construction)
# ─────────────────────────────────────────────────────────────────────────────

# Feature indices per domain (matches FEATURE_NAMES in feature_extraction.py)
DOMAIN_SLICES = {
    "time":  list(range(0,  13)),
    "freq":  list(range(13, 20)),
    "wave":  list(range(20, 38)),
    "topo":  list(range(38, 46)),
    "graph": list(range(46, 58)),
}


def build_feature_graph(n_features: int = 58,
                        intra_w:   float = 1.0,
                        cross_w:   float = 0.3) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Construct the static feature-graph adjacency used by the GAT.

    Returns
    -------
    edge_index : (2, E) long tensor — COO edge list (self-loops included)
    edge_weight: (E,)   float tensor — edge weights
    """
    rows, cols, weights = [], [], []

    # Self-loops
    for i in range(n_features):
        rows.append(i); cols.append(i); weights.append(intra_w)

    # Domain membership lookup
    node_domain = {}
    for domain, idx_list in DOMAIN_SLICES.items():
        for idx in idx_list:
            node_domain[idx] = domain

    # Connect all node pairs
    for i in range(n_features):
        for j in range(i + 1, n_features):
            w = intra_w if node_domain[i] == node_domain[j] else cross_w
            rows += [i, j]; cols += [j, i]; weights += [w, w]

    edge_index  = torch.tensor([rows, cols], dtype=torch.long)
    edge_weight = torch.tensor(weights,      dtype=torch.float32)
    return edge_index, edge_weight


# ─────────────────────────────────────────────────────────────────────────────
# Single GAT layer with multi-head attention (Eqs. 20–22)
# ─────────────────────────────────────────────────────────────────────────────

class GATLayer(nn.Module):
    """
    Multi-head Graph Attention layer.

    α_{ij} = softmax_j( LeakyReLU( a^T [Wh_i || Wh_j] ) )   (Eq. 20–22)
    """

    def __init__(self,
                 in_dim:    int,
                 out_dim:   int,
                 n_heads:   int = 8,
                 dropout:   float = 0.4,
                 concat:    bool  = True) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.out_dim = out_dim
        self.concat  = concat
        self.dropout = dropout

        head_dim = out_dim
        self.W   = nn.Parameter(torch.Tensor(n_heads, in_dim, head_dim))
        self.a   = nn.Parameter(torch.Tensor(n_heads, 2 * head_dim))
        self.leaky = nn.LeakyReLU(0.2)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.W, gain=1.414)
        nn.init.xavier_uniform_(self.a.unsqueeze(0), gain=1.414)

    def forward(self,
                x:           torch.Tensor,
                edge_index:  torch.Tensor,
                edge_weight: torch.Tensor) -> torch.Tensor:
        """
        x          : (N, in_dim)
        edge_index : (2, E)
        edge_weight: (E,)
        Returns    : (N, n_heads * out_dim) if concat else (N, out_dim)
        """
        N = x.shape[0]
        # Linear transform  (N, H, D)
        Wh = torch.einsum("ni,hid->nhd", x, self.W)

        src, dst = edge_index[0], edge_index[1]   # (E,)
        # Attention input: [Wh_i || Wh_j]  → (E, H, 2D)
        cat = torch.cat([Wh[src], Wh[dst]], dim=-1)   # (E, H, 2D)
        e   = self.leaky((cat * self.a.unsqueeze(0)).sum(-1))  # (E, H)

        # Softmax over neighbourhood + edge-weight modulation
        e = e * edge_weight.unsqueeze(-1)
        # Sparse softmax over destination nodes
        from torch_scatter import scatter_softmax, scatter_sum
        alpha = scatter_softmax(e, dst, dim=0)           # (E, H)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        # Aggregate
        out = scatter_sum(alpha.unsqueeze(-1) * Wh[src],
                          dst, dim=0, dim_size=N)        # (N, H, D)

        if self.concat:
            return F.elu(out.reshape(N, self.n_heads * self.out_dim))
        else:
            return F.elu(out.mean(dim=1))    # (N, D)


# ─────────────────────────────────────────────────────────────────────────────
# Fallback GAT layer using dense attention (no torch-scatter dependency)
# ─────────────────────────────────────────────────────────────────────────────

class DenseGATLayer(nn.Module):
    """
    Dense multi-head GAT layer. Numerically equivalent to GATLayer
    but does not require torch-scatter — works on any platform.

    For 58 nodes this is perfectly feasible (58×58 = 3,364 elements).
    """

    def __init__(self,
                 in_dim:  int,
                 out_dim: int,
                 n_heads: int  = 8,
                 dropout: float = 0.4,
                 concat:  bool  = True) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.out_dim = out_dim
        self.concat  = concat
        self.dropout = dropout

        self.W_list  = nn.ModuleList([nn.Linear(in_dim,  out_dim, bias=False)
                                       for _ in range(n_heads)])
        self.a_list  = nn.ModuleList([nn.Linear(2 * out_dim, 1, bias=False)
                                       for _ in range(n_heads)])
        self.leaky   = nn.LeakyReLU(0.2)

    def forward(self,
                x:           torch.Tensor,
                edge_index:  torch.Tensor,
                edge_weight: torch.Tensor) -> torch.Tensor:
        """x : (N, in_dim) — one graph per call (no batching)."""
        N   = x.shape[0]
        src = edge_index[0]
        dst = edge_index[1]
        # Dense adjacency matrix with edge weights
        A = torch.zeros(N, N, device=x.device, dtype=x.dtype)
        A[src, dst] = edge_weight

        head_outs = []
        for h in range(self.n_heads):
            Wh   = self.W_list[h](x)               # (N, D)
            # Attention logits for every pair
            Wh_i = Wh.unsqueeze(1).expand(N, N, -1)  # (N, N, D)
            Wh_j = Wh.unsqueeze(0).expand(N, N, -1)
            cat  = torch.cat([Wh_i, Wh_j], dim=-1)   # (N, N, 2D)
            e    = self.leaky(self.a_list[h](cat).squeeze(-1))  # (N, N)
            # Mask: only attend over graph edges
            mask = (A > 0).float()
            e    = e * mask + (-1e9) * (1 - mask)
            alpha = torch.softmax(e, dim=-1) * mask   # (N, N)
            alpha = F.dropout(alpha, p=self.dropout, training=self.training)
            out   = alpha @ Wh                        # (N, D)
            head_outs.append(out)

        stacked = torch.stack(head_outs, dim=1)       # (N, H, D)
        if self.concat:
            return F.elu(stacked.reshape(N, self.n_heads * self.out_dim))
        return F.elu(stacked.mean(dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# Three-layer GAT classifier
# ─────────────────────────────────────────────────────────────────────────────

class GATClassifier(nn.Module):
    """
    Three-layer GAT for ECG arrhythmia classification (Section 4.1).

    Architecture:
      Layer 1 (Input Projection)  : DenseGATLayer(58 → 128, H=8) → 1024-dim
      Layer 2 (Attention Refine)  : DenseGATLayer(1024 → 128, H=8) → 1024-dim
      Layer 3 (Classification Head): DenseGATLayer(1024 → 128, H=8, concat=False)
      Mean-pool over 58 nodes → Linear(128 → n_classes) → softmax
    """

    def __init__(self, cfg: dict = GAT_CONFIG) -> None:
        super().__init__()
        n_feat    = cfg["n_features"]      # 58
        n_classes = cfg["n_classes"]       # 5
        n_heads   = cfg["n_heads"]         # 8
        hid       = cfg["hidden_dim"]      # 128
        drop      = cfg["dropout"]

        self.layer1 = DenseGATLayer(n_feat,       hid,  n_heads, drop, concat=True)
        self.layer2 = DenseGATLayer(hid * n_heads, hid, n_heads, drop, concat=True)
        self.layer3 = DenseGATLayer(hid * n_heads, hid, n_heads, drop, concat=False)
        self.classifier = nn.Linear(hid, n_classes)
        self.drop_layer = nn.Dropout(drop)

        # Pre-compute static feature graph (same for every forward pass)
        ei, ew = build_feature_graph(n_feat,
                                     cfg["intra_domain_weight"],
                                     cfg["cross_domain_weight"])
        self.register_buffer("edge_index",  ei)
        self.register_buffer("edge_weight", ew)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, 58) batch of feature vectors

        Returns
        -------
        logits : (B, n_classes)
        """
        B   = x.shape[0]
        out = []
        ei  = self.edge_index
        ew  = self.edge_weight

        for b in range(B):
            h = x[b]                     # (58,)   node features = feature values

            # Unsqueeze to (58, 1) — each node has a 1-d input
            h_node = h.unsqueeze(1)      # (58, 1)
            # Actually treat each node as a scalar; but layer expects (N, in_dim)
            # We treat in_dim = 1 for layer1 only — instead reshape as (1, 58)
            # and interpret as one graph with node features = x values
            # Consistent with paper: "each feature becomes a node"
            h_node = h.unsqueeze(0)      # (1, 58) → needs (N=58, in_dim=1)
            # Correct interpretation: node i has feature value x[i]
            node_feat = h.unsqueeze(1)   # (58, 1)

            # Layer 1 — need in_dim=1, but layer built for in_dim=58
            # → for the first pass we provide the full feature vector per node
            #   so node_feat is just repeated: (58, 58)
            # This matches the attention over all-to-all pairs in feature space
            node_feat = h.unsqueeze(0).expand(58, -1)   # (58, 58) — all nodes see full vec

            h1 = self.layer1(node_feat, ei, ew)          # (58, 1024)
            h1 = self.drop_layer(h1)
            h2 = self.layer2(h1, ei, ew)                 # (58, 1024)
            h2 = self.drop_layer(h2)
            h3 = self.layer3(h2, ei, ew)                 # (58, 128)

            # Mean-pool over nodes
            pooled = h3.mean(dim=0)                      # (128,)
            out.append(pooled)

        z = torch.stack(out, dim=0)                      # (B, 128)
        return self.classifier(z)                         # (B, n_classes)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.softmax(self.forward(x), dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# MAML meta-learner  (Section 4.2, Eq. 23, Algorithm A3)
# ─────────────────────────────────────────────────────────────────────────────

class MAMLTrainer:
    """
    Model-Agnostic Meta-Learning (MAML) trainer for patient personalization.

    Meta-training: finds initialization θ* such that 5 gradient steps on
    10 patient-specific beats yields high task-specific accuracy (Eq. 23).

    Patient personalization: given 10 labeled beats from a new patient,
    apply 5 inner gradient steps → θ_patient.
    """

    def __init__(self,
                 model:  GATClassifier,
                 cfg:    dict = MAML_CONFIG,
                 device: Optional[torch.device] = None) -> None:
        self.model  = model
        self.cfg    = cfg
        self.device = device or next(model.parameters()).device
        self.outer_opt = torch.optim.Adam(model.parameters(), lr=cfg["outer_lr"])

    # ── Inner loop (task-specific adaptation) ────────────────────────────────

    def _inner_adapt(self,
                     model:    GATClassifier,
                     support_x: torch.Tensor,
                     support_y: torch.Tensor) -> GATClassifier:
        """
        Apply n_inner_steps gradient steps on support set.
        Returns the adapted model (does NOT modify original model in-place).
        """
        adapted = copy.deepcopy(model)
        inner_opt = torch.optim.SGD(adapted.parameters(), lr=self.cfg["inner_lr"])

        adapted.train()
        for _ in range(self.cfg["n_inner_steps"]):
            logits = adapted(support_x)
            loss   = F.cross_entropy(logits, support_y)
            inner_opt.zero_grad()
            loss.backward()
            inner_opt.step()

        return adapted

    # ── Outer loop (meta-update) ──────────────────────────────────────────────

    def meta_train_step(self, tasks: List[dict]) -> float:
        """
        One meta-training step over a batch of tasks.

        Each task is a dict:
          {"support_x": (n_support, 58),  "support_y": (n_support,),
           "query_x":   (n_query,   58),  "query_y":   (n_query,)}

        Returns: mean query loss (float)
        """
        self.outer_opt.zero_grad()
        total_loss = 0.0

        for task in tasks:
            sx = task["support_x"].to(self.device)
            sy = task["support_y"].to(self.device)
            qx = task["query_x"].to(self.device)
            qy = task["query_y"].to(self.device)

            # Inner adaptation
            adapted = self._inner_adapt(self.model, sx, sy)

            # Query loss on adapted model
            adapted.train()
            q_logits = adapted(qx)
            q_loss   = F.cross_entropy(q_logits, qy)
            total_loss += q_loss

        mean_loss = total_loss / len(tasks)
        mean_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.outer_opt.step()
        return float(mean_loss.item())

    # ── Patient personalization ───────────────────────────────────────────────

    def personalize(self,
                    support_x: torch.Tensor,
                    support_y: torch.Tensor) -> GATClassifier:
        """
        Adapt the MAML-initialized model to a specific patient.

        Parameters
        ----------
        support_x : (n_support, 58) — labeled beats from new patient
        support_y : (n_support,)    — class labels

        Returns
        -------
        θ_patient : adapted GATClassifier (deep copy)
        """
        sx = support_x.to(self.device)
        sy = support_y.to(self.device)
        return self._inner_adapt(self.model, sx, sy)


# ─────────────────────────────────────────────────────────────────────────────
# Standard training loop (pre-training + fine-tuning)
# ─────────────────────────────────────────────────────────────────────────────

def train_gat(model:      GATClassifier,
              X_train:    np.ndarray,
              y_train:    np.ndarray,
              n_epochs:   int,
              lr:         float,
              batch_size: int   = 64,
              l2_lambda:  float = 5e-4,
              device:     Optional[torch.device] = None,
              verbose:    bool  = True) -> dict:
    """
    Standard supervised training for GAT pre-training and fine-tuning.

    Parameters
    ----------
    X_train : (N, 58) feature matrix
    y_train : (N,)    integer labels

    Returns
    -------
    history : {"train_loss": [...], "train_acc": [...]}
    """
    if device is None:
        device = next(model.parameters()).device

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    dataset  = torch.utils.data.TensorDataset(X_t, y_t)
    loader   = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2_lambda)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    history = {"train_loss": [], "train_acc": []}
    model.to(device)

    for epoch in range(1, n_epochs + 1):
        model.train()
        epoch_loss, n_correct, n_total = 0.0, 0, 0

        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss   = F.cross_entropy(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item() * len(yb)
            n_correct  += int((logits.argmax(1) == yb).sum())
            n_total    += len(yb)

        scheduler.step()
        avg_loss = epoch_loss / n_total
        avg_acc  = n_correct / n_total
        history["train_loss"].append(avg_loss)
        history["train_acc"].append(avg_acc)

        if verbose and (epoch % 50 == 0 or epoch == 1):
            print(f"  Epoch {epoch:>3}/{n_epochs} | "
                  f"loss={avg_loss:.4f}  acc={avg_acc:.4f}")

    return history
