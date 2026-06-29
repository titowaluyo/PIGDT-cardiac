"""
feature_extraction.py
---------------------
Multi-domain 58-dimensional feature extraction pipeline (Section 3):

  • 38 Classical signal-processing features
      – 13 time-domain statistical & HRV features  (Section 3.1)
      –  7 frequency-domain Welch PSD features     (Section 3.2)
      – 15 hybrid Mexican-hat / Morlet wavelet features +
         3 inter-scale energy ratios               (Section 3.3)

  •  8 Topological Data Analysis features
        (Vietoris-Rips persistent homology, Section 3.4)

  • 12 Graph spectral features of ECG R-peak connectivity graph
        (Section 3.5)

Total: 13 + 7 + 18 + 8 + 12 = 58 features.

Reference:
    Purboyo TW (2025) Physics-Informed Generative Digital Twin …
    Sections 3.1–3.5, Equations 14–19.
"""

import numpy as np
import warnings
from typing import Tuple, Optional

from config import FEATURE_CONFIG, DATASET_CONFIG
from utils import pan_tompkins_rpeak

# Suppress noisy scipy/ripser warnings during feature extraction
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# 3.1  Time-domain statistical & HRV features  (13 features)
# ─────────────────────────────────────────────────────────────────────────────

def extract_time_domain(ecg: np.ndarray,
                        fs:  float = 360.0) -> np.ndarray:
    """
    13 time-domain features:
      [mean, std, rms, skewness, kurtosis, max, min, peak_to_peak,
       mean_rr, sdnn, rmssd, pnn50, mean_hr]
    """
    from scipy.stats import skew, kurtosis

    # Amplitude statistics
    mean_amp = float(np.mean(ecg))
    std_amp  = float(np.std(ecg))
    rms      = float(np.sqrt(np.mean(ecg ** 2)))
    skew_    = float(skew(ecg))
    kurt_    = float(kurtosis(ecg))
    max_     = float(np.max(ecg))
    min_     = float(np.min(ecg))
    ptp      = max_ - min_

    # HRV metrics
    r_peaks = pan_tompkins_rpeak(ecg, fs)
    if len(r_peaks) >= 2:
        rr_s    = np.diff(r_peaks) / fs * 1000.0    # ms
        mean_rr = float(np.mean(rr_s))
        sdnn    = float(np.std(rr_s))
        diff_rr = np.abs(np.diff(rr_s))
        rmssd   = float(np.sqrt(np.mean(diff_rr ** 2))) if len(diff_rr) > 0 else 0.0
        pnn50   = float(np.sum(diff_rr > 50.0) / len(diff_rr)) if len(diff_rr) > 0 else 0.0
        mean_hr = float(60_000.0 / mean_rr) if mean_rr > 0 else 0.0
    else:
        mean_rr = sdnn = rmssd = pnn50 = 0.0
        mean_hr = 0.0

    return np.array([mean_amp, std_amp, rms, skew_, kurt_,
                     max_, min_, ptp, mean_rr, sdnn, rmssd, pnn50, mean_hr],
                    dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 3.2  Frequency-domain Welch PSD features  (7 features)
# ─────────────────────────────────────────────────────────────────────────────

def extract_frequency_domain(ecg: np.ndarray,
                              fs:  float = 360.0) -> np.ndarray:
    """
    7 frequency-domain features:
      [vlf_power, lf_power, hf_power, lf_hf_ratio, total_power,
       peak_freq, spectral_entropy]
    Using Welch's method (512-sample Hann window, 50% overlap).
    Eq. 14 for spectral entropy.
    """
    from scipy.signal import welch

    cfg    = FEATURE_CONFIG
    nperseg = cfg["welch_window"]        # 512
    noverlap = int(nperseg * cfg["welch_overlap"])

    freqs, psd = welch(ecg, fs=fs, window="hann",
                       nperseg=min(nperseg, len(ecg)),
                       noverlap=noverlap)

    def band_power(fmin, fmax):
        mask = (freqs >= fmin) & (freqs < fmax)
        return float(np.trapz(psd[mask], freqs[mask])) if mask.any() else 0.0

    vlf   = band_power(*cfg["vlf_band"])
    lf    = band_power(*cfg["lf_band"])
    hf    = band_power(*cfg["hf_band"])
    total = vlf + lf + hf
    ratio = lf / hf if hf > 1e-12 else 0.0

    # Peak frequency (0.003–0.40 Hz)
    mask_hrv = (freqs >= 0.003) & (freqs <= 0.40)
    peak_f   = float(freqs[mask_hrv][np.argmax(psd[mask_hrv])]) if mask_hrv.any() else 0.0

    # Spectral entropy (Eq. 14)
    pk = psd / (psd.sum() + 1e-12)
    h_spec = float(-np.sum(pk * np.log2(pk + 1e-12)))

    return np.array([vlf, lf, hf, ratio, total, peak_f, h_spec],
                    dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 3.3  Hybrid Mexican-hat / Morlet wavelet features  (15 + 3 = 18 features)
# ─────────────────────────────────────────────────────────────────────────────

def _hybrid_wavelet_transform(ecg: np.ndarray,
                               scale_hz: float,
                               fs: float = 360.0) -> np.ndarray:
    """
    Apply the hybrid ψ_hybrid(t, f) mother wavelet at a given frequency
    scale using the continuous wavelet transform.

    α(f) = sigmoid((f - f_c) / δ) blends Mexican-hat ↔ Morlet (Eq. 15).
    """
    import pywt

    fc = FEATURE_CONFIG["fc_crossover"]     # 8 Hz
    delta = FEATURE_CONFIG["delta_transition"]   # 3 Hz

    alpha = 1.0 / (1.0 + np.exp(-(scale_hz - fc) / delta))   # sigmoid

    # Compute scale parameter from frequency
    # scale = fs / (centre_freq * pseudo_freq_of_wavelet)
    # For CWT in pywt: scale = pywt.scale2frequency(wavelet, scale, 1) * fs
    scale_mh = pywt.scale2frequency("mexh",    1, 1) * fs / scale_hz
    scale_mo = pywt.scale2frequency("morl",    1, 1) * fs / scale_hz

    coef_mh, _ = pywt.cwt(ecg, [scale_mh], "mexh")
    coef_mo, _ = pywt.cwt(ecg, [scale_mo], "morl")

    coef = (1 - alpha) * coef_mh[0] + alpha * coef_mo[0]
    return coef


def extract_wavelet(ecg: np.ndarray,
                    fs:  float = 360.0) -> np.ndarray:
    """
    18 wavelet features:
      For each of 5 scales (40, 20, 10, 5, 2.5 Hz):
        [energy_l, mean_l, std_l]  → 15 features
      + 3 inter-scale energy ratios: η_12, η_34, η_45  (Eqs. 16–18)
    """
    scales = FEATURE_CONFIG["wavelet_scales"]      # [40, 20, 10, 5, 2.5]
    energies = []
    features = []

    for scale_hz in scales:
        try:
            coef = _hybrid_wavelet_transform(ecg, scale_hz, fs)
        except Exception:
            coef = np.zeros_like(ecg, dtype=np.float32)

        E_l   = float(np.sum(coef ** 2))           # Eq. 16
        mu_l  = float(np.mean(coef))               # Eq. 17
        sig_l = float(np.std(coef))                # Eq. 18

        energies.append(E_l)
        features.extend([E_l, mu_l, sig_l])

    # Inter-scale energy ratios η_12, η_34, η_45
    def safe_ratio(a, b):
        return float(a / b) if b > 1e-12 else 0.0

    eta_12 = safe_ratio(energies[0], energies[1])
    eta_34 = safe_ratio(energies[2], energies[3])
    eta_45 = safe_ratio(energies[3], energies[4])

    return np.array(features + [eta_12, eta_34, eta_45], dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 3.4  Topological Data Analysis — Persistent Homology  (8 features)
# ─────────────────────────────────────────────────────────────────────────────

def _takens_embedding(ecg: np.ndarray,
                      d: int = 3,
                      tau: int = 18) -> np.ndarray:
    """
    Construct Takens delay-embedding point cloud in ℝ^d (Eq. 19).
    d=3, τ=18 samples (50 ms at 360 Hz).
    """
    N = len(ecg)
    n_points = N - (d - 1) * tau
    if n_points <= 0:
        return np.zeros((1, d), dtype=np.float32)
    P = np.stack([ecg[i:i + n_points] for i in range(0, d * tau, tau)], axis=1)
    return P.astype(np.float32)


def extract_topological(ecg: np.ndarray,
                         ref_diagram: Optional[np.ndarray] = None) -> np.ndarray:
    """
    8 topological features from Vietoris-Rips persistent homology:
      [H0_mean, H0_max, H1_mean, H1_max,
       H0_entropy, H1_entropy,
       wasserstein_to_normal, total_persistence]

    Requires the ``ripser`` package (pip install ripser).
    Falls back to zeros if unavailable.
    """
    try:
        from ripser import ripser as ripser_fn
        from scipy.stats import entropy as scipy_entropy
        from scipy.spatial.distance import directed_hausdorff

        d, tau = FEATURE_CONFIG["embed_dim"], FEATURE_CONFIG["embed_tau"]
        # Subsample to max 500 points for computational feasibility
        P = _takens_embedding(ecg, d, tau)
        if len(P) > 500:
            idx = np.random.choice(len(P), 500, replace=False)
            P   = P[idx]

        result   = ripser_fn(P, maxdim=1, coeff=2)
        diagrams = result["dgms"]   # [H0_diagram, H1_diagram]

        def diagram_features(dgm: np.ndarray, name: str):
            # Remove the infinite bar (H0 always has one)
            lifetimes = dgm[:, 1] - dgm[:, 0]
            lifetimes = lifetimes[np.isfinite(lifetimes)]
            if len(lifetimes) == 0:
                return 0.0, 0.0, 0.0
            lt_mean = float(np.mean(lifetimes))
            lt_max  = float(np.max(lifetimes))
            prob    = lifetimes / (lifetimes.sum() + 1e-12)
            lt_ent  = float(-np.sum(prob * np.log2(prob + 1e-12)))
            return lt_mean, lt_max, lt_ent

        H0 = diagrams[0] if len(diagrams) > 0 else np.zeros((1, 2))
        H1 = diagrams[1] if len(diagrams) > 1 else np.zeros((0, 2))

        H0_mean, H0_max, H0_ent = diagram_features(H0, "H0")
        H1_mean, H1_max, H1_ent = diagram_features(H1, "H1")

        # Total persistence
        total_pers = 0.0
        for dgm in [H0, H1]:
            lt = dgm[:, 1] - dgm[:, 0]
            lt = lt[np.isfinite(lt)]
            total_pers += float(lt.sum())

        # Wasserstein distance to normal reference (simplified: Euclidean if no ref)
        if ref_diagram is not None:
            # Approximate Wasserstein-1 via sorted lifetimes difference
            H0_lt = np.sort((H0[:, 1] - H0[:, 0])[np.isfinite(H0[:, 1] - H0[:, 0])])
            ref_lt = np.sort(ref_diagram)
            n = min(len(H0_lt), len(ref_lt))
            if n > 0:
                wass = float(np.abs(H0_lt[:n] - ref_lt[:n]).mean())
            else:
                wass = H0_mean
        else:
            # Use mean lifetime as a proxy
            wass = H0_mean

        return np.array([H0_mean, H0_max, H1_mean, H1_max,
                          H0_ent, H1_ent, wass, total_pers],
                         dtype=np.float32)

    except ImportError:
        # ripser not installed — return zero placeholder
        return np.zeros(8, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 3.5  Graph spectral features of ECG R-peak connectivity graph  (12 features)
# ─────────────────────────────────────────────────────────────────────────────

def extract_graph_spectral(ecg: np.ndarray,
                            fs:  float = 360.0) -> np.ndarray:
    """
    12 graph spectral features from the R-peak RR-interval graph:
      G = (V=R-peaks, E=adjacent beats, W=|RR_i - RR_j|)

    Features:
      [fiedler_value (λ₂), spectral_gap, λ₃, λ₄, λ_max,
       graph_energy, spectral_entropy,
       betweenness_mean, betweenness_max,
       clustering_coeff, avg_path_length, graph_diameter]
    """
    r_peaks = pan_tompkins_rpeak(ecg, fs)

    if len(r_peaks) < 3:
        return np.zeros(12, dtype=np.float32)

    rr_intervals = np.diff(r_peaks).astype(np.float32) / fs * 1000.0  # ms
    n = len(rr_intervals)   # number of edges (= number of nodes − 1 + self)
    # Nodes: R-peak positions (use RR intervals as node identifiers)
    n_nodes = n + 1

    # Build weight matrix W_{ij} = |RR_i - RR_j| for adjacent beats
    import networkx as nx
    G_nx = nx.path_graph(n_nodes)
    for i in range(n - 1):
        u, v = i + 1, i + 2
        G_nx[i][i + 1]["weight"] = float(abs(rr_intervals[i] - rr_intervals[min(i + 1, n - 1)]))

    # Normalized Laplacian
    L = nx.normalized_laplacian_matrix(G_nx, weight="weight").toarray()
    eigenvalues = np.linalg.eigvalsh(L)
    eigenvalues = np.sort(eigenvalues)

    lam2  = float(eigenvalues[1])  if len(eigenvalues) > 1 else 0.0
    lam3  = float(eigenvalues[2])  if len(eigenvalues) > 2 else 0.0
    lam4  = float(eigenvalues[3])  if len(eigenvalues) > 3 else 0.0
    lam_m = float(eigenvalues[-1]) if len(eigenvalues) > 0 else 0.0

    spectral_gap  = float(eigenvalues[1] - eigenvalues[0]) if len(eigenvalues) > 1 else 0.0
    graph_energy  = float(np.sum(np.abs(eigenvalues)))
    pk = eigenvalues / (eigenvalues.sum() + 1e-12)
    pk = np.abs(pk)
    spec_entropy  = float(-np.sum(pk * np.log2(pk + 1e-12)))

    # Betweenness centrality
    bc   = nx.betweenness_centrality(G_nx, normalized=True)
    bc_v = np.array(list(bc.values()), dtype=np.float32)
    bc_mean = float(bc_v.mean())
    bc_max  = float(bc_v.max())

    # Clustering coefficient
    clust = float(nx.average_clustering(G_nx))

    # Average path length & diameter (may fail on disconnected graphs)
    try:
        if nx.is_connected(G_nx):
            apl  = float(nx.average_shortest_path_length(G_nx))
            diam = float(nx.diameter(G_nx))
        else:
            apl  = float(nx.average_shortest_path_length(
                nx.Graph(nx.minimum_spanning_tree(G_nx))))
            diam = 0.0
    except Exception:
        apl  = 0.0
        diam = 0.0

    return np.array([lam2, spectral_gap, lam3, lam4, lam_m,
                     graph_energy, spec_entropy,
                     bc_mean, bc_max,
                     clust, apl, diam],
                    dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Full 58-dimensional feature vector
# ─────────────────────────────────────────────────────────────────────────────

def extract_features(ecg:         np.ndarray,
                     fs:          float = 360.0,
                     ref_diagram: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Compute the complete 58-dimensional feature vector for one ECG signal.

    Parameters
    ----------
    ecg         : (N,) float array — single-lead ECG signal
    fs          : sampling frequency (default 360 Hz)
    ref_diagram : optional reference H0 persistence lifetimes for Wasserstein
                  distance computation (normal class prototype)

    Returns
    -------
    features : (58,) float32 array
      [0:13]   time-domain & HRV
      [13:20]  frequency-domain
      [20:38]  wavelet (15 stats + 3 ratios)
      [38:46]  topological (8)
      [46:58]  graph spectral (12)
    """
    td  = extract_time_domain(ecg, fs)        # 13
    fd  = extract_frequency_domain(ecg, fs)   #  7
    wv  = extract_wavelet(ecg, fs)            # 18
    tda = extract_topological(ecg, ref_diagram)  #  8
    gs  = extract_graph_spectral(ecg, fs)     # 12

    feat = np.concatenate([td, fd, wv, tda, gs])
    assert feat.shape[0] == 58, f"Expected 58 features, got {feat.shape[0]}"

    # Replace NaN/Inf with 0
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    return feat.astype(np.float32)


def extract_batch(signals:     np.ndarray,
                  fs:          float = 360.0,
                  ref_diagram: Optional[np.ndarray] = None,
                  verbose:     bool  = True) -> np.ndarray:
    """
    Extract features from a batch of ECG signals.

    Parameters
    ----------
    signals : (M, N) float array

    Returns
    -------
    features : (M, 58) float32 array
    """
    M = signals.shape[0]
    features = np.zeros((M, 58), dtype=np.float32)
    for i in range(M):
        if verbose and (i % 100 == 0):
            print(f"  Feature extraction: {i}/{M}")
        features[i] = extract_features(signals[i], fs, ref_diagram)
    return features


# ─────────────────────────────────────────────────────────────────────────────
# Feature names (for SHAP labelling, Table 4)
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_NAMES = [
    # Time-domain (0–12)
    "mean_amp", "std_amp", "rms", "skewness", "kurtosis",
    "max_amp", "min_amp", "peak_to_peak",
    "mean_rr", "sdnn", "rmssd", "pnn50", "mean_hr",
    # Frequency-domain (13–19)
    "vlf_power", "lf_power", "hf_power", "lf_hf_ratio",
    "total_power", "peak_freq", "spectral_entropy",
    # Wavelet (20–37): energy, mean, std per level + 3 ratios
    "wavelet_energy_l1", "wavelet_mean_l1", "wavelet_sigma_l1",
    "wavelet_energy_l2", "wavelet_mean_l2", "wavelet_sigma_l2",
    "wavelet_energy_l3", "wavelet_mean_l3", "wavelet_sigma_l3",
    "wavelet_energy_l4", "wavelet_mean_l4", "wavelet_sigma_l4",
    "wavelet_energy_l5", "wavelet_mean_l5", "wavelet_sigma_l5",
    "wavelet_ratio_12", "wavelet_ratio_34", "wavelet_ratio_45",
    # Topological (38–45)
    "H0_persistence_mean", "H0_persistence_max",
    "H1_persistence_mean", "H1_persistence_max",
    "H0_persistence_entropy", "H1_persistence_entropy",
    "H0_wasserstein_dist", "total_persistence",
    # Graph spectral (46–57)
    "fiedler_value", "spectral_gap", "lambda3", "lambda4",
    "spectral_radius", "graph_energy", "graph_spectral_entropy",
    "betweenness_centrality_mean", "betweenness_centrality_max",
    "clustering_coefficient", "avg_path_length", "graph_diameter",
]

assert len(FEATURE_NAMES) == 58
