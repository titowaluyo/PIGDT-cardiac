"""
config.py
---------
Central configuration for the PIGDT (Physics-Informed Generative Digital Twin)
framework for personalized multi-class ECG-based heart disease detection.

Reference:
    Purboyo TW (2025) Physics-Informed Generative Digital Twin with Graph Neural
    Networks for Personalized Multi-Class ECG-Based Heart Disease Detection.
"""

import os

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(BASE_DIR, "data")
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────
DATASET_CONFIG = {
    "n_signals"       : 1200,          # total synthetic ECG signals
    "n_classes"       : 5,             # Normal, AF, VT, Ischemia, BBB
    "signals_per_class": 240,          # balanced
    "train_ratio"     : 0.80,          # 960 train / 240 test
    "fs"              : 360,           # Hz  (MIT-BIH standard)
    "duration_s"      : 10.0,          # seconds
    "n_samples"       : 3600,          # 360 × 10
    "class_labels"    : {
        0: "Normal Sinus Rhythm",
        1: "Atrial Fibrillation",
        2: "Ventricular Tachycardia",
        3: "Myocardial Ischemia",
        4: "Bundle Branch Block",
    },
    "wfdb_dir"        : os.path.join(DATA_DIR, "synthetic_ecg_wfdb"),
}

# ─────────────────────────────────────────────────────────────────────────────
# PINN-WINDKESSEL
# ─────────────────────────────────────────────────────────────────────────────
PINN_CONFIG = {
    # Architecture
    "n_layers"     : 6,
    "hidden_size"  : 128,
    "activation"   : "siren",          # sinusoidal (SIREN)
    "siren_omega"  : 30.0,             # SIREN first-layer frequency
    # Training
    "n_epochs"     : 25_000,
    "lr"           : 1e-3,
    "lr_schedule"  : "cosine",
    "lambda_pde"   : 0.5,              # physics loss weight λ
    "n_collocation": 5_000,            # N_c interior collocation points
    "t_start"      : 0.0,
    "t_end"        : 60.0,             # simulation horizon [s]
    "batch_size"   : 512,
    # Healthy physiological parameters (Table 1)
    "params_healthy": {
        "Rs"  : 1.00,   # mmHg·s/mL
        "Ca"  : 1.50,   # mL/mmHg
        "Cv"  : 30.0,   # mL/mmHg
        "Emax": 2.50,   # mmHg/mL
        "Emin": 0.10,   # mmHg/mL
        "Vd"  : 50.0,   # mL  dead volume
        "kb"  : 0.50,   # bpm/mmHg  baroreceptor gain
        "kd"  : 0.12,   # s·bpm/mmHg  derivative baro gain
    },
    # Hypertensive disease parameters (Table 1)
    "params_disease": {
        "Rs"  : 1.62,
        "Ca"  : 1.07,
        "Cv"  : 27.4,
        "Emax": 1.93,
        "Emin": 0.14,
        "Vd"  : 53.2,
        "kb"  : 0.37,
        "kd"  : 0.09,
    },
    "Tc"          : 5.0,               # autonomic time constant [s]
    "HR0"         : 70.0,              # baseline HR [bpm]
    "Pset"        : 90.0,              # baroreceptor set-point [mmHg]
    "weights_path": os.path.join(WEIGHTS_DIR, "pinn_weights.pt"),
}

# ─────────────────────────────────────────────────────────────────────────────
# hcDDPM — Hemodynamically-Conditioned DDPM
# ─────────────────────────────────────────────────────────────────────────────
HCDDPM_CONFIG = {
    "T"               : 1000,          # diffusion timesteps
    "beta_schedule"   : "cosine",      # cosine noise schedule
    "gamma"           : 0.8,           # hemodynamic conditioning strength
    "hemo_dim"        : 4,             # dim(h) = [Pa, Vlv, HR, EF]
    "latent_dim"      : 256,
    "unet_channels"   : [64, 128, 256, 512],
    "n_res_blocks"    : 2,
    "attention_heads" : 8,
    "n_epochs"        : 200,
    "lr"              : 2e-4,
    "batch_size"      : 32,
    "ema_decay"       : 0.9999,
    "freq_band_low"   : 0.5,           # Hz  clinically relevant band
    "freq_band_high"  : 40.0,          # Hz
    "weights_path"    : os.path.join(WEIGHTS_DIR, "hcddpm_checkpoint.pt"),
}

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_CONFIG = {
    "n_features"       : 58,
    # Wavelet
    "wavelet_scales"   : [40, 20, 10, 5, 2.5],    # Hz centres → 5 levels
    "fc_crossover"     : 8.0,                      # Hz  Mexican-hat / Morlet blend
    "delta_transition" : 3.0,                      # Hz  transition width
    # TDA
    "embed_dim"        : 3,                        # Takens embedding dimension
    "embed_tau"        : 18,                       # samples (50 ms @ 360 Hz)
    "ripser_max_dim"   : 1,                        # H0, H1
    # Graph spectral
    "n_graph_features" : 12,
    # HRV Welch PSD
    "welch_window"     : 512,
    "welch_overlap"    : 0.5,
    "vlf_band"         : (0.003, 0.04),
    "lf_band"          : (0.04,  0.15),
    "hf_band"          : (0.15,  0.40),
}

# ─────────────────────────────────────────────────────────────────────────────
# GAT CLASSIFIER
# ─────────────────────────────────────────────────────────────────────────────
GAT_CONFIG = {
    "n_features"   : 58,
    "n_classes"    : 5,
    "n_layers"     : 3,
    "hidden_dim"   : 128,
    "n_heads"      : 8,                # multi-head attention  → 1024-dim total
    "dropout"      : 0.4,
    "l2_lambda"    : 5e-4,
    "intra_domain_weight" : 1.0,
    "cross_domain_weight" : 0.3,
    # Pre-training on synthetic data
    "pretrain_epochs"  : 200,
    "pretrain_lr"      : 2e-3,
    "pretrain_lr_sched": "cosine",
    # Fine-tuning on real data
    "finetune_epochs"  : 50,
    "finetune_lr"      : 5e-4,
    "weights_path"     : os.path.join(WEIGHTS_DIR, "gat_init_weights.pt"),
}

# ─────────────────────────────────────────────────────────────────────────────
# MAML META-LEARNING
# ─────────────────────────────────────────────────────────────────────────────
MAML_CONFIG = {
    "inner_lr"    : 0.01,              # α
    "outer_lr"    : 1e-3,
    "n_inner_steps": 5,               # gradient steps per task
    "n_support"   : 10,               # labeled beats per patient
    "n_query"     : 50,               # query samples per task
    "meta_batch"  : 16,               # tasks per outer update
    "meta_epochs" : 100,
}

# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
EVAL_CONFIG = {
    "metrics"       : ["accuracy", "macro_f1", "precision", "recall", "auc"],
    "n_bootstrap"   : 1000,
    "confidence"    : 0.95,
    "mitbih_path"   : os.path.join(DATA_DIR, "mitdb"),
    "ptbxl_path"    : os.path.join(DATA_DIR, "ptb-xl"),
}

# ─────────────────────────────────────────────────────────────────────────────
# CLASS-SPECIFIC ECG PHYSIOLOGICAL PRIORS  (Table from Section 2.4)
# ─────────────────────────────────────────────────────────────────────────────
CLASS_PRIORS = {
    0: {  # Normal Sinus Rhythm
        "hr_range"     : (58, 98),
        "rr_std_max"   : 30.0,         # ms
        "qrs_width_ms" : (60, 100),
        "st_shift_mv"  : (-0.05, 0.05),
    },
    1: {  # Atrial Fibrillation
        "hr_range"      : (88, 165),
        "p_wave_absent" : True,
        "fib_baseline_mv": (0.05, 0.30),
        "rr_irregular"  : True,
    },
    2: {  # Ventricular Tachycardia
        "hr_range"         : (102, 205),
        "qrs_width_factor" : 1.60,     # 160 % broadening
        "av_dissociation"  : True,
        "sv_reduction"     : True,
    },
    3: {  # Myocardial Ischemia
        "st_shift_mv"   : (-0.4, 0.4),
        "t_inversion"   : True,
        "q_wave"        : True,
        "ef_reduced"    : True,
    },
    4: {  # Bundle Branch Block
        "qrs_width_ms_min" : 120,
        "left_right_morph" : True,
        "e_lv_dyssync"     : True,
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
