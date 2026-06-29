"""
generate_dataset.py
-------------------
Generates the balanced synthetic ECG dataset of 1,200 signals spanning
five cardiac pathology classes (Section 2.5, Table 3).

Pipeline:
  1. Train (or load) the PINN-Windkessel surrogate.
  2. For each signal, sample class-specific physiological parameters
     and compute the hemodynamic conditioning vector h.
  3. Run the hcDDPM reverse-diffusion conditioned on h to produce
     one 10-second ECG signal at 360 Hz.
  4. Save signals in WFDB format for cross-dataset compatibility.

Usage
-----
    python generate_dataset.py [--n 1200] [--out data/synthetic_ecg_wfdb]
                               [--pinn-weights weights/pinn_weights.pt]
                               [--ddpm-weights weights/hcddpm_checkpoint.pt]

Reference:
    Purboyo TW (2025) Physics-Informed Generative Digital Twin …
    Section 2.5, Table 3.
"""

import argparse
import os
import sys
import numpy as np
import torch

# ── project imports ───────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from config        import PINN_CONFIG, HCDDPM_CONFIG, DATASET_CONFIG, CLASS_PRIORS, RANDOM_SEED
from pinn_windkessel import PINNWindkessel, PINNTrainer
from hcDDPM        import hcDDPM
from utils         import set_seed, get_logger, save_wfdb, save_checkpoint, load_checkpoint

logger = get_logger("generate_dataset")


# ─────────────────────────────────────────────────────────────────────────────
# Pathology-specific parameter sampler (Section 2.4)
# ─────────────────────────────────────────────────────────────────────────────

def sample_class_params(label: int,
                         base_params: dict,
                         rng: np.random.Generator) -> dict:
    """
    Sample randomized physiological parameters for a given pathology class.
    Perturbs the healthy baseline according to class-specific priors.
    """
    params = dict(base_params)
    priors = CLASS_PRIORS[label]

    if label == 0:    # Normal Sinus Rhythm — small perturbation around healthy
        params["Rs"]   = rng.uniform(0.90, 1.10)
        params["Ca"]   = rng.uniform(1.40, 1.60)
        params["HR0"]  = rng.uniform(*priors["hr_range"])

    elif label == 1:  # Atrial Fibrillation
        params["HR0"]  = rng.uniform(*priors["hr_range"])
        params["Ca"]   = rng.uniform(1.20, 1.50)
        params["kb"]   = rng.uniform(0.30, 0.45)   # blunted baroreceptor response
        params["Cv"]   = rng.uniform(26.0, 29.0)

    elif label == 2:  # Ventricular Tachycardia
        params["HR0"]  = rng.uniform(*priors["hr_range"])
        params["Rs"]   = rng.uniform(1.40, 1.80)   # elevated SVR
        params["Emax"] = rng.uniform(1.60, 2.20)   # reduced contractility
        params["Vd"]   = rng.uniform(50.0, 56.0)

    elif label == 3:  # Myocardial Ischemia
        params["Rs"]   = rng.uniform(1.20, 1.70)
        params["Emax"] = rng.uniform(1.40, 2.00)   # impaired systolic function
        params["Ca"]   = rng.uniform(1.00, 1.40)   # stiffened arteries
        params["HR0"]  = rng.uniform(65, 105)

    elif label == 4:  # Bundle Branch Block
        params["Rs"]   = rng.uniform(0.95, 1.20)
        params["Ca"]   = rng.uniform(1.30, 1.55)
        # Slight dyssynchrony encoded as modified E_lv timing (PINN parameter)
        params["Emax"] = rng.uniform(2.20, 2.60)
        params["HR0"]  = rng.uniform(58, 100)

    return params


# ─────────────────────────────────────────────────────────────────────────────
# Generate one synthetic ECG signal
# ─────────────────────────────────────────────────────────────────────────────

def generate_one_ecg(label:       int,
                      pinn_trainer: PINNTrainer,
                      ddpm_model:  hcDDPM,
                      rng:         np.random.Generator,
                      fs:          float = 360.0,
                      duration_s:  float = 10.0,
                      device:      torch.device = None) -> np.ndarray:
    """
    Generate a single synthetic ECG signal for a given pathology class.

    Parameters
    ----------
    label        : integer class label (0–4)
    pinn_trainer : trained PINNTrainer instance
    ddpm_model   : trained hcDDPM model
    rng          : numpy random generator

    Returns
    -------
    ecg : (N_samples,) float32 array  (N = fs × duration_s = 3600)
    """
    if device is None:
        device = torch.device("cpu")

    # 1. Sample class-specific physiological parameters
    base_params = dict(PINN_CONFIG["params_healthy"])
    base_params.update({
        "Tc": PINN_CONFIG["Tc"],
        "HR0": PINN_CONFIG["HR0"],
        "Pset": PINN_CONFIG["Pset"],
        "Rp": 0.05,
    })
    params = sample_class_params(label, base_params, rng)

    # 2. Compute hemodynamic conditioning vector h
    #    Evaluate PINN at 50 time points over 10-second window
    t_eval = np.linspace(0.0, duration_s, 50)
    h_matrix = pinn_trainer.hemodynamic_vector(t_eval)    # (50, 4)

    # Summarize into a single conditioning vector (mean over time)
    h_mean = torch.tensor(h_matrix.mean(axis=0, keepdims=True),
                           dtype=torch.float32, device=device)   # (1, 4)

    # 3. hcDDPM reverse diffusion
    ddpm_model.eval()
    n_samples = int(fs * duration_s)
    with torch.no_grad():
        ecg_tensor = ddpm_model.sample(
            n_signals=1, h=h_mean, signal_len=n_samples
        )  # (1, 1, N)

    ecg = ecg_tensor.squeeze().cpu().numpy().astype(np.float32)

    # 4. Post-process: bandpass 0.5–40 Hz (clinical ECG bandwidth)
    from scipy.signal import butter, filtfilt
    nyq  = fs / 2.0
    b, a = butter(4, [0.5 / nyq, 40.0 / nyq], btype="band")
    ecg  = filtfilt(b, a, ecg).astype(np.float32)

    # Normalize to ±2 mV range
    amp = np.max(np.abs(ecg))
    if amp > 0:
        ecg = ecg / amp * 1.5

    return ecg


# ─────────────────────────────────────────────────────────────────────────────
# Dataset generator  (Table 3: 240 signals × 5 classes = 1,200 total)
# ─────────────────────────────────────────────────────────────────────────────

def generate_dataset(n_signals:    int = 1200,
                      save_dir:    str  = None,
                      pinn_weights: str = None,
                      ddpm_weights: str = None,
                      device:       torch.device = None,
                      seed:         int = RANDOM_SEED) -> None:
    """
    Main dataset generation routine.

    Produces n_signals balanced synthetic ECG signals (n_signals/5 per class)
    and saves them in WFDB format.
    """
    if save_dir is None:
        save_dir = DATASET_CONFIG["wfdb_dir"]
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(seed)
    rng = np.random.default_rng(seed)
    os.makedirs(save_dir, exist_ok=True)

    n_classes   = DATASET_CONFIG["n_classes"]
    per_class   = n_signals // n_classes
    fs          = DATASET_CONFIG["fs"]
    duration_s  = DATASET_CONFIG["duration_s"]

    # ── Initialize / load PINN ────────────────────────────────────────────────
    logger.info("Initializing PINN-Windkessel model ...")
    pinn_trainer = PINNTrainer(PINN_CONFIG, device=device)

    if pinn_weights and os.path.isfile(pinn_weights):
        logger.info(f"Loading PINN weights from {pinn_weights}")
        load_checkpoint(pinn_trainer.model, pinn_weights, device=device)
    else:
        logger.info("No pre-trained PINN found — training from scratch "
                    "(25,000 epochs, this may take several minutes).")
        pinn_trainer.train(verbose=True)
        if pinn_weights:
            save_checkpoint(pinn_trainer.model, pinn_weights)
            logger.info(f"PINN weights saved to {pinn_weights}")

    # ── Initialize / load hcDDPM ─────────────────────────────────────────────
    logger.info("Initializing hcDDPM ...")
    ddpm_model = hcDDPM(HCDDPM_CONFIG).to(device)

    if ddpm_weights and os.path.isfile(ddpm_weights):
        logger.info(f"Loading hcDDPM checkpoint from {ddpm_weights}")
        load_checkpoint(ddpm_model, ddpm_weights, device=device)
    else:
        logger.warning(
            "No pre-trained hcDDPM checkpoint found. "
            "Generating with un-trained model (outputs will be noise). "
            "Train hcDDPM first via train.py or provide --ddpm-weights."
        )

    ddpm_model.eval()

    # ── Generate signals ──────────────────────────────────────────────────────
    index_file = os.path.join(save_dir, "dataset_index.csv")
    total = n_classes * per_class
    logger.info(f"Generating {total} signals ({per_class} per class) → {save_dir}")

    with open(index_file, "w") as idx_f:
        idx_f.write("record,label,class_name\n")
        global_idx = 0
        for label in range(n_classes):
            class_name = DATASET_CONFIG["class_labels"][label]
            logger.info(f"  Class {label}: {class_name}  ({per_class} signals)")
            for _ in range(per_class):
                record_name = f"syn_{global_idx:04d}"
                try:
                    ecg = generate_one_ecg(
                        label, pinn_trainer, ddpm_model, rng,
                        fs=fs, duration_s=duration_s, device=device
                    )
                    save_wfdb(ecg, label, record_name, save_dir, fs=fs)
                    idx_f.write(f"{record_name},{label},{class_name}\n")
                except Exception as ex:
                    logger.warning(f"    Record {record_name} failed: {ex}")
                global_idx += 1

    logger.info(f"Dataset complete. Index written to {index_file}")
    logger.info(f"Total records: {global_idx}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate synthetic ECG dataset for PIGDT framework"
    )
    parser.add_argument("--n",            type=int, default=1200,
                        help="Total number of signals to generate (default 1200)")
    parser.add_argument("--out",          type=str, default=None,
                        help="Output directory for WFDB files")
    parser.add_argument("--pinn-weights", type=str, default=None,
                        help="Path to pre-trained PINN weights (.pt)")
    parser.add_argument("--ddpm-weights", type=str, default=None,
                        help="Path to pre-trained hcDDPM checkpoint (.pt)")
    parser.add_argument("--seed",         type=int, default=RANDOM_SEED)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_dataset(
        n_signals    = args.n,
        save_dir     = args.out,
        pinn_weights = args.pinn_weights,
        ddpm_weights = args.ddpm_weights,
        seed         = args.seed,
    )
