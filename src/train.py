"""
train.py
--------
Full three-stage PIGDT training pipeline (Section 4.3):

  Stage 1 — PINN pre-training:
    Train PINN-Windkessel surrogate on composite ODE + boundary-condition loss.

  Stage 2 — hcDDPM pre-training:
    Train hemodynamically-conditioned DDPM on existing ECG signals
    (or use already-generated synthetic dataset).

  Stage 3a — GAT synthetic pre-training:
    Pre-train GAT classifier on 960 synthetic PIGDT signals (200 epochs).

  Stage 3b — GAT fine-tuning on real data:
    Fine-tune on MIT-BIH + PTB-XL (80/20 patient-stratified split, 50 epochs).

  Stage 3c — MAML meta-training:
    MAML outer-loop optimization over synthetic patient tasks.

Usage
-----
    python train.py --stage all          # run all stages
    python train.py --stage pinn         # only PINN
    python train.py --stage ddpm         # only hcDDPM
    python train.py --stage gat          # only GAT pre-train
    python train.py --stage finetune     # only real-data fine-tune
    python train.py --stage maml         # only MAML

Reference:
    Purboyo TW (2025) Physics-Informed Generative Digital Twin …
    Sections 4.3, 5.1.
"""

import argparse
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from config            import (PINN_CONFIG, HCDDPM_CONFIG, GAT_CONFIG,
                                MAML_CONFIG, EVAL_CONFIG, DATASET_CONFIG,
                                RANDOM_SEED)
from pinn_windkessel   import PINNTrainer
from hcDDPM            import hcDDPM, hcDDPMTrainer
from feature_extraction import extract_batch
from gat_maml          import GATClassifier, MAMLTrainer, train_gat
from utils             import (set_seed, get_logger, get_device,
                                save_checkpoint, load_checkpoint,
                                stratified_split, save_results)

logger = get_logger("train", log_file=os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "results", "train.log"
))


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1: PINN-Windkessel training
# ─────────────────────────────────────────────────────────────────────────────

def stage_pinn(device: torch.device, force: bool = False) -> PINNTrainer:
    weights_path = PINN_CONFIG["weights_path"]
    trainer = PINNTrainer(PINN_CONFIG, device=device)

    if os.path.isfile(weights_path) and not force:
        logger.info(f"[Stage 1] Loading PINN from {weights_path}")
        load_checkpoint(trainer.model, weights_path, device=device)
    else:
        logger.info("[Stage 1] Training PINN-Windkessel (Algorithm A1) ...")
        # Healthy parameters
        history = trainer.train(phys_params=PINN_CONFIG["params_healthy"])
        save_checkpoint(trainer.model, weights_path,
                        extra={"final_loss": history["loss_total"][-1]})
        logger.info(f"[Stage 1] PINN trained. Final loss: "
                    f"{history['loss_total'][-1]:.6f}")

    return trainer


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2: hcDDPM training
# ─────────────────────────────────────────────────────────────────────────────

def stage_ddpm(pinn_trainer: PINNTrainer,
               device:       torch.device,
               force:        bool = False) -> hcDDPM:
    weights_path = HCDDPM_CONFIG["weights_path"]
    ddpm = hcDDPM(HCDDPM_CONFIG).to(device)

    if os.path.isfile(weights_path) and not force:
        logger.info(f"[Stage 2] Loading hcDDPM from {weights_path}")
        load_checkpoint(ddpm, weights_path, device=device)
        return ddpm

    logger.info("[Stage 2] Training hcDDPM (Algorithm A2) ...")
    trainer_ddpm = hcDDPMTrainer(HCDDPM_CONFIG, device=device)
    n_epochs     = HCDDPM_CONFIG["n_epochs"]
    batch_size   = HCDDPM_CONFIG["batch_size"]

    # Build training dataset using PINN hemodynamic vectors
    # Here we use the synthetic WFDB dataset if available, else generate on-the-fly
    wfdb_dir = DATASET_CONFIG["wfdb_dir"]
    if os.path.isdir(wfdb_dir):
        logger.info(f"[Stage 2] Loading synthetic ECGs from {wfdb_dir}")
        try:
            from utils import load_wfdb
            import glob
            records = sorted(glob.glob(os.path.join(wfdb_dir, "*.hea")))
            signals, labels = [], []
            for rec in records:
                rec_base = rec.replace(".hea", "")
                sig, lab, _ = load_wfdb(rec_base)
                signals.append(sig)
                labels.append(lab)
            signals = np.stack(signals)
            labels  = np.array(labels)
        except Exception as e:
            logger.warning(f"Failed to load WFDB dataset: {e}. Using dummy data.")
            signals = np.random.randn(64, DATASET_CONFIG["n_samples"]).astype(np.float32)
            labels  = np.zeros(64, dtype=np.int64)
    else:
        logger.warning("[Stage 2] No WFDB dataset found. Run generate_dataset.py first.")
        # Fallback: small dummy dataset for structure testing
        signals = np.random.randn(64, DATASET_CONFIG["n_samples"]).astype(np.float32)
        labels  = np.zeros(64, dtype=np.int64)

    # Compute hemodynamic conditioning vectors
    t_eval   = np.linspace(0, DATASET_CONFIG["duration_s"], 50)
    h_matrix = pinn_trainer.hemodynamic_vector(t_eval)         # (50, 4)
    h_mean   = h_matrix.mean(axis=0)                           # (4,)

    X_tensor = torch.tensor(signals[:, None, :], dtype=torch.float32)
    h_tensor = torch.tensor(
        np.tile(h_mean, (len(signals), 1)), dtype=torch.float32
    )
    dataset  = torch.utils.data.TensorDataset(X_tensor, h_tensor)
    loader   = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(1, n_epochs + 1):
        epoch_loss = 0.0
        for x_batch, h_batch in loader:
            loss = trainer_ddpm.train_step(x_batch, h_batch)
            epoch_loss += loss
        if epoch % 50 == 0:
            logger.info(f"  [Stage 2] Epoch {epoch}/{n_epochs} | "
                        f"loss={epoch_loss/len(loader):.5f}")

    save_checkpoint(trainer_ddpm.ema_model, weights_path)
    ddpm.load_state_dict(trainer_ddpm.ema_model.state_dict())
    logger.info(f"[Stage 2] hcDDPM trained and saved to {weights_path}")
    return ddpm


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3a: GAT pre-training on synthetic data
# ─────────────────────────────────────────────────────────────────────────────

def stage_gat_pretrain(device: torch.device,
                        force:  bool = False) -> GATClassifier:
    weights_path = GAT_CONFIG["weights_path"]
    model = GATClassifier(GAT_CONFIG).to(device)

    if os.path.isfile(weights_path) and not force:
        logger.info(f"[Stage 3a] Loading GAT from {weights_path}")
        load_checkpoint(model, weights_path, device=device)
        return model

    wfdb_dir = DATASET_CONFIG["wfdb_dir"]
    if not os.path.isdir(wfdb_dir):
        logger.error("[Stage 3a] Synthetic dataset not found. "
                     "Run generate_dataset.py first.")
        raise FileNotFoundError(wfdb_dir)

    # Load synthetic signals
    try:
        from utils import load_wfdb
        import glob
        records = sorted(glob.glob(os.path.join(wfdb_dir, "*.hea")))
        signals, labels = [], []
        for rec in records:
            rec_base = rec.replace(".hea", "")
            sig, lab, _ = load_wfdb(rec_base)
            signals.append(sig)
            labels.append(lab)
        signals = np.stack(signals)
        labels  = np.array(labels)
    except Exception as e:
        logger.error(f"[Stage 3a] Could not load dataset: {e}")
        raise

    # Feature extraction
    logger.info(f"[Stage 3a] Extracting features from {len(signals)} synthetic signals ...")
    X = extract_batch(signals, fs=DATASET_CONFIG["fs"], verbose=True)
    y = labels

    X_train, X_test, y_train, y_test = stratified_split(X, y, 0.80)

    logger.info(f"[Stage 3a] Pre-training GAT on {len(X_train)} signals ...")
    history = train_gat(
        model, X_train, y_train,
        n_epochs   = GAT_CONFIG["pretrain_epochs"],
        lr         = GAT_CONFIG["pretrain_lr"],
        l2_lambda  = GAT_CONFIG["l2_lambda"],
        device     = device,
        verbose    = True,
    )

    save_checkpoint(model, weights_path,
                    extra={"pretrain_history": history})
    logger.info(f"[Stage 3a] Pre-training complete. "
                f"Final train accuracy: {history['train_acc'][-1]:.4f}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3b: Fine-tune on real MIT-BIH / PTB-XL data
# ─────────────────────────────────────────────────────────────────────────────

def stage_finetune(model:  GATClassifier,
                   device: torch.device) -> GATClassifier:
    """
    Fine-tune pre-trained GAT on real MIT-BIH and PTB-XL recordings.
    Assumes signals are pre-downloaded and available in EVAL_CONFIG paths.
    """
    mitbih_path = EVAL_CONFIG["mitbih_path"]
    ptbxl_path  = EVAL_CONFIG["ptbxl_path"]

    all_signals, all_labels = [], []

    def load_physionet_db(db_path: str, max_records: int = 500) -> tuple:
        """Load ECG records from a PhysioNet database directory."""
        import glob
        signals, labels = [], []
        hea_files = sorted(glob.glob(os.path.join(db_path, "*.hea")))[:max_records]
        for hf in hea_files:
            try:
                import wfdb
                record = wfdb.rdrecord(hf.replace(".hea", ""))
                ann    = wfdb.rdann(hf.replace(".hea", ""), extension="atr")
                sig    = record.p_signal[:, 0].astype(np.float32)
                # Map MIT-BIH annotation symbols to PIGDT labels
                dominant = _map_annotation(ann.symbol)
                if dominant is not None:
                    # Segment into 10-second windows
                    fs   = record.fs
                    wlen = int(10 * fs)
                    for start in range(0, len(sig) - wlen, wlen):
                        segment = sig[start:start + wlen]
                        signals.append(segment)
                        labels.append(dominant)
            except Exception:
                pass
        return np.array(signals, dtype=object), np.array(labels)

    for db_path in [mitbih_path, ptbxl_path]:
        if os.path.isdir(db_path):
            logger.info(f"[Stage 3b] Loading from {db_path}")
            sigs, labs = load_physionet_db(db_path)
            if len(sigs) > 0:
                all_signals.extend(sigs.tolist())
                all_labels.extend(labs.tolist())
        else:
            logger.warning(f"[Stage 3b] Database not found: {db_path}")

    if len(all_signals) == 0:
        logger.warning("[Stage 3b] No real data available. Skipping fine-tuning.")
        return model

    all_labels = np.array(all_labels)
    logger.info(f"[Stage 3b] Extracting features from {len(all_signals)} real signals ...")
    all_feat = extract_batch(
        np.stack([s for s in all_signals]), fs=360.0, verbose=True
    )

    X_tr, X_te, y_tr, y_te = stratified_split(all_feat, all_labels, 0.80)
    logger.info(f"[Stage 3b] Fine-tuning on {len(X_tr)} real signals ...")
    history = train_gat(
        model, X_tr, y_tr,
        n_epochs  = GAT_CONFIG["finetune_epochs"],
        lr        = GAT_CONFIG["finetune_lr"],
        l2_lambda = GAT_CONFIG["l2_lambda"],
        device    = device,
        verbose   = True,
    )
    ft_path = GAT_CONFIG["weights_path"].replace(".pt", "_finetuned.pt")
    save_checkpoint(model, ft_path, extra={"finetune_history": history})
    logger.info(f"[Stage 3b] Fine-tuning complete. Weights saved to {ft_path}")
    return model


def _map_annotation(symbols) -> int | None:
    """Map MIT-BIH beat annotation symbols to PIGDT class labels."""
    from collections import Counter
    counts = Counter(symbols)
    dominant = counts.most_common(1)[0][0]
    mapping = {
        "N": 0, "·": 0, "L": 4, "R": 4,       # Normal, BBB
        "A": 1, "a": 1, "J": 1, "S": 1,        # AF-like (supraventricular)
        "V": 2, "E": 2, "F": 2,                 # VT-like
        "!": 2,                                  # Ventricular flutter
        "/": 3, "f": 1,                          # Ischemia proxy
    }
    return mapping.get(dominant, None)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3c: MAML meta-training
# ─────────────────────────────────────────────────────────────────────────────

def stage_maml(model:  GATClassifier,
               device: torch.device) -> MAMLTrainer:
    """
    MAML meta-training on synthetic patient tasks (Algorithm A3).
    Each task = 10-beat support + 50-beat query from one synthetic patient.
    """
    logger.info("[Stage 3c] MAML meta-training ...")
    maml_trainer = MAMLTrainer(model, MAML_CONFIG, device=device)
    n_epochs     = MAML_CONFIG["meta_epochs"]
    meta_batch   = MAML_CONFIG["meta_batch"]

    # Build synthetic tasks from dataset features
    wfdb_dir = DATASET_CONFIG["wfdb_dir"]
    if not os.path.isdir(wfdb_dir):
        logger.warning("[Stage 3c] Synthetic dataset missing. Skipping MAML.")
        return maml_trainer

    try:
        from utils import load_wfdb
        import glob
        records = sorted(glob.glob(os.path.join(wfdb_dir, "*.hea")))
        signals, labels = [], []
        for rec in records:
            sig, lab, _ = load_wfdb(rec.replace(".hea", ""))
            signals.append(sig)
            labels.append(lab)
        X_all = extract_batch(np.stack(signals), fs=DATASET_CONFIG["fs"], verbose=False)
        y_all = np.array(labels)
    except Exception as e:
        logger.error(f"[Stage 3c] Failed to load features: {e}")
        return maml_trainer

    X_t = torch.tensor(X_all, dtype=torch.float32)
    y_t = torch.tensor(y_all, dtype=torch.long)

    rng = np.random.default_rng(RANDOM_SEED)
    n_support = MAML_CONFIG["n_support"]
    n_query   = MAML_CONFIG["n_query"]

    for epoch in range(1, n_epochs + 1):
        tasks = []
        for _ in range(meta_batch):
            # Sample a random "patient task" — a unique class subset
            cls = int(rng.integers(0, DATASET_CONFIG["n_classes"]))
            idx = np.where(y_all == cls)[0]
            if len(idx) < n_support + n_query:
                continue
            chosen = rng.choice(idx, n_support + n_query, replace=False)
            tasks.append({
                "support_x": X_t[chosen[:n_support]],
                "support_y": y_t[chosen[:n_support]],
                "query_x":   X_t[chosen[n_support:]],
                "query_y":   y_t[chosen[n_support:]],
            })

        if not tasks:
            continue

        loss = maml_trainer.meta_train_step(tasks)
        if epoch % 20 == 0:
            logger.info(f"  [Stage 3c] Meta-epoch {epoch}/{n_epochs} | loss={loss:.5f}")

    maml_path = GAT_CONFIG["weights_path"].replace(".pt", "_maml.pt")
    save_checkpoint(model, maml_path)
    logger.info(f"[Stage 3c] MAML complete. Weights saved to {maml_path}")
    return maml_trainer


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="PIGDT training pipeline")
    parser.add_argument("--stage",  type=str, default="all",
                        choices=["all", "pinn", "ddpm", "gat", "finetune", "maml"],
                        help="Training stage to run")
    parser.add_argument("--force",  action="store_true",
                        help="Re-train even if weights already exist")
    parser.add_argument("--device", type=str, default=None,
                        help="Compute device (cpu / cuda / cuda:0 ...)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    set_seed(RANDOM_SEED)

    device = (torch.device(args.device) if args.device
              else get_device())
    logger.info(f"Using device: {device}")

    run_all     = args.stage == "all"
    pinn_trainer = None
    gat_model    = None

    if run_all or args.stage == "pinn":
        pinn_trainer = stage_pinn(device, force=args.force)

    if run_all or args.stage == "ddpm":
        if pinn_trainer is None:
            pinn_trainer = stage_pinn(device, force=False)
        stage_ddpm(pinn_trainer, device, force=args.force)

    if run_all or args.stage == "gat":
        gat_model = stage_gat_pretrain(device, force=args.force)

    if run_all or args.stage == "finetune":
        if gat_model is None:
            gat_model = stage_gat_pretrain(device, force=False)
        gat_model = stage_finetune(gat_model, device)

    if run_all or args.stage == "maml":
        if gat_model is None:
            gat_model = stage_gat_pretrain(device, force=False)
        stage_maml(gat_model, device)

    logger.info("Training pipeline complete.")
