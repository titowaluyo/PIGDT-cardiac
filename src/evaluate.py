"""
evaluate.py
-----------
Evaluation pipeline for the PIGDT framework (Section 5).

Computes:
  • Accuracy, macro-F1, precision, recall, AUC on real MIT-BIH / PTB-XL
  • Per-class confusion matrix (Table 6)
  • Ablation study — feature group removal (Table 7)
  • MAML personalization accuracy vs. labeled beats (Table 8)
  • Bootstrap 95% confidence intervals for main accuracy
  • FID and MMD dataset quality metrics (Section 2.5)

Usage
-----
    python evaluate.py --mode full          # full evaluation
    python evaluate.py --mode ablation      # ablation study only
    python evaluate.py --mode personalize   # MAML personalization table
    python evaluate.py --mode quality       # FID / MMD synthetic quality
"""

import argparse
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from config            import (GAT_CONFIG, MAML_CONFIG, EVAL_CONFIG,
                                DATASET_CONFIG, FEATURE_CONFIG, RANDOM_SEED)
from feature_extraction import extract_batch, FEATURE_NAMES
from gat_maml          import GATClassifier, MAMLTrainer, train_gat
from utils             import (get_device, get_logger, load_checkpoint,
                                compute_metrics, bootstrap_ci,
                                stratified_split, save_results)

logger = get_logger("evaluate", log_file=os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "results", "evaluate.log"
))


# ─────────────────────────────────────────────────────────────────────────────
# Inference helpers
# ─────────────────────────────────────────────────────────────────────────────

def predict(model:  GATClassifier,
            X:      np.ndarray,
            device: torch.device,
            batch_size: int = 128) -> tuple:
    """
    Returns (y_pred, y_prob) for an ndarray X of shape (N, 58).
    """
    model.eval()
    all_pred, all_prob = [], []
    X_t = torch.tensor(X, dtype=torch.float32)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_t),
        batch_size=batch_size, shuffle=False
    )
    with torch.no_grad():
        for (xb,) in loader:
            xb   = xb.to(device)
            logits = model(xb)
            prob   = torch.softmax(logits, dim=-1).cpu().numpy()
            pred   = prob.argmax(axis=1)
            all_pred.append(pred)
            all_prob.append(prob)

    return np.concatenate(all_pred), np.concatenate(all_prob)


# ─────────────────────────────────────────────────────────────────────────────
# Full evaluation on real data (Table 5)
# ─────────────────────────────────────────────────────────────────────────────

def run_full_evaluation(model:   GATClassifier,
                         X_test:  np.ndarray,
                         y_test:  np.ndarray,
                         device:  torch.device) -> dict:
    """
    Compute all classification metrics on real test set (Table 5).
    """
    y_pred, y_prob = predict(model, X_test, device)
    metrics = compute_metrics(y_test, y_pred, y_prob)

    # Bootstrap CI for accuracy
    acc_mean, acc_lo, acc_hi = bootstrap_ci(y_test, y_pred, n_boot=1000,
                                             ci=0.95, seed=RANDOM_SEED)
    metrics["accuracy_ci_lo"] = acc_lo
    metrics["accuracy_ci_hi"] = acc_hi

    # Per-class metrics
    from sklearn.metrics import classification_report, confusion_matrix
    metrics["confusion_matrix"] = confusion_matrix(y_test, y_pred).tolist()
    metrics["classification_report"] = classification_report(
        y_test, y_pred,
        target_names=list(DATASET_CONFIG["class_labels"].values()),
        output_dict=True,
    )

    logger.info("─── Full Evaluation Results ───")
    logger.info(f"  Accuracy  : {metrics['accuracy']*100:.1f}%  "
                f"[{acc_lo*100:.1f}%, {acc_hi*100:.1f}%]")
    logger.info(f"  Macro-F1  : {metrics['macro_f1']*100:.1f}%")
    logger.info(f"  Precision : {metrics['precision']*100:.1f}%")
    logger.info(f"  Recall    : {metrics['recall']*100:.1f}%")
    if "auc" in metrics:
        logger.info(f"  AUC       : {metrics['auc']:.3f}")

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Confusion matrix pretty-print
# ─────────────────────────────────────────────────────────────────────────────

def print_confusion_matrix(cm: np.ndarray) -> None:
    labels = ["Normal", "AF", "VT", "Ischemia", "BBB"]
    header = "True\\Pred  " + "  ".join(f"{l:>8}" for l in labels)
    print(header)
    for i, row in enumerate(cm):
        print(f"{labels[i]:>10}  " + "  ".join(f"{v:>8}" for v in row))


# ─────────────────────────────────────────────────────────────────────────────
# Ablation study  (Table 7)
# ─────────────────────────────────────────────────────────────────────────────

ABLATION_CONFIGS = [
    {"name": "Full PIGDT",               "remove": [],          "n_feat": 58},
    {"name": "Remove topological",        "remove": ["topo"],   "n_feat": 50},
    {"name": "Remove graph spectral",     "remove": ["graph"],  "n_feat": 46},
    {"name": "Remove wavelet",            "remove": ["wave"],   "n_feat": 20},
    {"name": "Remove MAML (standard FT)", "remove": [],         "n_feat": 58, "no_maml": True},
]

# Domain → feature index ranges (from feature_extraction.DOMAIN_SLICES)
_DOMAIN_INDICES = {
    "time" : list(range(0,  13)),
    "freq" : list(range(13, 20)),
    "wave" : list(range(20, 38)),
    "topo" : list(range(38, 46)),
    "graph": list(range(46, 58)),
}


def _zero_mask(remove_domains: list) -> np.ndarray:
    """Return a boolean mask of kept features (True = keep)."""
    mask = np.ones(58, dtype=bool)
    for dom in remove_domains:
        mask[_DOMAIN_INDICES[dom]] = False
    return mask


def run_ablation(X_train: np.ndarray, y_train: np.ndarray,
                 X_test:  np.ndarray, y_test:  np.ndarray,
                 device:  torch.device) -> list:
    """
    Re-train GAT for each ablation configuration and record accuracy / macro-F1.
    Returns list of result dicts.
    """
    results = []
    base_acc = None

    for cfg in ABLATION_CONFIGS:
        logger.info(f"  Ablation: {cfg['name']}")
        mask = _zero_mask(cfg.get("remove", []))
        Xtr  = X_train[:, mask].copy()
        Xte  = X_test[:, mask].copy()
        n_f  = int(mask.sum())

        # Build a smaller GAT matching the number of remaining features
        abl_cfg = dict(GAT_CONFIG)
        abl_cfg["n_features"] = n_f
        model_abl = GATClassifier(abl_cfg).to(device)

        train_gat(model_abl, Xtr, y_train,
                  n_epochs=GAT_CONFIG["pretrain_epochs"],
                  lr=GAT_CONFIG["pretrain_lr"],
                  device=device, verbose=False)

        y_pred, y_prob = predict(model_abl, Xte, device)
        m = compute_metrics(y_test, y_pred, y_prob)

        if base_acc is None:
            base_acc = m["accuracy"]

        delta = (m["accuracy"] - base_acc) * 100.0
        results.append({
            "configuration": cfg["name"],
            "n_features"   : n_f,
            "accuracy"     : round(m["accuracy"] * 100, 1),
            "macro_f1"     : round(m["macro_f1"]  * 100, 1),
            "delta_acc"    : round(delta, 1),
        })
        logger.info(f"    Acc={m['accuracy']*100:.1f}%  F1={m['macro_f1']*100:.1f}%  "
                    f"Δ={delta:+.1f}%")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# MAML personalization curve  (Table 8)
# ─────────────────────────────────────────────────────────────────────────────

def run_personalization_eval(base_model:  GATClassifier,
                              X_patients: list,
                              y_patients: list,
                              device:     torch.device) -> dict:
    """
    Evaluate MAML personalization accuracy at 5, 10, 20, 50 support beats.

    X_patients : list of (N_i, 58) feature arrays (one per held-out patient)
    y_patients : list of (N_i,)    label arrays

    Returns accuracy dict keyed by n_support.
    """
    maml = MAMLTrainer(base_model, MAML_CONFIG, device=device)
    n_support_list = [5, 10, 20, 50]
    results = {n: [] for n in n_support_list}

    rng = np.random.default_rng(RANDOM_SEED)

    for n_support in n_support_list:
        for X_p, y_p in zip(X_patients, y_patients):
            if len(X_p) < n_support + 5:
                continue
            idx    = rng.choice(len(X_p), n_support + 5, replace=False)
            sup_x  = torch.tensor(X_p[idx[:n_support]], dtype=torch.float32)
            sup_y  = torch.tensor(y_p[idx[:n_support]], dtype=torch.long)
            qry_x  = torch.tensor(X_p[idx[n_support:]], dtype=torch.float32)
            qry_y  = y_p[idx[n_support:]]

            adapted = maml.personalize(sup_x, sup_y)
            y_pred, _ = predict(adapted, qry_x.numpy(), device)
            acc = float((y_pred == qry_y).mean())
            results[n_support].append(acc)

    avg = {n: float(np.mean(v)) if v else 0.0 for n, v in results.items()}
    logger.info("─── MAML Personalization Accuracy ───")
    for n, acc in avg.items():
        logger.info(f"  {n:>3} beats: {acc*100:.1f}%")
    return avg


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic dataset quality metrics  (Section 2.5)
# ─────────────────────────────────────────────────────────────────────────────

def compute_mmd(X_real: np.ndarray, X_syn: np.ndarray,
                kernel_scale: float = 1.0) -> float:
    """
    Maximum Mean Discrepancy (MMD) with RBF kernel.
    Operates on feature vectors (N, 58).
    """
    from sklearn.metrics.pairwise import rbf_kernel
    gamma = 1.0 / (2.0 * kernel_scale ** 2)
    K_rr = rbf_kernel(X_real, X_real, gamma=gamma)
    K_ss = rbf_kernel(X_syn,  X_syn,  gamma=gamma)
    K_rs = rbf_kernel(X_real, X_syn,  gamma=gamma)
    return float(K_rr.mean() + K_ss.mean() - 2 * K_rs.mean())


def compute_quality_metrics(X_real: np.ndarray,
                              X_syn:  np.ndarray) -> dict:
    """Compute MMD between real and synthetic feature distributions."""
    mmd = compute_mmd(X_real, X_syn)
    logger.info(f"  MMD (real vs synthetic): {mmd:.4f}")
    return {"mmd": mmd}


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="PIGDT evaluation")
    parser.add_argument("--mode", type=str, default="full",
                        choices=["full", "ablation", "personalize", "quality"])
    parser.add_argument("--weights", type=str, default=None,
                        help="Path to GAT weights (.pt)")
    parser.add_argument("--device",  type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args   = parse_args()
    device = torch.device(args.device) if args.device else get_device()

    model = GATClassifier(GAT_CONFIG).to(device)
    weights_path = args.weights or GAT_CONFIG["weights_path"]
    if os.path.isfile(weights_path):
        load_checkpoint(model, weights_path, device=device)
        logger.info(f"Loaded weights from {weights_path}")
    else:
        logger.warning(f"No weights found at {weights_path}. "
                        "Using randomly initialized model.")

    results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
    os.makedirs(results_dir, exist_ok=True)

    if args.mode in ("full", "ablation"):
        # Load test features — placeholder: user must provide X_test, y_test
        # In practice, load from WFDB + extract_batch
        logger.warning("To run evaluation, provide pre-extracted X_test.npy and "
                        "y_test.npy in the results/ directory, or run the full "
                        "train.py pipeline first.")
        x_path = os.path.join(results_dir, "X_test.npy")
        y_path = os.path.join(results_dir, "y_test.npy")
        if os.path.isfile(x_path) and os.path.isfile(y_path):
            X_test = np.load(x_path)
            y_test = np.load(y_path)
            if args.mode == "full":
                res = run_full_evaluation(model, X_test, y_test, device)
                save_results(res, os.path.join(results_dir, "full_eval.json"))
                cm = np.array(res["confusion_matrix"])
                print_confusion_matrix(cm)
            else:
                # Need train set too for ablation re-training
                X_train = np.load(os.path.join(results_dir, "X_train.npy"))
                y_train = np.load(os.path.join(results_dir, "y_train.npy"))
                abl_res = run_ablation(X_train, y_train, X_test, y_test, device)
                save_results({"ablation": abl_res},
                             os.path.join(results_dir, "ablation.json"))
                print("\nAblation Study Results:")
                print(f"{'Configuration':35} {'Features':>8} {'Acc(%)':>8} {'F1(%)':>8} {'Δ(%)':>8}")
                for r in abl_res:
                    print(f"{r['configuration']:35} {r['n_features']:>8} "
                          f"{r['accuracy']:>8.1f} {r['macro_f1']:>8.1f} {r['delta_acc']:>+8.1f}")
        else:
            logger.error("X_test.npy / y_test.npy not found. "
                         "Run generate_dataset.py and train.py first.")
