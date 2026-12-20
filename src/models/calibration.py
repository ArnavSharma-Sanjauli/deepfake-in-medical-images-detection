"""
calibration.py - temperature scaling of the classifier on VALIDATION logits (Phase 3).

WHY CALIBRATION:
  A neural network often says "99% fake" when it is really only ~80% sure.
  Temperature scaling fixes this with ONE number T > 0:
        calibrated probability = sigmoid(logit / T)
  * T > 1 softens over-confident predictions (the usual case)
  * T = 1 leaves the model unchanged
  * T < 1 sharpens under-confident predictions
  T is fitted by minimising the negative log-likelihood (NLL) on the
  VALIDATION split only (the held-out test split is never used in Phase 3).

WHAT IT REPORTS:
  NLL, Brier score and ECE (expected calibration error) BEFORE and AFTER
  calibration, plus a reliability diagram. If fitting cannot improve on T = 1
  (within floating-point noise) we keep T = 1.0, so calibration never makes
  the validation NLL worse.

WHAT IT WRITES (normal run; --smoke uses outputs/smoke/...):
  outputs/models/temperature.json          (T + before/after metrics)
  outputs/figures/reliability_diagram.png  (before vs after)
  Both files are also mirrored to Drive when paths.drive_outputs is set.

HOW TO RUN:
  python src/models/calibration.py            # after train_classifier.py
  python src/models/calibration.py --smoke    # quick local check on smoke outputs

Preliminary screening research only - not a medical diagnostic tool.
"""

import argparse
import sys
from pathlib import Path

# Make "from src... import ..." work when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.models.classifier import collect_logits, load_trained_classifier
from src.models.training_utils import (
    build_val_loader,
    get_device,
    get_output_dirs,
    save_json,
    sync_to_drive,
)
from src.utils.config import load_config

# Safe range for the fitted temperature T (T = 1 means "no change").
# 0.05 = very sharp, 100 = very soft; the bounds stop a tiny validation set
# from pushing T to 0 or infinity.
TEMPERATURE_MIN = 0.05
TEMPERATURE_MAX = 100.0


def sigmoid(x):
    """Numerically stable sigmoid: 1 / (1 + exp(-x))."""
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


def nll_from_probs(probs, labels, eps: float = 1e-12) -> float:
    """Mean negative log-likelihood = binary cross-entropy of probabilities."""
    probs = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    labels = np.asarray(labels, dtype=np.float64)
    return float(-np.mean(labels * np.log(probs) + (1.0 - labels) * np.log(1.0 - probs)))


def brier_score(probs, labels) -> float:
    """Brier score = mean squared error between probability and true label (lower is better)."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    return float(np.mean((probs - labels) ** 2))


def reliability_bins(probs, labels, n_bins: int = 15) -> list:
    """Split [0, 1] into equal-width confidence bins and measure accuracy per bin."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bins = []
    for i in range(int(n_bins)):
        low, high = float(edges[i]), float(edges[i + 1])
        # Last bin is closed on the right so probability 1.0 is included.
        if i == n_bins - 1:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        count = int(mask.sum())
        bins.append({
            "low": round(low, 4),
            "high": round(high, 4),
            "count": count,
            "confidence": float(probs[mask].mean()) if count else None,
            "accuracy": float(labels[mask].mean()) if count else None,
        })
    return bins


def expected_calibration_error(probs, labels, n_bins: int = 15) -> float:
    """ECE = weighted average |accuracy - confidence| over confidence bins (0 = perfect)."""
    probs = np.asarray(probs, dtype=np.float64)
    n = len(probs)
    if n == 0:
        return float("nan")
    ece = 0.0
    for b in reliability_bins(probs, labels, n_bins=n_bins):
        if b["count"] > 0:
            ece += (b["count"] / n) * abs(b["accuracy"] - b["confidence"])
    return float(ece)


def max_calibration_error(probs, labels, n_bins: int = 15) -> float:
    """MCE = largest |accuracy - confidence| among bins that contain samples."""
    worst = 0.0
    for b in reliability_bins(probs, labels, n_bins=n_bins):
        if b["count"] > 0:
            worst = max(worst, abs(b["accuracy"] - b["confidence"]))
    return float(worst)


def apply_temperature(logits, temperature: float):
    """Calibrated fake-probabilities: sigmoid(logits / T)."""
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    return sigmoid(np.asarray(logits, dtype=np.float64) / float(temperature))


def fit_temperature(logits, labels, max_iter: int = 100) -> float:
    """Fit ONE temperature T on validation logits by minimising NLL (LBFGS).

    We optimise log(T) instead of T so that T can never become negative.
    LBFGS always sees the T = 1 starting point, and at the end we explicitly
    compare the NLL at the fitted T with the NLL at T = 1: if the fit did not
    improve (or produced a non-finite value) we return 1.0. Therefore
    calibration can never increase the validation NLL.

    T is also kept inside [TEMPERATURE_MIN, TEMPERATURE_MAX] = [0.05, 100].
    Without a bound, a tiny or unlucky validation set can push T to an extreme
    value (e.g. T -> infinity makes every probability 0.5, i.e. it throws the
    classifier away). Inside this range T can still soften or sharpen the
    probabilities strongly, but stays a usable model.
    """
    logits_t = torch.as_tensor(logits, dtype=torch.float32).reshape(-1)
    labels_t = torch.as_tensor(labels, dtype=torch.float32).reshape(-1)
    if logits_t.numel() == 0:
        return 1.0
    loss_fn = torch.nn.BCEWithLogitsLoss()

    log_t = torch.zeros(1, dtype=torch.float32, requires_grad=True)  # start at T = exp(0) = 1
    optimiser = torch.optim.LBFGS([log_t], lr=0.1, max_iter=int(max_iter),
                                  tolerance_grad=1e-9, tolerance_change=1e-12,
                                  line_search_fn="strong_wolfe")

    def closure():
        optimiser.zero_grad()
        loss = loss_fn(logits_t / torch.exp(log_t), labels_t)
        loss.backward()
        return loss

    try:
        optimiser.step(closure)
        fitted = float(torch.exp(log_t.detach()).item())
    except Exception as exc:  # extremely defensive: never fail calibration because of the optimiser
        print(f"  [calibration] optimiser warning: {exc}; keeping T = 1.0")
        fitted = 1.0
    if np.isfinite(fitted):
        fitted = float(np.clip(fitted, TEMPERATURE_MIN, TEMPERATURE_MAX))

    before = float(loss_fn(logits_t, labels_t).item())
    after = float(loss_fn(logits_t / fitted, labels_t).item()) if np.isfinite(fitted) and fitted > 0 else float("inf")
    if not np.isfinite(fitted) or fitted <= 0 or not np.isfinite(after) or after > before:
        return 1.0
    return fitted


def calibration_metrics(logits, labels, temperature: float, n_bins: int = 15) -> dict:
    """NLL, Brier, ECE and MCE of sigmoid(logits / temperature)."""
    probs = apply_temperature(logits, temperature)
    return {
        "nll": nll_from_probs(probs, labels),
        "brier": brier_score(probs, labels),
        "ece": expected_calibration_error(probs, labels, n_bins=n_bins),
        "mce": max_calibration_error(probs, labels, n_bins=n_bins),
    }


def plot_reliability_diagram(probs_before, probs_after, labels, n_bins: int, temperature: float,
                             metrics_before: dict, metrics_after: dict, out_path: Path,
                             cfg: dict, smoke: bool = False) -> None:
    """Reliability diagram: confidence (x) vs accuracy (y) before and after calibration.

    A perfectly calibrated model lies on the diagonal y = x.
    """
    fig, ax = plt.subplots(figsize=(6.4, 5.6), layout="constrained")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="perfect calibration")
    for probs, metrics, color, marker, name in (
        (probs_before, metrics_before, "#2b6cb0", "o", "before (T = 1)"),
        (probs_after, metrics_after, "#c53030", "s", f"after (T = {temperature:.3f})"),
    ):
        bins = reliability_bins(probs, labels, n_bins=n_bins)
        xs = [b["confidence"] for b in bins if b["count"] > 0]
        ys = [b["accuracy"] for b in bins if b["count"] > 0]
        label = (f"{name}: ECE={metrics['ece']:.3f}, NLL={metrics['nll']:.3f}, "
                 f"Brier={metrics['brier']:.3f}")
        ax.plot(xs, ys, marker=marker, color=color, linewidth=1.6, markersize=5, label=label)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Predicted probability of fake (confidence)")
    ax.set_ylabel("Observed fraction of fakes (accuracy)")
    ax.set_title("Reliability diagram on validation (temperature scaling)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    sync_to_drive(cfg, out_path, smoke)


def run_calibration(cfg: dict, smoke: bool = False) -> dict:
    """Fit T on validation logits, save temperature.json + reliability diagram."""
    device = get_device(smoke=smoke)
    dirs = get_output_dirs(cfg, smoke=smoke)
    cal_cfg = cfg.get("calibration", {})
    n_bins = int(cal_cfg.get("n_bins", 15))
    max_iter = int(cal_cfg.get("max_iter", 100))

    best_path = dirs["models"] / "classifier_best.pt"
    model, checkpoint = load_trained_classifier(cfg, best_path, device, smoke=smoke)
    val_loader = build_val_loader(cfg, smoke=smoke)
    labels, logits, _ids = collect_logits(model, val_loader, device)
    print("=" * 78)
    print(f"Calibration (temperature scaling)  |  smoke={smoke}  device={device}")
    print(f"  classifier : {best_path.name} (epoch {checkpoint.get('epoch')}, "
          f"val AUROC {checkpoint.get('best_auroc', float('nan')):.4f})")
    print(f"  fitted on  : VALIDATION split, n = {len(labels):,} "
          f"({int((labels == 0).sum()):,} real, {int((labels == 1).sum()):,} fake)")

    temperature = fit_temperature(logits, labels, max_iter=max_iter)
    metrics_before = calibration_metrics(logits, labels, 1.0, n_bins=n_bins)
    metrics_after = calibration_metrics(logits, labels, temperature, n_bins=n_bins)
    probs_before = apply_temperature(logits, 1.0)
    probs_after = apply_temperature(logits, temperature)

    payload = {
        "temperature": float(temperature),
        "temperature_bounds": [TEMPERATURE_MIN, TEMPERATURE_MAX],
        "method": "temperature scaling: p = sigmoid(logit / T); single T fitted by minimising NLL with LBFGS",
        "fitted_on": "validation split (data/splits/val.csv)" + (" - smoke subset" if smoke else ""),
        "n_samples": int(len(labels)),
        "n_real": int((labels == 0).sum()),
        "n_fake": int((labels == 1).sum()),
        "checkpoint": best_path.name,
        "checkpoint_epoch": int(checkpoint.get("epoch", 0)),
        "n_bins": n_bins,
        "before": metrics_before,
        "after": metrics_after,
        "smoke": bool(smoke),
        "note": "Fitted and evaluated on the validation split. The test split is not used in Phase 3.",
    }
    temp_path = save_json(dirs["models"] / "temperature.json", payload)
    sync_to_drive(cfg, temp_path, smoke)

    plot_reliability_diagram(probs_before, probs_after, labels, n_bins, temperature,
                             metrics_before, metrics_after,
                             dirs["figures"] / "reliability_diagram.png", cfg, smoke=smoke)

    print(f"  fitted temperature T = {temperature:.6f}")
    print(f"  {'metric':<7} {'before (T=1)':>14} {'after (T=' + f'{temperature:.3f})':>18}")
    for key in ("nll", "brier", "ece"):
        print(f"  {key:<7} {metrics_before[key]:>14.5f} {metrics_after[key]:>18.5f}")
    print(f"  saved: {temp_path}")
    print(f"  saved: {dirs['figures'] / 'reliability_diagram.png'}")
    return payload


def main():
    parser = argparse.ArgumentParser(description="Fit temperature scaling on validation logits (Phase 3).")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: project config).")
    parser.add_argument("--smoke", action="store_true", help="Use the smoke-test checkpoint and val subset.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_calibration(cfg, smoke=args.smoke)


if __name__ == "__main__":
    main()
