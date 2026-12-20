"""
abstain.py - calibrated "Real / Fake / Inconclusive" rule for MediScan-RAG (Phase 3).

THE RULE (on the calibrated probability p of "fake"):
        p >= hi  ->  "Fake"
        p <= lo  ->  "Real"
        otherwise -> "Inconclusive"   (the model abstains instead of guessing)
  with 0 <= lo < hi <= 1 taken from the calibrated VALIDATION probabilities.

HOW lo AND hi ARE CHOSEN:
  We search every (lo, hi) pair built from the validation probabilities (plus
  the extremes 0 and 1) and keep the pair that gives the WIDEST coverage
  (fraction of validation images that are NOT "Inconclusive") such that the
  accuracy on the non-abstained predictions is at least the target
  (config: abstention.target_selective_accuracy = 0.95). Ties are broken by
  higher selective accuracy, then by more symmetric thresholds (lo + hi ~ 1).

WHAT IT WRITES (normal run; --smoke uses outputs/smoke/...):
  outputs/models/abstain_thresholds.json
  outputs/figures/coverage_accuracy.png   (coverage vs selective accuracy)

FUNCTION FOR LATER PHASES (API / UI / RAG):
  predict_with_abstain(logits) -> (labels, calibrated_probs, statuses)
      labels   : int array, 0 = Real, 1 = Fake (the model's best guess)
      probs    : calibrated P(fake) = sigmoid(logit / T)
      statuses : str array with ONLY "Real", "Fake" or "Inconclusive"
  If temperature / lo / hi are not passed, they are loaded from the saved
  temperature.json and abstain_thresholds.json files.

HOW TO RUN:
  python src/models/calibration.py            # creates temperature.json first
  python src/models/abstain.py                # uses the validation split only
  python src/models/abstain.py --smoke        # quick local check on smoke outputs

Preliminary screening research only - not a medical diagnostic tool.
"""

import argparse
import json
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

from src.models.calibration import apply_temperature, sigmoid
from src.models.classifier import collect_logits, load_trained_classifier
from src.models.training_utils import (
    build_val_loader,
    get_device,
    get_output_dirs,
    restore_from_drive,
    save_json,
    sync_to_drive,
)
from src.utils.config import get_path, load_config, resolve_path

# The only three statuses the abstain rule may ever return.
STATUS_REAL = "Real"
STATUS_FAKE = "Fake"
STATUS_INCONCLUSIVE = "Inconclusive"
ALLOWED_STATUSES = (STATUS_REAL, STATUS_FAKE, STATUS_INCONCLUSIVE)


def pick_abstain_thresholds(probs, labels, target_accuracy: float = 0.95) -> dict:
    """Search (lo, hi) pairs and return the widest-coverage pair meeting the target.

    Candidates:
      lo in {0.0} union {validation probabilities < 0.5}
      hi in {1.0} union {validation probabilities > 0.5}
    For every pair we count how many validation images are accepted
    (p <= lo or p >= hi) and how many of those are correct
    (p <= lo and real, or p >= hi and fake).

    Returns a dict with lo, hi, coverage, selective_accuracy, accepted,
    correct_accepted, n_total, target_accuracy, target_met.
    """
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=int).reshape(-1)
    if len(probs) == 0:
        raise ValueError("pick_abstain_thresholds needs at least one validation probability")
    if len(probs) != len(labels):
        raise ValueError("probs and labels must have the same length")

    unique_probs = np.unique(probs)
    # Thresholds below 0.5 can only produce "Real"; above 0.5 only "Fake".
    lo_candidates = np.array(sorted({0.0, *[float(v) for v in unique_probs if v < 0.5]}))
    hi_candidates = np.array(sorted({1.0, *[float(v) for v in unique_probs if v > 0.5]}))

    # For each lo: how many are accepted as Real, and how many of those are truly real.
    n_lo = np.zeros(len(lo_candidates), dtype=int)   # accepted (real side)
    c_lo = np.zeros(len(lo_candidates), dtype=int)   # correct (real side)
    for i, lo in enumerate(lo_candidates):
        mask = probs <= lo
        n_lo[i] = int(mask.sum())
        c_lo[i] = int((mask & (labels == 0)).sum())

    # For each hi: how many are accepted as Fake, and how many of those are truly fake.
    n_hi = np.zeros(len(hi_candidates), dtype=int)
    c_hi = np.zeros(len(hi_candidates), dtype=int)
    for j, hi in enumerate(hi_candidates):
        mask = probs >= hi
        n_hi[j] = int(mask.sum())
        c_hi[j] = int((mask & (labels == 1)).sum())

    # Combine every lo with every hi (small 2-D table, e.g. 500 x 500 at most).
    accepted = n_lo[:, None] + n_hi[None, :]                 # accepted = non-abstained
    correct = c_lo[:, None] + c_hi[None, :]                  # accepted AND right
    selective_accuracy = correct / np.maximum(accepted, 1)
    coverage = accepted / float(len(probs))

    feasible = (accepted > 0) & (selective_accuracy >= float(target_accuracy) - 1e-12)
    target_met = bool(feasible.any())
    if target_met:
        # 1) widest coverage, 2) highest selective accuracy, 3) most symmetric lo/hi
        #    (lo + hi close to 1, i.e. equal margins around 0.5), 4) smaller lo.
        best = None
        lo_grid = np.broadcast_to(lo_candidates[:, None], accepted.shape)
        hi_grid = np.broadcast_to(hi_candidates[None, :], accepted.shape)
        for i, j in zip(*np.nonzero(feasible)):
            key = (round(float(coverage[i, j]), 12), round(float(selective_accuracy[i, j]), 12),
                   -round(abs(float(lo_grid[i, j]) + float(hi_grid[i, j]) - 1.0), 12),
                   -float(lo_candidates[i]))
            if best is None or key > best[0]:
                best = (key, int(i), int(j))
    else:
        # No pair reaches the target (only possible on tiny/degenerate data):
        # fall back to the pair with the best selective accuracy, then coverage.
        best = None
        for i, j in zip(*np.nonzero(accepted > 0)):
            key = (round(float(selective_accuracy[i, j]), 12), round(float(coverage[i, j]), 12),
                   -round(abs(float(lo_candidates[i]) + float(hi_candidates[j]) - 1.0), 12),
                   -float(lo_candidates[i]))
            if best is None or key > best[0]:
                best = (key, int(i), int(j))

    _, i_best, j_best = best
    return {
        "lo": float(lo_candidates[i_best]),
        "hi": float(hi_candidates[j_best]),
        "coverage": float(coverage[i_best, j_best]),
        "selective_accuracy": float(selective_accuracy[i_best, j_best]),
        "accepted": int(accepted[i_best, j_best]),
        "correct_accepted": int(correct[i_best, j_best]),
        "n_total": int(len(probs)),
        "target_accuracy": float(target_accuracy),
        "target_met": target_met,
    }


def _load_saved_calibration(models_dir: Path, smoke: bool) -> tuple:
    """Read (temperature, lo, hi) from the JSON files saved by calibration/abstain."""
    temp_path = models_dir / "temperature.json"
    thr_path = models_dir / "abstain_thresholds.json"
    if not temp_path.is_file():
        raise FileNotFoundError(f"{temp_path} not found. Run 'python src/models/calibration.py' first.")
    if not thr_path.is_file():
        raise FileNotFoundError(f"{thr_path} not found. Run 'python src/models/abstain.py' first.")
    temperature = float(json.loads(temp_path.read_text(encoding="utf-8"))["temperature"])
    thresholds = json.loads(thr_path.read_text(encoding="utf-8"))
    return temperature, float(thresholds["lo"]), float(thresholds["hi"])


def predict_with_abstain(logits, temperature=None, lo=None, hi=None,
                         smoke: bool = False, models_dir=None, cfg: dict = None):
    """Apply the calibrated abstain rule to raw classifier logits.

    Parameters
    ----------
    logits      : raw model outputs (scalar, list, numpy array or torch tensor).
    temperature : temperature T from calibration. If any of temperature / lo / hi
                  is None, the missing values are read from the saved JSON files
                  (temperature.json, abstain_thresholds.json).
    lo, hi      : Real/Fake thresholds. Must satisfy 0 <= lo < hi <= 1.
    smoke       : read the JSON files from outputs/smoke/models instead of outputs/models.
    models_dir  : optional explicit folder containing the JSON files (overrides cfg/smoke).
    cfg         : optional config dict (loaded from config.yaml when needed).

    Returns
    -------
    (labels, probs, statuses) as numpy arrays with the same shape as the input:
      labels   : int 0 (Real) or 1 (Fake) - the model's best guess for every item
      probs    : calibrated P(fake) = sigmoid(logit / T)
      statuses : "Real" if p <= lo, "Fake" if p >= hi, else "Inconclusive"
    """
    # Convert torch tensors / lists / scalars to a float64 numpy array.
    if hasattr(logits, "detach"):
        logits = logits.detach().cpu().numpy()
    logits = np.asarray(logits, dtype=np.float64)

    if temperature is None or lo is None or hi is None:
        if models_dir is None:
            if cfg is None:
                cfg = load_config()
            if smoke:
                root = resolve_path(cfg, cfg["paths"].get("smoke_dir", "outputs/smoke"))
                models_dir = root / "models"
            else:
                models_dir = get_path(cfg, "paths.models")
        saved_temperature, saved_lo, saved_hi = _load_saved_calibration(Path(models_dir), smoke)
        if temperature is None:
            temperature = saved_temperature
        if lo is None:
            lo = saved_lo
        if hi is None:
            hi = saved_hi

    temperature, lo, hi = float(temperature), float(lo), float(hi)
    if not (temperature > 0):
        raise ValueError(f"temperature must be positive, got {temperature}")
    if not (0.0 <= lo < hi <= 1.0):
        raise ValueError(f"Thresholds must satisfy 0 <= lo < hi <= 1, got lo={lo}, hi={hi}")

    # Work on a flat copy and restore the original shape at the end (scalars stay scalars).
    original_shape = logits.shape
    flat_logits = logits.reshape(-1)

    probs = apply_temperature(flat_logits, temperature)  # sigmoid(logit / T)
    labels = (probs >= 0.5).astype(int)                  # best guess: 0 Real, 1 Fake

    statuses = np.full(probs.shape, STATUS_INCONCLUSIVE, dtype=object)
    statuses[probs <= lo] = STATUS_REAL                  # confident it is real
    statuses[probs >= hi] = STATUS_FAKE                  # confident it is fake
    # (lo < hi guarantees the two conditions can never overlap.)
    return (labels.reshape(original_shape), probs.reshape(original_shape),
            statuses.reshape(original_shape))


def coverage_curve(probs, labels, n_points: int = 101) -> tuple:
    """Sweep a symmetric confidence margin tau in [0, 0.5] for the risk-coverage plot.

    At margin tau an image is accepted when p <= tau (Real) or p >= 1 - tau (Fake).
    Returns (coverage_list, selective_accuracy_list).
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    coverages, accuracies = [], []
    for tau in np.linspace(0.0, 0.5, int(n_points)):
        accepted = (probs <= tau) | (probs >= 1.0 - tau)
        n_acc = int(accepted.sum())
        # Best guess for an accepted image: p >= 0.5 -> fake (1), else real (0).
        pred = (probs[accepted] >= 0.5).astype(int)
        correct = int((pred == labels[accepted]).sum()) if n_acc > 0 else 0
        coverages.append(n_acc / float(len(probs)))
        accuracies.append(correct / n_acc if n_acc > 0 else float("nan"))
    return coverages, accuracies


def plot_coverage_accuracy(probs, labels, result: dict, target: float, out_path: Path,
                           cfg: dict, smoke: bool = False) -> None:
    """Plot coverage (x) against accuracy on the non-abstained predictions (y)."""
    coverages, accuracies = coverage_curve(probs, labels)
    fig, ax = plt.subplots(figsize=(6.6, 4.6), layout="constrained")
    ax.plot(coverages, accuracies, color="#2b6cb0", marker=".", linewidth=1.5,
            label="symmetric abstain margin sweep")
    ax.axhline(target, color="#c53030", linestyle="--", linewidth=1.2,
               label=f"target selective accuracy = {target:.2f}")
    ax.scatter([result["coverage"]], [result["selective_accuracy"]], color="#c53030", s=90,
               marker="*", zorder=5,
               label=(f"chosen lo={result['lo']:.3f}, hi={result['hi']:.3f}\n"
                      f"coverage={result['coverage'] * 100:.1f}%, "
                      f"selective acc={result['selective_accuracy'] * 100:.1f}%"))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(max(0.0, min(0.9, np.nanmin(accuracies) - 0.03) if np.isfinite(accuracies).any() else 0.0),
                1.02)
    ax.set_xlabel("Coverage (fraction of validation images that are not Inconclusive)")
    ax.set_ylabel("Accuracy on non-abstained predictions")
    ax.set_title("Coverage vs selective accuracy (calibrated validation split)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    sync_to_drive(cfg, out_path, smoke)


def run_abstain(cfg: dict, smoke: bool = False) -> dict:
    """Choose lo/hi on calibrated validation probabilities and save thresholds + plot."""
    device = get_device(smoke=smoke)
    dirs = get_output_dirs(cfg, smoke=smoke)
    target = float(cfg.get("abstention", {}).get("target_selective_accuracy", 0.95))

    temp_path = dirs["models"] / "temperature.json"
    restore_from_drive(cfg, temp_path, smoke)   # bring it back after a Colab disconnect
    if not temp_path.is_file():
        raise FileNotFoundError(
            f"{temp_path} not found. Run 'python src/models/calibration.py"
            + (" --smoke" if smoke else "") + "' first."
        )
    temperature = float(json.loads(temp_path.read_text(encoding="utf-8"))["temperature"])

    best_path = dirs["models"] / "classifier_best.pt"
    model, checkpoint = load_trained_classifier(cfg, best_path, device, smoke=smoke)
    val_loader = build_val_loader(cfg, smoke=smoke)
    labels, logits, _ids = collect_logits(model, val_loader, device)
    probs = apply_temperature(logits, temperature)

    result = pick_abstain_thresholds(probs, labels, target_accuracy=target)

    # Use the public function to describe the final rule (consistency check).
    pred_labels, cal_probs, statuses = predict_with_abstain(
        logits, temperature=temperature, lo=result["lo"], hi=result["hi"]
    )
    assert np.allclose(cal_probs, probs)
    assert set(statuses.tolist()).issubset(set(ALLOWED_STATUSES))
    accepted = statuses != STATUS_INCONCLUSIVE
    n_accepted = int(accepted.sum())
    n_correct = int((pred_labels[accepted] == labels[accepted]).sum())

    payload = {
        "rule": "p >= hi -> Fake; p <= lo -> Real; lo < p < hi -> Inconclusive",
        "lo": result["lo"],
        "hi": result["hi"],
        "temperature": temperature,
        "target_selective_accuracy": target,
        "target_met": bool(result["target_met"]),
        "calibrated_probability": "p = sigmoid(classifier_logit / temperature)",
        "fitted_on": "calibrated validation probabilities (data/splits/val.csv)"
                     + (" - smoke subset" if smoke else ""),
        "checkpoint": best_path.name,
        "checkpoint_epoch": int(checkpoint.get("epoch", 0)),
        "n_samples": int(len(labels)),
        "validation": {
            "accepted": n_accepted,
            "correct_accepted": n_correct,
            "coverage": float(n_accepted / len(labels)),
            "selective_accuracy": float(n_correct / n_accepted) if n_accepted else float("nan"),
            "accuracy_if_forced_at_0.5": float(np.mean((probs >= 0.5).astype(int) == labels)),
            "status_counts": {s: int((statuses == s).sum()) for s in ALLOWED_STATUSES},
            "thresholds_from_search": {
                "coverage": result["coverage"],
                "selective_accuracy": result["selective_accuracy"],
                "accepted": result["accepted"],
            },
        },
        "smoke": bool(smoke),
        "note": "Thresholds are chosen and measured on the same validation split; "
                "the test split is not used in Phase 3.",
    }
    thr_path = save_json(dirs["models"] / "abstain_thresholds.json", payload)
    sync_to_drive(cfg, thr_path, smoke)
    plot_coverage_accuracy(probs, labels, result, target,
                           dirs["figures"] / "coverage_accuracy.png", cfg, smoke=smoke)

    print("=" * 78)
    print(f"Abstain thresholds  |  smoke={smoke}  device={device}")
    print(f"  calibrated probabilities: p = sigmoid(logit / {temperature:.4f})")
    print(f"  target selective accuracy: >= {target:.2f}")
    print(f"  chosen thresholds: lo = {result['lo']:.6f}  ->  'Real' if p <= lo")
    print(f"                     hi = {result['hi']:.6f}  ->  'Fake' if p >= hi")
    print(f"  validation (n={len(labels):,}): coverage = {result['coverage'] * 100:.1f}% "
          f"({n_accepted:,} accepted), selective accuracy = "
          f"{payload['validation']['selective_accuracy'] * 100:.2f}%")
    print(f"  status counts: {payload['validation']['status_counts']}  "
          f"(accuracy if forced at 0.5: {payload['validation']['accuracy_if_forced_at_0.5'] * 100:.2f}%)")
    if not result["target_met"]:
        print("  WARNING: target selective accuracy was NOT reachable; best pair chosen instead.")
    print(f"  saved: {thr_path}")
    print(f"  saved: {dirs['figures'] / 'coverage_accuracy.png'}")
    return payload


def main():
    parser = argparse.ArgumentParser(description="Pick Real/Fake/Inconclusive thresholds on validation (Phase 3).")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: project config).")
    parser.add_argument("--smoke", action="store_true", help="Use the smoke-test checkpoint and val subset.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_abstain(cfg, smoke=args.smoke)


if __name__ == "__main__":
    main()
