"""Derive decision thresholds from the LFW *train* split scores.

Run ``python benchmarks/lfw_pairs.py --subset train`` first. This script only
reads the train-split CSVs, so the test-split numbers reported in the README
are measured on pairs that played no part in choosing the thresholds.

Rules:

* recognition thresholds: the lowest threshold whose false accept rate on the
  train impostor pairs is at most ``--target-far`` (0.1 % by default);
* spoof heuristics: the threshold that flags at most ``--bona-fide-reject``
  (5 %) of the genuine train photos. LFW contains no attacks, so this fixes the
  false-alarm rate only; how many attacks get caught remains unmeasured.

Usage::

    python benchmarks/calibrate.py --backend Facenet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).parent / "results"


def threshold_for_far(scores: np.ndarray, same: np.ndarray, target_far: float) -> float:
    """Lowest t such that at most ``target_far`` of impostors have score >= t."""
    impostor = np.sort(scores[same == 0])
    k = int(np.floor(target_far * len(impostor)))  # impostors allowed through
    if k == 0:
        return float(np.nextafter(impostor[-1], np.inf))
    # Accepting the k highest impostors: threshold sits just above the next one.
    return float(np.nextafter(impostor[len(impostor) - k - 1], np.inf))


def rates(scores: np.ndarray, same: np.ndarray, t: float) -> dict:
    accept = scores >= t
    return {
        "far": round(float(accept[same == 0].mean()), 4),
        "frr": round(float((~accept[same == 1]).mean()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--backend", default="Facenet")
    parser.add_argument("--target-far", type=float, default=0.001)
    parser.add_argument("--bona-fide-reject", type=float, default=0.05)
    args = parser.parse_args()

    stem = f"lfw_pairs_{args.backend.lower()}_train"
    data = np.genfromtxt(RESULTS_DIR / f"{stem}_scores.csv", delimiter=",", names=True)
    spoof = np.genfromtxt(RESULTS_DIR / f"{stem}_spoof_scores.csv", delimiter=",", names=True)
    same = data["same_person"].astype(int)

    recognition = {}
    for name in ("deep", "deep_biohash", "fused_biohash"):
        # Round up so rounding never lets an extra impostor through.
        t = float(np.ceil(threshold_for_far(data[name], same, args.target_far) * 1000) / 1000)
        recognition[name] = {"threshold": t, "train": rates(data[name], same, t)}

    q = args.bona_fide_reject
    # Round towards fewer false alarms (FFT flags score >= t, LBP rejects score < t).
    fft_t = float(np.ceil(np.quantile(spoof["fft_fake_score"], 1.0 - q) * 1000) / 1000)
    lbp_t = float(np.floor(np.quantile(spoof["lbp_live_score"], q) * 10000) / 10000)

    result = {
        "calibrated_on": f"LFW View 1 train split ({len(same)} pairs, {len(spoof)} photos)",
        "backend": args.backend,
        "rules": {
            "recognition": f"lowest threshold with train FAR <= {args.target_far:.0%}",
            "spoof": f"flag at most {q:.0%} of genuine train photos",
        },
        "recognition": recognition,
        "spoof": {
            "fft_artifact_threshold": fft_t,
            "fft_train_false_alarm": round(float((spoof["fft_fake_score"] >= fft_t).mean()), 4),
            "lbp_liveness_threshold": lbp_t,
            "lbp_train_false_reject": round(float((spoof["lbp_live_score"] < lbp_t).mean()), 4),
        },
        "config": {
            "DEEP_DISTANCE_THRESHOLD": round(1.0 - recognition["deep"]["threshold"], 3),
            "VAULT_COSINE_THRESHOLD": recognition["deep_biohash"]["threshold"],
            "AUTH_THRESHOLD": recognition["fused_biohash"]["threshold"],
            "FFT_ARTIFACT_THRESHOLD": fft_t,
            "LBP_LIVENESS_THRESHOLD": lbp_t,
        },
    }
    out = RESULTS_DIR / f"calibration_{args.backend.lower()}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
