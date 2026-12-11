"""Measure the recognition and spoof-check components on the public LFW pairs benchmark.

Dataset: LFW "View 1" test split as shipped by scikit-learn
(``sklearn.datasets.fetch_lfw_pairs(subset="test")``): 1,000 pairs of
250x250 images, 500 same-person and 500 different-person.

Every score comes from the project's own code:

* faces are found with ``face_auth.preprocessing.preprocess_image`` (Haar, plus
  dlib HOG/alignment when dlib is installed); when nothing is detected, the
  centre 125x94 crop that scikit-learn uses by default is normalised instead
  and the miss is counted;
* ``deep``          cosine similarity of DeepFace embeddings
                    (``DeepFaceModel.extract_embedding`` + ``cosine_similarity``);
* ``deep_biohash``  the same embeddings padded to 512-D, protected with
                    ``CancelableBiometrics`` under one token, compared with cosine
                    similarity exactly as ``EmbeddingVault.verify`` does;
* ``lbph``          ``LBPHModel`` trained on the first image, scored on the second;
* ``fused``         ``Authenticator.fuse_scores(lbph, deep)`` with the shipped
                    0.4 / 0.6 weights;
* ``fused_biohash`` ``Authenticator.fuse_scores(lbph, deep_biohash)``: the deep
                    score as the CLI gets it from the vault.

Per-pair scores (numbers only, no images) are saved next to the JSON summary.

Eigenfaces is not measured: it needs several enrollment images per person,
which a pair protocol does not provide.

The deepfake (FFT) and liveness (LBP texture) checks are run on the 2,000 real
LFW photos only, which gives their false-alarm rate on genuine faces. LFW has no
spoof or deepfake samples, so this script does not and cannot measure how many
attacks they stop.

Usage::

    python benchmarks/lfw_pairs.py --backend Facenet
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_lfw_pairs
from sklearn.metrics import roc_auc_score

from face_auth import config
from face_auth.authenticator import Authenticator
from face_auth.cancelable_biometrics import CancelableBiometrics
from face_auth.classical_model import LBPHModel
from face_auth.deep_model import DeepFaceModel, cosine_similarity
from face_auth.deepfake_detector import DeepfakeDetector
from face_auth.evaluation import compute_auc, compute_eer, compute_far_frr, compute_roc
from face_auth.liveness import LBPLivenessDetector
from face_auth.preprocessing import dlib, normalize_face, preprocess_image

RESULTS_DIR = Path(__file__).parent / "results"
# scikit-learn's default face crop of the 250x250 LFW image
DEFAULT_CROP = (slice(70, 195), slice(78, 172))
BENCH_TOKEN = "lfw-benchmark-token"


def load_pairs(data_home: str | None, subset: str = "test") -> tuple[np.ndarray, np.ndarray]:
    """Return (pairs as BGR uint8 of shape (N, 2, 250, 250, 3), labels 1=same)."""
    lfw = fetch_lfw_pairs(
        subset=subset, color=True, resize=1.0, slice_=None, data_home=data_home
    )
    pairs = lfw.pairs
    if pairs.max() <= 1.0:
        pairs = pairs * 255.0
    pairs = np.clip(pairs, 0, 255).astype(np.uint8)[..., ::-1]  # RGB -> BGR
    return np.ascontiguousarray(pairs), lfw.target.astype(int)


def face_of(img: np.ndarray) -> tuple[dict, bool]:
    faces = preprocess_image(img)
    if faces:
        return faces[0], True
    return normalize_face(np.ascontiguousarray(img[DEFAULT_CROP])), False


def pad(emb: np.ndarray) -> np.ndarray:
    target = config.PROJECTION_INPUT_DIM
    if emb.shape[0] < target:
        return np.pad(emb, (0, target - emb.shape[0]))
    return emb[:target]


def metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    fpr, tpr, _ = compute_roc(labels, scores, n_thresholds=1001)
    thresholds, far, frr = compute_far_frr(labels, scores, n_thresholds=1001)
    eer, eer_t = compute_eer(thresholds, far, frr)
    accept = scores >= threshold
    genuine, impostor = labels == 1, labels == 0
    return {
        "auc": round(compute_auc(fpr, tpr), 4),
        "auc_sklearn": round(float(roc_auc_score(labels, scores)), 4),
        "eer": round(eer, 4),
        "eer_threshold": round(eer_t, 3),
        "operating_threshold": threshold,
        "far_at_operating_threshold": round(float(accept[impostor].mean()), 4),
        "frr_at_operating_threshold": round(float((~accept[genuine]).mean()), 4),
    }


def roc_plot(labels: np.ndarray, scores: dict[str, np.ndarray], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, s in scores.items():
        fpr, tpr, _ = compute_roc(labels, s, n_thresholds=1001)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC {compute_auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    ax.set_xlabel("False accept rate")
    ax.set_ylabel("True accept rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--backend", default=config.FACENET_BACKEND,
                        choices=[config.FACENET_BACKEND, config.ARCFACE_BACKEND])
    parser.add_argument("--data-home", default=None, help="scikit-learn dataset cache")
    parser.add_argument("--limit", type=int, default=None, help="use only N pairs (debug)")
    parser.add_argument("--subset", default="test", choices=["train", "test"],
                        help="LFW View 1 split: 'train' (2,200 pairs) calibrates, 'test' reports")
    args = parser.parse_args()

    t0 = time.time()
    pairs, labels = load_pairs(args.data_home, args.subset)
    if args.limit:
        idx = np.r_[0 : args.limit // 2, len(labels) - args.limit // 2 : len(labels)]
        pairs, labels = pairs[idx], labels[idx]
    print(f"Loaded {len(labels)} pairs ({labels.sum()} same / {(labels == 0).sum()} different)")

    model = DeepFaceModel(backend=args.backend)
    cb = CancelableBiometrics()
    detector = DeepfakeDetector()
    liveness = LBPLivenessDetector()

    s_deep, s_bio, s_lbph, fft_scores, live_scores = [], [], [], [], []
    detected = flagged_fake = flagged_spoof = n_images = 0
    emb_dim = None
    for i, (img_a, img_b) in enumerate(pairs):
        fa, ok_a = face_of(img_a)
        fb, ok_b = face_of(img_b)
        detected += ok_a + ok_b
        for img, face in ((img_a, fa), (img_b, fb)):
            n_images += 1
            is_fake, fft_score = detector.predict(img)  # the CLI runs it on the full frame
            is_live, live_score = liveness.predict(face["gray"])
            flagged_fake += is_fake
            flagged_spoof += not is_live
            fft_scores.append(fft_score)
            live_scores.append(live_score)

        ea = model.extract_embedding(fa["color"])
        eb = model.extract_embedding(fb["color"])
        if ea is None or eb is None:
            raise RuntimeError(f"Embedding extraction failed on pair {i}")
        emb_dim = int(ea.shape[0])
        s_deep.append(cosine_similarity(ea, eb))
        s_bio.append(
            cosine_similarity(cb.protect(pad(ea), BENCH_TOKEN), cb.protect(pad(eb), BENCH_TOKEN))
        )

        lbph = LBPHModel()
        lbph.train([fa["gray"]], ["a"])
        s_lbph.append(lbph.predict(fb["gray"])[1])
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(labels)} pairs ({time.time() - t0:.0f}s)", flush=True)

    auth = Authenticator()
    scores = {
        "deep": np.array(s_deep),
        "deep_biohash": np.array(s_bio),
        "lbph": np.array(s_lbph),
    }
    scores["fused"] = np.array(
        [auth.fuse_scores(c, d) for c, d in zip(s_lbph, s_deep, strict=True)]
    )
    scores["fused_biohash"] = np.array(
        [auth.fuse_scores(c, d) for c, d in zip(s_lbph, s_bio, strict=True)]
    )

    deep_threshold = round(1.0 - config.DEEP_DISTANCE_THRESHOLD, 4)
    thresholds = {
        "deep": deep_threshold,
        "deep_biohash": config.VAULT_COSINE_THRESHOLD,
        "lbph": config.AUTH_THRESHOLD,
        "fused": config.AUTH_THRESHOLD,
        "fused_biohash": config.AUTH_THRESHOLD,
    }
    result = {
        "dataset": f"LFW View 1 {args.subset} split via "
        f"sklearn.datasets.fetch_lfw_pairs(subset='{args.subset}')",
        "n_pairs": int(len(labels)),
        "n_same": int(labels.sum()),
        "n_different": int((labels == 0).sum()),
        "backend": args.backend,
        "embedding_dim": emb_dim,
        "dlib_available": dlib is not None,
        "face_detected_rate": round(detected / n_images, 4),
        "scores": {k: metrics(labels, v, thresholds[k]) for k, v in scores.items()},
        "bona_fide_checks": {
            "n_real_images": n_images,
            "fft_deepfake_false_alarm_rate": round(flagged_fake / n_images, 4),
            "lbp_liveness_false_reject_rate": round(flagged_spoof / n_images, 4),
            "fft_threshold": config.FFT_ARTIFACT_THRESHOLD,
            "fft_score_median": round(float(np.median(fft_scores)), 4),
            "lbp_threshold": config.LBP_LIVENESS_THRESHOLD,
            "lbp_score_median": round(float(np.median(live_scores)), 4),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(terse=True),
        },
        "runtime_sec": round(time.time() - t0, 1),
        "command": "python benchmarks/lfw_pairs.py "
        f"--backend {args.backend} --subset {args.subset}",
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    stem = f"lfw_pairs_{args.backend.lower()}" + ("_train" if args.subset == "train" else "")
    stem += f"_limit{args.limit}" if args.limit else ""
    (RESULTS_DIR / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n")
    header = "pair,same_person," + ",".join(scores)
    rows = np.column_stack([np.arange(len(labels)), labels, *scores.values()])
    np.savetxt(RESULTS_DIR / f"{stem}_scores.csv", rows, delimiter=",", header=header,
               comments="", fmt=["%d", "%d"] + ["%.6f"] * len(scores))
    np.savetxt(RESULTS_DIR / f"{stem}_spoof_scores.csv",
               np.column_stack([np.arange(n_images), fft_scores, live_scores]),
               delimiter=",", header="image,fft_fake_score,lbp_live_score", comments="",
               fmt=["%d", "%.6f", "%.6f"])
    roc_plot(labels, scores, RESULTS_DIR / f"{stem}_roc.png",
             f"LFW pairs (test, n={len(labels)}) - {args.backend}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
