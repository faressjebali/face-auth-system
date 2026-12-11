# Face Authentication System

[![CI](https://github.com/faressjebali/face-auth-system/actions/workflows/ci.yml/badge.svg)](https://github.com/faressjebali/face-auth-system/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10--3.12-blue)

**Verifies a claimed identity from a face photo or webcam frame by fusing a classical recognizer (Eigenfaces/LBPH) with a deep one (FaceNet/ArcFace), after liveness and deepfake checks, and keeps each face template revocable (BioHashing) and encrypted (AES-256-GCM).**

<p align="center"><img src="docs/gui_home.png" width="640" alt="Desktop app home screen (no user enrolled)"></p>

## Pipeline (`face-auth auth`)

```mermaid
flowchart TD
    U([claim: user + password + token]) --> S{Lockout / rate limit}
    S -- blocked --> B[BLOCKED]
    S -- allowed --> C[Capture: image file or webcam]
    C --> L{Liveness<br/>LBP texture}
    L -- spoof --> D[DENIED<br/>failure counter +1]
    L -- live --> F{Deepfake<br/>FFT spectrum}
    F -- synthetic --> D
    F -- real --> P[Detect, align, normalise<br/>Haar + dlib HOG, CLAHE]
    P --> CL[Classical: Eigenfaces<br/>PCA + 1-NN]
    P --> DL[Deep: FaceNet / ArcFace<br/>embedding]
    DL --> BH[BioHashing<br/>token-seeded projection]
    BH --> V[Vault: AES-256-GCM decrypt<br/>with password, compare]
    CL --> FU[Score fusion<br/>0.4 classical + 0.6 deep]
    V --> FU
    FU --> T{score >= 0.6}
    T -- yes --> G[GRANTED]
    T -- no --> D
```

Liveness and deepfake checks are enabled with `--liveness` and `--deepfake`. Every decision is written to a JSON-lines audit log, where the user ID is pseudonymised (SHA-256).

## Security design

| Mechanism | What it does | Where |
|---|---|---|
| **BioHashing** (cancelable template) | A secret token seeds a random orthonormal projection (512 → 256) followed by sign binarisation. The raw embedding is never stored. If a template leaks, re-enrolling with a new token gives an unlinkable template (about 50 % of bits agree, see tests). | `cancelable_biometrics.py` |
| **AES-256-GCM vault** | Each template is encrypted with a fresh 16-byte salt and 12-byte nonce. GCM authentication rejects any tampered file. File names are SHA-256 hashes of user IDs. | `vault.py` |
| **PBKDF2-HMAC-SHA256** | Derives the 256-bit key from the user's password (100,000 iterations). The password is never written to disk. | `vault.py` |
| **Encrypted 1:N gallery** | The desktop app's embedding gallery is serialised without pickle and encrypted with AES-256-GCM under a random local 256-bit key. A legacy plaintext pickle is migrated once and then deleted. | `gallery.py` |
| **Lockout + rate limit** | 5 consecutive failures lock the account for 5 minutes. At most 3 attempts per 30 s. The state survives restarts. | `security_monitor.py` |

These defaults are pinned by `tests/test_security_config.py`, so weakening one by accident breaks CI.

## Results (measured)

Benchmark on the public **LFW** pairs protocol: the View 1 test split from `sklearn.datasets.fetch_lfw_pairs`, with 1,000 pairs (500 same person, 500 different people). Every score is computed by the project's own code, with one enrollment photo per pair (see [`benchmarks/lfw_pairs.py`](benchmarks/lfw_pairs.py)).

| Score (FaceNet backend) | AUC | EER | FAR / FRR at the shipped threshold |
|---|---|---|---|
| Deep: FaceNet cosine similarity | 0.988 | 3.4 % | 0.0 % / 22.2 % (sim ≥ 0.60) |
| Deep after BioHashing (what the vault compares) | 0.981 | 6.0 % | 0.0 % / 75.8 % (sim ≥ 0.80) |
| Classical: LBPH | 0.706 | 35.7 % | 0.0 % / 100 % (score ≥ 0.60) |
| Fusion 0.4 LBPH + 0.6 FaceNet | 0.984 | 4.4 % | 0.0 % / 88.2 % (score ≥ 0.60) |
| Fusion 0.4 LBPH + 0.6 BioHashed FaceNet | 0.963 | 9.9 % | 0.0 % / 89.0 % (score ≥ 0.60) |

With the **ArcFace** backend (512-D), on the same pairs: deep cosine AUC 0.983 / EER 6.4 %, after BioHashing AUC 0.961 / EER 9.4 %, LBPH + ArcFace fusion AUC 0.973 / EER 7.4 %. FAR stays at 0 % at the shipped thresholds, and FRR ranges from 69 % to 97 %. On these low-resolution web crops, FaceNet does better than ArcFace. Full numbers: [`facenet`](benchmarks/results/lfw_pairs_facenet.json), [`arcface`](benchmarks/results/lfw_pairs_arcface.json).

| Spoof checks on the 2,000 genuine LFW photos | Rejected as attack |
|---|---|
| Deepfake (FFT spectrum, threshold 0.55, median score 0.73) | 100 % |
| Liveness (LBP texture, threshold 0.55, median score 0.03) | 100 % |

**How to read this.** The deep embeddings separate identities well (AUC 0.988). BioHashing costs about 3 EER points, which is the usual price of a revocable template. The **shipped thresholds are badly calibrated**: they never let an impostor through on this set, but they reject most genuine pairs. A typical genuine pair scores about 0.14 on LBPH and 0.72 on FaceNet (medians), so the fused score lands near 0.49, below 0.6. The two spoof heuristics flag every real photo at their default thresholds. Changing these thresholds is a security decision, so it is left for a separate change. LFW has no spoof or deepfake samples, so **no attack-detection rate is claimed**.

<p align="center"><img src="benchmarks/results/lfw_pairs_facenet_roc.png" width="420" alt="ROC curves on LFW pairs"></p>

Reproduce (downloads LFW through scikit-learn and the FaceNet weights, 88 MB; about 12 min on a laptop CPU):

```bash
pip install -r requirements.txt
python benchmarks/lfw_pairs.py --backend Facenet   # writes benchmarks/results/*.json, *_scores.csv, *_roc.png
```

Measured on Windows 11, Python 3.12, CPU only, without dlib (Haar detection found a face in 99.25 % of the images; the default crop is used otherwise). Per-pair scores are in `benchmarks/results/lfw_pairs_facenet_scores.csv`.

## How to run

```bash
git clone https://github.com/faressjebali/face-auth-system && cd face-auth-system
pip install -r requirements.txt        # Python 3.10-3.12; dlib needs CMake + a C++ compiler
face-auth-gui                          # or: face-auth --help
```

Tests and lint only need the lightweight stack (no TensorFlow, no webcam, no model download):

```bash
pip install -r requirements-dev.txt && ruff check . && pytest
```

<details>
<summary>CLI reference</summary>

```bash
face-auth enroll --user alice --images a1.jpg a2.jpg --password '...' --token '...'
face-auth enroll --user alice --camera --password '...' --token '...'
face-auth auth   --user alice --image probe.jpg --password '...' --token '...' --liveness --deepfake
face-auth list | delete --user alice | train | eval
```

Runtime data (vault, models, enrolled crops, logs, lockout state) goes to `./data` and `./models`, or under `$FACE_AUTH_HOME` if set. All of it is git-ignored. For better alignment, place dlib's `shape_predictor_68_face_landmarks.dat` at the repository root (or in `$FACE_AUTH_HOME`). Without it, detection still works and alignment is skipped.
</details>

## Project layout

```
src/face_auth/
  main.py                   CLI (enroll, auth, list, delete, train, eval)
  app.py                    Tkinter desktop app (FaceNet 1:N login)
  preprocessing.py          detection (Haar + dlib HOG), alignment, normalisation
  classical_model.py        Eigenfaces (PCA + k-NN), LBPH
  deep_model.py             FaceNet / ArcFace via DeepFace
  authenticator.py          weighted score fusion and decision
  liveness.py               EAR blink counter, LBP texture check
  deepfake_detector.py      FFT spectral artefact score
  cancelable_biometrics.py  BioHashing
  vault.py                  AES-256-GCM + PBKDF2 template store
  security_monitor.py       lockout and rate limiting
  evaluation.py             FAR / FRR / ROC / EER
tests/                      pytest suite (DeepFace and dlib replaced by fakes)
benchmarks/lfw_pairs.py     reproducible benchmark on LFW
```

## Limitations

- **Thresholds are not calibrated** (see Results). On LFW, the fused decision rejects about 9 in 10 genuine pairs at 0.6. Its EER thresholds (0.25 to 0.41) are a starting point for calibration, ideally on webcam data close to real use.
- **Deepfake detection is a simple FFT heuristic** (high-frequency ratio, Nyquist "checkerboard" energy, spectral flatness), not a trained detector. It has not been evaluated on any deepfake dataset, and it flags every genuine LFW photo at its default threshold.
- **Liveness is a texture-variance heuristic.** The LBP check has no trained classifier unless one is loaded. The blink (EAR) detector is implemented and tested, but neither the CLI nor the GUI uses it yet.
- **The classical path is weak.** LBPH reaches 35.7 % EER on LFW. The CLI fuses Eigenfaces, which a pair protocol cannot measure (it needs several enrollment photos per person). LBPH is trained but not used in the CLI decision.
- **The desktop app is a 1:N FaceNet login.** It has no password, token, vault, liveness or deepfake check. The full pipeline above is the CLI.
- **Known issue (fix in a follow-up pull request):** with 512-D embeddings (ArcFace), `auth` can accept an enrolled user claiming another identity, because a 1:N gallery match and the Eigenfaces neighbour are not tied to the claimed user, and a wrong password only zeroes the vault score.
- Enrolled face crops are kept unencrypted under `data/enrolled_faces/` to retrain Eigenfaces. They are git-ignored, but they are raw biometric data on disk.
- The 1:N gallery used by the desktop app is encrypted with a key stored on the same machine (`data/keys/gallery.key`). This protects the file if it is copied or leaked on its own, not against someone with access to the whole data directory.
- The benchmark uses one photo per enrollment, web photos rather than webcam frames, and no dlib alignment. Real-use error rates will differ.
