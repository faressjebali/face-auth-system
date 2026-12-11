# Face Authentication System

[![CI](https://github.com/faressjebali/face-auth-system/actions/workflows/ci.yml/badge.svg)](https://github.com/faressjebali/face-auth-system/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10--3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Web demo](https://img.shields.io/badge/demo-live-00f5ff)](https://faressjebali.github.io/face-auth-system/)

**Verifies a claimed identity from a face photo or webcam frame by fusing a classical recognizer (Eigenfaces/LBPH) with a deep one (FaceNet/ArcFace), after liveness and deepfake checks, and keeps each face template revocable (BioHashing) and encrypted (AES-256-GCM).**

<p align="center"><img src="docs/gui_home.png" width="640" alt="Desktop app home screen (no user enrolled)"></p>

**Try it in the browser:** [faressjebali.github.io/face-auth-system](https://faressjebali.github.io/face-auth-system/), a lightweight webcam demo (see [Web demo](#web-demo)).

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
    FU --> T{score >= 0.486}
    T -- yes --> G[GRANTED]
    T -- no --> D
```

Verification is strictly 1:1. If the claimed user's vault entry cannot be decrypted (unknown user or wrong password), the claim is rejected and counts toward lockout. The Eigenfaces score counts only when its nearest neighbour is the claimed user (`verification.py`). Liveness and deepfake checks are enabled with `--liveness` and `--deepfake`. Every decision is written to a JSON-lines audit log, where the user ID is pseudonymised (SHA-256).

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

Thresholds were **calibrated on the separate LFW train split** (2,200 pairs, [`benchmarks/calibrate.py`](benchmarks/calibrate.py)): recognition thresholds at ≤ 0.1 % false accepts on train impostors, spoof heuristics at ≤ 5 % false alarms on genuine train photos. The table reports the **test split**, which played no part in that choice.

| Score (FaceNet backend) | AUC | EER | FAR / FRR at the calibrated threshold |
|---|---|---|---|
| Deep: FaceNet cosine similarity (desktop app login) | 0.988 | 3.4 % | 0.6 % / 11.8 % (sim ≥ 0.518) |
| Deep after BioHashing (what the vault compares) | 0.981 | 6.0 % | 0.0 % / 27.8 % (sim ≥ 0.716) |
| Classical: LBPH | 0.706 | 35.7 % | not used alone |
| Fusion 0.4 LBPH + 0.6 FaceNet | 0.984 | 4.4 % | 0.0 % / 52.6 % (score ≥ 0.486) |
| **Fusion 0.4 LBPH + 0.6 BioHashed FaceNet** (closest to the CLI decision) | 0.963 | 9.9 % | **0.4 % / 37.8 %** (score ≥ 0.486) |

With the **ArcFace** backend (512-D), on the same pairs: deep cosine AUC 0.983 / EER 6.4 %, after BioHashing AUC 0.961 / EER 9.4 %, LBPH + ArcFace fusion AUC 0.973 / EER 7.4 %. On these low-resolution web crops, FaceNet does better than ArcFace, and the thresholds are calibrated for FaceNet. Full numbers: [`facenet`](benchmarks/results/lfw_pairs_facenet.json), [`arcface`](benchmarks/results/lfw_pairs_arcface.json), [`calibration`](benchmarks/results/calibration_facenet.json).

| Spoof checks on the 2,000 genuine LFW test photos | Flagged as attack | Before calibration |
|---|---|---|
| Deepfake (FFT spectrum, threshold 0.772) | 4.1 % | 100 % (threshold 0.55) |
| Liveness (LBP texture, threshold 0.0189) | 4.05 % | 100 % (threshold 0.55) |

**How to read this.** The deep embeddings separate identities well (AUC 0.988). BioHashing costs about 3 EER points, which is the usual price of a revocable template. The thresholds lean towards security: they accept fewer than 1 % of impostors and reject about a third of genuine attempts, against 89 % before calibration. Multi-photo enrollment (the CLI webcam mode takes 10) is not measured here. LFW has no spoof or deepfake samples, so these thresholds only fix the false-alarm rate on genuine photos: **no attack-detection rate is claimed**.

<p align="center"><img src="benchmarks/results/lfw_pairs_facenet_roc.png" width="420" alt="ROC curves on LFW pairs"></p>

Reproduce (downloads LFW through scikit-learn and the FaceNet weights, 88 MB; about 12 min per 1,000 pairs on a laptop CPU):

```bash
pip install -r requirements.txt
python benchmarks/lfw_pairs.py --backend Facenet --subset train   # calibration scores
python benchmarks/calibrate.py                                     # -> results/calibration_facenet.json
python benchmarks/lfw_pairs.py --backend Facenet                   # test split -> results/*.json, *.csv, *_roc.png
```

Measured on Windows 11, Python 3.12, CPU only, without dlib (Haar detection found a face in 99.25 % of the images; the default crop is used otherwise). Per-pair scores are in `benchmarks/results/lfw_pairs_facenet_scores.csv`.

## Web demo

<p align="center"><img src="docs/web_home.jpg" width="640" alt="Web demo home screen (no user enrolled)"></p>

[`web/`](https://faressjebali.github.io/face-auth-system/) is a static, browser-only version of the 1:N login: create an account from the webcam, then log in with your face. It uses [face-api.js](https://github.com/justadudewhohacks/face-api.js) 0.22.2: Tiny Face Detector, 68 landmarks, and a 128-D descriptor matched by Euclidean distance ≤ 0.50 over 3 consecutive frames.

- **Privacy:** frames and descriptors never leave the browser. Accounts are kept in `localStorage`, unencrypted, and clearing site data deletes them. Model weights and the library are loaded from jsDelivr.
- **Scope:** it is a UI demo. It has none of the Python pipeline's liveness, deepfake, BioHashing, vault or lockout checks, and its threshold is face-api.js's usual value, not one measured here.
- Run it locally with `python -m http.server -d web 8000` and open `http://localhost:8000`. Browsers only allow the webcam on `localhost` or HTTPS.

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
benchmarks/calibrate.py     threshold calibration on the LFW train split
web/                        browser demo (face-api.js), deployed to GitHub Pages
```

## Limitations

- **Thresholds are calibrated on LFW web photos** with one enrollment photo per person. Recalibrate them on webcam captures close to real use before relying on them (`benchmarks/calibrate.py` works with any score file of the same shape).
- **Deepfake detection is a simple FFT heuristic** (high-frequency ratio, Nyquist "checkerboard" energy, spectral flatness), not a trained detector. Its threshold only sets about 5 % false alarms on genuine photos. Whether it catches real deepfakes has not been measured.
- **Liveness is a texture-variance heuristic.** The LBP check has no trained classifier unless one is loaded, and its calibrated threshold says nothing about printed or screen attacks. The blink (EAR) detector is implemented and tested, but neither the CLI nor the GUI uses it yet.
- **The classical path is weak.** LBPH reaches 35.7 % EER on LFW. The CLI fuses Eigenfaces, which a pair protocol cannot measure (it needs several enrollment photos per person). LBPH is trained but not used in the CLI decision.
- **The desktop app is a 1:N FaceNet login.** It has no password, token, vault, liveness or deepfake check. The full pipeline above is the CLI.
- Enrolled face crops are kept unencrypted under `data/enrolled_faces/` to retrain Eigenfaces. They are git-ignored, but they are raw biometric data on disk.
- The 1:N gallery used by the desktop app is encrypted with a key stored on the same machine (`data/keys/gallery.key`). This protects the file if it is copied or leaked on its own, not against someone with access to the whole data directory.
- The benchmark uses one photo per enrollment, web photos rather than webcam frames, and no dlib alignment. Real-use error rates will differ.

## License

[MIT](LICENSE) © 2026 Fares Jebali. LFW images and the face-api.js / DeepFace model weights are under their own licenses and are not part of this repository.
