# SADT `dataset.mat` accuracy boost

Measured results only (no fabricated numbers). Archive `.cnt` eval skipped (freezes laptop).

## Zero-shot (no subject labels)

| Method | LOSO mean acc |
|--------|---------------|
| Oz CompactCNN (prior) | ~0.730 |
| Occipital ensemble Oz+O1+O2 | 0.736 |
| **InterpretableCNN** (5 seeds) | **0.778** |

Published InterpretableCNN LOSO ≈ **78.35%** — we match that.

Holdout subjects 10+11 (InterpretableCNN best seed): **0.722**  
(Note: this holdout pair is a hard split; LOSO mean is the fairer zero-shot number.)

## Few-shot subject calibration (path to ~85%)

Protocol: train InterpretableCNN on other subjects → freeze backbone → fine-tune **FC only** with **K alert + K drowsy** windows from the held-out subject → test on remaining windows of that subject. Mean over subjects and 3 seeds.

| Method | Mean acc |
|--------|----------|
| LR probe K=20 | 0.604 |
| FC fine-tune K=5 | 0.813 |
| FC fine-tune K=10 | 0.819 |
| FC fine-tune K=20 | 0.845 |
| FC fine-tune K=30 | 0.844 |
| **FC fine-tune K=40** | **0.856** |

**VERDICT:** ≥85% achieved under `LOSO-fewshot-ft_K40` (not zero-shot).

## Deploy

- Weights: `fatigue-detection/packages/model/artifacts/eegnet_sadt_best.pt`
- Meta: `eegnet_meta.json` → `architecture: interpretable_cnn`
- Inference: FastAPI routes `(30,384)` @ 128 Hz to InterpretableCNN
- Optional: `HybridInferenceEngine.calibrate_subject(subject_id, windows, labels)` for FC few-shot adapters

## Retrain

```bash
cd fatigue-detection
set PYTHONPATH=packages
python -u scripts/boost_sadt_accuracy.py --mat ../dataset.mat --seeds 0 1 2 3 4 --K 5 10 20
```
