# fatigue-detection

EEG-based early fatigue detection — single modality (EEG), multi-feature (entropy + blink).

## Quickstart

```bash
# 1. install
pip install poetry && poetry install

# 2. preprocess raw recording
python scripts/preprocess.py --input data/raw/your_session.edf

# 3. extract features  (--fit-scaler on first/training run)
python scripts/extract_features.py \
  --input data/processed/your_session_epochs.npy --fit-scaler

# 4. train
python scripts/train_model.py \
  --features data/features/your_session_features.npy \
  --labels   data/labels/your_session_labels.npy

# 5. serve
cp .env.example .env
uvicorn apps.api.main:app --reload --port 8000
```

## API

| Method | Path | Description |
|--------|------|-------------|
| POST | /api/v1/predict | Single EEG window → fatigue response |
| WS   | /api/v1/stream  | Real-time streaming predictions |
| GET  | /api/v1/health  | Liveness check |

## Response schema
```json
{
  "fatigue_score":   0.72,
  "stage":           "EarlyFatigue",
  "confidence":      0.81,
  "entropy_trend":   [1.23, 1.10, 0.98, 0.87, 0.74, 0.65, 0.58],
  "blink_rate":      18.4,
  "blink_amplitude": 73.2,
  "blink_duration":  0.084
}
```
