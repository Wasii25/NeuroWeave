# MEFAR dataset (NeuroSky 1-ch mental fatigue)

Download: https://data.mendeley.com/datasets/z3g26tphnv/5

Extract preprocessed CSVs (MEFAR_MID / MEFAR_UP / MEFAR_DOWN) into this folder, then:

```bash
cd fatigue-detection
set PYTHONPATH=packages;.
python scripts/train_exg1ch_mefar.py
```

If MEFAR is missing, `train_exg1ch_mefar.py --synthetic` builds a smoke-test proxy checkpoint so the API pipeline works; retrain on real MEFAR (and later your EXG Pill CSVs) before trusting live accuracy.
