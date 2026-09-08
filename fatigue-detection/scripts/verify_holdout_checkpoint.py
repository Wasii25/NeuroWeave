"""Verify deploy checkpoint accuracy on holdout subjects 10+11."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "packages"))
from model.compact_cnn import CuiCompactCNN
from model.sadt_data import CH30, load_dataset_mat

art = ROOT / "packages" / "model" / "artifacts"
meta = json.loads((art / "eegnet_meta.json").read_text(encoding="utf-8"))
model = CuiCompactCNN(
    n_classes=2, channels=32, kernel_length=64,
    sample_length=384, n_in_channels=1, return_logprob=False,
)
model.load_state_dict(torch.load(art / "eegnet_sadt_best.pt", map_location="cpu"))
model.eval()

eeg, y, sub = load_dataset_mat(ROOT.parent / "dataset.mat")
te = np.isin(sub, meta["test_subjects"])
X = eeg[te][:, CH30.index("Oz"): CH30.index("Oz") + 1]
yte = y[te]
with torch.no_grad():
    xb = torch.tensor(X[:, None], dtype=torch.float32)
    pred = model(xb).argmax(1).numpy()
acc = accuracy_score(yte, pred)
f1 = f1_score(yte, pred, average="macro")
print(f"holdout float32 deploy: acc={acc:.4f} macro-F1={f1:.4f} n={len(yte)}")
assert acc > 0.70, acc
print("VERIFY OK")
