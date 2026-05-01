"""Evaluate saved model on held-out test split."""
import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from .lstm import FatigueLSTM


def evaluate(model: FatigueLSTM, X_test: np.ndarray,
             y_test: np.ndarray) -> dict:
    model.eval()
    with torch.no_grad():
        logits, _ = model(torch.tensor(X_test, dtype=torch.float32))
        preds = logits.argmax(dim=1).numpy()
    labels = ["Alert", "EarlyFatigue", "SevereFatigue"]
    report = classification_report(y_test, preds, target_names=labels,
                                   output_dict=True)
    cm = confusion_matrix(y_test, preds)
    print(classification_report(y_test, preds, target_names=labels))
    return {"report": report, "confusion_matrix": cm.tolist()}
