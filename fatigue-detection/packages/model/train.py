"""Train the LSTM and save best weights."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from pathlib import Path
from .lstm import FatigueLSTM


def train(X: "np.ndarray", y: "np.ndarray", cfg: dict,
          save_path: str | Path = "packages/model/artifacts/lstm_best.pt"):
    import numpy as np
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    dataset = TensorDataset(X_t, y_t)

    n = len(dataset)
    n_val = int(n * cfg["val_split"])
    n_test = int(n * cfg["test_split"])
    n_train = n - n_val - n_test
    train_ds, val_ds, _ = random_split(dataset, [n_train, n_val, n_test])

    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=cfg["batch_size"])

    input_size = X.shape[-1]
    model = FatigueLSTM(input_size, cfg["hidden_size"],
                        cfg["num_layers"], cfg["output_size"], cfg["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(cfg["epochs"]):
        model.train()
        for xb, yb in train_dl:
            opt.zero_grad()
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_dl:
                logits, _ = model(xb)
                val_loss += criterion(logits, yb).item()
        val_loss /= len(val_dl)

        print(f"Epoch {epoch+1:03d} | val_loss={val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg["patience"]:
                print(f"Early stopping at epoch {epoch+1}")
                break

    print(f"Best model saved → {save_path}")
    return model
