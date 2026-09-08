"""Reproduce Cui LeaveOneOut protocol against local dataset.mat."""
from pathlib import Path
import sys
import numpy as np
import torch
import torch.optim as optim
from sklearn.metrics import accuracy_score
import scipy.io as sio

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "packages"))
from model.compact_cnn import CuiCompactCNN  # noqa: E402

torch.manual_seed(0)
filename = ROOT.parent / "dataset.mat"
tmp = sio.loadmat(str(filename))
xdata = np.array(tmp["EEGsample"])
label = np.array(tmp["substate"]).astype(int).ravel()
subIdx = np.array(tmp["subindex"]).astype(int).ravel()
print("shapes", xdata.shape, label.shape, subIdx.shape)

xdata = xdata[:, [28], :]
results = []
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
lr = 1e-2
batch_size = 50
n_epoch = 6

for i in range(1, 12):
    tr = subIdx != i
    te = subIdx == i
    x_train = xdata[tr].reshape(-1, 1, 1, 384)
    y_train = label[tr].astype(np.int64)
    x_test = xdata[te].reshape(-1, 1, 1, 384)
    y_test = label[te].astype(np.int64)
    train = torch.utils.data.TensorDataset(
        torch.from_numpy(x_train), torch.from_numpy(y_train)
    )
    train_loader = torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True)
    my_net = CuiCompactCNN(return_logprob=True).double().to(device)
    optimizer = optim.Adam(my_net.parameters(), lr=lr)
    loss_class = torch.nn.NLLLoss().to(device)
    for epoch in range(n_epoch):
        my_net.train()
        for inputs, labels in train_loader:
            input_data = inputs.to(device)
            class_label = labels.to(device)
            my_net.zero_grad()
            class_output = my_net(input_data)
            err = loss_class(class_output, class_label)
            err.backward()
            optimizer.step()
    my_net.eval()
    with torch.no_grad():
        xt = torch.DoubleTensor(x_test).to(device)
        probs = my_net(xt).cpu().numpy()
        preds = probs.argmax(axis=-1)
        acc = accuracy_score(y_test, preds)
    print(f"subject {i}: {acc:.4f}")
    results.append(acc)
print("mean", float(np.mean(results)))
