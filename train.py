# trains a resnet-18 to tell normal vs pneumonia chest x-rays
# transfer learning: start from imagenet weights, swap the last layer for 2 classes,
# then fine tune the whole thing. saves the best model (by val AUC) to models/best.pt
#
# run: python train.py   (8 epochs, ~1 min each on my m3 mac when it doesnt go to sleep lol)

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision import models

from data import XrayDataset, eval_tf, get_device, train_tf

EPOCHS = 8
BATCH = 32
LR = 1e-4
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
device = get_device()
print("device:", device)

train_ds = XrayDataset("train", train_tf)
val_ds = XrayDataset("val", eval_tf)
train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
val_dl = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)


def build_model():
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


model = build_model().to(device)

# about 3x more pneumonia than normal in train, so weight the loss.
# otherwise it can just say pneumonia a lot and still look good
counts = np.bincount(train_ds.labels, minlength=2)
weights = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32).to(device)
print("class counts:", counts.tolist(), "loss weights:", [round(w, 2) for w in weights.tolist()])
loss_fn = nn.CrossEntropyLoss(weight=weights)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)


def evaluate(dl):
    model.eval()
    probs, ys = [], []
    with torch.no_grad():
        for x, y in dl:
            p = torch.softmax(model(x.to(device)), dim=1)[:, 1]
            probs.append(p.cpu())
            ys.append(y)
    probs = torch.cat(probs).numpy()
    ys = torch.cat(ys).numpy()
    acc = ((probs >= 0.5) == ys).mean()
    return roc_auc_score(ys, probs), acc


os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
best_auc, log = 0, []
for epoch in range(1, EPOCHS + 1):
    model.train()
    t0, total = time.time(), 0.0
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        total += loss.item() * len(y)
    sched.step()
    val_auc, val_acc = evaluate(val_dl)
    train_loss = total / len(train_ds)
    print(f"epoch {epoch}: train loss {train_loss:.4f} | val auc {val_auc:.4f} acc {val_acc:.4f} | {time.time() - t0:.0f}s")
    log.append(dict(epoch=epoch, train_loss=round(train_loss, 4), val_auc=round(val_auc, 4), val_acc=round(float(val_acc), 4)))
    if val_auc > best_auc:
        best_auc = val_auc
        torch.save(model.state_dict(), "models/best.pt")
        print("  saved new best")

json.dump(log, open("results/train_log.json", "w"), indent=1)
print("best val auc:", round(best_auc, 4))
