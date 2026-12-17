# tests the saved model on the test set (624 x-rays it never saw during training)
# writes results/metrics.json, a confusion matrix, an roc curve and some grad-cam examples
#
# run: python evaluate.py

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from torchvision import models

from data import CLASSES, XrayDataset, eval_tf, get_device
from gradcam import GradCAM, overlay

device = get_device()
model = models.resnet18()
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("models/best.pt", map_location="cpu"))
model.to(device).eval()

test_ds = XrayDataset("test", eval_tf)
dl = DataLoader(test_ds, batch_size=64, shuffle=False)
probs = []
with torch.no_grad():
    for x, _ in dl:
        probs.append(torch.softmax(model(x.to(device)), dim=1)[:, 1].cpu())
probs = torch.cat(probs).numpy()
y = test_ds.labels
pred = (probs >= 0.5).astype(int)

tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
m = dict(
    test_images=int(len(y)),
    accuracy=round(float((pred == y).mean()), 4),
    roc_auc=round(float(roc_auc_score(y, probs)), 4),
    sensitivity_recall=round(tp / (tp + fn), 4),   # of the real pneumonia cases, how many we caught
    specificity=round(tn / (tn + fp), 4),          # of the normal ones, how many we correctly said normal
    precision=round(tp / (tp + fp), 4),
    confusion=dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)),
)
json.dump(m, open("results/metrics.json", "w"), indent=1)
print(json.dumps(m, indent=1))

# confusion matrix picture
fig, ax = plt.subplots(figsize=(4, 4))
cm = np.array([[tn, fp], [fn, tp]])
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks([0, 1], CLASSES)
ax.set_yticks([0, 1], CLASSES)
ax.set_xlabel("predicted")
ax.set_ylabel("actual")
ax.set_title("test set confusion matrix")
fig.tight_layout()
fig.savefig("results/confusion_matrix.png", dpi=150)

# roc curve
fpr, tpr, _ = roc_curve(y, probs)
fig, ax = plt.subplots(figsize=(4, 4))
ax.plot(fpr, tpr, label=f"AUC = {m['roc_auc']:.3f}")
ax.plot([0, 1], [0, 1], "--", color="gray")
ax.set_xlabel("false positive rate")
ax.set_ylabel("true positive rate")
ax.set_title("ROC curve (test set)")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig("results/roc_curve.png", dpi=150)

# a few grad-cam examples: 3 correct pneumonia, 3 correct normal
cam = GradCAM(model, model.layer4)
picks = list(np.where((y == 1) & (pred == 1))[0][:3]) + list(np.where((y == 0) & (pred == 0))[0][:3])
fig, axes = plt.subplots(2, 6, figsize=(15, 5.5))
for col, i in enumerate(picks):
    x = test_ds[i][0].unsqueeze(0).to(device)
    heat, p = cam(x, target_class=1)  # always show "where does it see pneumonia"
    axes[0, col].imshow(test_ds.images[i], cmap="gray")
    axes[0, col].set_title(f"actual: {CLASSES[y[i]]}", fontsize=9)
    # scale by the probability so normal x-rays dont show a bright heatmap made of tiny noise
    axes[1, col].imshow(overlay(test_ds.images[i], heat * p[1]))
    axes[1, col].set_title(f"pneumonia prob {p[1]:.2f}", fontsize=9)
    for r in range(2):
        axes[r, col].axis("off")
fig.suptitle("grad-cam: where the model looks for pneumonia")
fig.tight_layout()
fig.savefig("results/gradcam_examples.png", dpi=120)
print("saved pictures in results/")
