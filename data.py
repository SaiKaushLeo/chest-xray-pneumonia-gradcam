# loads the chest x-ray images from the npz file and turns them into pytorch datasets
# dataset: PneumoniaMNIST (MedMNIST v2), 224x224 version. its the Kermany pediatric
# chest x-ray set (normal vs pneumonia) resized, with their train/val/test split.
# label 0 = normal, 1 = pneumonia

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

DATA_PATH = "data/pneumoniamnist_224.npz"
CLASSES = ["Normal", "Pneumonia"]

# resnet was pretrained on imagenet so i normalize with the imagenet mean/std
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# small augmentations only. no horizontal flip because the heart is on one side
# and flipping makes x-rays that dont really exist
train_tf = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=3),  # model expects 3 channels
    transforms.RandomRotation(10),
    transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

eval_tf = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class XrayDataset(Dataset):
    def __init__(self, split, transform):
        d = np.load(DATA_PATH, allow_pickle=False)
        self.images = d[split + "_images"]          # (N, 224, 224) uint8
        self.labels = d[split + "_labels"].ravel()  # (N,)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = self.transform(self.images[i])
        y = torch.tensor(int(self.labels[i]))
        return x, y


def get_device():
    # mac m-series gpu if possible
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
