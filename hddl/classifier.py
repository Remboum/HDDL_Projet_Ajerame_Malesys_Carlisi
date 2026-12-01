"""Classifieur d'images minimal (PyTorch), compatible Xplique.

Convention : les images sortent du DataLoader en float dans [0, 1], forme (N, C, H, W).
La normalisation ImageNet est faite DANS le modèle : Xplique peut donc perturber
directement les pixels de l'image.
"""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- Données ----------

class ImageFolderClasses(datasets.ImageFolder):
    """ImageFolder (root/<classe>/*.jpg) limité aux classes demandées.

    Le label d'une classe est sa position dans la liste `classes`.
    """

    def __init__(self, root, classes=None, transform=None):
        self.wanted = classes
        super().__init__(root, transform=transform)

    def find_classes(self, directory):
        if self.wanted is None:
            return super().find_classes(directory)
        return list(self.wanted), {c: i for i, c in enumerate(self.wanted)}


def make_loader(root, classes=None, image_size=128, batch_size=32, shuffle=False):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),  # -> [0, 1]
    ])
    dataset = ImageFolderClasses(root, classes, transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=4)


# ---------- Modèle ----------

class Normalize(nn.Module):
    def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def build_model(num_classes, arch="resnet18", pretrained=False):
    net = models.get_model(arch, weights="DEFAULT" if pretrained else None)
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    return nn.Sequential(Normalize(), net)


# ---------- Entraînement / évaluation ----------

def train(model, loader, epochs=5, lr=1e-3, device=DEVICE):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, seen = 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        print(f"epoch {epoch}/{epochs}  loss {total_loss / seen:.3f}  train acc {correct / seen:.3f}")
    return model.eval()


@torch.no_grad()
def predict(model, loader, device=DEVICE):
    """Renvoie (y_true, y_pred) en NumPy."""
    model.to(device).eval()
    y_true, y_pred = [], []
    for x, y in loader:
        y_pred.append(model(x.to(device)).argmax(1).cpu())
        y_true.append(y)
    return torch.cat(y_true).numpy(), torch.cat(y_pred).numpy()


def confusion_matrix(model, loader, device=DEVICE):
    """Lignes = vraie classe, colonnes = classe prédite."""
    n = len(loader.dataset.classes)
    y_true, y_pred = predict(model, loader, device)
    return np.bincount(y_true * n + y_pred, minlength=n * n).reshape(n, n)


def accuracy(cm):
    return float(np.trace(cm) / cm.sum())


# ---------- Sauvegarde ----------

def save(model, path, classes, arch="resnet18"):
    torch.save({"state_dict": model.state_dict(), "classes": list(classes), "arch": arch}, path)


def load(path, device=DEVICE):
    """Renvoie (modèle en mode eval, liste des classes)."""
    ckpt = torch.load(path, map_location="cpu")
    model = build_model(len(ckpt["classes"]), ckpt["arch"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["classes"]
