"""Classifieur d'images minimal (PyTorch), compatible Xplique.

Convention : les images sortent du DataLoader en float dans [0, 1], forme (N, C, H, W).
La normalisation ImageNet est faite DANS le modèle : Xplique peut donc perturber
directement les pixels de l'image.
"""
import copy
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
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


def _transform(image_size):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),  # -> [0, 1]
    ])


def _dataset(root, classes, image_size):
    return ImageFolderClasses(root, classes, _transform(image_size))


class ImageList(Dataset):
    """Dataset à partir d'une liste [(chemin, label), ...] (ex. VisDA, réel + synthétique)."""

    def __init__(self, samples, classes, image_size=128):
        self.samples = list(samples)
        self.classes = list(classes)
        self.transform = _transform(image_size)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        with Image.open(path) as im:
            return self.transform(im.convert("RGB")), label


def loader_from_samples(samples, classes, image_size=128, batch_size=32, shuffle=False, seed=0):
    return _loader(ImageList(samples, classes, image_size), batch_size, shuffle, seed)


def _loader(dataset, batch_size, shuffle, seed=0):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=4,
                      generator=torch.Generator().manual_seed(seed))


def make_loader(root, classes=None, image_size=128, batch_size=32, shuffle=False, seed=0):
    """Un DataLoader sur tout le dossier root/<classe>/ (ex. le test)."""
    return _loader(_dataset(root, classes, image_size), batch_size, shuffle, seed)


def make_train_val_loaders(root, classes=None, image_size=128, batch_size=32,
                           val_fraction=0.1, seed=0):
    """Découpe root/ en train et validation, avec la même proportion dans chaque classe.

    Le découpage dépend seulement de `seed` : il est identique d'un appel à l'autre.
    """
    dataset = _dataset(root, classes, image_size)
    targets = np.array(dataset.targets)
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for label in range(len(dataset.classes)):
        idx = rng.permutation(np.flatnonzero(targets == label))
        n_val = round(val_fraction * len(idx))
        val_idx += idx[:n_val].tolist()
        train_idx += idx[n_val:].tolist()
    loaders = []
    for indices, shuffle in ((train_idx, True), (val_idx, False)):
        subset = Subset(dataset, indices)
        subset.classes = dataset.classes
        loaders.append(_loader(subset, batch_size, shuffle, seed))
    return tuple(loaders)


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

def set_seed(seed):
    """Rend l'initialisation du modèle et l'ordre des batchs reproductibles."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # sur GPU, cuDNN choisit sinon des algorithmes non déterministes
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train(model, train_loader, val_loader=None, epochs=5, lr=1e-3, device=DEVICE,
          checkpoint=None):
    """Entraîne le modèle. Renvoie (modèle, historique).

    Avec val_loader : mesure la validation à chaque epoch et garde à la fin les poids
    de la meilleure epoch en validation (pas forcément la dernière).
    historique : liste de {"epoch", "train_loss", "train_acc", "val_acc"}.
    val_acc est la balanced accuracy : avec une validation déséquilibrée, l'accuracy brute
    ferait garder un modèle qui répond presque toujours la classe majoritaire.

    checkpoint : fichier mis à jour à chaque epoch. S'il existe déjà, l'entraînement reprend
    après la dernière epoch finie (à n'utiliser qu'avec les mêmes données et réglages).
    """
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history, best_acc, best_state = [], -1.0, None
    start = 1
    if checkpoint:
        Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
    if checkpoint and Path(checkpoint).is_file():
        ckpt = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        history, best_acc, best_state = ckpt["history"], ckpt["best_acc"], ckpt["best_state"]
        start = len(history) + 1
        print(f"reprise à l'epoch {start} ({checkpoint})")
    for epoch in range(start, epochs + 1):
        model.train()
        total_loss, correct, seen = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        row = {"epoch": epoch, "train_loss": total_loss / seen, "train_acc": correct / seen}
        line = f"epoch {epoch}/{epochs}  loss {row['train_loss']:.3f}  train acc {row['train_acc']:.3f}"
        if val_loader is not None:
            row["val_acc"] = balanced_accuracy(confusion_matrix(model, val_loader, device))
            line += f"  val bal acc {row['val_acc']:.3f}"
            if row["val_acc"] > best_acc:
                best_acc = row["val_acc"]
                best_state = copy.deepcopy(model.state_dict())
                line += "  *"
        history.append(row)
        print(line, flush=True)
        if checkpoint:  # écrit à côté puis renomme : une coupure ne corrompt pas le fichier
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "history": history, "best_acc": best_acc, "best_state": best_state},
                       f"{checkpoint}.tmp")
            os.replace(f"{checkpoint}.tmp", checkpoint)
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"meilleure validation : {best_acc:.3f} (poids gardés, marqués *)")
    return model.eval(), history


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


def balanced_accuracy(cm):
    """Moyenne des rappels par classe : 1/nb_classes au hasard, même si les classes sont
    déséquilibrées (dans VisDA, il y a deux fois plus de car que de truck)."""
    return float(np.mean(np.diag(cm) / cm.sum(axis=1)))


# ---------- Sauvegarde ----------

def save(model, path, classes, arch="resnet18"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)  # runs/ n'existe pas sur un clone neuf
    torch.save({"state_dict": model.state_dict(), "classes": list(classes), "arch": arch}, path)


def load(path, device=DEVICE):
    """Renvoie (modèle en mode eval, liste des classes)."""
    ckpt = torch.load(path, map_location="cpu")
    model = build_model(len(ckpt["classes"]), ckpt["arch"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["classes"]
