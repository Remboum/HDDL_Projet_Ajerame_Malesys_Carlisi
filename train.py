"""Entraîne tous les modèles, puis les évalue sur des photos réelles jamais vues (le test).

Les noms des fichiers, et leur nom dans la présentation :
    baseline              Référence    3000 photos réelles par classe
    finetune_3d_N         A            la référence, fine-tunée un peu (lr 1e-5, 5 epochs) avec N images 3D par classe (10 à 1000)
    melange_3d_N          B            réel et N images 3D par classe mélangés, depuis zéro
    phase1_3d_N + 3d_puis_reel_N   C   N images 3D depuis zéro (phase1), puis fine-tuning sur les 3000 photos réelles
    reel_puis_3d_N        ancien A     la référence, puis +3000 images 3D par classe, trois fois de suite (annexe)
    ..._3d_fond_...                    les mêmes, avec les images 3D + fond

    .venv/bin/python train.py      # un fichier par modèle dans results/, les poids dans runs/

Interrompu ? Relancer la même commande : les modèles finis ne sont pas refaits.
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models, transforms

import data

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED, BATCH = 0, 64
LR, LR_FINETUNE = 1e-3, 1e-4  # depuis zéro / à partir d'un modèle déjà entraîné
LR_SMALL, EPOCHS_SMALL = 1e-5, 5  # fine-tuning léger : on ajuste un peu le modèle réel...
FEW = (10, 25, 50, 100, 1000)     # ... avec quelques images synthétiques par classe


def new_model():
    """ResNet-18 depuis zéro, toujours avec les mêmes poids de départ."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    normalize = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    return nn.Sequential(normalize, models.resnet18(num_classes=len(data.CLASSES))).to(DEVICE)


def batches(images, labels, order):
    for idx in order.split(BATCH):
        yield images[idx].to(DEVICE).float() / 255, labels[idx].to(DEVICE)


@torch.no_grad()
def confusion(model, images, labels):
    """Matrice de confusion : lignes = vraie classe, colonnes = classe prédite."""
    model.eval()
    matrix = torch.zeros(len(data.CLASSES), len(data.CLASSES), dtype=int)
    for x, y in batches(images, labels, torch.arange(len(labels))):
        for true, predicted in zip(y.tolist(), model(x).argmax(1).tolist()):
            matrix[true, predicted] += 1
    return matrix


def accuracy(matrix):
    return (matrix.trace() / matrix.sum()).item()


def fit(model, train_set, val_set, epochs, lr, keep_best=True):
    """Entraîne `model`. Renvoie (modèle, temps en secondes, accuracy de validation par epoch).

    keep_best : garde la meilleure epoch en validation, sinon la dernière.
    """
    images, labels = train_set
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    history, best = [], None
    start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        for x, y in batches(images, labels, torch.randperm(len(labels))):
            loss = nn.functional.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        history.append(accuracy(confusion(model, *val_set)))
        if keep_best and history[-1] == max(history):
            best = copy.deepcopy(model.state_dict())
        print(f"  epoch {epoch + 1}/{epochs}  validation {history[-1]:.3f}", flush=True)
    if keep_best:
        model.load_state_dict(best)
    return model, time.perf_counter() - start, history


def main(epochs, out, runs):
    out.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    val, test = data.load(data.real_paths("val")), data.load(data.real_paths("test"))

    def step(name, train_set, start=None, lr=None, n_epochs=None, **options):
        """Une étape : entraîne à partir du modèle `start` (None = zéro), évalue, enregistre."""
        result_file = out / f"{name}.json"
        if result_file.is_file():
            return name
        print(f"=== {name} : {len(train_set[1])} images, départ : {start or 'zéro'}", flush=True)
        model, total = new_model(), 0
        if start:
            model.load_state_dict(torch.load(runs / f"{start}.pt", map_location=DEVICE))
            total = json.loads((out / f"{start}.json").read_text())["total_seconds"]
        model, seconds, history = fit(model, train_set, val, n_epochs or epochs,
                                      lr or (LR_FINETUNE if start else LR), **options)
        result = {"name": name, "start": start, "n_images": len(train_set[1]), "val": history,
                  "seconds": seconds, "total_seconds": total + seconds}  # total = depuis zéro
        matrix = confusion(model, *test)
        result |= {"test_accuracy": accuracy(matrix), "confusion": matrix.tolist()}
        print(f"  test {result['test_accuracy']:.3f}, {seconds / 60:.1f} min", flush=True)
        torch.save(model.state_dict(), runs / f"{name}.pt")
        result_file.write_text(json.dumps(result))
        return name

    n_real, n_classes = data.N_REAL * len(data.CLASSES), len(data.CLASSES)

    def methods(kind):
        """Les trois méthodes pour un type de synthétique."""
        # un seul tableau : [réel | 3D n° 0-3000 | 3D n° 3000-6000 | 3D n° 6000-9000]
        packs = [data.synth_paths(kind, n - data.STEP, n) for n in data.LEVELS]
        images, labels = data.load(data.real_paths("train"), *packs)
        part = lambda start, stop: (images[start:stop], labels[start:stop])
        real = part(0, n_real)

        previous = step("baseline", real)  # la même pour les deux types : entraînée une seule fois
        for n in data.LEVELS:
            end = n_real + n * n_classes
            previous = step(f"reel_puis_{kind}_{n}", part(end - data.STEP * n_classes, end), start=previous)
            step(f"melange_{kind}_{n}", part(0, end))
            # phase 1 : dernière epoch gardée, pour que le réel ne serve qu'en phase 2
            first = step(f"phase1_{kind}_{n}", part(n_real, end), keep_best=False)
            step(f"{kind}_puis_reel_{n}", real, start=first)
        # fine-tuning léger : le modèle réel, ajusté un peu avec n images synthétiques par classe (chaque n part du modèle réel)
        for n in FEW:
            step(f"finetune_{kind}_{n}", data.load(data.synth_paths(kind, 0, n)), start="baseline", lr=LR_SMALL, n_epochs=EPOCHS_SMALL)

    for kind in ("3d", "3d_fond"):
        methods(kind)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20, help="par étape")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    main(**vars(parser.parse_args()))
