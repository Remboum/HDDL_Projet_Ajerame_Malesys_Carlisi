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


# ---------- Paramètres ----------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
BATCH = 64

LR = 1e-3           # entraînement depuis zéro
LR_FINETUNE = 1e-4  # à partir d'un modèle déjà entraîné

# Fine-tuning léger (méthode A) : on ajuste un peu le modèle réel...
LR_SMALL = 1e-5
EPOCHS_SMALL = 5
FEW = (10, 25, 50, 100, 1000)  # ... avec quelques images synthétiques par classe


# ---------- Modèle ----------

def new_model():
    """ResNet-18 depuis zéro, toujours avec les mêmes poids de départ."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    normalize = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    resnet = models.resnet18(num_classes=len(data.CLASSES))
    return nn.Sequential(normalize, resnet).to(DEVICE)


# ---------- Évaluation ----------

def batches(images, labels, order):
    """Lots d'images dans l'ordre `order`, envoyés sur DEVICE, pixels ramenés dans [0, 1]."""
    for idx in order.split(BATCH):
        x = images[idx].to(DEVICE).float() / 255
        y = labels[idx].to(DEVICE)
        yield x, y


@torch.no_grad()
def confusion(model, images, labels):
    """Matrice de confusion : lignes = vraie classe, colonnes = classe prédite."""
    model.eval()
    n_classes = len(data.CLASSES)
    matrix = torch.zeros(n_classes, n_classes, dtype=int)
    in_order = torch.arange(len(labels))
    for x, y in batches(images, labels, in_order):
        predictions = model(x).argmax(1)
        for true, predicted in zip(y.tolist(), predictions.tolist()):
            matrix[true, predicted] += 1
    return matrix


def accuracy(matrix):
    return (matrix.trace() / matrix.sum()).item()


# ---------- Entraînement ----------

def fit(model, train_set, val_set, epochs, lr, keep_best=True):
    """Entraîne `model`. Renvoie (modèle, temps en secondes, accuracy de validation par epoch).

    keep_best : garde la meilleure epoch en validation, sinon la dernière.
    """
    images, labels = train_set
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    history = []
    best = None
    start = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        random_order = torch.randperm(len(labels))
        for x, y in batches(images, labels, random_order):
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
    seconds = time.perf_counter() - start
    return model, seconds, history


# ---------- Une étape : entraîner, évaluer, enregistrer ----------

class Steps:
    """Lance les étapes une par une. Une étape déjà faite (son fichier existe) n'est pas refaite."""

    def __init__(self, epochs, out, runs):
        self.epochs = epochs  # nombre d'epochs par défaut d'une étape
        self.out = out        # dossier des résultats (.json)
        self.runs = runs      # dossier des poids (.pt)
        out.mkdir(parents=True, exist_ok=True)
        runs.mkdir(parents=True, exist_ok=True)
        self.val = data.load(data.real_paths("val"))
        self.test = data.load(data.real_paths("test"))

    def run(self, name, train_set, start=None, lr=None, n_epochs=None, keep_best=True):
        """Entraîne à partir du modèle `start` (None = depuis zéro), évalue sur le test, enregistre.

        Renvoie `name`, pour pouvoir enchaîner : l'étape suivante peut partir de ce modèle.
        """
        result_file = self.out / f"{name}.json"
        if result_file.is_file():
            return name

        n_images = len(train_set[1])
        print(f"=== {name} : {n_images} images, départ : {start or 'zéro'}", flush=True)

        # Point de départ : zéro, ou un modèle déjà entraîné
        model = new_model()
        previous_seconds = 0
        if start:
            model.load_state_dict(torch.load(self.runs / f"{start}.pt", map_location=DEVICE))
            previous = json.loads((self.out / f"{start}.json").read_text())
            previous_seconds = previous["total_seconds"]

        # Valeurs par défaut : epochs de la ligne de commande, lr selon le point de départ
        if not n_epochs:
            n_epochs = self.epochs
        if not lr:
            lr = LR_FINETUNE if start else LR

        model, seconds, history = fit(model, train_set, self.val, n_epochs, lr, keep_best=keep_best)

        result = {
            "name": name,
            "start": start,
            "n_images": n_images,
            "val": history,
            "seconds": seconds,
            "total_seconds": previous_seconds + seconds,  # depuis zéro, étapes précédentes comprises
        }
        matrix = confusion(model, *self.test)
        result["test_accuracy"] = accuracy(matrix)
        result["confusion"] = matrix.tolist()
        print(f"  test {result['test_accuracy']:.3f}, {seconds / 60:.1f} min", flush=True)

        torch.save(model.state_dict(), self.runs / f"{name}.pt")
        result_file.write_text(json.dumps(result))
        return name


# ---------- Toutes les expériences ----------

def all_methods(steps, kind):
    """Toutes les méthodes pour un type de synthétique (kind = "3d" ou "3d_fond")."""
    n_classes = len(data.CLASSES)
    n_real = data.N_REAL * n_classes   # nombre total de photos réelles d'entraînement
    pack_size = data.STEP * n_classes  # nombre total d'images d'un palier synthétique

    # Tout est chargé dans un seul tableau : [réel | 3D n° 0-3000 | 3D n° 3000-6000 | 3D n° 6000-9000]
    packs = [data.synth_paths(kind, n - data.STEP, n) for n in data.LEVELS]
    images, labels = data.load(data.real_paths("train"), *packs)

    def part(start, stop):
        return images[start:stop], labels[start:stop]

    real = part(0, n_real)

    # Référence : la même pour les deux types, donc entraînée une seule fois
    previous = steps.run("baseline", real)

    for n in data.LEVELS:
        end = n_real + n * n_classes  # fin du palier n dans le tableau

        # Ancien A : on repart de l'étape précédente, avec les 3000 nouvelles images 3D par classe
        new_pack = part(end - pack_size, end)
        previous = steps.run(f"reel_puis_{kind}_{n}", new_pack, start=previous)

        # B : réel + n images 3D par classe, mélangés, depuis zéro
        steps.run(f"melange_{kind}_{n}", part(0, end))

        # C, phase 1 : n images 3D seules, depuis zéro.
        # On garde la dernière epoch, pour que le réel ne serve qu'en phase 2.
        phase1 = steps.run(f"phase1_{kind}_{n}", part(n_real, end), keep_best=False)

        # C, phase 2 : fine-tuning sur le réel
        steps.run(f"{kind}_puis_reel_{n}", real, start=phase1)

    # A, fine-tuning léger : le modèle réel, ajusté un peu avec n images synthétiques par classe.
    # Chaque n repart du modèle réel.
    for n in FEW:
        few_images = data.load(data.synth_paths(kind, 0, n))
        steps.run(f"finetune_{kind}_{n}", few_images, start="baseline", lr=LR_SMALL, n_epochs=EPOCHS_SMALL)


def main(epochs, out, runs):
    steps = Steps(epochs, out, runs)
    for kind in ("3d", "3d_fond"):
        all_methods(steps, kind)


# ---------- Programme principal ----------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20, help="par étape")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    main(**vars(parser.parse_args()))
