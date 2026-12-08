"""Choix et chargement des images : 3 classes de VisDA, toujours le même nombre d'images par classe.

Attention aux noms des dossiers de VisDA :
    data/train/       = images SYNTHÉTIQUES (rendus 3D)
    data/validation/  = images RÉELLES (photos)
    data/synth_fond/  = les mêmes rendus 3D avec une photo en fond (créé par fonds.py)
"""
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image


# ---------- Paramètres ----------

DATA = Path(__file__).resolve().parent / "data"
CLASSES = ["horse", "car", "truck"]  # label d'une image = position de sa classe dans la liste

FOLDERS = {
    "reel": DATA / "validation",
    "3d": DATA / "train",
    "3d_fond": DATA / "synth_fond",
}

# Nombre d'images PAR CLASSE
N_VAL = 704
N_TEST = 704
N_REAL = 3000                # photos réelles d'entraînement
STEP = 3000                  # taille d'un palier synthétique
LEVELS = [3000, 6000, 9000]  # paliers synthétiques

IMAGE_SIZE = 128


# ---------- Choix des images (chemins seulement) ----------

def shuffled(kind, name):
    """Images d'une classe dans un ordre mélangé, mais toujours le même."""
    paths = sorted((FOLDERS[kind] / name).iterdir())
    random.Random(0).shuffle(paths)
    return paths


def real_paths(part):
    """{classe: chemins} des photos réelles, pour part = "val", "test" ou "train".

    Dans l'ordre mélangé, les photos sont découpées en [val | test | train].
    """
    starts = {"val": 0, "test": N_VAL, "train": N_VAL + N_TEST}
    sizes = {"val": N_VAL, "test": N_TEST, "train": N_REAL}
    start, size = starts[part], sizes[part]
    return {name: shuffled("reel", name)[start:start + size] for name in CLASSES}


def synth_paths(kind, start, stop):
    """{classe: chemins} des images synthétiques n° start à stop, pour kind = "3d" ou "3d_fond".

    "3d" et "3d_fond" donnent les mêmes objets : on choisit dans les rendus 3D,
    puis on prend le fichier du même nom dans le dossier demandé.
    """
    paths = {}
    for name in CLASSES:
        chosen = shuffled("3d", name)[start:stop]
        paths[name] = [FOLDERS[kind] / name / p.name for p in chosen]
    return paths


# ---------- Chargement en mémoire ----------

def read_image(path):
    """Une image redimensionnée, au format (3, H, W)."""
    with Image.open(path) as image:
        image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    return np.array(image).transpose(2, 0, 1)


def load(*groups):
    """Charge des groupes {classe: chemins}, l'un après l'autre -> (images uint8, labels)."""
    paths, labels = [], []
    for group in groups:
        for label, name in enumerate(CLASSES):
            for path in group[name]:
                paths.append(path)
                labels.append(label)

    images = np.empty((len(paths), 3, IMAGE_SIZE, IMAGE_SIZE), np.uint8)
    with ThreadPoolExecutor(8) as pool:  # lecture des fichiers en parallèle
        for i, image in enumerate(pool.map(read_image, paths)):
            images[i] = image

    return torch.from_numpy(images), torch.tensor(labels)
