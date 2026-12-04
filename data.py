"""Choix et chargement des images : 3 classes de VisDA, toujours le même nombre d'images par classe.

Attention aux noms des dossiers de VisDA :
    data/train/       = images SYNTHÉTIQUES (rendus 3D)
    data/validation/  = images RÉELLES (photos)
    data/synth_fond/  = les mêmes rendus 3D avec une photo en fond (créé par fonds.py)
"""
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DATA = Path(__file__).resolve().parent / "data"
CLASSES = ["horse", "car", "truck"]  # label = position dans la liste
FOLDERS = {"reel": DATA / "validation", "3d": DATA / "train", "3d_fond": DATA / "synth_fond"}

# Nombre d'images PAR CLASSE
N_VAL, N_TEST, N_REAL = 704, 704, 3000
STEP = 3000                      # taille d'un palier synthétique
LEVELS = [3000, 6000, 9000]      # paliers synthétiques
IMAGE_SIZE = 128


def shuffled(kind, name):
    """Images d'une classe dans un ordre mélangé, mais toujours le même."""
    paths = sorted((FOLDERS[kind] / name).iterdir())
    random.Random(0).shuffle(paths)
    return paths


def real_paths(part):
    """{classe: chemins} des photos réelles, pour part = "val", "test" ou "train"."""
    start, size = {"val": (0, N_VAL), "test": (N_VAL, N_TEST), "train": (N_VAL + N_TEST, N_REAL)}[part]
    return {name: shuffled("reel", name)[start:start + size] for name in CLASSES}


def synth_paths(kind, start, stop):
    """{classe: chemins} des synthétiques n° start à stop. "3d" et "3d_fond" : mêmes objets."""
    chosen = {name: shuffled("3d", name)[start:stop] for name in CLASSES}
    return {name: [FOLDERS[kind] / name / p.name for p in paths] for name, paths in chosen.items()}


def read_image(path):
    with Image.open(path) as image:
        image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    return np.array(image).transpose(2, 0, 1)  # (3, H, W)


def load(*groups):
    """Charge des groupes {classe: chemins}, l'un après l'autre -> (images uint8, labels)."""
    samples = [(path, label) for group in groups
               for label, name in enumerate(CLASSES) for path in group[name]]
    images = np.empty((len(samples), 3, IMAGE_SIZE, IMAGE_SIZE), np.uint8)
    with ProcessPoolExecutor(8) as pool:
        for i, image in enumerate(pool.map(read_image, [path for path, _ in samples], chunksize=100)):
            images[i] = image
    return torch.from_numpy(images), torch.tensor([label for _, label in samples])
