"""Ajoute un fond aux images 3D : on remplace le blanc par une photo de paysage.

    1. masque  : un pixel presque blanc est du fond, le reste est l'objet
    2. collage : le fond est remplacé par une photo
    3. bords   : le masque est un peu flouté, pour un contour moins net

Les photos viennent de Places365 (paysages avec peu de véhicules). Les 3 classes utilisent les mêmes
photos, tirées au hasard : le fond ne donne donc aucun indice sur la classe.

    .venv/bin/python fonds.py          # toutes les images utiles, dans data/synth_fond/
    .venv/bin/python fonds.py --n 10   # 10 par classe, pour regarder figures/exemples.png
"""
import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from torchvision.datasets import Places365

import data


# ---------- Paramètres ----------

# Scènes de Places365 utilisées comme fonds (champs, forêts, déserts, routes de campagne)
SCENES = [
    "/f/field/wild",
    "/f/field/cultivated",
    "/f/field_road",
    "/f/forest_road",
    "/f/forest_path",
    "/d/desert_road",
    "/d/desert/vegetation",
    "/d/desert/sand",
    "/h/hayfield",
    "/w/wheat_field",
]

WHITE = 225     # niveau de gris : au-dessus c'est le fond blanc, en dessous c'est l'objet
MAX_HOLE = 600  # les trous du masque plus petits que ça (en pixels) sont rebouchés


# ---------- Photos de fond ----------

@lru_cache
def backgrounds():
    """Chemins des photos de paysage (100 par scène). Télécharge Places365 la première fois."""
    root = data.DATA / "places365"
    already_downloaded = (root / "val_256").is_dir()
    places = Places365(root, split="val", small=True, download=not already_downloaded)

    wanted_labels = {places.class_to_idx[scene] for scene in SCENES}
    return [path for path, label in places.imgs if label in wanted_labels]


# ---------- 1. Masque de l'objet ----------

def object_mask(image):
    """Masque de l'objet : 1 sur l'objet, 0 sur le fond blanc."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    mask = (gray < WHITE).astype(np.uint8)

    # Les petits reflets blancs sur l'objet ne sont pas du fond : on les rebouche.
    # On cherche les zones blanches connexes, et on remplit celles qui sont petites.
    _, zone_of_pixel, stats, _ = cv2.connectedComponentsWithStats(1 - mask)
    zone_is_small = stats[:, cv2.CC_STAT_AREA] < MAX_HOLE
    mask[zone_is_small[zone_of_pixel]] = 1
    return mask


# ---------- 2 et 3. Collage sur la photo, bords adoucis ----------

def crop_to_shape(photo, height, width):
    """Bande centrale de la photo aux proportions du rendu, redimensionnée à sa taille."""
    band_height = photo.shape[1] * height // width
    top = (photo.shape[0] - band_height) // 2
    band = photo[top:top + band_height]
    return cv2.resize(band, (width, height))


def add_background(image, photo):
    """Colle l'objet du rendu 3D `image` sur la photo de paysage `photo`."""
    height, width = image.shape[:2]
    photo = crop_to_shape(photo, height, width)

    # Masque flouté : sur les bords, on mélange progressivement l'objet et la photo
    mask = object_mask(image).astype(np.float32)
    alpha = cv2.GaussianBlur(mask, (5, 5), 0)[..., None]

    blended = alpha * image + (1 - alpha) * photo
    return blended.astype(np.uint8)


def create(job):
    """Crée une image avec fond, si elle n'existe pas déjà.

    job = (chemin du rendu 3D, chemin de l'image à créer).
    Le fond est tiré au hasard à partir du nom du rendu : on obtient donc toujours le même résultat.
    """
    source, target = job
    if target.is_file():
        return

    photo_path = random.Random(source.name).choice(backgrounds())
    image = cv2.imread(str(source))
    photo = cv2.imread(str(photo_path))

    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), add_background(image, photo))


# ---------- Figure d'exemples ----------

def show_examples(n=4):
    """figures/exemples.png : par classe, des photos réelles, des rendus 3D, et les mêmes avec fond."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {"reel": "réel", "3d": "3D", "3d_fond": "3D + fond"}
    real = data.real_paths("train")

    n_rows = len(data.CLASSES) * len(titles)
    fig, axes = plt.subplots(n_rows, n, figsize=(2.6 * n, 14), layout="constrained")

    # Pour chaque classe, 3 lignes : réel, 3D, 3D + fond
    for i, name in enumerate(data.CLASSES):
        for j, kind in enumerate(titles):
            row = axes[3 * i + j]
            if kind == "reel":
                paths = real[name]
            else:
                paths = data.synth_paths(kind, 0, n)[name]

            for ax, path in zip(row, paths):
                ax.imshow(plt.imread(path))
                ax.set(xticks=[], yticks=[])
            row[0].set_ylabel(f"{name}\n{titles[kind]}")

    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/exemples.png", dpi=80)


# ---------- Programme principal ----------

def make_jobs(n):
    """Les tâches (rendu 3D, image avec fond à créer) pour les n premiers rendus de chaque classe."""
    sources = data.synth_paths("3d", 0, n)
    targets = data.synth_paths("3d_fond", 0, n)
    jobs = []
    for name in data.CLASSES:
        jobs += zip(sources[name], targets[name])
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=max(data.LEVELS), help="images par classe")
    n = parser.parse_args().n

    jobs = make_jobs(n)
    backgrounds()  # télécharge les photos une seule fois, avant de lancer les processus
    with ProcessPoolExecutor() as pool:
        list(pool.map(create, jobs, chunksize=50))

    show_examples()
    print(f"{len(jobs)} images dans {data.FOLDERS['3d_fond']}, exemples dans figures/exemples.png")
