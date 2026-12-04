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

SCENES = ["/f/field/wild", "/f/field/cultivated", "/f/field_road", "/f/forest_road", "/f/forest_path",
          "/d/desert_road", "/d/desert/vegetation", "/d/desert/sand", "/h/hayfield", "/w/wheat_field"]
WHITE = 225     # au-dessus : fond blanc ; en dessous : objet
MAX_HOLE = 600  # trous du masque bouchés s'ils ont moins de pixels que ça


@lru_cache
def backgrounds():
    """Chemins des photos de paysage (100 par scène)."""
    root = data.DATA / "places365"
    places = Places365(root, split="val", small=True, download=not (root / "val_256").is_dir())
    wanted = {places.class_to_idx[scene] for scene in SCENES}
    return [path for path, label in places.imgs if label in wanted]


def object_mask(image):
    """Masque de l'objet : 1 sur l'objet, 0 sur le fond blanc."""
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    mask = (gray < WHITE).astype(np.uint8)
    # petits reflets blancs dans l'objet : on les rebouche
    _, zones, stats, _ = cv2.connectedComponentsWithStats(1 - mask)
    small = stats[:, cv2.CC_STAT_AREA] < MAX_HOLE
    mask[small[zones]] = 1
    return mask


def add_background(image, photo):
    height, width = image.shape[:2]
    band = photo.shape[1] * height // width            # bande centrale, aux proportions du rendu
    top = (photo.shape[0] - band) // 2
    photo = cv2.resize(photo[top:top + band], (width, height))
    alpha = cv2.GaussianBlur(object_mask(image).astype(np.float32), (5, 5), 0)[..., None]
    return (alpha * image + (1 - alpha) * photo).astype(np.uint8)


def create(job):
    """Crée une image. Le fond dépend seulement du nom du rendu : toujours le même résultat."""
    source, target = job
    if not target.is_file():
        photo = random.Random(source.name).choice(backgrounds())
        target.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(target), add_background(cv2.imread(str(source)), cv2.imread(str(photo))))


def show_examples(n=4):
    """figures/exemples.png : par classe, des photos réelles, des rendus 3D, et les mêmes avec fond."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {"reel": "réel", "3d": "3D", "3d_fond": "3D + fond"}
    real = data.real_paths("train")
    fig, axes = plt.subplots(len(data.CLASSES) * 3, n, figsize=(2.6 * n, 14), layout="constrained")
    for i, name in enumerate(data.CLASSES):
        for j, kind in enumerate(titles):
            paths = real[name] if kind == "reel" else data.synth_paths(kind, 0, n)[name]
            for ax, path in zip(axes[3 * i + j], paths):
                ax.imshow(plt.imread(path))
                ax.set(xticks=[], yticks=[])
            axes[3 * i + j, 0].set_ylabel(f"{name}\n{titles[kind]}")
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/exemples.png", dpi=80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=max(data.LEVELS), help="images par classe")
    n = parser.parse_args().n
    sources, targets = data.synth_paths("3d", 0, n), data.synth_paths("3d_fond", 0, n)
    jobs = [job for name in data.CLASSES for job in zip(sources[name], targets[name])]
    backgrounds()  # télécharge les photos une seule fois, avant de lancer les processus
    with ProcessPoolExecutor() as pool:
        list(pool.map(create, jobs, chunksize=50))
    show_examples()
    print(f"{len(jobs)} images dans {data.FOLDERS['3d_fond']}, exemples dans figures/exemples.png")
