"""Colle les objets synthétiques de VisDA (fond blanc) sur de vraies photos.

Fonds : photos d'Imagenette (églises, balles de golf, chiens, parachutes), donc aucune image
de VisDA en plus et aucune fuite depuis la validation ou le test. Limite : quelques fonds
contiennent des personnes, une classe de VisDA.
"""
import random
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import imagenette, visda

OUT = visda.DATA / "visda_fonds_reels"
BACKGROUNDS = ("church", "golf_ball", "springer", "parachute")


@lru_cache
def backgrounds():
    root = imagenette.download() / "train"
    return [p for c in BACKGROUNDS for p in sorted((root / imagenette.CLASSES[c]).glob("*.JPEG"))]


def object_mask(image, tolerance=2):
    """Masque (H, W) de l'objet : tout sauf la zone claire et lisse reliée au bord de l'image,
    et sauf le blanc pur enfermé dans l'objet."""
    h, w = image.shape[:2]
    smooth = cv2.GaussianBlur(image, (3, 3), 0)
    filled = np.zeros((h + 2, w + 2), np.uint8)
    border = [(x, y) for x in range(0, w, 8) for y in (0, h - 1)]
    border += [(x, y) for y in range(0, h, 8) for x in (0, w - 1)]
    for x, y in border:
        if filled[y + 1, x + 1] == 0 and smooth[y, x].min() > 150:
            cv2.floodFill(smooth, filled, (x, y), 0, (tolerance,) * 3, (tolerance,) * 3,
                          4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
    # zones enfermées (intérieur des roues, entre les rayons) : même blanc que le fond
    enclosed = smooth.min(axis=2) >= 238
    mask = ((filled[1:-1, 1:-1] == 0) & ~enclosed).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def paste(image, background):
    """Objet de `image` sur `background`. Au bord de l'objet, produit des deux images :
    le liseré blanc disparaît sans effacer les parties fines (cadres de vélo)."""
    background = cv2.resize(background, image.shape[1::-1], interpolation=cv2.INTER_AREA)
    mask = object_mask(image)
    inside = cv2.erode(mask, np.ones((5, 5), np.uint8))
    product = (image.astype(np.float32) * background / 255).astype(np.uint8)
    out = np.where(mask[..., None] > 0, product, background)
    return np.where(inside[..., None] > 0, image, out)


def composite(path):
    """Chemin de la version « fond réel » d'une image synthétique (créée une seule fois).

    Le fond dépend seulement du nom de l'image : même image = même fond.
    """
    path = Path(path)
    out = OUT / path.parent.name / f"{path.stem}.png"
    if not out.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        background = random.Random(path.name).choice(backgrounds())
        cv2.imwrite(str(out), paste(cv2.imread(str(path)), cv2.imread(str(background))))
    return out
