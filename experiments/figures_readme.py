"""Les deux figures du README (dans figures/).

    .venv/bin/python experiments/figures_readme.py

exemples.png       : réel, synthétique et synthétique collé sur une vraie photo
velo_concepts.png  : le concept principal des vrais vélos et celui des vélos synthétiques,
                     pour le modèle entraîné sur réel + synthétique (experiments/fonds_reels.py, seed 0)
"""
import tensorflow as tf  # noqa: F401  (avant torch, recommandé par Xplique)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from hddl import classifier as clf
from hddl import composite, concepts, visda

CLASSES = visda.CLASSES
ROOT = visda.DATA.parent
FIGURES = ROOT / "figures"


def examples(classes=("bicycle", "car", "aeroplane", "horse", "knife", "truck")):
    test, synth = visda.real_splits(CLASSES)["test"], visda.list_images(visda.SYNTH)
    fig, axes = plt.subplots(3, len(classes), figsize=(1.8 * len(classes), 5.6))
    for col, name in enumerate(classes):
        path = visda._shuffled(synth[name], 0, name)[0]
        for ax, p in zip(axes[:, col], (test[name][0], path, composite.composite(path))):
            ax.imshow(Image.open(p).convert("RGB").resize((256, 256)))
            ax.set(xticks=[], yticks=[])
        axes[0, col].set_title(name)
    for ax, label in zip(axes[:, 0], ("réel", "synthétique", "synthétique\nsur vraie photo")):
        ax.set_ylabel(label)
    fig.tight_layout()
    fig.savefig(FIGURES / "exemples.png", dpi=90)


def bike(model_name="blanc_s0.pt", n=120, n_concepts=30, cols=7):
    model, _ = clf.load(ROOT / "runs/fonds_reels" / model_name)
    test, synth = visda.real_splits(CLASSES)["test"], visda.list_images(visda.SYNTH)
    x_real = concepts.load_images([p for c in CLASSES for p in test[c][:n]])
    # fin du tirage : des images synthétiques jamais vues à l'entraînement
    x_synth = concepts.load_images([p for c in CLASSES for p in visda._shuffled(synth[c], 0, c)[-n:]])
    craft = concepts.holistic_craft(model, n_concepts)
    craft.fit(torch.cat([x_real, x_synth]))
    b = CLASSES.index("bicycle")
    data = {}
    for kind, x in (("vrais vélos", x_real), ("vélos synthétiques", x_synth)):
        x = x[b * n:(b + 1) * n]
        u = np.asarray(craft.transform(x))
        contrib = concepts.contributions_all(model, craft, u)[:, b]
        share = contrib.mean(0).clip(0)
        data[kind] = x, u, contrib, share / share.sum()
    tops = {kind: int(d[3].argmax()) for kind, d in data.items()}
    fig = plt.figure(figsize=(1.7 * cols, 4.6), layout="constrained")
    for sub, (kind, (x, u, contrib, _)) in zip(fig.subfigures(2, 1), data.items()):
        row = sub.subplots(1, cols)
        k = tops[kind]
        shares = ", ".join(f"{d[3][k]:.0%} chez les {other}" for other, d in data.items())
        for ax, i in zip(row, np.argsort(contrib[:, k])[::-1]):
            heat = tf.image.resize(u[i, ..., k][..., None], (128, 128), "bicubic")[..., 0]
            ax.imshow(x[i].permute(1, 2, 0))
            ax.imshow(heat, cmap="jet", alpha=0.35, vmin=0, vmax=u[i, ..., k].max() + 1e-8)
            ax.axis("off")
        sub.suptitle(f"Concept principal des {kind}. Part dans le score « bicycle » : {shares}",
                     fontsize=11)
        print(kind, f"C{k}", shares)
    fig.savefig(FIGURES / "velo_concepts.png", dpi=90)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    examples()
    bike()
