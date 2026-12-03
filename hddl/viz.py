"""Visualisation rapide d'images d'Imagenette (pratique dans un notebook).

    from hddl.viz import show_samples
    show_samples()                        # 1 image de chaque classe
    show_samples("gas_pump", n=8)         # 8 images d'une classe
    show_samples(["church", "parachute"], n=4, split="val", seed=0)
    show_samples(save_to="results/exemples.png")   # sauvegarde aussi la figure
"""
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from . import imagenette


def _finish(fig, save_to):
    """Sauvegarde si demandé puis affiche. Ne renvoie rien : sinon Jupyter affiche
    la dernière figure d'une cellule en double."""
    fig.tight_layout()
    if save_to:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=150, bbox_inches="tight")
    plt.show()


def sample_paths(classes=None, n=1, split="train", seed=None):
    """Renvoie {nom de classe: [n chemins d'images tirés au hasard]}.

    classes : None (toutes), un nom ("gas_pump") ou une liste de noms.
    seed    : None = d'autres images à chaque appel, un entier = toujours les mêmes.
    """
    if classes is None:
        classes = list(imagenette.CLASSES)
    elif isinstance(classes, str):
        classes = [classes]
    root = imagenette.download() / split
    rng = random.Random(seed)
    out = {}
    for name in classes:
        if name not in imagenette.CLASSES:
            raise ValueError(f"Classe inconnue : {name}. Choix : {list(imagenette.CLASSES)}")
        files = sorted((root / imagenette.CLASSES[name]).glob("*.JPEG"))
        out[name] = rng.sample(files, min(n, len(files)))
    return out


def show_samples(classes=None, n=1, split="train", seed=None, cols=8, size=2.0, save_to=None):
    """Affiche n images par classe : une ligne par classe (retour à la ligne après `cols`).

    save_to : chemin d'image (.png) pour sauvegarder la figure (optionnel).
    """
    paths = sample_paths(classes, n, split, seed)
    if n == 1:  # une image par classe : toutes les classes sur une même grille
        grid = [[(name, p) for name, ps in paths.items() for p in ps]]
    else:
        grid = [[(name, p) for p in ps] for name, ps in paths.items()]
    cols = min(cols, max(len(row) for row in grid))
    # découpe chaque ligne en morceaux de `cols` images
    rows = [row[i:i + cols] for row in grid for i in range(0, len(row), cols)]

    fig, axes = plt.subplots(len(rows), cols, figsize=(size * cols, size * len(rows)),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for r, row in enumerate(rows):
        for c, (name, path) in enumerate(row):
            ax = axes[r][c]
            ax.imshow(Image.open(path).convert("RGB"))
            ax.set_title(name, fontsize=9)
    _finish(fig, save_to)


def show_visda(classes=("car", "truck"), n=6, seed=None, cols=8, size=2.0, save_to=None):
    """Pour chaque classe : une ligne d'images RÉELLES puis une ligne de SYNTHÉTIQUES."""
    from . import visda

    real, synth = visda.list_images(visda.REAL), visda.list_images(visda.SYNTH)
    rng = random.Random(seed)
    rows = []
    for name in classes:
        for kind, pool in (("réel", real[name]), ("synth", synth[name])):
            rows.append([(f"{name} ({kind})", p) for p in rng.sample(pool, min(n, len(pool)))])
    cols = min(cols, n)
    rows = [row[i:i + cols] for row in rows for i in range(0, len(row), cols)]
    fig, axes = plt.subplots(len(rows), cols, figsize=(size * cols, size * len(rows)),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for r, row in enumerate(rows):
        for c, (title, path) in enumerate(row):
            axes[r][c].imshow(Image.open(path).convert("RGB"))
            axes[r][c].set_title(title, fontsize=8)
    _finish(fig, save_to)


def plot_confusion(cm, names, normalize=True, size=None, save_to=None):
    """Matrice de confusion : lignes = vraie classe, colonnes = classe prédite.

    normalize=True : couleurs et nombres en % de chaque vraie classe (le rappel est sur
    la diagonale) ; False : nombres d'images bruts.
    save_to : chemin d'image (.png) pour sauvegarder la figure (optionnel).
    """
    cm = np.asarray(cm)
    values = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm
    size = size or max(4, 0.7 * len(names) + 2)
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(values, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Vraie classe")
    acc = np.trace(cm) / cm.sum()
    ax.set_title(f"Matrice de confusion (accuracy {acc:.1%})")
    for i in range(len(names)):
        for j in range(len(names)):
            text = f"{values[i, j]:.0%}" if normalize else str(cm[i, j])
            color = "white" if values[i, j] > values.max() / 2 else "black"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=8)
    _finish(fig, save_to)


def plot_history(history, save_to=None):
    """Courbes d'apprentissage : loss d'entraînement, accuracy train vs validation.

    Si la validation plafonne ou baisse alors que le train monte : sur-apprentissage.
    """
    epochs = [h["epoch"] for h in history]
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 3.5))
    ax_loss.plot(epochs, [h["train_loss"] for h in history], marker="o")
    ax_loss.set(title="Loss (train)", xlabel="epoch")
    ax_acc.plot(epochs, [h["train_acc"] for h in history], marker="o", label="train")
    if "val_acc" in history[0]:
        val = [h["val_acc"] for h in history]
        ax_acc.plot(epochs, val, marker="o", label="validation (balanced)")
        best = int(np.argmax(val))
        ax_acc.scatter(epochs[best], val[best], s=150, facecolors="none", edgecolors="red",
                       zorder=3, label="meilleur epoch (gardé)")
    ax_acc.set(title="Accuracy", xlabel="epoch", ylim=(0, 1))
    ax_acc.legend()
    for ax in (ax_loss, ax_acc):
        ax.grid(alpha=0.3)
    _finish(fig, save_to)


if __name__ == "__main__":
    show_samples()
