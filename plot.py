"""Lit results/*.json : trace figures/resultats.png (les 3 graphiques A, B, C de la présentation) et affiche le tableau complet.

    .venv/bin/python plot.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data
from train import FEW  # paliers du fine-tuning léger


# ---------- Paramètres ----------

# Un panneau par méthode :
# (titre, nom des fichiers, paliers en images synthétiques par classe, ce qu'on ajoute, axe y zoomé)
PANELS = [
    ("A. Fine-tuning léger", "finetune_{}_{}", FEW,
     "le modèle réel, fine-tuné avec N images 3D par classe", (45, 80)),
    ("B. Mélangés", "melange_{}_{}", data.LEVELS,
     "3000 vraies photos + N images 3D par classe", (66, 78)),
    ("C. 3D puis réel", "{}_puis_reel_{}", data.LEVELS,
     "N images 3D par classe, puis 3000 vraies photos", (66, 78)),
]

# Type de synthétique : (légende, couleur, marqueur)
KINDS = {
    "3d": ("3D", "#D9822B", "o"),
    "3d_fond": ("3D + fond", "#2A9D8F", "s"),
}

# Couleurs du graphique
INK = "#1F2328"
GREY = "#6E7781"
GRID = "#ECEEF0"
REAL = "#2F5D8A"


def acc(results, name):
    """Accuracy de test d'un modèle, en %."""
    return 100 * results[name]["test_accuracy"]


def french(number):
    """1 chiffre après la virgule, avec une virgule : 74.04 -> "74,0"."""
    return f"{number:.1f}".replace(".", ",")


# ---------- Figure ----------

def style(ax, title, xlabel, ticks, ylim):
    """Mise en forme d'un panneau."""
    ax.set_title(title, loc="left", color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=GREY)
    ax.set_xticks(range(len(ticks)), ticks)
    ax.set_ylim(*ylim)  # axes zoomés : ne pas comparer les panneaux à l'œil
    ax.margins(x=0.08)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=GREY, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#D0D7DE")


def plot(results, save_to):
    """Un point = un modèle, testé sur les 2112 vraies photos du test. Le point 0 = le modèle réel seul."""
    baseline = acc(results, "baseline")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")

    for ax, (title, pattern, levels, xlabel, ylim) in zip(axes, PANELS):
        ax.axhline(baseline, color=REAL, lw=1.5, ls="--", label=f"réel seul ({french(baseline)} %)")

        for kind, (label, color, marker) in KINDS.items():
            scores = [baseline] + [acc(results, pattern.format(kind, n)) for n in levels]
            ax.plot(scores, color=color, marker=marker, lw=2, ms=7, mec="white", mew=1.5, label=label)

            # Valeur du dernier point, au-dessus s'il dépasse la référence, en dessous sinon
            last = scores[-1]
            offset = 8 if last > baseline else -16
            ax.annotate(french(last), (len(scores) - 1, last), ha="center", color=color,
                        fontweight="bold", xytext=(0, offset), textcoords="offset points")

        ticks = ["0", *map(str, levels)]  # paliers à intervalles égaux, comme sur les slides
        style(ax, title, xlabel, ticks, ylim)

    axes[0].set_ylabel("accuracy sur les vraies photos du test (%)", color=GREY)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside upper left", ncols=3, frameon=False)
    save_to.parent.mkdir(exist_ok=True)
    fig.savefig(save_to, dpi=110)


# ---------- Tableau ----------

def table(results):
    """Tableau Markdown de tous les modèles. Temps total = depuis zéro, étapes précédentes comprises."""
    n_classes = len(data.CLASSES)
    print("| Modèle | Synthétiques par classe | Accuracy test | "
          + " | ".join(data.CLASSES) + " | Temps de l'étape | Temps total |")
    print("|---|---|---:|" + "---:|" * n_classes + "---:|---:|")

    # Les 3 méthodes des graphiques, puis les modèles en plus (phase 1 de C, ancien A)
    groups = [(title, pattern, levels) for title, pattern, levels, _, _ in PANELS]
    groups += [
        ("C, phase 3D seule (avant le réel)", "phase1_{}_{}", data.LEVELS),
        ("Ancien A : fine-tuning lourd", "reel_puis_{}_{}", data.LEVELS),
    ]

    # Une ligne = (titre, images synthétiques par classe, nom du fichier)
    rows = [("Réel seul (référence)", 0, "baseline")]
    for title, pattern, levels in groups:
        for kind in KINDS:
            for n in levels:
                rows.append((f"{title}, {KINDS[kind][0]}", n, pattern.format(kind, n)))

    for title, n, name in rows:
        r = results[name]
        # accuracy de chaque classe = diagonale / total de la ligne de la matrice de confusion
        per_class = [row[i] / sum(row) for i, row in enumerate(r["confusion"])]
        cells = [f"{100 * v:.1f} %" for v in (r["test_accuracy"], *per_class)]
        times = [f"{r[key] / 60:.1f} min" for key in ("seconds", "total_seconds")]
        print(f"| {title} | {n} | " + " | ".join(cells + times).replace(".", ",") + " |")


# ---------- Programme principal ----------

def read_results(folder):
    """{nom du modèle: résultats} pour tous les fichiers de train.py (sans celui de concepts.py)."""
    results = {}
    for path in folder.glob("*.json"):
        if path.stem != "concepts":
            results[path.stem] = json.loads(path.read_text())
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figure", type=Path, default=Path("figures/resultats.png"))
    args = parser.parse_args()

    results = read_results(args.results)
    table(results)
    plot(results, args.figure)
