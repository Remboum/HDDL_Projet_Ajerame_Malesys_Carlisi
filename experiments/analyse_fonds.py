"""Détail par classe de l'expérience experiments/fonds_reels.py (à lancer après elle).

    .venv/bin/python experiments/analyse_fonds.py

Rappel     : part des vraies images d'une classe qui sont bien reconnues.
Précision  : quand le modèle prédit cette classe, part des fois où il a raison.
F1         : résume les deux ; ne monte pas si le modèle prédit juste la classe plus souvent.
"""
import json

import numpy as np

from hddl import visda

CLASSES = visda.CLASSES
CONDITIONS = ("reel", "blanc", "fonds", "pre")
OUT = visda.DATA.parent / "results" / "fonds_reels"


def table(title, values):
    """values : {condition: (seeds, classes)}, en moyenne sur les seeds."""
    print(f"\n{title}\n{'':<12}" + "".join(f"{c:>8}" for c in CONDITIONS))
    for i, name in enumerate(CLASSES):
        print(f"{name:<12}" + "".join(f"{100 * values[c][:, i].mean():8.1f}" for c in CONDITIONS))


if __name__ == "__main__":
    results = {c: [json.loads(p.read_text()) for p in sorted(OUT.glob(f"{c}_s*.json"))]
               for c in CONDITIONS}
    cm = {c: np.array([r["cm"] for r in rs], float) for c, rs in results.items()}
    good = {c: np.einsum("sii->si", m) for c, m in cm.items()}
    recall = {c: good[c] / cm[c].sum(2) for c in CONDITIONS}
    precision = {c: good[c] / cm[c].sum(1) for c in CONDITIONS}
    f1 = {c: 2 * good[c] / (cm[c].sum(1) + cm[c].sum(2)) for c in CONDITIONS}

    print("balanced accuracy de chaque seed (%)")
    for c, rs in results.items():
        print(f"  {c:<6}", "  ".join(f"{100 * r['test_bal_acc']:.1f}" for r in rs))
    table("rappel (%)", recall)
    table("précision (%)", precision)
    table("F1 (%)", f1)

    print("\nrecouvrement de concepts réel / synthétique (0 à 1), selon les images synthétiques montrées")
    for c, rs in results.items():
        for kind in ("blanc", "fonds"):
            overlap = np.array([r["overlap"][kind] for r in rs])
            print(f"  modèle {c:<6} images {kind:<6} moyenne {overlap.mean():.2f}   "
                  f"vélo {overlap[:, CLASSES.index('bicycle')].mean():.2f}")
