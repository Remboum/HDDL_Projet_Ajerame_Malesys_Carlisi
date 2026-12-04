"""Lit results/*.json : trace figures/resultats.png et affiche les scores et les temps.

    .venv/bin/python plot.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data

PANELS = {"Réel, puis synthétique": "reel_puis_{}", "Réel et synthétique mélangés": "melange_{}",
          "Synthétique, puis réel": "{}_puis_reel"}
KINDS = {"3d": ("3D", "#257de0", "o"), "3d_fond": ("3D + fond", "#f47230", "s")}
INK, GREY, GRID = "#191919", "#666666", "#e7e7e7"


def plot(results, save_to):
    baseline = 100 * results["baseline"]["test_accuracy"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True, layout="constrained")
    for ax, (title, pattern) in zip(axes, PANELS.items()):
        ax.axhline(baseline, color=GREY, lw=1.5, ls="--", label=f"réel seul ({baseline:.1f} %)".replace(".", ","))
        for kind, (label, color, marker) in KINDS.items():
            scores = [100 * results[f"{pattern.format(kind)}_{n}"]["test_accuracy"] for n in data.LEVELS]
            ax.plot([0, *data.LEVELS], [baseline, *scores], color=color, marker=marker, lw=2, ms=8,
                    mec="white", mew=1.5, label=label)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("images synthétiques par classe", color=GREY)
        ax.set_xticks([0, *data.LEVELS])
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=GREY, length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
    axes[0].set_ylabel("accuracy sur le test réel (%)", color=GREY)
    axes[0].set_ylim(30, 90)  # 33 % = réponse au hasard
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", ncols=3, frameon=False)
    save_to.parent.mkdir(exist_ok=True)
    fig.savefig(save_to, dpi=110)


def table(results):
    """Tableau Markdown. Temps total = depuis zéro, étapes précédentes comprises."""
    print("| Modèle | Synthétiques par classe | Accuracy test | "
          + " | ".join(data.CLASSES) + " | Temps de l'étape | Temps total |")
    print("|---|---:|---:|" + "---:|" * len(data.CLASSES) + "---:|---:|")
    rows = [("Réel seul (baseline)", 0, "baseline")]
    rows += [(f"{title} ({label})", n, f"{pattern.format(kind)}_{n}") for title, pattern in PANELS.items()
             for kind, (label, *_) in KINDS.items() for n in data.LEVELS]
    for title, n, name in rows:
        r = results[name]
        recalls = [row[i] / sum(row) for i, row in enumerate(r["confusion"])]
        cells = [f"{100 * v:.1f} %" for v in (r["test_accuracy"], *recalls)]
        times = [f"{r[key] / 60:.1f} min" for key in ("seconds", "total_seconds")]
        print(f"| {title} | {n} | " + " | ".join(cells + times).replace(".", ",") + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figure", type=Path, default=Path("figures/resultats.png"))
    args = parser.parse_args()
    results = {path.stem: json.loads(path.read_text()) for path in args.results.glob("*.json")}
    table(results)
    plot(results, args.figure)
