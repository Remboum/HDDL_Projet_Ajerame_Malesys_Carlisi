"""Le synthétique aide-t-il quand on a peu de vraies photos ?

Trois entraînements sur les 12 classes, pour N = 25, 50, 100, 300 réelles par classe :
    reel   : N réelles par classe
    blanc  : + 600 synthétiques par classe, mélangées au réel
    pre    : les mêmes 600 synthétiques d'abord, puis le réel seul
Les 600 synthétiques sont les mêmes pour tous les N (à seed égale). Les réelles sont répétées
pour que chaque epoch en voie toujours 300 par classe : même nombre de pas sur le réel pour tous.
N = 300 est déjà fait par experiments/fonds_reels.py (même protocole) : on relit ses résultats.

    .venv/bin/python experiments/courbe.py                  # résultats dans results/courbe/

Interrompu ? Relancer la même commande : reprise à la dernière epoch finie.
"""
import argparse
import json

import numpy as np
import torch
from torch.utils.data import Dataset

from hddl import classifier as clf
from hddl import visda

CLASSES = visda.CLASSES
CONDITIONS = ("reel", "blanc", "pre")
N_REF, N_SYNTH = 300, 600  # par classe, comme dans fonds_reels.py


class RamImages(Dataset):
    """Mêmes images que clf.ImageList, décodées une seule fois et gardées en mémoire (uint8)."""
    cache = {}

    def __init__(self, samples):
        self.samples, self.classes = list(samples), CLASSES
        todo = [(p, 0) for p in dict.fromkeys(p for p, _ in self.samples) if p not in self.cache]
        if todo:
            loader = clf.loader_from_samples(todo, CLASSES, 128, 64)
            images = torch.cat([(x * 255).round().byte() for x, _ in loader])
            self.cache.update((p, im) for (p, _), im in zip(todo, images))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        return self.cache[path].float() / 255, label


def run(condition, n_real, seed, args, out, runs, splits):
    name = f"{condition}_n{n_real}_s{seed}"
    if (out / f"{name}.json").is_file():
        return
    print(f"=== {name}", flush=True)
    load = lambda samples, shuffle=False: clf._loader(RamImages(samples), 64, shuffle, seed)
    samples = visda.make_train(CLASSES, n_real, N_SYNTH / n_real, seed)
    synth_dir = visda.DATA / visda.SYNTH
    synth = [s for s in samples if synth_dir in s[0].parents]
    real = [s for s in samples if synth_dir not in s[0].parents]
    assert len(real) == n_real * len(CLASSES) and len(synth) == N_SYNTH * len(CLASSES)
    real = real * (N_REF // n_real)

    clf.set_seed(seed)
    model = clf.build_model(len(CLASSES))
    if condition == "pre":  # étape 1 identique pour tous les N : faite une seule fois par seed
        model, _ = clf.train(model, load(synth, True), epochs=args.epochs,
                             checkpoint=runs / f"etape1_s{seed}.ckpt")
    train = real + synth if condition == "blanc" else real
    model, history = clf.train(model, load(train, True), load(visda.to_samples(splits["val"], CLASSES)),
                               epochs=args.epochs, checkpoint=runs / f"{name}.ckpt")
    cm = clf.confusion_matrix(model, load(visda.to_samples(splits["test"], CLASSES)))
    clf.save(model, runs / f"{name}.pt", CLASSES)
    (out / f"{name}.json").write_text(json.dumps({
        "condition": condition, "seed": seed, "n_real": n_real, "n_synth": N_SYNTH,
        "epochs": args.epochs, "test_acc": clf.accuracy(cm),
        "test_bal_acc": clf.balanced_accuracy(cm), "cm": cm.tolist(), "history": history}))
    (runs / f"{name}.ckpt").unlink()
    print(f"test : balanced {clf.balanced_accuracy(cm):.3f}", flush=True)


def scores(out):
    """{(condition, N): {seed: balanced accuracy de test}}"""
    table = {}
    for path in [*out.glob("*_n*_s*.json"), *(out.parent / "fonds_reels").glob("*_s*.json")]:
        r = json.loads(path.read_text())
        if r["condition"] in CONDITIONS:
            table.setdefault((r["condition"], r["n_real"]), {})[r["seed"]] = r["test_bal_acc"]
    return table


def summary(out):
    table = scores(out)
    print(f"\nbalanced accuracy (test réel)\n{'N réel':>7}  " + "".join(f"{c:>16}" for c in CONDITIONS)
          + "   écart avec reel, seed par seed (points)")
    for n in sorted({n for _, n in table}):
        row = [table.get((c, n), {}) for c in CONDITIONS]
        cells = [f"{np.mean(list(r.values())):.1%} ± {np.std(list(r.values())):.1%}" if r else "-"
                 for r in row]
        gaps = [f"{c} " + " ".join(f"{100 * (r[s] - row[0][s]):+.1f}" for s in sorted(r) if s in row[0])
                for c, r in zip(CONDITIONS[1:], row[1:])]
        print(f"{n:>7}  " + "".join(f"{c:>16}" for c in cells) + "   " + "  |  ".join(gaps))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-real", type=int, nargs="+", default=[25, 50, 100])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--name", default="courbe")
    args = parser.parse_args()
    root = visda.DATA.parent
    out, runs = root / "results" / args.name, root / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    splits = visda.real_splits(CLASSES)
    for seed in args.seeds:          # une seed complète avant la suivante : résultats tôt
        for n_real in args.n_real:
            for condition in CONDITIONS:
                run(condition, n_real, seed, args, out, runs, splits)
    summary(out)
