"""Pourquoi le synthétique n'aide pas : est-ce la faute du fond blanc ?

Quatre entraînements sur les 12 classes, avec les mêmes images pour une même seed :
    reel   : N réelles par classe
    blanc  : + 2N synthétiques, telles quelles (fond blanc)
    fonds  : + les mêmes 2N synthétiques, collées sur de vraies photos
    pre    : mêmes images que blanc, mais l'une après l'autre : d'abord le synthétique seul,
             puis le réel seul (même nombre d'epochs à chaque étape)
Test : le même que partout (réel). On mesure aussi si chaque classe utilise les mêmes
concepts en réel et en synthétique (hddl.concepts.concept_overlap).

    .venv/bin/python experiments/fonds_reels.py             # résultats dans results/fonds_reels/

Interrompu ? Relancer la même commande : reprise à la dernière epoch finie.
"""
import argparse
import json

import numpy as np

from hddl import classifier as clf
from hddl import composite, visda

CLASSES = visda.CLASSES
CONDITIONS = ("reel", "blanc", "fonds", "pre")


def train_samples(condition, n_real, ratio, seed):
    samples = visda.make_train(CLASSES, n_real, 0 if condition == "reel" else ratio, seed)
    if condition == "fonds":
        synth_dir = visda.DATA / visda.SYNTH
        samples = [(composite.composite(p) if synth_dir in p.parents else p, y) for p, y in samples]
    return samples


def run(condition, seed, args, out, runs):
    name = f"{condition}_s{seed}"
    if (out / f"{name}.json").is_file():
        return
    print(f"=== {name}", flush=True)
    clf.set_seed(seed)
    load = lambda s, shuffle=False: clf.loader_from_samples(s, CLASSES, 128, 64, shuffle, seed)
    splits = visda.real_splits(CLASSES)
    samples = train_samples(condition, args.n_real, args.ratio, seed)
    model, real = clf.build_model(len(CLASSES)), samples
    if condition == "pre":
        synth_dir = visda.DATA / visda.SYNTH
        real = [s for s in samples if synth_dir not in s[0].parents]
        synth = [s for s in samples if synth_dir in s[0].parents]
        print(f"étape 1 : {len(synth)} synthétiques, puis étape 2 : {len(real)} réelles", flush=True)
        # sans validation : on garde la dernière epoch, le réel ne sert qu'à l'étape 2
        model, _ = clf.train(model, load(synth, True), epochs=args.epochs,
                             checkpoint=runs / f"{name}.etape1.ckpt")
    model, history = clf.train(model, load(real, True),
                               load(visda.to_samples(splits["val"], CLASSES)),
                               epochs=args.epochs, checkpoint=runs / f"{name}.ckpt")
    cm = clf.confusion_matrix(model, load(visda.to_samples(splits["test"], CLASSES)))
    clf.save(model, runs / f"{name}.pt", CLASSES)
    result = {"condition": condition, "seed": seed, "n_train": len(samples),
              "n_real": args.n_real, "ratio": args.ratio, "epochs": args.epochs,
              "test_acc": clf.accuracy(cm), "test_bal_acc": clf.balanced_accuracy(cm),
              "cm": cm.tolist(), "history": history}
    (out / f"{name}.json").write_text(json.dumps(result))
    for ckpt in runs.glob(f"{name}.*ckpt"):
        ckpt.unlink()
    print(f"test : accuracy {result['test_acc']:.3f}, balanced {result['test_bal_acc']:.3f}",
          flush=True)


def overlaps(args, out, runs, n=120, n_concepts=(20, 30, 40)):
    """Ajoute à chaque résultat le recouvrement de concepts avec le synthétique (blanc et fonds)."""
    import tensorflow as tf  # noqa: F401  (avant les concepts Xplique)

    from hddl import concepts

    test = visda.real_splits(CLASSES)["test"]
    synth = visda.list_images(visda.SYNTH)
    y = np.repeat(np.arange(len(CLASSES)), n)
    x_real = concepts.load_images([p for c in CLASSES for p in test[c][:n]])
    for path in sorted(out.glob("*_s*.json")):
        result = json.loads(path.read_text())
        if "overlap" in result:
            continue
        # fin du tirage : des images synthétiques jamais vues à l'entraînement
        held_out = [p for c in CLASSES for p in visda._shuffled(synth[c], result["seed"], c)[-n:]]
        model, _ = clf.load(runs / f"{path.stem}.pt")
        result["overlap"] = {}
        for kind, paths in (("blanc", held_out), ("fonds", [composite.composite(p) for p in held_out])):
            x_synth = concepts.load_images(paths)
            result["overlap"][kind] = np.mean([concepts.concept_overlap(model, x_real, x_synth, y, k)
                                               for k in n_concepts], axis=0).tolist()
        path.write_text(json.dumps(result))


def summary(out):
    results = [json.loads(p.read_text()) for p in sorted(out.glob("*_s*.json"))]
    bike = CLASSES.index("bicycle")
    print(f"\n{'train':<8}{'seeds':>6}{'balanced acc':>18}{'vélo bien classé':>20}"
          f"{'recouvr. moyen':>16}{'recouvr. vélo':>15}")
    for condition in CONDITIONS:
        rs = [r for r in results if r["condition"] == condition]
        if not rs:
            continue
        acc = np.array([r["test_bal_acc"] for r in rs])
        cms = np.array([r["cm"] for r in rs])
        recall = cms[:, bike, bike] / cms[:, bike].sum(1)
        # concepts comparés avec le type de synthétique vu à l'entraînement (blanc pour reel)
        kind = "fonds" if condition == "fonds" else "blanc"
        ov = np.array([r["overlap"][kind] for r in rs])
        print(f"{condition:<8}{len(rs):>6}{acc.mean():>11.1%} ± {acc.std():.1%}"
              f"{recall.mean():>13.1%} ± {recall.std():.1%}{ov.mean():>16.2f}{ov[:, bike].mean():>15.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-real", type=int, default=300)
    parser.add_argument("--ratio", type=float, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--name", default="fonds_reels")
    args = parser.parse_args()
    root = visda.DATA.parent
    out, runs = root / "results" / args.name, root / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:          # une seed complète avant la suivante : résultats tôt
        for condition in CONDITIONS:
            run(condition, seed, args, out, runs)
    overlaps(args, out, runs)
    summary(out)
