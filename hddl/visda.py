"""VisDA-2017 (classification) : images synthétiques et réelles, 12 classes.

Téléchargement : ./download_visda.sh (branche main), qui crée :
    data/train/       SYNTHÉTIQUE : rendus de modèles 3D (CAD)   + image_list.txt
    data/validation/  RÉEL        : objets découpés dans MS-COCO + image_list.txt
image_list.txt : une ligne « chemin/relatif.jpg label » par image.

Protocole (README du projet) :
    le RÉEL est découpé une fois pour toutes (seed fixe) en real_train / real_val / real_test ;
    val et test ne contiennent que du réel et ne changent jamais ;
    le train = N réelles par classe (+ k*N synthétiques par classe).
Les tirages sont emboîtés : avec la même seed, N=200 contient les images de N=100.
"""
import random
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
CLASSES = ["aeroplane", "bicycle", "bus", "car", "horse", "knife",
           "motorcycle", "person", "plant", "skateboard", "train", "truck"]  # label = position
SYNTH, REAL = "train", "validation"  # noms des dossiers VisDA


def select_classes(choice="all"):
    """Traduit un choix de classes en liste de noms.

    "all" ou None      -> les 12 classes
    3                  -> les 3 premières de CLASSES
    ["car", "truck"]   -> exactement celles-là (au moins 2, sans doublon)
    """
    if choice is None or choice == "all":
        return list(CLASSES)
    if isinstance(choice, int):
        if not 2 <= choice <= len(CLASSES):
            raise ValueError(f"Nombre de classes entre 2 et {len(CLASSES)}, pas {choice}")
        return CLASSES[:choice]
    names = [choice] if isinstance(choice, str) else list(choice)
    unknown = [n for n in names if n not in CLASSES]
    if unknown:
        raise ValueError(f"Classes inconnues : {unknown}. Choix : {CLASSES}")
    if len(names) < 2 or len(set(names)) < len(names):
        raise ValueError(f"Il faut au moins 2 classes différentes, pas {names}")
    return names


def list_images(split, data_dir=DATA):
    """{nom de classe: [chemins triés]} pour split = SYNTH ou REAL."""
    folder = Path(data_dir) / split
    out = {name: [] for name in CLASSES}
    with open(folder / "image_list.txt") as f:
        for line in f:
            if line.strip():
                rel_path, label = line.split()
                out[CLASSES[int(label)]].append(folder / rel_path)
    return {name: sorted(paths) for name, paths in out.items()}


def _shuffled(paths, seed, name):
    paths = list(paths)
    random.Random(f"{seed}-{name}").shuffle(paths)
    return paths


def real_splits(classes, val=0.15, test=0.15, seed=0, data_dir=DATA):
    """Découpe le réel de chaque classe en {"train", "val", "test"} -> {classe: [chemins]}.

    Ne dépend que de seed, val et test : à garder fixes pour toute l'étude
    (ne pas passer ici la seed d'entraînement, sinon des images de test passent dans le train).
    """
    real = list_images(REAL, data_dir)
    splits = {"train": {}, "val": {}, "test": {}}
    for name in classes:
        paths = _shuffled(real[name], seed, name)
        n_val, n_test = round(val * len(paths)), round(test * len(paths))
        splits["val"][name] = paths[:n_val]
        splits["test"][name] = paths[n_val:n_val + n_test]
        splits["train"][name] = paths[n_val + n_test:]
    return splits


def to_samples(paths_by_class, classes):
    """{classe: [chemins]} -> [(chemin, label)] avec label = position dans `classes`."""
    return [(p, i) for i, name in enumerate(classes) for p in paths_by_class[name]]


def make_train(classes, n_real=None, synth_ratio=0.0, seed=0, splits=None, data_dir=DATA):
    """Train = n_real réelles + round(synth_ratio * n_real) synthétiques, par classe.

    n_real=None : tout le réel de real_train. synth_ratio="all" : tout le synthétique.
    Ces deux cas gardent le déséquilibre entre classes de VisDA. Tirages emboîtés pour une même seed.
    seed choisit les images tirées dans real_train ; val et test n'en dépendent pas.
    """
    splits = splits or real_splits(classes, data_dir=data_dir)
    synth = list_images(SYNTH, data_dir) if synth_ratio == "all" or synth_ratio > 0 else None
    chosen = {}
    for name in classes:
        real = _shuffled(splits["train"][name], seed, name)
        n = len(real) if n_real is None else n_real
        if n > len(real):
            raise ValueError(f"{name} : {n} réelles demandées, {len(real)} disponibles")
        chosen[name] = real[:n]
        if synth:
            pool = _shuffled(synth[name], seed, name)
            k = len(pool) if synth_ratio == "all" else round(synth_ratio * n)
            if k > len(pool):
                raise ValueError(f"{name} : {k} synthétiques demandées, {len(pool)} disponibles")
            chosen[name] = chosen[name] + pool[:k]
    return to_samples(chosen, classes)
