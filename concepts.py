"""Pourquoi le fond aide-t-il ? On ouvre les modèles avec Holistic CRAFT, de Xplique (après train.py).

    1. fidélité     : le métamodèle (A remplacé par U W) prédit-il comme le vrai modèle ?
    2. recouvrement : le modèle utilise-t-il les mêmes concepts sur le réel et sur le synthétique ?
    3. effacement   : les concepts propres au synthétique servent-ils sur les vraies photos ?
    4. images       : à quoi ressemblent les concepts principaux des modèles mélangés ?

    .venv/bin/python concepts.py    # results/concepts.json et figures/xplique_concepts_*.png

Holistic CRAFT apprend les concepts sur les images entières : les activations du dernier bloc du ResNet (A) sont écrites
A = U W. W contient les concepts, U dit où ils sont dans chaque image.
Ils sont appris sur 120 images par classe et par type ; la fidélité et l'effacement sont mesurés sur 300 autres.
Réel : photos du test. Synthétique : images jamais vues à l'entraînement.

Les images sont rangées dans un dictionnaire `sets` :
    sets[type][partie] = (images dans [0, 1], labels)
    type   = "reel", "3d" ou "3d_fond"
    partie = "fit" (pour apprendre les concepts) ou "eval" (pour mesurer)
"""
import json
from pathlib import Path

import tensorflow as tf  # à importer avant torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from xplique.concepts import HolisticCraftTorch
from xplique.concepts.torch.factorizer import TorchSklearnNMFFactorizer
from xplique.concepts.torch.layered_model_latent_extractor import LayeredModelExtractorBuilder

import data
import fonds
from train import DEVICE, new_model


# ---------- Paramètres ----------

N_FIT = 120   # images par classe pour apprendre les concepts
N_EVAL = 300  # images par classe pour mesurer

KINDS = {"3d": "3D", "3d_fond": "3D + fond"}

# Modèles étudiés : {titre : {type de synthétique : nom du modèle dans runs/}}
MODELS = {
    "Réel seul": {"3d": "baseline", "3d_fond": "baseline"},
    "Mélangés": {"3d": "melange_3d_9000", "3d_fond": "melange_3d_fond_9000"},
    "Réel puis synthétique": {"3d": "reel_puis_3d_9000", "3d_fond": "reel_puis_3d_fond_9000"},
}


# ---------- Images et modèles ----------

def load_images():
    """Le dictionnaire `sets` (voir en haut du fichier)."""
    # Les synthétiques après le dernier palier n'ont servi à entraîner aucun modèle
    first = max(data.LEVELS)
    last = first + N_FIT + N_EVAL
    paths = {"reel": data.real_paths("test")}
    for kind in KINDS:
        paths[kind] = data.synth_paths(kind, first, last)

    # Leur version avec fond n'existe pas encore : on la crée
    for name in data.CLASSES:
        for job in zip(paths["3d"][name], paths["3d_fond"][name]):
            fonds.create(job)

    parts = {"fit": (0, N_FIT), "eval": (N_FIT, N_FIT + N_EVAL)}
    sets = {}
    for kind, by_class in paths.items():
        sets[kind] = {}
        for part, (a, b) in parts.items():
            images, labels = data.load({name: p[a:b] for name, p in by_class.items()})
            sets[kind][part] = images.float() / 255, labels.numpy()
    return sets


def load_model(name):
    model = new_model()
    model.load_state_dict(torch.load(f"runs/{name}.pt", map_location=DEVICE))
    return model.eval()


def last_weights(model):
    """(classes, 512) : poids de la dernière couche."""
    return model[1].fc.weight.detach().cpu().numpy()


def last_bias(model):
    """(classes,) : biais de la dernière couche."""
    return model[1].fc.bias.detach().cpu().numpy()


# ---------- Concepts : outils ----------

def fit_concepts(model, images, n_concepts):
    """Un seul dictionnaire de concepts, appris sur toutes les images données."""
    # Le ResNet découpé en 2 : partie 0 = jusqu'au dernier bloc (activations A), puis pool + couche linéaire
    normalize, resnet = model
    *features, pool, fc = resnet.children()
    layers = nn.Sequential(nn.Sequential(normalize, *features), pool, nn.Flatten(), fc).eval()

    extractor = LayeredModelExtractorBuilder.build(layers, split_layer=0, device=DEVICE, batch_size=64)
    nmf = TorchSklearnNMFFactorizer(n_components=n_concepts, alpha_W=1e-2, max_iter=2000)
    craft = HolisticCraftTorch(extractor, number_of_concepts=n_concepts, device=DEVICE, factorizer=nmf)
    craft.fit(images)
    return craft


def fit_on_real_and_synth(model, sets, kind, n_concepts):
    """Concepts appris sur les images "fit" réelles et synthétiques ensemble."""
    images = torch.cat([sets["reel"]["fit"][0], sets[kind]["fit"][0]])
    return fit_concepts(model, images, n_concepts)


def presence(craft, images):
    """U : (images, hauteur, largeur, concepts), où est chaque concept dans chaque image."""
    return np.asarray(craft.transform(images))


def shares(model, craft, images, labels):
    """(classes, concepts) : part de chaque concept dans le score de la bonne classe (somme = 1)."""
    mean_presence = presence(craft, images).mean((1, 2))                   # (images, concepts)
    weights = last_weights(model) @ craft.factorization.concept_bank_w.T  # (classes, concepts)

    parts = []
    for c in range(len(weights)):
        parts.append(mean_presence[labels == c].mean(0) * weights[c])
    parts = np.stack(parts).clip(0)
    return parts / parts.sum(1, keepdims=True).clip(1e-8)


def meta_logits(model, craft, images, remove=()):
    """Logits du métamodèle : W figé, A remplacé par U W, concepts `remove` effacés.

    Même calcul que la fin du ResNet : moyenne sur l'image, puis couche linéaire.
    """
    u = np.array(craft.transform(images))
    u[..., list(remove)] = 0
    activations = (u @ craft.factorization.concept_bank_w).mean((1, 2))
    return activations @ last_weights(model).T + last_bias(model)


def accuracy_without(model, craft, images, labels, remove=()):
    """Accuracy (%) du métamodèle quand on efface des concepts."""
    predictions = meta_logits(model, craft, images, remove).argmax(1)
    return float(100 * (predictions == labels).mean())


# ---------- Les trois mesures : fidélité, recouvrement, effacement ----------

@torch.no_grad()
def fidelity(model, sets, kind, n_concepts=20):
    """Part (%) des vraies photos jamais vues par la NMF où le métamodèle prédit la même classe que le modèle."""
    craft = fit_on_real_and_synth(model, sets, kind, n_concepts)
    images = sets["reel"]["eval"][0]

    model_logits = torch.cat([model(batch.to(DEVICE)).cpu() for batch in images.split(64)]).numpy()
    meta_predictions = meta_logits(model, craft, images).argmax(1)
    return float(100 * (meta_predictions == model_logits.argmax(1)).mean())


def overlap(model, sets, kind, n_concepts):
    """Recouvrement réel / synthétique par classe : 1 = mêmes concepts, 0 = rien en commun."""
    craft = fit_on_real_and_synth(model, sets, kind, n_concepts)
    real = shares(model, craft, *sets["reel"]["fit"])
    synth = shares(model, craft, *sets[kind]["fit"])
    return np.minimum(real, synth).sum(1).tolist()


def erase(model, sets, kind, n_concepts, draws=20):
    """Efface les concepts présents surtout sur le synthétique, puis autant de concepts au hasard."""
    craft = fit_on_real_and_synth(model, sets, kind, n_concepts)

    # Concepts du synthétique : moins de 30 % de leur présence est sur le réel
    real = presence(craft, sets["reel"]["fit"][0]).mean((0, 1, 2))
    synth = presence(craft, sets[kind]["fit"][0]).mean((0, 1, 2))
    only_synth = np.flatnonzero(real / (real + synth + 1e-9) < 0.3)

    def score(remove):
        return accuracy_without(model, craft, *sets["reel"]["eval"], remove)

    rng = np.random.default_rng(0)
    random_scores = []
    for _ in range(draws):
        random_scores.append(score(rng.choice(n_concepts, len(only_synth), replace=False)))

    return {
        "n_synth": len(only_synth),
        "avant": score(()),
        "sans_synth": score(only_synth),
        "sans_hasard": float(np.mean(random_scores)),
    }


# ---------- Figures (4. images) ----------

def heatmap(ax, image, heat, cmap):
    """L'image, avec par-dessus la carte `heat` d'un concept agrandie à sa taille."""
    ax.imshow(image.permute(1, 2, 0))
    heat = np.asarray(heat, np.float32)[..., None]
    heat = tf.image.resize(heat, image.shape[1:], "bicubic").numpy()[..., 0].clip(0, 1)
    ax.imshow(heat, cmap=cmap, alpha=0.75 * heat, vmin=0, vmax=1)


def clean(axes):
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)


def type_name(kind, article=""):
    """Nom affiché d'un type : "réel" (ou "le réel"), "3D", "3D + fond"."""
    return f"{article}réel" if kind == "reel" else KINDS[kind]


def concept_figure(sets, name, n_concepts=20, n=4):
    """Pour un modèle mélangé : le concept principal de chaque classe sur le réel, puis sur le synthétique.

    Une ligne par (classe, type sur lequel le concept est le 1er) : les n images réelles puis les
    n images synthétiques où ce concept est le plus présent, même échelle de couleur pour les deux types.
    """
    kind = "3d_fond" if "fond" in name else "3d"
    sources = ("reel", kind)
    model = load_model(name)
    craft = fit_on_real_and_synth(model, sets, kind, n_concepts)
    share = {s: shares(model, craft, *sets[s]["fit"]) for s in sources}
    u = {s: presence(craft, sets[s]["fit"][0]) for s in sources}

    n_rows = 2 * len(data.CLASSES)
    fig, axes = plt.subplots(n_rows, 2 * n, figsize=(2 * n * 1.7, 11.5), layout="constrained")
    info = {}

    for c, class_name in enumerate(data.CLASSES):
        for r, top_source in enumerate(sources):
            k = int(share[top_source][c].argmax())  # concept principal de la classe sur ce type
            row = axes[2 * c + r]

            # Échelle de couleur commune : 99e centile du concept sur les images de la classe
            maps = [u[s][sets[s]["fit"][1] == c][..., k] for s in sources]
            scale = np.percentile(np.concatenate(maps), 99) + 1e-8

            for s, spots in (("reel", row[:n]), (kind, row[n:])):
                in_class = np.flatnonzero(sets[s]["fit"][1] == c)
                most_present = in_class[np.argsort(-u[s][in_class, ..., k].mean((1, 2)))]
                for ax, i in zip(spots, most_present):
                    heatmap(ax, sets[s]["fit"][0][i], u[s][i, ..., k] / scale, "Greens")
                spots[0].set_title(f"{100 * share[s][c, k]:.0f} % du score ({type_name(s)})", loc="left", fontsize=10)

            first_on = type_name(top_source, article="le ")
            row[0].set_ylabel(f"{class_name}\nconcept {k}\n(1er sur {first_on})", fontsize=9)
            info[f"{class_name}, 1er sur {top_source}"] = {"concept": k, **{s: float(share[s][c, k]) for s in sources}}

    clean(axes)
    fig.savefig(f"figures/xplique_concepts_{kind}.png", dpi=80)
    return info


# ---------- Programme principal ----------

def all_fidelities(sets):
    results = {}
    for title, names in MODELS.items():
        results[title] = {kind: fidelity(load_model(name), sets, kind) for kind, name in names.items()}
        print(f"fidélité {title} :", results[title], flush=True)
    return results


def all_overlaps(sets):
    """Recouvrement pour 20, 30 et 40 concepts."""
    results = {}
    for title, names in MODELS.items():
        results[title] = {}
        for kind, name in names.items():
            model = load_model(name)
            values = {k: overlap(model, sets, kind, k) for k in (20, 30, 40)}
            results[title][kind] = values
            rounded = {k: np.round(v, 2).tolist() for k, v in values.items()}
            print(f"recouvrement {title}, {KINDS[kind]} :", rounded, flush=True)
    return results


def all_erasures(sets):
    """Effacement pour 10, 20 et 30 concepts, sur la référence et les modèles mélangés."""
    results = {}
    for title in ("Réel seul", "Mélangés"):
        for kind, name in MODELS[title].items():
            model = load_model(name)
            values = {k: erase(model, sets, kind, k) for k in (10, 20, 30)}
            results[f"{title}, {KINDS[kind]}"] = values
            print(f"effacement {title}, {KINDS[kind]} :", values, flush=True)
    return results


if __name__ == "__main__":
    Path("figures").mkdir(exist_ok=True)
    sets = load_images()
    results = {
        "fidelite": all_fidelities(sets),
        "recouvrement": all_overlaps(sets),
        "effacement": all_erasures(sets),
        "concepts": {name: concept_figure(sets, name) for name in MODELS["Mélangés"].values()},
    }
    Path("results/concepts.json").write_text(json.dumps(results, indent=1))
