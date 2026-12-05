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

N_FIT, N_EVAL = 120, 300                       # images par classe
KINDS = {"3d": "3D", "3d_fond": "3D + fond"}
MODELS = {"Réel seul": {"3d": "baseline", "3d_fond": "baseline"},
          "Mélangés": {"3d": "melange_3d_9000", "3d_fond": "melange_3d_fond_9000"},
          "Réel puis synthétique": {"3d": "reel_puis_3d_9000", "3d_fond": "reel_puis_3d_fond_9000"}}


# ---------- Images et modèles ----------

def load_images():
    """{"reel", "3d" ou "3d_fond": {"fit" ou "eval": (images dans [0, 1], labels)}}"""
    first = max(data.LEVELS)                   # les synthétiques d'après n'ont servi à aucun modèle
    paths = {"reel": data.real_paths("test"), **{k: data.synth_paths(k, first, first + N_FIT + N_EVAL) for k in KINDS}}
    for name in data.CLASSES:                  # leur version avec fond n'existe pas encore
        for job in zip(paths["3d"][name], paths["3d_fond"][name]):
            fonds.create(job)
    out = {}
    for kind, by_class in paths.items():
        out[kind] = {}
        for part, (a, b) in {"fit": (0, N_FIT), "eval": (N_FIT, N_FIT + N_EVAL)}.items():
            images, labels = data.load({name: p[a:b] for name, p in by_class.items()})
            out[kind][part] = images.float() / 255, labels.numpy()
    return out


def load_model(name):
    model = new_model()
    model.load_state_dict(torch.load(f"runs/{name}.pt", map_location=DEVICE))
    return model.eval()


def last_weights(model):
    """(classes, 512) : poids de la dernière couche."""
    return model[1].fc.weight.detach().cpu().numpy()


# ---------- Concepts ----------

def fit_concepts(model, images, n_concepts):
    """Un seul dictionnaire de concepts, appris sur toutes les images données."""
    normalize, resnet = model
    *features, pool, fc = resnet.children()
    layers = nn.Sequential(nn.Sequential(normalize, *features), pool, nn.Flatten(), fc).eval()
    extractor = LayeredModelExtractorBuilder.build(layers, split_layer=0, device=DEVICE, batch_size=64)
    nmf = TorchSklearnNMFFactorizer(n_components=n_concepts, alpha_W=1e-2, max_iter=2000)
    craft = HolisticCraftTorch(extractor, number_of_concepts=n_concepts, device=DEVICE, factorizer=nmf)
    craft.fit(images)
    return craft


def shares(model, craft, images, labels):
    """(classes, concepts) : part de chaque concept dans le score de la bonne classe (somme = 1)."""
    presence = np.asarray(craft.transform(images)).mean((1, 2))                 # (images, concepts)
    weights = last_weights(model) @ craft.factorization.concept_bank_w.T        # (classes, concepts)
    parts = np.stack([presence[labels == c].mean(0) * weights[c] for c in range(len(weights))]).clip(0)
    return parts / parts.sum(1, keepdims=True).clip(1e-8)


def meta_logits(model, craft, images, remove=()):
    """Logits du métamodèle (W figé, A remplacé par U W). Même calcul que la fin du ResNet : moyenne + couche linéaire."""
    u = np.array(craft.transform(images))
    u[..., list(remove)] = 0
    activations = (u @ craft.factorization.concept_bank_w).mean((1, 2))
    return activations @ last_weights(model).T + model[1].fc.bias.detach().cpu().numpy()


def accuracy_without(model, craft, images, labels, remove=()):
    """Accuracy (%) du métamodèle quand on efface des concepts."""
    return float(100 * (meta_logits(model, craft, images, remove).argmax(1) == labels).mean())


@torch.no_grad()
def fidelity(model, x, kind, n_concepts=20):
    """Part (%) des vraies photos jamais vues par la NMF où le métamodèle prédit la même classe que le modèle."""
    craft = fit_concepts(model, torch.cat([x["reel"]["fit"][0], x[kind]["fit"][0]]), n_concepts)
    images = x["reel"]["eval"][0]
    real = torch.cat([model(batch.to(DEVICE)).cpu() for batch in images.split(64)]).numpy()
    return float(100 * (meta_logits(model, craft, images).argmax(1) == real.argmax(1)).mean())


def overlap(model, x, kind, n_concepts):
    """Recouvrement réel / synthétique par classe : 1 = mêmes concepts, 0 = rien en commun."""
    craft = fit_concepts(model, torch.cat([x["reel"]["fit"][0], x[kind]["fit"][0]]), n_concepts)
    real, synth = (shares(model, craft, *x[k]["fit"]) for k in ("reel", kind))
    return np.minimum(real, synth).sum(1).tolist()


def erase(model, x, kind, n_concepts, draws=20):
    """Efface les concepts présents surtout sur le synthétique, puis autant de concepts au hasard."""
    craft = fit_concepts(model, torch.cat([x["reel"]["fit"][0], x[kind]["fit"][0]]), n_concepts)
    real, synth = (np.asarray(craft.transform(x[k]["fit"][0])).mean((0, 1, 2)) for k in ("reel", kind))
    only_synth = np.flatnonzero(real / (real + synth + 1e-9) < 0.3)             # moins de 30 % sur le réel
    score = lambda remove: accuracy_without(model, craft, *x["reel"]["eval"], remove)
    rng = np.random.default_rng(0)
    random = [score(rng.choice(n_concepts, len(only_synth), replace=False)) for _ in range(draws)]
    return {"n_synth": len(only_synth), "avant": score(()), "sans_synth": score(only_synth),
            "sans_hasard": float(np.mean(random))}


# ---------- Figures ----------

def heatmap(ax, image, heat, cmap):
    ax.imshow(image.permute(1, 2, 0))
    heat = tf.image.resize(np.asarray(heat, np.float32)[..., None], image.shape[1:], "bicubic").numpy()[..., 0].clip(0, 1)
    ax.imshow(heat, cmap=cmap, alpha=0.75 * heat, vmin=0, vmax=1)


def clean(axes):
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)


def concept_figure(x, name, n_concepts=20, n=4):
    """Pour un modèle mélangé : le concept principal de chaque classe sur le réel, puis sur le synthétique.

    Images où le concept est le plus présent, même échelle de couleur pour les deux types.
    """
    kind = "3d_fond" if "fond" in name else "3d"
    model = load_model(name)
    craft = fit_concepts(model, torch.cat([x["reel"]["fit"][0], x[kind]["fit"][0]]), n_concepts)
    part = {k: shares(model, craft, *x[k]["fit"]) for k in ("reel", kind)}
    u = {k: np.asarray(craft.transform(x[k]["fit"][0])) for k in part}
    fig, axes = plt.subplots(2 * len(data.CLASSES), 2 * n, figsize=(2 * n * 1.7, 11.5), layout="constrained")
    info = {}
    for c, class_name in enumerate(data.CLASSES):
        for r, source in enumerate(("reel", kind)):
            k = int(part[source][c].argmax())
            row = axes[2 * c + r]
            scale = np.percentile(np.concatenate([u[s][x[s]["fit"][1] == c][..., k] for s in u]), 99) + 1e-8
            for s, spots in (("reel", row[:n]), (kind, row[n:])):
                idx = np.flatnonzero(x[s]["fit"][1] == c)
                for ax, i in zip(spots, idx[np.argsort(-u[s][idx, ..., k].mean((1, 2)))]):
                    heatmap(ax, x[s]["fit"][0][i], u[s][i, ..., k] / scale, "Greens")
                spots[0].set_title(f"{100 * part[s][c, k]:.0f} % du score ({'réel' if s == 'reel' else KINDS[kind]})", loc="left", fontsize=10)
            row[0].set_ylabel(f"{class_name}\nconcept {k}\n(1er sur {'le réel' if r == 0 else KINDS[kind]})", fontsize=9)
            info[f"{class_name}, 1er sur {source}"] = {"concept": k, **{s: float(part[s][c, k]) for s in part}}
    clean(axes)
    fig.savefig(f"figures/xplique_concepts_{kind}.png", dpi=80)
    return info


if __name__ == "__main__":
    Path("figures").mkdir(exist_ok=True)
    x = load_images()
    results = {"fidelite": {}, "recouvrement": {}, "effacement": {}, "concepts": {}}
    for title, names in MODELS.items():
        results["fidelite"][title] = {kind: fidelity(load_model(name), x, kind) for kind, name in names.items()}
        print(f"fidélité {title} :", results["fidelite"][title], flush=True)
    for title, names in MODELS.items():
        results["recouvrement"][title] = {}
        for kind, name in names.items():
            model = load_model(name)
            values = {k: overlap(model, x, kind, k) for k in (20, 30, 40)}
            results["recouvrement"][title][kind] = values
            print(f"recouvrement {title}, {KINDS[kind]} :", {k: np.round(v, 2).tolist() for k, v in values.items()}, flush=True)
    for title in ("Réel seul", "Mélangés"):
        for kind, name in MODELS[title].items():
            model = load_model(name)
            values = {k: erase(model, x, kind, k) for k in (10, 20, 30)}
            results["effacement"][f"{title}, {KINDS[kind]}"] = values
            print(f"effacement {title}, {KINDS[kind]} :", values, flush=True)
    for name in MODELS["Mélangés"].values():
        results["concepts"][name] = concept_figure(x, name)
    Path("results/concepts.json").write_text(json.dumps(results, indent=1))
