"""Outils pour expliquer nos ResNet PyTorch avec Xplique (attributions et concepts CRAFT).

Les images sont des tenseurs (N, C, H, W) dans [0, 1], comme à l'entraînement.
"""
import numpy as np
import torch
from torch import nn

from . import classifier as clf


def load_images(paths, image_size=128):
    """Liste de chemins -> tenseur (N, 3, H, W), même prétraitement qu'à l'entraînement."""
    data = clf.ImageList([(p, 0) for p in paths], ["image"], image_size)
    return torch.stack([data[i][0] for i in range(len(data))])


def split_model(model):
    """Coupe un modèle de build_model() en g (image -> activations) et h (activations -> logits).

    La coupe est après le dernier bloc convolutif : activations positives, ce que CRAFT exige.
    """
    normalize, resnet = model
    *features, pool, fc = resnet.children()
    return nn.Sequential(normalize, *features).eval(), nn.Sequential(pool, nn.Flatten(), fc).eval()


@torch.no_grad()
def predict_proba(model, x, device=clf.DEVICE, batch_size=64):
    return torch.cat([model(b.to(device)).softmax(1).cpu() for b in x.split(batch_size)]).numpy()


def holistic_craft(model, n_concepts=10, batch_size=64, device=clf.DEVICE):
    """Holistic CRAFT (Xplique >= 2.0) sur un modèle de build_model(), prêt pour .fit(x).

    Les concepts viennent des cartes d'activation de l'image entière, sans découpage en
    morceaux. Après le dernier bloc conv il ne reste que moyenne + couche linéaire : avec
    gradient x input, la contribution de chaque concept au logit est donc exacte.
    """
    from xplique.concepts import HolisticCraftTorch
    from xplique.concepts.torch.factorizer import TorchSklearnNMFFactorizer
    from xplique.concepts.torch.layered_model_latent_extractor import LayeredModelExtractorBuilder

    g, h = split_model(model)
    extractor = LayeredModelExtractorBuilder.build(
        nn.Sequential(g, h[0], h[1], h[2]).eval(), split_layer=0, device=device,
        batch_size=batch_size)
    nmf = TorchSklearnNMFFactorizer(n_components=n_concepts, alpha_W=1e-2, max_iter=2000)
    return HolisticCraftTorch(extractor, number_of_concepts=n_concepts, device=device,
                              factorizer=nmf)


def contributions(craft, x, target):
    """(N, concepts) : ce que chaque concept ajoute (+) ou retire (-) au logit de `target`."""
    import xplique

    per_position = craft.estimate_importance(
        x, operator=xplique.Tasks.CLASSIFICATION, class_id=target, method="gradient_input",
        spatial_reducer="sum", abs_before_reduce=False, aggregation_reducer=None)
    return np.asarray(per_position)


@torch.no_grad()
def logits_without(model, craft, x, remove=(), device=clf.DEVICE):
    """Logits (N, classes) quand on efface les concepts `remove` des activations.

    remove=() : seulement la reconstruction par les concepts, à utiliser comme référence.
    """
    u = np.array(craft.transform(x))                    # (N, h, w, concepts)
    u[..., list(remove)] = 0
    activations = torch.from_numpy((u @ craft.factorization.concept_bank_w).astype(np.float32))
    _, h = split_model(model)
    return h(activations.permute(0, 3, 1, 2).to(device)).cpu().numpy()


def proba_without(model, craft, x, remove=(), device=clf.DEVICE):
    """Comme logits_without, en probabilités."""
    return torch.from_numpy(logits_without(model, craft, x, remove, device)).softmax(1).numpy()


def contributions_all(model, craft, u):
    """(N, classes, concepts) : contribution de chaque concept au logit de CHAQUE classe.

    u = craft.transform(x). Même résultat que contributions(), mais instantané : nos ResNet
    finissent par moyenne spatiale + couche linéaire, donc logit = somme des contributions + biais.
    """
    fc = split_model(model)[1][-1].weight.detach().cpu().numpy()        # (classes, canaux)
    presence = np.asarray(u).mean(axis=(1, 2))                          # (N, concepts)
    return presence[:, None, :] * (fc @ craft.factorization.concept_bank_w.T)[None]


def concept_overlap(model, x_real, x_synth, y, n_concepts=30):
    """(classes,) : à quel point une classe utilise les mêmes concepts en réel et en synthétique.

    Un seul dictionnaire est appris sur les deux. Pour chaque classe on compare la part de
    chaque concept dans le logit de la classe : 1 = mêmes concepts, 0 = aucun en commun.
    y : labels, dans le même ordre pour x_real et x_synth.
    """
    craft = holistic_craft(model, n_concepts)
    craft.fit(torch.cat([x_real, x_synth]))
    shares = []
    for x in (x_real, x_synth):
        contrib = contributions_all(model, craft, craft.transform(x))
        mean = np.stack([contrib[y == c, c].mean(0) for c in range(contrib.shape[1])]).clip(0)
        shares.append(mean / mean.sum(1, keepdims=True).clip(1e-8))
    return np.minimum(*shares).sum(1)
