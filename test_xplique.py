"""Test rapide : est-ce que Xplique fonctionne sur cette machine ?

Usage :   python test_xplique.py                       (Imagenette, camions poubelles)
          python test_xplique.py --classe church        (autre classe d'Imagenette)
          python test_xplique.py --images dossier       (vos propres images)

Modèle testé : ResNet-50 pré-entraîné sur ImageNet (pas besoin d'entraîner).
Résultats dans le dossier resultats_xplique/ : rapport.txt et des figures.
"""
import argparse
import sys
import tarfile
import time
import traceback
import urllib.request
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SORTIE = Path("resultats_xplique")
RAPPORT = []
MOYENNES_BGR = np.array([103.939, 116.779, 123.68])  # prétraitement ResNet-50 Keras

URL_IMAGENETTE = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
# classe -> (dossier dans l'archive, numéro de la classe dans ImageNet)
CLASSES = {
    "tench": ("n01440764", 0),
    "english_springer": ("n02102040", 217),
    "cassette_player": ("n02979186", 482),
    "chain_saw": ("n03000684", 491),
    "church": ("n03028079", 497),
    "french_horn": ("n03394916", 566),
    "garbage_truck": ("n03417042", 569),
    "gas_pump": ("n03425413", 571),
    "golf_ball": ("n03445777", 574),
    "parachute": ("n03888257", 701),
}


def images_imagenette(classe, nombre):
    """Télécharge Imagenette (une seule fois) et extrait les images d'une classe."""
    archive = Path("imagenette2-160.tgz")
    if not archive.exists():
        print("Téléchargement d'Imagenette (une centaine de Mo)...", flush=True)
        partiel = Path("imagenette.part")
        urllib.request.urlretrieve(URL_IMAGENETTE, partiel)
        partiel.replace(archive)
    wnid = CLASSES[classe][0]
    dossier = Path("donnees_imagenette") / classe
    dossier.mkdir(parents=True, exist_ok=True)
    chemins = []
    with tarfile.open(archive) as tar:
        membres = [m for m in tar.getmembers()
                   if m.isfile() and f"/val/{wnid}/" in m.name]
        for m in membres[:nombre]:
            chemin = dossier / Path(m.name).name
            chemin.write_bytes(tar.extractfile(m).read())
            chemins.append(chemin)
    return chemins


def noter(ligne):
    print(ligne, flush=True)
    RAPPORT.append(ligne)
    (SORTIE / "rapport.txt").write_text("\n".join(RAPPORT) + "\n", encoding="utf-8")


def essai(nom, fonction):
    """Lance un test sans arrêter le script s'il échoue."""
    debut = time.time()
    try:
        resultat = fonction()
        noter(f"[OK]    {nom} ({time.time() - debut:.1f} s)")
        return resultat
    except Exception as erreur:
        noter(f"[ECHEC] {nom} : {type(erreur).__name__} : {str(erreur)[:300]}")
        with open(SORTIE / "erreurs.txt", "a", encoding="utf-8") as f:
            f.write(f"\n===== {nom} =====\n{traceback.format_exc()}")
        return None


def en_carte(explications):
    """Ramène les explications à des cartes (N, H, W)."""
    cartes = np.asarray(explications, dtype=np.float32)
    if cartes.ndim == 4:
        cartes = np.abs(cartes).mean(-1) if cartes.shape[-1] == 3 else cartes[..., 0]
    if not np.isfinite(cartes).all():
        raise ValueError("la carte contient des NaN ou des infinis")
    if np.allclose(cartes.std(axis=(1, 2)), 0):
        raise ValueError("toutes les cartes sont uniformes (aucune information)")
    return cartes


def en_rgb(images_pretraitees):
    """Annule le prétraitement pour pouvoir afficher les images."""
    rgb = (np.asarray(images_pretraitees) + MOYENNES_BGR)[..., ::-1]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", help="votre dossier d'images (sinon : Imagenette)")
    parser.add_argument("--classe", default="garbage_truck", choices=CLASSES,
                        help="classe d'Imagenette")
    parser.add_argument("--nombre", type=int, default=40, help="nombre d'images")
    args = parser.parse_args()

    SORTIE.mkdir(exist_ok=True)
    (SORTIE / "erreurs.txt").unlink(missing_ok=True)

    noter(f"Python {sys.version.split()[0]}")
    for paquet in ("tensorflow", "keras", "xplique", "numpy"):
        try:
            noter(f"{paquet} {version(paquet)}")
        except PackageNotFoundError:
            noter(f"{paquet} : non trouvé")

    if args.images:
        chemins = sorted(p for p in Path(args.images).rglob("*")
                         if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:args.nombre]
        noter(f"Images : dossier {args.images}")
    else:
        chemins = images_imagenette(args.classe, args.nombre)
        noter(f"Images : Imagenette, classe {args.classe}")
    if not chemins:
        sys.exit("Aucune image trouvée dans ce dossier.")

    import tensorflow as tf
    brutes = np.stack([np.array(Image.open(p).convert("RGB").resize((224, 224)))
                       for p in chemins]).astype(np.float32)
    x_tout = tf.keras.applications.resnet50.preprocess_input(brutes.copy())

    # classifier_activation=None : on explique les logits, pas le softmax
    modele = tf.keras.applications.ResNet50(weights="imagenet", classifier_activation=None)
    classes = np.argmax(modele.predict(x_tout, verbose=0), axis=1)
    # classe expliquée : la vraie (Imagenette) ou la classe prédite (vos images)
    if args.images:
        cibles = classes
    else:
        vraie = CLASSES[args.classe][1]
        noter(f"Le modèle reconnaît {int((classes == vraie).sum())}/{len(classes)} images")
        cibles = np.full(len(classes), vraie)
    x = x_tout[:8]
    y = tf.one_hot(cibles[:8], 1000).numpy()
    noter(f"{len(chemins)} images chargées, attributions testées sur {len(x)}")

    # ---------- 1. Méthodes d'attribution ----------
    import xplique.attributions as attr
    methodes = {
        "Saliency": ("Saliency", {}),
        "GradientInput": ("GradientInput", {}),
        "IntegratedGradients": ("IntegratedGradients", {"steps": 30, "batch_size": 16}),
        "SmoothGrad": ("SmoothGrad", {"nb_samples": 30, "batch_size": 16}),
        "GradCAM": ("GradCAM", {}),
        "GradCAM++": ("GradCAMPP", {}),
        "Occlusion": ("Occlusion", {"patch_size": 32, "patch_stride": 16, "batch_size": 16}),
        "Rise": ("Rise", {"nb_samples": 500, "batch_size": 16}),
        "Sobol": ("SobolAttributionMethod", {"grid_size": 8, "nb_design": 16, "batch_size": 16}),
    }
    explications = {}
    for nom, (classe, parametres) in methodes.items():
        def calculer(classe=classe, parametres=parametres):
            e = getattr(attr, classe)(modele, **parametres).explain(x, y)
            en_carte(e)  # vérifie que le résultat est exploitable
            return e
        e = essai(f"Attribution {nom}", calculer)
        if e is not None:
            explications[nom] = e

    if explications:
        def figure():
            n = min(4, len(x))
            fig, axes = plt.subplots(n, len(explications) + 1, squeeze=False,
                                     figsize=(2.2 * (len(explications) + 1), 2.2 * n))
            images = en_rgb(x[:n])
            for i in range(n):
                axes[i, 0].imshow(images[i])
                axes[0, 0].set_title("image")
                for j, (nom, e) in enumerate(explications.items(), start=1):
                    carte = en_carte(e)[i]
                    # valeurs signées : on affiche l'amplitude pour les méthodes à
                    # gradient, et seulement les contributions positives sinon
                    if nom in ("Saliency", "GradientInput", "IntegratedGradients",
                               "SmoothGrad"):
                        carte = np.abs(carte)
                    else:
                        carte = np.maximum(carte, 0)
                    axes[i, j].imshow(images[i])
                    axes[i, j].imshow(carte, cmap="jet", alpha=0.5,
                                      vmax=np.percentile(carte, 99))
                    axes[0, j].set_title(nom, fontsize=9)
            for a in axes.flat:
                a.axis("off")
            fig.tight_layout()
            fig.savefig(SORTIE / "attributions.png", dpi=130)
            plt.close(fig)
        essai("Figure des attributions", figure)

    # ---------- 2. Métriques (avec une carte aléatoire comme témoin) ----------
    hasard = np.random.default_rng(0).random((len(x), 224, 224, 1)).astype(np.float32)
    a_evaluer = {"Aléatoire (témoin)": hasard, **explications}

    def metrique(classe, **parametres):
        import xplique.metrics as metrics
        m = getattr(metrics, classe)(modele, x, y, **parametres)
        for nom, e in a_evaluer.items():
            noter(f"          {classe:10s} {nom:22s} {float(m(e)):.3f}")

    noter("Deletion : plus bas = mieux ; Insertion et MuFidelity : plus haut = mieux")
    essai("Métrique Deletion", lambda: metrique("Deletion", batch_size=16))
    essai("Métrique Insertion", lambda: metrique("Insertion", batch_size=16))
    essai("Métrique MuFidelity", lambda: metrique("MuFidelity", nb_samples=100, batch_size=16))

    # ---------- 3. Concepts (CRAFT) ----------
    def craft_test():
        from xplique.concepts import CraftTf
        classe, nombre = Counter(cibles.tolist()).most_common(1)[0]
        x_classe = x_tout[cibles == classe]
        noter(f"          CRAFT sur la classe ImageNet {classe} ({nombre} images)")
        # g : jusqu'au dernier bloc (activations positives, après ReLU) ; h : le reste
        g = tf.keras.Model(modele.input, modele.layers[-3].output)
        h = tf.keras.Model(modele.layers[-2].input, modele.layers[-1].output)
        craft = CraftTf(input_to_latent_model=g, latent_to_logit_model=h,
                        number_of_concepts=5, patch_size=80, batch_size=16)
        crops, crops_u, _ = craft.fit(x_classe, class_id=int(classe))
        importances = np.asarray(craft.estimate_importance()).ravel()
        noter(f"          importances des concepts : {np.round(importances, 3).tolist()}")

        crops, crops_u = np.asarray(crops), np.asarray(crops_u)
        ordre = np.argsort(importances)[::-1]
        fig, axes = plt.subplots(len(ordre), 6, squeeze=False, figsize=(12, 2 * len(ordre)))
        for ligne, c in enumerate(ordre):
            meilleurs = np.argsort(crops_u[:, c])[::-1][:6]
            for col, k in enumerate(meilleurs):
                axes[ligne, col].imshow(en_rgb(crops[k]))
            axes[ligne, 0].set_title(f"concept {c} ({importances[c]:.2f})", fontsize=9)
        for a in axes.flat:
            a.axis("off")
        fig.tight_layout()
        fig.savefig(SORTIE / "craft_concepts.png", dpi=130)
        plt.close(fig)

    essai("Concepts CRAFT", craft_test)

    ok = sum(l.startswith("[OK]") for l in RAPPORT)
    echecs = sum(l.startswith("[ECHEC]") for l in RAPPORT)
    noter(f"\nBilan : {ok} tests réussis, {echecs} échecs. Voir {SORTIE}/")


if __name__ == "__main__":
    main()
