# Can synthetic images improve a classifier?

### Résumé du plan

* **Dataset de référence :** Déterminer le nombre minimal $N$ d'images réelles nécessaire pour atteindre une accuracy cible de référence (80% en binaire, 50% en $p$ classes) évaluée uniquement sur des données réelles.
* **Impact des données synthétiques :** Mesurer l'évolution des performances (gain, plateau, dégradation) en ajoutant progressivement des images synthétiques au dataset de référence selon des multiples de $N$ ($0N, 0.5N, N, 2N, \dots, 10N$), d'abord en binaire puis en $p$ classes.
* **Interprétabilité (Xplique) :** Analyser uniquement le classifieur binaire avec Xplique pour observer comment l'ajout de données synthétiques modifie les zones d'attention et les décisions du modèle sur les vraies images.

### Organisation du repo

```
hddl/                  code réutilisable
  classifier.py        DataLoader, ResNet, entraînement, matrice de confusion, sauvegarde
  imagenette.py        téléchargement d'Imagenette dans data/ et noms des classes
experiments/           scripts qui lancent des entraînements
xplique_tests/         test d'installation de Xplique (ResNet-50 Keras pré-entraîné)
data/                  datasets          (non versionné)
runs/                  modèles entraînés (non versionné)
results/               figures, rapports (non versionné)
```

### Installation et utilisation

`setup_mac_linux.sh` installe aussi le package `hddl` en mode éditable (`pip install -e .`) :
on peut donc lancer les scripts directement (bouton ▶ de VS Code) depuis n'importe quel dossier.
Si votre `.venv` existait déjà : `.venv/bin/python -m pip install -e .` une fois.

```bash
./setup_mac_linux.sh                                  # crée .venv, installe tout, teste Xplique
.venv/bin/python -m hddl.imagenette                   # télécharge Imagenette dans data/
.venv/bin/python experiments/essai_classifier.py     # entraîne garbage truck vs gas pump
```

Convention du classifieur : les images sont des tenseurs dans [0, 1] et la normalisation
est faite dans le modèle, ce qui permet de passer directement le modèle à Xplique
(`xplique.wrappers.TorchWrapper(model, device, is_channel_first=True)`).

### Pipeline d'implémentation

1. **Données (VisDA-C) :** Choix des classes (2 classes visuellement proches en binaire, puis $p$ classes), découpage du set réel en `Real_Train` / `Real_Val` / `Real_Test` (Val et Test gelés), redimensionnement et normalisation identiques pour le réel et le synthétique.
2. **Classifieur :** Mise en place d'une architecture CNN (extension vers ViT en bonus si le temps le permet).
3. **Baseline (Réf) :** Calibration de $N$ (pioché dans `Real_Train`) pour atteindre l'accuracy cible (80% en binaire, 50% en $p$ classes).
4. **Augmentation & Benchmark :** Entraînement avec ajout progressif ($0N$ à $10N$) d'images **synthétiques**, comparé à deux références : la **data augmentation classique** et l'ajout de $0N$ à $10N$ images **réelles** (borne supérieure / Oracle).
5. **Interprétabilité (Xplique) :** Analyse des cartes d'attribution (ex: Grad-CAM) sur le CNN binaire avant et après ajout de synthétique pour vérifier si le modèle se recentre sur l'objet plutôt que sur le décor.
