# Can synthetic images improve a classifier?

Projet 5A HDDL (N7) : Ajerame, Malesys, Carlisi.

**La question :** si on ajoute des images synthétiques (rendus 3D) aux vraies photos d'entraînement, est-ce que le classifieur reconnaît mieux de **vraies** images ?

**La réponse :** oui, mais seulement quand on a très peu de vraies photos, et le gain est petit. Avec 25 ou 50 vraies photos par classe, pré-entraîner sur le synthétique puis finir sur le réel fait gagner 2 à 4 points. À partir de 100, on ne voit plus de gain, et avec toutes les vraies photos le score baisse.

![Le synthétique aide avec 25 ou 50 vraies photos par classe, plus à partir de 100](figures/courbe.png)

À quoi ressemblent les images :

![Exemples d'images réelles, synthétiques, et synthétiques collées sur une vraie photo](figures/exemples.png)

## Sommaire

1. [Démarrage rapide](#1-démarrage-rapide)
2. [Le but du projet](#2-le-but-du-projet)
3. [Les données](#3-les-données)
4. [Le protocole](#4-le-protocole)
5. [Ce qu'on a trouvé](#5-ce-quon-a-trouvé)
6. [Organisation du repo](#6-organisation-du-repo)
7. [Les notebooks](#7-les-notebooks)
8. [Les fonctions](#8-les-fonctions)
9. [Refaire les expériences](#9-refaire-les-expériences)
10. [Travailler à plusieurs sur le GitHub](#10-travailler-à-plusieurs-sur-le-github)
11. [Problèmes fréquents](#11-problèmes-fréquents)

## 1. Démarrage rapide

Sous Linux ou macOS :

```bash
git clone https://github.com/Remboum/HDDL_Projet_Ajerame_Malesys_Carlisi.git
cd HDDL_Projet_Ajerame_Malesys_Carlisi
./setup_mac_linux.sh      # crée .venv (Python 3.11), installe tout et teste Xplique
./download_visda.sh       # télécharge VisDA-2017 dans data/ (plusieurs Go)
```

Ouvrir ensuite `visda.ipynb` dans VS Code, choisir le noyau `.venv`, et exécuter les cellules.

Un GPU n'est pas obligatoire, mais les entraînements sur toutes les images sont très longs sans. Nos résultats viennent d'un GPU de portable avec 4 Go de mémoire.

**Pour utiliser un modèle déjà entraîné**, pas besoin de réentraîner, ni de compte Hugging Face :

```python
from hddl import hub
model, classes = hub.load("visda_full_real.pt", "Remboum/hddl-visda")
```

## 2. Le but du projet

Les vraies photos annotées coûtent cher, alors que les rendus 3D se fabriquent en grande quantité. On veut savoir s'ils peuvent remplacer ou compléter le réel.

Le plan de départ :

1. **Référence :** trouver le nombre N de vraies images par classe qui donne une accuracy correcte (80 % avec 2 classes, 50 % avec les 12).
2. **Ajout de synthétique :** ajouter de 0 à 10 fois N images synthétiques et mesurer le gain, le plateau ou la perte.
3. **Comparaison :** faire de même avec de la data augmentation classique et avec plus de vraies images.
4. **Interprétabilité :** utiliser [Xplique](https://github.com/deel-ai/xplique) pour comprendre ce que le synthétique change dans le modèle.

| Étape | État |
|---|---|
| Référence sur 12 classes | Fait : N = 300 par classe donne environ 50 % |
| Référence avec 2 classes (80 %) | À faire |
| Synthétique ajouté, 12 classes | Fait pour 2N, et pour tout le réel + tout le synthétique |
| Concepts avec Xplique | Fait sur les 12 classes |
| Peu de vraies photos (25, 50, 100, 300) | Fait |
| Balayage complet de 0 à 10N | À faire |
| Data augmentation classique, ajout de réel | À faire |

## 3. Les données

[VisDA-2017](https://github.com/VisionLearningGroup/taskcv-2017-public/tree/master/classification), partie classification : 12 classes, en deux versions.

> **Attention aux noms des dossiers :** `data/train/` contient le **synthétique** et `data/validation/` contient le **réel**. Ce sont les noms d'origine de VisDA, pas notre découpage.

- **Synthétique :** 152 397 rendus de modèles 3D, sur fond presque blanc.
- **Réel :** 55 388 objets découpés dans des photos (MS-COCO).

On découpe le réel en trois parties, une fois pour toutes :

| Classe | Réel train | Réel val | Réel test | Synthétique |
|---|---:|---:|---:|---:|
| `aeroplane` | 2 552 | 547 | 547 | 14 309 |
| `bicycle` | 2 433 | 521 | 521 | 7 365 |
| `bus` | 3 282 | 704 | 704 | 16 640 |
| `car` | 7 281 | 1 560 | 1 560 | 12 800 |
| `horse` | 3 283 | 704 | 704 | 9 512 |
| `knife` | 1 453 | 311 | 311 | 14 240 |
| `motorcycle` | 4 058 | 869 | 869 | 17 360 |
| `person` | 2 800 | 600 | 600 | 12 160 |
| `plant` | 3 185 | 682 | 682 | 10 731 |
| `skateboard` | 1 597 | 342 | 342 | 11 680 |
| `train` | 2 966 | 635 | 635 | 16 000 |
| `truck` | 3 884 | 832 | 832 | 9 600 |
| **Total** | **38 774** | **8 307** | **8 307** | **152 397** |

Imagenette (10 classes d'ImageNet) sert à deux choses : les premiers essais du classifieur, et les photos de fond des collages. Elle se télécharge toute seule au premier usage.

## 4. Le protocole

- **On teste toujours sur du réel.** La validation et le test ne contiennent aucune image synthétique et ne changent jamais.
- **Modèle :** ResNet-18 entraîné depuis zéro, images en 128 × 128.
- **Mesure principale : la balanced accuracy**, c'est-à-dire la moyenne des taux de réussite de chaque classe. Les classes n'ont pas la même taille : l'accuracy simple favorise un modèle qui répond souvent `car`. Au hasard, on aurait 8,3 % avec 12 classes.
- **Meilleure epoch :** on garde les poids de l'epoch qui a la meilleure balanced accuracy en validation. Le test ne sert qu'à la fin.
- **La seed** change les images d'entraînement tirées, l'initialisation et l'ordre des images. Elle ne change jamais la validation ni le test.
- **Les tirages sont emboîtés :** avec la même seed, les 100 premières images font partie des 300.
- **Plusieurs seeds :** d'une seed à l'autre, le score peut bouger de 5 points. On ne conclut pas sur une seule.

## 5. Ce qu'on a trouvé

Tous les scores sont mesurés sur le test réel (8 307 images).

### 5.1 Surprise : ajouter tout le synthétique fait baisser le score

| Entraînement | Images | Accuracy | Balanced accuracy |
|---|---:|---:|---:|
| Tout le réel | 38 774 | **69,3 %** | **69,4 %** |
| Tout le réel + tout le synthétique | 191 171 | 65,7 % | 66,9 % |

L'effet dépend beaucoup de la classe :

| Classes qui perdent | Réel → réel + synth. | Classes qui gagnent | Réel → réel + synth. |
|---|---:|---|---:|
| `skateboard` | 70,8 → 56,7 % | `aeroplane` | 68,9 → 78,4 % |
| `motorcycle` | 66,6 → 52,8 % | `train` | 68,0 → 76,5 % |
| `car` | 77,1 → 63,5 % | `plant` | 82,1 → 87,0 % |
| `bicycle` | 72,4 → 59,5 % | `horse` | 81,0 → 83,9 % |

*Une seule seed, et 20 epochs pour le premier modèle contre 10 pour le second : c'est un indice, pas une preuve.*

### 5.2 Enquête : le modèle apprend « deux vélos »

On utilise **Holistic CRAFT** (Xplique) : il découpe ce que le modèle a appris en **concepts**, des motifs visuels qui reviennent dans les images, et donne la part de chacun dans le score d'une classe.

Pour le modèle entraîné sur réel + synthétique, les vrais vélos et les vélos synthétiques ne passent pas par le même concept :

![Le concept principal des vrais vélos et celui des vélos synthétiques sont différents](figures/velo_concepts.png)

**Le recouvrement** mesure si le modèle reconnaît un vrai vélo et un vélo 3D de la même façon. Pour chaque concept, on regarde sa part dans le score « vélo », chez les vrais et chez les synthétiques, et on garde la plus petite des deux : c'est ce qu'ils ont en commun. Avec les chiffres de la figure :

| Concept | Vrais vélos | Vélos synthétiques | Part commune |
|---|---:|---:|---:|
| Enchevêtrement de roues et de cadres | 58 % | 11 % | 11 % |
| Vélo 3D bien net, tout seul | 18 % | 74 % | 18 % |
| Tous les autres | 24 % | 15 % | 15 % au maximum |

Le recouvrement est la somme des parts communes : ici, 0,44 au maximum. Il vaut 1 si le modèle utilise exactement les mêmes indices en réel et en synthétique, et 0 s'il n'y a rien en commun.

En moyenne sur 3 seeds, pour le vélo :

- **modèle entraîné sur le réel seul : 0,84.** Il regarde à peu près les mêmes choses sur un vrai vélo et sur un vélo 3D ;
- **modèle entraîné sur réel + synthétique : 0,46.** Il a appris en grande partie deux recettes séparées. Ce qu'il apprend sur les vélos 3D sert donc moins à reconnaître les vrais.

La baisse apparaît sur chacune des 3 seeds : ce n'est probablement pas un hasard de tirage.

### 5.3 Hypothèse : c'est la faute du fond blanc ?

On compare quatre entraînements sur 12 classes, avec 300 vraies photos par classe, 600 synthétiques pour les trois derniers, et 3 seeds :

- `reel` : les vraies photos seules ;
- `blanc` : + le synthétique tel quel, sur fond blanc ;
- `fonds` : + les mêmes objets synthétiques, découpés et collés sur de vraies photos ;
- `pre` : les mêmes images que `blanc`, mais le synthétique d'abord, puis le réel seul.

| Entraînement | Seed 0 | Seed 1 | Seed 2 | Balanced accuracy moyenne | Vrais vélos reconnus | Recouvrement du vélo |
|---|---:|---:|---:|---:|---:|---:|
| `reel` | 51,1 | 52,3 | 46,9 | **50,1 %** | 40,7 % | 0,84 |
| `pre` | 48,8 | 47,1 | 48,7 | **48,2 %** | 44,2 % | 0,83 |
| `blanc` | 46,8 | 48,5 | 48,6 | **48,0 %** | 31,5 % | 0,46 |
| `fonds` | 45,4 | 44,7 | 44,6 | **44,9 %** | 58,8 % | 0,91 |

Ce qu'on en tire :

- **Aucune façon d'ajouter le synthétique ne fait mieux que le réel seul.** Pour `blanc` et `pre`, l'écart est petit et change de signe selon la seed : on ne peut pas dire qu'ils sont vraiment moins bons.
- **Nos collages sur de vraies photos font pire**, sur les 3 seeds. Le fond blanc ne suffit donc pas à expliquer la baisse.
- **Le vélo n'est pas réparé par `fonds`.** Il est mieux retrouvé parce que le modèle répond « vélo » presque deux fois plus souvent : 30 % des motos sont prises pour des vélos, contre 14 % avec `reel`.
- **Des concepts proches ne suffisent pas.** `fonds` a le meilleur recouvrement et le pire score. Le recouvrement aide à comprendre le modèle, pas à prédire son score.
- **Le synthétique aide au tout début.** Après une epoch sur le réel, `pre` est à environ 41 % en validation, contre 28 % pour `reel`, qui le rattrape ensuite.

### 5.4 Et avec très peu de vraies photos ?

L'avance de `pre` au départ suggère que le synthétique pourrait servir quand le réel manque. On compare donc `reel`, `blanc` et `pre` avec 25, 50, 100 et 300 vraies photos par classe, sur 3 seeds. Les 600 images synthétiques par classe sont les mêmes pour toutes les tailles, et tous les modèles font le même nombre de pas d'entraînement sur le réel. C'est la figure en haut de ce README.

| Vraies photos par classe | `reel` | `blanc` | `pre` | Écart `pre` − `reel`, seed par seed |
|---:|---:|---:|---:|---|
| 25 | 23,8 % | 26,5 % | **27,8 %** | +3,6 / +3,4 / +4,8 |
| 50 | 30,4 % | 32,2 % | **32,9 %** | +4,0 / +0,7 / +2,8 |
| 100 | 38,8 % | 39,4 % | 38,0 % | −2,0 / −2,4 / +2,0 |
| 300 | 50,1 % | 48,0 % | 48,2 % | −2,3 / −5,3 / +1,8 |

Ce qu'on en tire :

- **Avec 25 et 50 vraies photos, `pre` gagne sur les 3 seeds.** `blanc` gagne aussi en moyenne, mais perd sur une seed à 50.
- **À partir de 100, plus de gain clair :** le signe change d'une seed à l'autre.
- **Les vraies photos valent beaucoup plus.** Passer de 25 à 50 vraies photos par classe rapporte 6,6 points. Ajouter 600 images synthétiques par classe en rapporte 4.
- **Le gain dépend de la classe.** À 25 photos, `motorcycle` (+13 à +23 points), `horse` (+13 à +18) et `bicycle` (+4 à +14) progressent sur les 3 seeds, mais `aeroplane` recule (−7 à −12).

### 5.5 Les limites

- Un seul type de modèle (ResNet-18) et une seule taille d'image (128 × 128).
- 3 seeds, c'est peu : on ne commente que les écarts présents sur les trois.
- Les collages sont imparfaits : restes d'ombre, quatre types de décors seulement, et des personnes sur certains fonds. On ne peut pas en conclure que changer le fond n'aide jamais.
- On n'a pas comparé avec la data augmentation classique (retourner, recadrer les images). Elle est gratuite et donnerait peut-être autant de gain que le synthétique avec peu de photos.
- À 25 photos, le modèle reste faible (moins de 30 %) : le synthétique aide, mais ne remplace pas le réel.
- `pre` fait en plus des pas d'entraînement sur le synthétique : son calcul total est plus long que celui de `reel`.
- La validation réelle est grande (8 307 images). Quelqu'un qui n'a que 25 photos par classe n'aurait pas ce luxe.
- Le recouvrement est aussi élevé quand les images se ressemblent simplement plus : le modèle `reel`, qui n'a jamais vu de synthétique, atteint 0,90 pour le vélo sur les collages.

## 6. Organisation du repo

```
hddl/                      le code réutilisable (package Python)
  visda.py                 liste les images VisDA, découpe le réel, tire les images d'entraînement
  classifier.py            chargement des images, ResNet, entraînement, scores, sauvegarde
  experiment.py            entraîner + évaluer en un seul appel
  viz.py                   affiche des images, matrices de confusion, courbes d'apprentissage
  hub.py                   envoie et recharge les modèles sur Hugging Face
  concepts.py              concepts avec Holistic CRAFT (Xplique)
  composite.py             colle les objets synthétiques sur de vraies photos
  imagenette.py            télécharge Imagenette

experiments/               les scripts qui produisent les résultats (section 9)
figures/                   les images de ce README
visda.ipynb                entraîner et évaluer
concepts_visda.ipynb       les concepts des 12 classes
xplique_visda.ipynb        expliquer une classe en détail
visualization.ipynb        premiers essais sur Imagenette
Nolan.ipynb                exploration des données et premier classifieur de Nolan
xplique_tests/             vérifie que Xplique est bien installé
setup_mac_linux.sh         installation
download_visda.sh          téléchargement de VisDA

data/  runs/  results/     données, modèles et résultats : sur chaque PC, jamais sur GitHub
```

## 7. Les notebooks

| Notebook | À quoi il sert | Ce qu'on règle en haut |
|---|---|---|
| `visda.ipynb` | Entraîner sur le réel seul, puis sur réel + synthétique, et comparer | `CLASSES`, `N_REAL`, `SYNTH_RATIO`, `EPOCHS`, `SEED` |
| `concepts_visda.ipynb` | Voir les concepts des 12 classes, lesquels sont partagés, et ce qui se passe si on en efface un | `MODEL`, `REPO`, `N_CONCEPTS`, `N_PER_CLASS` |
| `xplique_visda.ipynb` | Étudier une seule classe : pixels importants, concepts, effacement de concepts | `MODEL`, `REPO`, `TARGET` |

**Choisir les classes** dans `visda.ipynb` :

```python
CLASSES = ["car", "truck"]          # deux classes précises
CLASSES = ["car", "truck", "bus"]   # trois ou plus
CLASSES = 5                         # les 5 premières
CLASSES = "all"                     # les 12
```

**Choisir le modèle** dans les notebooks de concepts : `REPO = "Remboum/hddl-visda"` le télécharge depuis Hugging Face, `REPO = None` le lit dans `runs/`.

Modèles disponibles sur [Hugging Face](https://huggingface.co/Remboum/hddl-visda) :

| Fichier | Entraîné sur | Balanced accuracy |
|---|---|---:|
| `visda_full_real.pt` | Tout le réel | 69,4 % |
| `visda_full_real_synth.pt` | Tout le réel + tout le synthétique | 66,9 % |
| `visda_all_real.pt` | Peu de réel (premier essai) | 51,1 % |

> Si la mémoire sature dans `concepts_visda.ipynb`, mettre `N_PER_CLASS = 100` au lieu de `None`.

## 8. Les fonctions

Toutes les images sont des tenseurs `(N, 3, H, W)` entre 0 et 1. La normalisation est **dans le modèle** : on peut donc donner directement les images au modèle ou à Xplique.

### Entraîner et évaluer : `hddl.experiment`

```python
from hddl.experiment import train_visda
from hddl.viz import plot_confusion, plot_history

res = train_visda(["car", "truck"], n_real=300, synth_ratio=2, epochs=10, seed=0,
                  save_to="runs/mon_modele.pt")
plot_history(res["history"])              # train et validation, epoch par epoch
plot_confusion(res["cm"], res["names"])   # sur le test réel
print(res["test_bal_acc"])
```

| Paramètre | Signification |
|---|---|
| `classes` | `"all"`, un nombre, ou une liste de noms |
| `n_real` | Vraies images par classe. `None` : toutes |
| `synth_ratio` | Synthétiques par vraie image : `0` aucune, `2` deux fois plus, `"all"` toutes |
| `epochs`, `lr`, `batch_size`, `image_size` | Réglages habituels |
| `seed` | Tirage des images d'entraînement, initialisation, ordre |
| `save_to` | Où enregistrer le modèle (facultatif) |
| `checkpoint` | Fichier de reprise : si l'entraînement est coupé, relancer la même commande le continue |

Le résultat est un dictionnaire : `model`, `cm` (matrice de confusion), `names`, `history`, `val_acc`, `test_acc`, `test_bal_acc`, `n_train`.

### Les données : `hddl.visda`

```python
from hddl import visda

visda.CLASSES                                  # les 12 noms, dans l'ordre des labels
visda.list_images(visda.REAL)["car"]           # chemins des vraies voitures (visda.SYNTH : synthétiques)
splits = visda.real_splits(["car", "truck"])   # {"train", "val", "test"} -> {classe: chemins}
samples = visda.make_train(["car", "truck"], n_real=100, synth_ratio=2, seed=0)   # [(chemin, label), ...]
```

> Ne jamais passer la seed d'entraînement à `real_splits` : des images de test passeraient dans l'entraînement.

### Le classifieur : `hddl.classifier`

| Fonction | Ce qu'elle fait |
|---|---|
| `build_model(num_classes)` | Crée un ResNet-18 avec la normalisation incluse |
| `loader_from_samples(samples, classes, image_size, batch_size, shuffle, seed)` | Liste `[(chemin, label)]` → `DataLoader` |
| `train(model, train_loader, val_loader, epochs)` | Entraîne, garde la meilleure epoch, renvoie `(model, history)` |
| `confusion_matrix(model, loader)` | Lignes : vraie classe. Colonnes : classe prédite |
| `accuracy(cm)`, `balanced_accuracy(cm)` | Les scores, à partir de cette matrice |
| `save(model, path, classes)`, `load(path)` | Enregistre ; recharge `(model, classes)` |
| `set_seed(seed)` | Rend l'entraînement reproductible |

### Les images et les courbes : `hddl.viz`

```python
from hddl.viz import show_visda
show_visda(["bicycle", "motorcycle"], n=6, seed=0)   # une ligne réelle puis une ligne synthétique par classe
```

`plot_confusion` et `plot_history` sont montrées plus haut. `show_samples` fait la même chose que `show_visda` pour Imagenette. Toutes acceptent `save_to="results/figure.png"`.

### Partager un modèle : `hddl.hub`

```python
from hddl import hub
model, classes = hub.load("visda_full_real.pt", "Remboum/hddl-visda")   # depuis Hugging Face
model, classes = hub.load("mon_modele.pt")                              # depuis runs/
hub.push("runs/mon_modele.pt", "mon-pseudo/mon-depot")                  # envoyer (dépôt privé par défaut)
```

Pour envoyer, il faut se connecter une fois dans un terminal avec `.venv/bin/hf auth login` et un token « write » créé sur [cette page](https://huggingface.co/settings/tokens). **Ne jamais écrire le token dans un notebook ou un fichier du repo.**

### Les concepts : `hddl.concepts`

```python
import tensorflow as tf   # à importer avant torch
from hddl import concepts, hub, visda

model, classes = hub.load("visda_full_real.pt", "Remboum/hddl-visda")
x = concepts.load_images(visda.real_splits(classes)["test"]["bicycle"][:100])

craft = concepts.holistic_craft(model, n_concepts=10)
craft.fit(x)                                            # apprend les concepts
u = craft.transform(x)                                  # où est chaque concept : (images, h, w, concepts)
contrib = concepts.contributions_all(model, craft, u)   # (images, classes, concepts)
```

| Fonction | Ce qu'elle fait |
|---|---|
| `load_images(paths)` | Chemins → tenseur, avec le même traitement qu'à l'entraînement |
| `predict_proba(model, x)` | Probabilité de chaque classe |
| `holistic_craft(model, n_concepts)` | Prépare Holistic CRAFT pour nos modèles |
| `contributions_all(model, craft, u)` | Ce que chaque concept ajoute ou retire au score de chaque classe |
| `contributions(craft, x, target)` | Pareil, pour une seule classe |
| `proba_without(model, craft, x, remove=[3])` | Probabilités quand on efface le concept 3 |
| `concept_overlap(model, x_real, x_synth, y)` | Recouvrement réel / synthétique de chaque classe (section 5.2) |

> Les numéros de concepts (`C0`, `C1`…) n'ont de sens que pour un modèle et un apprentissage : le `C3` d'un modèle n'a rien à voir avec le `C3` d'un autre.

### Les collages : `hddl.composite`

```python
from hddl import composite, visda
path = visda.list_images(visda.SYNTH)["bicycle"][0]
composite.composite(path)   # chemin de la même image, collée sur une vraie photo
```

Les images sont créées une seule fois, dans `data/visda_fonds_reels/`.

## 9. Refaire les expériences

Toutes les commandes se lancent depuis la racine du repo.

| Commande | Ce qu'elle produit | Section |
|---|---|---|
| `.venv/bin/python experiments/train_full.py` | Les deux modèles entraînés sur toutes les images (plusieurs heures) | 5.1 |
| `.venv/bin/python experiments/fonds_reels.py` | `reel`, `blanc`, `fonds`, `pre` sur 3 seeds (environ 1 h 30) | 5.3 |
| `.venv/bin/python experiments/analyse_fonds.py` | Le détail par classe de l'expérience précédente | 5.3 |
| `.venv/bin/python experiments/courbe.py` | 25, 50 et 100 vraies photos par classe, et la courbe (environ 2 h). Lancer `fonds_reels.py` avant : il fournit les points à 300 | 5.4 |
| `.venv/bin/python experiments/figures_readme.py` | Les deux autres figures de ce README. Lancer `fonds_reels.py` avant | 5.2 |
| `.venv/bin/python experiments/essai_classifier.py` | Petit test du classifieur sur Imagenette | |

Les durées sont celles d'un GPU de portable, branché sur secteur.

Les trois longs entraînements **reprennent là où ils se sont arrêtés** : après une coupure, relancer la même commande. Les résultats vont dans `results/` et les modèles dans `runs/`.

## 10. Travailler à plusieurs sur le GitHub

- **`main`** : la version qui marche. On n'y travaille pas directement.
- **`dev`** : la version en cours, qu'on fusionne dans `main` avec une pull request.

Pour ajouter quelque chose :

```bash
git switch dev && git pull              # partir de la dernière version
git switch -c ma-branche                # une branche par sujet
# ... modifier, tester ...
git status                              # vérifier ce qui va partir
git add hddl/mon_fichier.py             # choisir les fichiers, éviter « git add . »
git commit -m "Ce que ça change"
git push -u origin ma-branche           # puis ouvrir une pull request vers dev sur GitHub
```

Les règles qui évitent les ennuis :

- **Pas de données ni de modèles sur GitHub.** `data/`, `runs/` et `results/` sont ignorés. Les modèles passent par Hugging Face.
- **Pas de token ni de mot de passe** dans le code ou les notebooks.
- **Un notebook, une personne à la fois :** deux modifications du même notebook donnent des conflits pénibles à régler. Pour un essai personnel, travailler sur une copie.
- **Le code réutilisable va dans `hddl/`**, pas dans un notebook : tout le monde peut alors l'importer.
- **Après un `git pull` qui modifie `requirements.txt` ou `setup_mac_linux.sh`**, relancer `./setup_mac_linux.sh`.

## 11. Problèmes fréquents

| Problème | Solution |
|---|---|
| `ModuleNotFoundError: No module named 'hddl'` | Choisir le noyau `.venv`, ou lancer une fois `.venv/bin/python -m pip install -e .` |
| `FileNotFoundError` sur `image_list.txt` | VisDA n'est pas téléchargé : `./download_visda.sh` |
| `pip check` se plaint de Xplique et TensorFlow | Normal : Xplique 2 demande un TensorFlow plus récent, mais marche avec notre version 2.15 |
| Erreur 404 sur Hugging Face | Vérifier le nom du fichier et celui du dépôt |
| Erreur 401 ou 403 sur Hugging Face | Se connecter avec `.venv/bin/hf auth login`, et envoyer vers son propre dépôt |
| Le noyau s'arrête sans message | Souvent la mémoire : mettre `N_PER_CLASS = 100`, et ne rien entraîner en même temps |
| L'entraînement se bloque après une mise en veille | L'arrêter et relancer la même commande : il reprend à la dernière epoch finie |
| Grad-CAM ne marche pas | Celui de Xplique ne gère que Keras. Utiliser les méthodes de `xplique_visda.ipynb` |
