# Can synthetic images improve a classifier?

Projet HDDL, 5A, INSA Toulouse : Ajerame, Malesys, Carlisi. La présentation est dans [`presentation/presentation.pptx`](presentation/presentation.pptx).

Les vraies photos coûtent cher : il faut les prendre et les annoter. Les images 3D, elles, sont générées et déjà annotées. **Dans quelle mesure des images 3D aident-elles un classifieur à reconnaître de vraies photos ?**

On travaille sur 3 classes de [VisDA-2017](http://ai.bu.edu/visda-2017/) : `horse`, `car` et `truck`. Deux classes se ressemblent (la voiture et le camion), la troisième est très différente.

**En bref :**
- La 3D seule n'aide pas.
- Avec un fond ajouté aux images 3D, le meilleur modèle (B, mélangé) passe de 74,0 à 76,6 % sur les vraies photos. Ce gain n'est mesuré qu'avec une seule seed.
- Holistic CRAFT montre pourquoi le fond aide. Avec un fond, le modèle utilise beaucoup plus les mêmes concepts pour le réel et pour la 3D : le recouvrement passe de 0,39 à 0,78.

## Les données

Toujours le même nombre d'images par classe, et toujours les mêmes images (tirage fixe, seed 0).

| Partie | Images par classe | Total |
|---|---:|---:|
| Train réel | 3000 | 9000 |
| Validation réelle | 704 | 2112 |
| Test réel | 704 | 2112 |
| 3D, pour B et C | 3000, 6000, 9000 | jusqu'à 27000 |
| 3D, pour A | 10, 25, 50, 100, 1000 | jusqu'à 3000 |

Deux types d'images 3D, avec les mêmes objets :

- **3D** : les rendus de VisDA, sur fond blanc ;
- **3D + fond** : les mêmes rendus, avec une photo de paysage à la place du blanc.

![Exemples : réel, 3D, 3D + fond](figures/exemples.png)

**Comment on ajoute le fond** (`fonds.py`, sans réseau de neurones) :

1. **Masque** : un pixel presque blanc (niveau de gris ≥ 225 sur 255) est du fond, le reste est l'objet. On rebouche les petits trous de moins de 600 pixels.
2. **Paysage** : une photo de Places365 (champs, forêts, déserts, routes de campagne), tirée au hasard.
3. **Collage** : le masque est un peu flouté, pour adoucir le bord, puis on mélange l'objet et le paysage.

On n'a pas choisi le fond selon la classe (une ferme pour le cheval, une route pour le camion) : le modèle aurait pu apprendre le décor au lieu de l'objet. Les 3 classes utilisent donc les mêmes paysages, au hasard. Limite : l'ombre grise du rendu reste collée à l'objet.

## Les modèles

Toujours un ResNet-18 entraîné depuis zéro, sur des images de 128 × 128, avec AdamW et des batchs de 64. Chaque étape dure 20 epochs, et on garde la meilleure epoch en validation. Le test ne sert qu'à mesurer le score final.

| Nom (présentation) | Fichiers | Entraînement |
|---|---|---|
| Référence | `baseline` | les 3000 vraies photos par classe, lr 1e-3 |
| A. Fine-tuning | `finetune_{3d,3d_fond}_N` | la référence, fine-tunée un peu avec N images 3D par classe (N = 10, 25, 50, 100 ou 1000), lr 1e-5, 5 epochs au plus |
| B. Mélangés | `melange_{3d,3d_fond}_N` | depuis zéro, 3000 vraies photos + N images 3D par classe mélangées (N = 3000, 6000 ou 9000) |
| C. 3D puis réel | `phase1_..._N`, puis `{3d,3d_fond}_puis_reel_N` | depuis zéro sur N images 3D (dernière epoch gardée), puis fine-tuning sur les 3000 vraies photos, lr 1e-4 |
| Ancien A (annexe) | `reel_puis_{3d,3d_fond}_N` | notre première version du fine-tuning : la référence, puis +3000 images 3D par classe, trois fois de suite, lr 1e-4 |

À un palier donné, B et C ont vu les mêmes images, le même nombre de fois.

## Résultats

Un point = un modèle, testé sur les 2112 vraies photos du test. Le point 0 est la référence (74,0 %). **Les axes verticaux sont zoomés et différents d'un graphique à l'autre.**

![Résultats](figures/resultats.png)

- **A, fine-tuning :** jusqu'à 100 images 3D par classe, rien ne change (73,2 à 73,6 %). Avec 1000 images, le modèle oublie le réel et tombe à 53,4 %. Avec un fond, il oublie beaucoup moins : 72,4 %.
- **B, mélangés :** sans fond, on reste au niveau de la référence. Avec un fond, on la dépasse à chaque palier, jusqu'à **76,6 %** avec 9000 images par classe (+2,6 points). En validation, l'écart n'est que de 0,5 point : ce gain reste à confirmer avec d'autres seeds.
- **C, 3D puis réel :** sans fond, environ 3 points sous la référence. Avec un fond, on revient au niveau de la référence. Juste après la phase 3D, sans aucune vraie photo, le modèle est au hasard (33,2 % avec 9000 images 3D, 41,5 % avec fond).
- **Le fond aide partout :** pour B et C, la 3D + fond fait mieux que la 3D à chaque palier.

<details>
<summary>Le tableau complet (sortie de <code>plot.py</code>) : accuracy par classe et temps d'entraînement</summary>

Les colonnes `horse`, `car` et `truck` donnent l'accuracy de chaque classe sur le test. Le temps total part de zéro et compte les étapes précédentes (la référence pour A, la phase 3D pour C). Le chargement des images n'est pas compté. GPU d'un portable : NVIDIA RTX 500 Ada, 4 Go.

| Modèle | Synthétiques par classe | Accuracy test | horse | car | truck | Temps de l'étape | Temps total |
|---|---|---:|---:|---:|---:|---:|---:|
| Réel seul (référence) | 0 | 74,0 % | 91,9 % | 59,8 % | 70,3 % | 3,8 min | 3,8 min |
| A. Fine-tuning léger, 3D | 10 | 73,6 % | 90,9 % | 61,1 % | 68,8 % | 0,1 min | 3,9 min |
| A. Fine-tuning léger, 3D | 25 | 73,3 % | 90,8 % | 63,2 % | 66,1 % | 0,1 min | 3,8 min |
| A. Fine-tuning léger, 3D | 50 | 73,4 % | 89,3 % | 65,6 % | 65,2 % | 0,1 min | 3,9 min |
| A. Fine-tuning léger, 3D | 100 | 73,2 % | 86,5 % | 72,0 % | 61,1 % | 0,1 min | 3,9 min |
| A. Fine-tuning léger, 3D | 1000 | 53,4 % | 45,2 % | 94,0 % | 21,0 % | 0,4 min | 4,1 min |
| A. Fine-tuning léger, 3D + fond | 10 | 73,7 % | 89,2 % | 64,8 % | 67,2 % | 0,1 min | 3,8 min |
| A. Fine-tuning léger, 3D + fond | 25 | 73,9 % | 89,8 % | 66,1 % | 65,9 % | 0,1 min | 3,8 min |
| A. Fine-tuning léger, 3D + fond | 50 | 73,9 % | 89,2 % | 65,9 % | 66,6 % | 0,1 min | 3,9 min |
| A. Fine-tuning léger, 3D + fond | 100 | 73,8 % | 89,6 % | 65,5 % | 66,2 % | 0,1 min | 3,9 min |
| A. Fine-tuning léger, 3D + fond | 1000 | 72,4 % | 81,5 % | 80,5 % | 55,1 % | 0,4 min | 4,1 min |
| B. Mélangés, 3D | 3000 | 73,7 % | 89,5 % | 63,1 % | 68,5 % | 7,3 min | 7,3 min |
| B. Mélangés, 3D | 6000 | 74,5 % | 85,4 % | 68,6 % | 69,6 % | 11,4 min | 11,4 min |
| B. Mélangés, 3D | 9000 | 73,6 % | 87,9 % | 74,1 % | 58,8 % | 16,8 min | 16,8 min |
| B. Mélangés, 3D + fond | 3000 | 75,0 % | 87,8 % | 72,6 % | 64,8 % | 7,4 min | 7,4 min |
| B. Mélangés, 3D + fond | 6000 | 75,2 % | 87,2 % | 70,9 % | 67,5 % | 10,9 min | 10,9 min |
| B. Mélangés, 3D + fond | 9000 | 76,6 % | 90,3 % | 74,6 % | 64,8 % | 14,4 min | 14,4 min |
| C. 3D puis réel, 3D | 3000 | 70,4 % | 85,7 % | 71,6 % | 54,0 % | 3,8 min | 7,5 min |
| C. 3D puis réel, 3D | 6000 | 71,2 % | 83,1 % | 62,2 % | 68,3 % | 4,3 min | 12,7 min |
| C. 3D puis réel, 3D | 9000 | 70,8 % | 84,5 % | 64,2 % | 63,6 % | 3,9 min | 14,8 min |
| C. 3D puis réel, 3D + fond | 3000 | 74,5 % | 89,5 % | 64,1 % | 69,9 % | 3,8 min | 7,7 min |
| C. 3D puis réel, 3D + fond | 6000 | 73,5 % | 84,2 % | 66,9 % | 69,5 % | 3,8 min | 11,1 min |
| C. 3D puis réel, 3D + fond | 9000 | 74,6 % | 85,8 % | 70,9 % | 67,0 % | 3,8 min | 14,6 min |
| C, phase 3D seule (avant le réel), 3D | 3000 | 32,4 % | 0,0 % | 83,8 % | 13,4 % | 3,8 min | 3,8 min |
| C, phase 3D seule (avant le réel), 3D | 6000 | 33,1 % | 0,4 % | 89,2 % | 9,8 % | 8,4 min | 8,4 min |
| C, phase 3D seule (avant le réel), 3D | 9000 | 33,2 % | 1,4 % | 96,4 % | 1,8 % | 11,0 min | 11,0 min |
| C, phase 3D seule (avant le réel), 3D + fond | 3000 | 36,4 % | 23,3 % | 79,5 % | 6,2 % | 3,8 min | 3,8 min |
| C, phase 3D seule (avant le réel), 3D + fond | 6000 | 39,6 % | 37,9 % | 70,7 % | 10,1 % | 7,3 min | 7,3 min |
| C, phase 3D seule (avant le réel), 3D + fond | 9000 | 41,5 % | 48,3 % | 73,0 % | 3,1 % | 10,9 min | 10,9 min |
| Ancien A : fine-tuning lourd, 3D | 3000 | 42,4 % | 22,0 % | 96,9 % | 8,4 % | 3,8 min | 7,6 min |
| Ancien A : fine-tuning lourd, 3D | 6000 | 40,3 % | 18,2 % | 95,5 % | 7,4 % | 3,8 min | 11,3 min |
| Ancien A : fine-tuning lourd, 3D | 9000 | 39,6 % | 15,9 % | 94,3 % | 8,5 % | 4,3 min | 15,7 min |
| Ancien A : fine-tuning lourd, 3D + fond | 3000 | 65,6 % | 77,3 % | 76,1 % | 43,5 % | 3,8 min | 7,6 min |
| Ancien A : fine-tuning lourd, 3D + fond | 6000 | 59,3 % | 65,8 % | 82,4 % | 29,8 % | 3,9 min | 11,5 min |
| Ancien A : fine-tuning lourd, 3D + fond | 9000 | 55,7 % | 67,2 % | 85,8 % | 14,1 % | 3,8 min | 15,3 min |

</details>

## Pourquoi le fond aide-t-il ? Holistic CRAFT

On ouvre le modèle B à 9000 images 3D par classe, sans fond puis avec fond, avec Holistic CRAFT, une méthode de [Xplique](https://github.com/deel-ai/xplique). Tout est dans `concepts.py`.

### Le métamodèle

1. **On coupe le modèle en deux.** g, ce sont les convolutions : l'image entre, les activations A sortent. h, c'est la tête : une moyenne, puis une couche linéaire qui donne un score par classe. Le modèle est figé : on ne réentraîne rien.
2. **On apprend les concepts.** On passe 720 images dans g : pour chaque classe, 120 vraies photos du test et 120 images 3D jamais vues à l'entraînement (les n° 9001 à 9120). Une NMF écrit les activations **A ≈ U W**, avec U et W positifs. **W** contient les 20 concepts, des motifs d'activations. **U** dit où chaque concept se trouve dans chaque image, et avec quelle force. La NMF ne voit pas les étiquettes.
3. **On vérifie.** On remplace A par U W, on remet la tête h, et on prédit sur 900 autres vraies photos du test, W restant figé. Le métamodèle donne la même classe que le vrai modèle dans 97,0 % des cas sans fond, et 97,7 % avec fond. On peut donc lire les concepts à la place du réseau.

Il y a un métamodèle par modèle : un pour B sans fond, appris avec les images 3D, et un pour B avec fond, appris avec les mêmes rendus et un paysage. Les vraies photos sont les mêmes pour les deux.

### La part d'un concept dans le score (pₖ)

Comme h est linéaire, le score « camion » d'une image x est exactement une somme, avec une contribution par concept :

score(x) = b + Σₖ uₖ(x) βₖ

- uₖ(x) : la présence du concept k dans l'image x (lue dans U) ;
- βₖ : le poids du concept k dans le score de la classe (les poids de la classe dans h, multipliés par la ligne k de W).

Si on efface le concept k, le score baisse exactement de sa contribution, uₖ(x) βₖ. Pour obtenir la part du concept dans le score d'une classe (fonction `shares`) :

1. on fait la moyenne de la présence uₖ(x) sur les 120 images de la classe : les 120 vraies photos d'un côté, les 120 images 3D de l'autre ;
2. on multiplie par βₖ ;
3. on met à 0 les concepts qui poussent contre la classe (βₖ négatif) ;
4. on divise par la somme. On obtient pₖ, la part du concept k dans le score de la classe, qui fait 100 % en tout.

### 1. Le réel et la 3D partagent-ils leurs concepts ?

Le **recouvrement** compare les parts sur le réel et sur la 3D : R = Σₖ min(pₖ réel, pₖ 3D). 0 = aucun concept en commun, 1 = les mêmes concepts, dans les mêmes proportions.

| Modèle B, 20 concepts | Cheval | Voiture | Camion | Moyenne |
|---|---:|---:|---:|---:|
| Sans fond | 0,36 | 0,37 | 0,43 | **0,39** |
| Avec fond | 0,76 | 0,71 | 0,87 | **0,78** |

Avec 30 et 40 concepts, le sens est le même (en moyenne sur 20, 30 et 40 : 0,38 sans fond, 0,74 avec fond).

À nuancer :
- **Une partie de l'effet vient des images elles-mêmes.** La référence, qui n'a jamais vu de 3D, passe déjà de 0,78 à 0,88.
- **Un fort recouvrement ne fait pas un bon score.** L'ancien A a un recouvrement de 0,77 sans fond, pour seulement 39,6 % d'accuracy.

**Exemple, le camion.** Sans fond, le concept principal des camions 3D fait 30 % de leur score, mais seulement 5 % sur les vrais camions. Avec un fond, le concept principal est le même pour les deux : 21 % sur les vrais camions, 25 % sur la 3D. C'est la même chose pour le cheval, pas pour la voiture.

| B sans fond | B avec fond |
|---|---|
| ![Concepts, sans fond](figures/xplique_concepts_3d.png) | ![Concepts, avec fond](figures/xplique_concepts_3d_fond.png) |

En vert, là où le concept est présent. On montre les 4 images, sur 120, où il est le plus présent. Deux lignes par classe : le concept principal sur le réel, puis celui sur la 3D. Le vert est souvent en bas, vers les pattes, les roues et le sol : un concept peut contenir une part de décor.

### 2. Les concepts de la 3D servent-ils sur les vraies photos ?

Pour chaque concept, on calcule la part de sa présence qui vient des vraies photos : présence sur le réel / (présence sur le réel + présence sur la 3D), sur les 360 + 360 images. Un concept est **surtout 3D** sous 30 %. Sans fond, il y en a **12 sur 20** ; avec fond, **7 sur 20**.

On efface ensuite ces concepts dans le métamodèle (uₖ = 0) et on mesure ses bonnes réponses sur 900 autres vraies photos. Pour comparer, on efface autant de concepts tirés au hasard (moyenne de 20 tirages).

| Modèle | Concepts | Surtout 3D | Avant | Sans eux | Sans autant au hasard |
|---|---:|---:|---:|---:|---:|
| B sans fond | 10 | 6 | 72,2 % | 72,0 % | 54,1 % |
| B sans fond | 20 | 12 | 72,2 % | 72,0 % | 58,6 % |
| B sans fond | 30 | 18 | 72,3 % | 72,2 % | 64,3 % |
| B avec fond | 10 | 5 | 73,8 % | 70,9 % | 65,0 % |
| B avec fond | 20 | 7 | 73,6 % | 74,9 % | 70,9 % |
| B avec fond | 30 | 15 | 74,1 % | 73,8 % | 70,8 % |

- **Sans fond, effacer les 12 concepts surtout 3D ne change rien sur les vraies photos** (72,2 → 72,0 %), alors qu'en effacer 12 au hasard fait tomber le score à 58,6 %. Ces concepts ne servaient qu'à la 3D : une bonne partie de ce que le modèle apprend sur la 3D sans fond est perdue pour le réel.
- **Avec fond, il y en a moins**, et l'effet de leur effacement n'est pas net.

Ces scores sont ceux du métamodèle, sur 900 photos, et pas ceux du ResNet sur le test (73,6 % sans fond, 76,6 % avec fond).

## Limites

- **Une seule seed** : on ne commente pas les écarts de 1 ou 2 points. Le gain de B avec fond est à confirmer.
- **Des fonds simples, au hasard** : l'ombre reste collée à l'objet, et les images restent peu réalistes.
- **Le recouvrement aide à comprendre, il ne prouve pas la cause** du gain.
- **Le temps de calcul n'est pas le même** : plus il y a de 3D, plus l'entraînement fait de pas.

## Utiliser le code

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
./download_visda.sh            # VisDA dans data/ (train = 3D, validation = vraies photos)
.venv/bin/python fonds.py      # télécharge les paysages (525 Mo) et crée data/synth_fond/
.venv/bin/python train.py      # entraîne tous les modèles (environ 3 h sur un GPU de portable)
.venv/bin/python plot.py       # figures/resultats.png et le tableau complet
.venv/bin/python concepts.py   # Holistic CRAFT : results/concepts.json et figures/xplique_concepts_*.png
```

`train.py` saute les modèles qui ont déjà un fichier dans `results/`. Pour tout réentraîner, vider `results/` d'abord.

## Les fichiers

| Fichier | Rôle |
|---|---|
| `download_visda.sh` | télécharge et décompresse VisDA-2017 dans `data/` |
| `data.py` | choix et chargement des images |
| `fonds.py` | crée les images 3D + fond |
| `train.py` | entraîne et évalue tous les modèles |
| `plot.py` | le graphique et le tableau des résultats |
| `concepts.py` | Holistic CRAFT |
| `results/` | un fichier JSON par modèle, plus `concepts.json` |
| `figures/` | les images du README |
| `presentation/` | la présentation |

**`data.py`** : choisit et charge les images.
- Attention aux noms de VisDA : `data/train/` contient les images **3D**, et `data/validation/` les **vraies photos**.
- Pour chaque classe, les fichiers sont mélangés dans un ordre fixe (seed 0), puis découpés : 704 photos pour la validation, 704 pour le test, 3000 pour l'entraînement. Aucune image n'est commune à deux parties.
- `synth_paths(kind, start, stop)` donne les images 3D n° `start` à `stop`, les mêmes objets pour la 3D et la 3D + fond.
- `load` les charge en mémoire, en 128 × 128.

**`fonds.py`** : crée les images 3D + fond dans `data/synth_fond/`, avec le masque, le paysage et le collage décrits plus haut.
- Le paysage dépend seulement du nom du rendu : relancer le script donne exactement les mêmes images.
- `--n 10` n'en crée que 10 par classe, pour vérifier `figures/exemples.png`.

**`train.py`** : entraîne et évalue tous les modèles du tableau.
- `new_model` crée un ResNet-18 avec toujours les mêmes poids de départ.
- `fit` entraîne et garde la meilleure epoch en validation.
- `step` fait une étape (depuis zéro ou depuis un autre modèle), puis la teste sur les 2112 vraies photos du test.
- Chaque modèle donne `results/<nom>.json` (accuracy de validation par epoch, accuracy de test, matrice de confusion, temps) et `runs/<nom>.pt` (les poids).
- Le dossier `runs/` n'est pas dans le dépôt : il faut lancer `train.py` avant `concepts.py`.

**`plot.py`** : lit `results/*.json`.
- Trace les 3 graphiques A, B, C de la présentation dans `figures/resultats.png`.
- Affiche le tableau complet en Markdown.

**`concepts.py`** : Holistic CRAFT, sur la référence, sur B et sur l'ancien A (sans fond et avec fond). Les fonctions :
- `load_images` : les 720 images pour apprendre les concepts, et les 900 vraies photos pour les tester ;
- `fit_concepts` : coupe le modèle en g et h, puis apprend U et W par NMF ;
- `shares` : la part pₖ de chaque concept dans le score de chaque classe ;
- `meta_logits` : les scores du métamodèle, en effaçant éventuellement des concepts ;
- `fidelity` : fidélité du métamodèle ;
- `overlap` : recouvrement R ;
- `erase` : effacement des concepts surtout 3D ;
- `concept_figure` : les images des concepts principaux.

Tout est écrit dans `results/concepts.json`, en environ 7 minutes sur GPU.
