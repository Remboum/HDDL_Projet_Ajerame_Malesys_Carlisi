# Can synthetic images improve a classifier?

Projet 5A HDDL (N7) : Ajerame, Malesys, Carlisi.

On entraîne un classifieur sur 3 classes de [VisDA-2017](http://ai.bu.edu/visda-2017/) (`horse`, `car`, `truck`) et on regarde si des images 3D l'aident à reconnaître de **vraies** photos.

## Les données

Toujours le même nombre d'images par classe, et toujours les mêmes images.

| Partie | Images par classe | Total |
|---|---:|---:|
| Train réel | 3000 | 9000 |
| Validation réelle | 704 | 2112 |
| Test réel | 704 | 2112 |
| Synthétique (paliers) | 3000, 6000, 9000 | 9000, 18000, 27000 |

Deux types d'images synthétiques, avec les mêmes objets :

- **3D** : les rendus de VisDA, sur fond blanc ;
- **3D + fond** : les mêmes rendus, avec une photo de paysage à la place du blanc.

![Exemples](figures/exemples.png)

### Comment on ajoute le fond

1. **Masque** : un pixel presque blanc est du fond, le reste est l'objet. On rebouche les petits trous.
2. **Collage** : le fond est remplacé par une photo de paysage de Places365 (champs, forêts, déserts).
3. **Bords** : le masque est un peu flouté, pour un contour moins net.

Les trois classes utilisent les mêmes photos, tirées au hasard : le fond ne donne aucun indice sur la classe.

## Les modèles

Un ResNet-18 entraîné depuis zéro, images 128 × 128. La **baseline** voit seulement les 3000 photos réelles par classe.

| Méthode | Entraînement |
|---|---|
| Réel, puis synthétique | on part de la baseline, puis +3000 synthétiques par classe, trois fois de suite |
| Réel et synthétique mélangés | depuis zéro, avec les deux ensemble |
| Synthétique, puis réel | depuis zéro sur le synthétique, puis fine-tuning sur le réel |

Chaque méthode est faite avec la 3D et avec la 3D + fond : 6 méthodes, 3 paliers, plus la baseline.

Chaque étape dure 20 epochs. À un palier donné, toutes les méthodes ont donc vu les mêmes images, le même nombre de fois. On garde la meilleure epoch en validation (la dernière pour la phase synthétique de « synthétique, puis réel »). Le test ne sert qu'à mesurer le score final.

## Résultats

**Réponse courte : pas de gain clair avec 3000 vraies photos par classe.** Le meilleur modèle est le mélange réel et 3D + fond (9000 par classe) : 76,6 % sur le test, contre 74,0 % pour la baseline. En validation, l'écart n'est que de 0,5 point (75,8 % contre 75,3 %), et on n'a qu'une seule seed : ce gain reste à confirmer.

![Résultats](figures/resultats.png)

- **Le fond aide.** À chaque palier et pour chaque méthode, la 3D + fond fait mieux que la 3D seule : de 0,7 à 3 points pour le mélange, de 2 à 4 points pour « synthétique, puis réel ».
- **Finir sur le synthétique fait oublier le réel.** « Réel, puis synthétique » tombe à 40 % avec la 3D et à 56 % avec la 3D + fond (9000 par classe). Le score baisse à chaque palier.
- **Sans fond, la 3D n'apporte rien** : le mélange reste au niveau de la baseline, et « synthétique, puis réel » est environ 3 points en dessous.
- **Les classes ne bougent pas pareil.** Avec le meilleur modèle, `car` passe de 59,8 à 74,6 %, mais `truck` baisse de 70,3 à 64,8 %.

### Scores et temps d'entraînement

Les colonnes `horse`, `car` et `truck` donnent l'accuracy de chaque classe sur le test. Le temps total part de zéro : il compte aussi les étapes précédentes (la baseline pour « réel, puis synthétique », la phase synthétique pour « synthétique, puis réel »).

| Modèle | Synthétiques par classe | Accuracy test | horse | car | truck | Temps de l'étape | Temps total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Réel seul (baseline) | 0 | 74,0 % | 91,9 % | 59,8 % | 70,3 % | 3,8 min | 3,8 min |
| Réel, puis synthétique (3D) | 3000 | 42,4 % | 22,0 % | 96,9 % | 8,4 % | 3,8 min | 7,6 min |
| Réel, puis synthétique (3D) | 6000 | 40,3 % | 18,2 % | 95,5 % | 7,4 % | 3,8 min | 11,3 min |
| Réel, puis synthétique (3D) | 9000 | 39,6 % | 15,9 % | 94,3 % | 8,5 % | 4,3 min | 15,7 min |
| Réel, puis synthétique (3D + fond) | 3000 | 65,6 % | 77,3 % | 76,1 % | 43,5 % | 3,8 min | 7,6 min |
| Réel, puis synthétique (3D + fond) | 6000 | 59,3 % | 65,8 % | 82,4 % | 29,8 % | 3,9 min | 11,5 min |
| Réel, puis synthétique (3D + fond) | 9000 | 55,7 % | 67,2 % | 85,8 % | 14,1 % | 3,8 min | 15,3 min |
| Réel et synthétique mélangés (3D) | 3000 | 73,7 % | 89,5 % | 63,1 % | 68,5 % | 7,3 min | 7,3 min |
| Réel et synthétique mélangés (3D) | 6000 | 74,5 % | 85,4 % | 68,6 % | 69,6 % | 11,4 min | 11,4 min |
| Réel et synthétique mélangés (3D) | 9000 | 73,6 % | 87,9 % | 74,1 % | 58,8 % | 16,8 min | 16,8 min |
| Réel et synthétique mélangés (3D + fond) | 3000 | 75,0 % | 87,8 % | 72,6 % | 64,8 % | 7,4 min | 7,4 min |
| Réel et synthétique mélangés (3D + fond) | 6000 | 75,2 % | 87,2 % | 70,9 % | 67,5 % | 10,9 min | 10,9 min |
| Réel et synthétique mélangés (3D + fond) | 9000 | 76,6 % | 90,3 % | 74,6 % | 64,8 % | 14,4 min | 14,4 min |
| Synthétique, puis réel (3D) | 3000 | 70,4 % | 85,7 % | 71,6 % | 54,0 % | 3,8 min | 7,5 min |
| Synthétique, puis réel (3D) | 6000 | 71,2 % | 83,1 % | 62,2 % | 68,3 % | 4,3 min | 12,7 min |
| Synthétique, puis réel (3D) | 9000 | 70,8 % | 84,5 % | 64,2 % | 63,6 % | 3,9 min | 14,8 min |
| Synthétique, puis réel (3D + fond) | 3000 | 74,5 % | 89,5 % | 64,1 % | 69,9 % | 3,8 min | 7,7 min |
| Synthétique, puis réel (3D + fond) | 6000 | 73,5 % | 84,2 % | 66,9 % | 69,5 % | 3,8 min | 11,1 min |
| Synthétique, puis réel (3D + fond) | 9000 | 74,6 % | 85,8 % | 70,9 % | 67,0 % | 3,8 min | 14,6 min |

Les temps ne comptent pas le chargement des images. Ils sont mesurés sur le GPU d'un portable (NVIDIA RTX 500 Ada, 4 Go). Quelques étapes 3D à 6000 et 9000 ont pris jusqu'à 15 % de plus que prévu, probablement parce que le PC était sur batterie à ce moment-là.

### Limites

- **Une seule seed** : on ne peut pas commenter les écarts de 1 ou 2 points.
- **Les fonds sont simples** : l'ombre du rendu reste collée à l'objet, en gris clair, et quelques paysages contiennent un véhicule ou un animal.
- **Le temps de calcul n'est pas le même** : plus il y a de synthétique, plus il y a de pas d'entraînement que pour la baseline.

## Utiliser le code

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
./download_visda.sh            # VisDA dans data/
.venv/bin/python fonds.py      # télécharge les paysages (525 Mo) et crée les images 3D + fond
rm -r results                  # pour tout réentraîner : train.py saute les modèles déjà dans results/
.venv/bin/python train.py      # entraîne tout (environ 3 h sur un GPU de portable)
.venv/bin/python plot.py       # graphique et tableau
```

| Fichier | Rôle |
|---|---|
| `data.py` | choisit et charge les images |
| `fonds.py` | ajoute les fonds |
| `train.py` | entraîne et évalue les modèles, un fichier par modèle dans `results/` |
| `plot.py` | trace `figures/resultats.png` et affiche le tableau |
