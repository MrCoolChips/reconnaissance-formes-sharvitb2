# Reconnaissance des formes sur la base SharvitB2

Projet M1 Informatique, Université Paris Cité (2026–2027)
Binôme : Berat Cibikci, Egemen Yapsik

Code en Java 17 (ou plus récent), sans bibliothèque externe.

## Lancer le projet

Depuis ce dossier (macOS, Linux ou Windows) :

```bash
javac -encoding UTF-8 --release 17 -d out -sourcepath src src/experiment/Main.java
java -cp out experiment.Main --experience tout
```

| Option | Rôle | Défaut |
|---|---|---|
| `--experience` | `tout`, `knn`, `nuees`, `vote`, `svmmlp`, `pr`, `echelle`, `sousensembles`, `extensions`, `ui` | `tout` |
| `--donnees` | dossier des signatures | `exemples/=Signatures` |
| `--sortie` | dossier des résultats | `results` |
| `--graine` | graine aléatoire | `42` |

Durée : moins d'une minute par expérience, sauf `svmmlp` (environ 5 min) et
`sousensembles` (environ 6 min). `ui` régénère seulement le tableau de bord.

## Organisation du code (`src/`)

| Paquetage | Contenu |
|---|---|
| `model` | formes, jeu de données, choix des 6 / 12 / 18 classes |
| `io` | lecture des fichiers `SxxNyyy.MET`, écriture des CSV, tableau de bord |
| `distance` | distances de Minkowski (L1, L2) |
| `classifier` | k-PPV, k-means, vote, SVM, MLP, Bayes, choix automatique de k |
| `evaluation` | leave-one-out, K plis, matrice de confusion, précision / rappel, algorithme hongrois |
| `experiment` | `Main` et une classe par expérience |

Correspondance avec le sujet :

- **2.a** k-PPV : `classifier/KPlusProchesVoisins`
- **2.b** k-means : `classifier/NueesDynamiques` et `evaluation/AffectationHongroise`
- **2.c** vote majoritaire : `classifier/VoteMajoritaire`
- **2.d** SVM et MLP (facultatif) : `classifier/Svm`, `classifier/Mlp`
- **3** évaluation : `evaluation/` ; **4** expériences : `experiment/`

## Résultats (`results/`)

- un fichier CSV par expérience (`knn_*`, `kmeans_*`, `vote_*`, `svm_*`, `mlp_*`,
  `pr_*`, `echelle_*`, `sous_ensembles_*`, `extensions_*`) ;
- `journal.txt` : toute la sortie de la console ;
- `tableau_de_bord.html` : tous les résultats en graphiques, à ouvrir dans un navigateur
  (fonctionne sans connexion).

## Remarques

- Le protocole principal est le leave-one-out. La normalisation et les poids du vote
  sont toujours calculés sur l'apprentissage seulement.
- La graine est fixe : les résultats sont identiques à chaque exécution.
- Le fichier `s05n011.zrkt.txt` a une faute dans son extension : il est lu comme ZRK,
  avec un avertissement.
