# Classification de fleurs — Projet annuel Machine Learning

Classification supervisée de trois espèces (jasmin, jonquille, tournesol) avec un modèle linéaire implémenté en C++ et piloté en Python via `ctypes`. Le projet étudie la validité du modèle, sa convergence et sa généralisation avant son évaluation finale.

## Données et qualité

Le nettoyage documenté dans le notebook 00 a retiré 15 occurrences redondantes sur 5 368 images (0,28 %), sans conflit de classes ni erreur de lecture. Les fichiers ont été déplacés hors du dataset, dans `doublons_dataset/`. Une seconde analyse a confirmé zéro doublon selon la comparaison SHA-256 des pixels RGB redimensionnés à 64 × 64.

| Classe | Train | Test | Total |
|---|---:|---:|---:|
| Jasmin | 1408 | 352 | 1760 |
| Jonquille | 1428 | 353 | 1781 |
| Tournesol | 1450 | 362 | 1812 |
| **Total** | **4286** | **1067** | **5353** |

Les quasi-doublons (recadrage, rotation, augmentation) ne sont pas exclus par ce contrôle. La provenance et les licences des images doivent être documentées avant redistribution.

## Architecture

```text
Projet-Annuel-ML/
├── dataset/                 # classe/train et classe/test
├── doublons_dataset/        # sauvegarde locale des images retirées
├── cache/                   # données prétraitées, générées automatiquement
├── models/                  # configuration et poids générés
├── notebooks/
│   ├── 00_Nettoyage_Dataset.ipynb
│   ├── 01_Linear_Cas_de_tests.ipynb
│   ├── 02_Linear_Donnees.ipynb
│   ├── 03_Linear_Convergence.ipynb
│   ├── 04_Linear_Generalisation.ipynb
│   └── 05_Linear_Modele_final.ipynb
├── python/
│   ├── linear_model.py      # interface ctypes
│   ├── outils.py            # données, prétraitement, métriques
│   ├── cas_de_tests.py      # expériences synthétiques
│   └── nettoyer_dataset.py # audit et déplacement avec confirmation
├── src/
│   ├── linear_model.cpp
│   └── linear_model.dll    # bibliothèque Windows compilée
└── README.md
```

## Installation (Windows / PowerShell)

Prérequis : Python 3, compilateur g++ compatible C++17, dataset local organisé comme ci-dessus. Depuis la racine du projet :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy matplotlib pillow pandas notebook ipykernel ipywidgets
python -m ipykernel install --user --name fleurs --display-name "Python (Fleurs)"
g++ -O2 -std=c++17 -shared -static -o src/linear_model.dll src/linear_model.cpp
jupyter notebook
```

Vérifier que `python/outils.py` définit `CPP_DIR = os.path.join(RACINE, "src")`. Dans `python/linear_model.py`, le chemin par défaut de `load_library` doit également pointer vers `src/` si la bibliothèque est chargée sans chemin explicite. Sélectionner le noyau **Python (Fleurs)** et ouvrir les notebooks depuis `notebooks/`.

## Exécution et reproductibilité

| Notebook | Objectif |
|---|---|
| 00 | Historique du nettoyage et audit non destructif du dataset actuel |
| 01 | Cas synthétiques de classification et de régression |
| 02 | Effectifs, prétraitement, contrôle des doublons et complexité |
| 03 | Convergence de Rosenblatt, influence du pas et du momentum |
| 04 | Biais, complexité, courbes d’apprentissage et sélection sur validation |
| 05 | Réentraînement final, test, erreurs, sauvegarde et prédiction d’images |

Exécuter les notebooks dans cet ordre avec **Restart Kernel and Run All Cells**, puis sauvegarder. Le notebook 00 ne déplace aucun fichier. Pour nettoyer un dataset initial, utiliser `python python/nettoyer_dataset.py` depuis la racine et examiner les chemins avant confirmation. Après une modification des données, supprimer les caches `dataset_*.npz` devenus obsolètes et réexécuter 02 à 05 ; le notebook 04 génère `models/choix_linear.json` nécessaire au 05.

## Méthodologie

Les images sont converties en RGB, réduites à 64 × 64 puis agrégées à la résolution étudiée, aplaties et normalisées. Les statistiques de standardisation sont calculées sur les données d’ajustement appropriées, sans utiliser le test. Le train est subdivisé de manière stratifiée en ajustement et validation ; un sous-échantillonnage équilibré est utilisé dans les expériences prévues.

Le modèle calcule un score affine par classe, puis choisit la classe de score maximal. Deux méthodes sont comparées : Rosenblatt (mise à jour itérative) et pseudo-inverse (résolution des équations normales avec garde-fou numérique). Les scores bruts ne sont pas des probabilités.

La configuration est sélectionnée sur validation dans le notebook 04. Le notebook 05 mesure l’accuracy et les rappels par classe sur le test, affiche les matrices de confusion et des exemples corrects/incorrects, puis sauvegarde `modele_lineaire.bin` et `modele_lineaire.npz`. Les résultats finaux après nettoyage sont ceux affichés lors de la nouvelle exécution ; aucun score non mesuré n’est annoncé ici.

## Limites et perspectives

Un modèle linéaire sur pixels réduits ne capture pas directement les formes complexes ni les invariances géométriques. La couleur, le fond et le cadrage peuvent influencer les prédictions. Un audit perceptuel des quasi-doublons, notamment des images augmentées, et une évaluation sur des images indépendantes constituent des prolongements utiles.

## Fichiers locaux à exclure du dépôt

Ajouter si nécessaire à `.gitignore` : `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, `cache/`, `doublons_dataset/`. Ne redistribuer les images que si leurs droits le permettent.
