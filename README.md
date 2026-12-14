# FlorID : classification d'images de fleurs par Machine Learning

Projet annuel de Machine Learning (3A IABD, ESGI)

Application qui classe une photo de fleur en **3 catégories** : `jasmin` / `jonquille` / `tournesol`.
Les **3 modèles de Machine Learning sont implémentés from scratch en C++** (aucune bibliothèque
de ML pour l'entraînement), exposés à Python via **ctypes**, évalués dans des **notebooks** et
sauvegardés dans `models/` pour être utilisés par l'application cliente.

---

## Équipe et répartition

| Modèle | Auteur | Fichiers |
|---|---|---|
| **Modèle linéaire** (Rosenblatt + pseudo-inverse) | Assia | `src/linear_model.cpp`, `python/linear_model.py` |
| **MLP / PMC** (perceptron multi-couches) | Nadine | `src/MLP.cpp`, `python/mlp_wrapper.py` |
| **RBF Network** (naïf + K-means, un-contre-tous) | Aya | `src/RBF.cpp`, appels ctypes dans le notebook |

Le modèle linéaire a aussi écrit les outils communs (`python/outils.py` : lecture du dataset,
prétraitement, évaluation) et les cas de tests (`python/cas_de_tests.py`).

---

## Résultats

Même dataset, même découpage train / test pour les trois modèles. Images réduites à
**8 × 8 en couleur** (192 entrées).

> **Baseline = 33,3 %** : le score d'un modèle qui répondrait toujours la même classe.
> Tout modèle en dessous n'a rien appris.

| Modèle | Configuration | Train | Test | Entraînement |
|---|---|---|---|---|
| Linéaire | pseudo-inverse, 579 paramètres | 78,7 % | **77,0 %** | 0,05 s |
| MLP | `[192, 16, 3]`, tanh, α = 0,008, 56 époques, 3139 poids | 90,8 % | **78,7 %** | ≈ 2 s |
| RBF naïf | 1000 images = 1000 centres, γ = 0,005 | 100 % | **73,3 %** | ≈ 2 s |
| RBF K-means | K = 180 centres, γ = 0,005 | 82,1 % | **83,0 %** | ≈ 14 s |

Pour interpréter ces chiffres :
- Avec 1056 images de test, l'incertitude est d'environ **±2,5 points** : le linéaire et le MLP
  sont à égalité, le RBF K-means se détache nettement.
- Le RBF K-means donne **82,1 % ± 0,3** sur 5 initialisations (le 83,0 % correspond à la graine retenue).
- Le RBF naïf est limité à 1000 images (voir plus bas) : son écart train / test mélange
  sur-apprentissage et manque de données.
- La classe la plus difficile pour les trois modèles est **jonquille**
  (60,8 % linéaire, 73,9 % MLP, 70,5 % RBF K-means).
- Les chiffres peuvent varier d'environ 1 point d'une machine à l'autre (générateurs aléatoires
  des compilateurs différents).

---

## Architecture

```
  C++ (src/)                       Python (python/)                Notebooks / App
  ┌───────────────────┐            ┌────────────────────┐        ┌─────────────────────────┐
  │ linear_model.cpp  │   DLL      │ linear_model.py    │        │ notebooks/              │
  │ MLP.cpp           │ ────────►  │ mlp_wrapper.py     │ ─────► │  01_Cas_de_tests        │
  │ RBF.cpp           │  (ctypes)  │ outils.py          │        │  FlorID_Experimentation │
  └───────────────────┘            │ cas_de_tests.py    │        └────────────┬────────────┘
                                   │ images_utils.py    │                     │
                                   │ nettoyer_dataset.py│          models/*.bin | *.npz  ──►  app/
                                   └────────────────────┘
```

**Pourquoi ctypes ?** L'interface C (`extern "C"`) est la plus simple et la plus portable :
aucune dépendance lourde, un seul fichier `.dll` / `.so` / `.dylib` à charger.

### Structure du dépôt

| Dossier | Contenu |
|---|---|
| `src/` | sources C++ : `linear_model.cpp` (modèle linéaire), `MLP.cpp`, `RBF.cpp` |
| `python/` | `linear_model.py` (pont ctypes), `mlp_wrapper.py`, `outils.py` (dataset, prétraitement, évaluation), `cas_de_tests.py`, `images_utils.py` (utilitaires images), `nettoyer_dataset.py` (nettoyage du dataset) |
| `notebooks/` | `01_Cas_de_tests.ipynb` (cas de tests du cours), `FlorID_Experimentation.ipynb` (expériences sur les fleurs) |
| `dataset/` | images, une classe par dossier avec `train/` et `test/` (**non versionné**) |
| `models/` | modèles entraînés, créés par les notebooks |
| `cache/` | images réduites en cache, créé automatiquement |
| `app/` | application cliente qui utilise les modèles sauvegardés |
| `CMakeLists.txt` | construction de la bibliothèque `libPA_V2` (MLP et RBF) |

La bibliothèque `libPA_V2` (MLP et RBF) est construite avec CMake à partir de `CMakeLists.txt` (à la racine). Les notebooks la cherchent
dans `libPA_V2.dll` (racine ou `notebooks/`), `build/` et `cmake-build-debug/`.

---

## Les données

- **5280 photos** : **1760 par classe** (1408 en train + 352 en test), dataset **équilibré**
- Découpage **80 / 20** par classe, fourni par les dossiers `train/` et `test/`
- Dataset nettoyé (script `python/nettoyer_dataset.py`) : **0 doublon, 0 fichier corrompu**, images en 256 × 256, **0 image commune** entre train et test
- Prétraitement : RGB → **64 × 64** (moyenne de blocs, mis en cache) → **8 × 8** (moyenne de blocs) → pixels dans [0,1]
  - linéaire : pixels **standardisés** (moyenne et écart-type calculés sur le train uniquement)
  - MLP et RBF : pixels ramenés dans **[−1, 1]**
- Formats lus : `.jpg .jpeg .png .webp .bmp`
- **Règle du ×10** : on ne peut pas espérer généraliser avec moins de 10 fois plus d'exemples que
  de paramètres. C'est pourquoi les 256 × 256 (196 609 paramètres par sortie) sont réduits.

Organisation attendue :

```
dataset/
├── jasmin/       train/  test/
├── jonquille/    train/  test/
└── tournesol/    train/  test/
```
Les images sont directement dans `train/` et `test/`. Les noms de dossiers deviennent les noms de
classes (ordre alphabétique). Lien de téléchargement : *[à compléter]*

---

## Prérequis

- **Python 3.10 ou plus** (testé avec 3.13), environnement virtuel `.venv/` à la racine
- **Un compilateur C++** (`g++`) :
  - Windows : MSYS2 (https://www.msys2.org), `pacman -S mingw-w64-ucrt-x86_64-gcc`, puis ajouter `C:\msys64\ucrt64\bin` au `PATH`
  - macOS : `xcode-select --install` ; Linux : `sudo apt install build-essential`
- **CMake** (pour `libPA_V2`)

```powershell
# Depuis la racine du projet
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux : source .venv/bin/activate
pip install numpy matplotlib pillow jupyter ipykernel
python -m ipykernel install --user --name fleurs --display-name "Python (Fleurs)"
```
Les notebooks utilisent le noyau **« Python (Fleurs) »**.

---

## Lancer le projet

> ### Règle d'or : **compiler le C++ AVANT d'ouvrir Jupyter**
> Dès qu'un noyau Python charge une DLL, **Windows la verrouille** et la recompilation échoue
> (`Permission denied` / `Access is denied`). Avant de modifier et recompiler le C++ :
> **Kernel → Shut Down** dans Jupyter, puis recompiler.

### 1. Compiler les bibliothèques C++

**Modèle linéaire** : rien à faire, `outils.charger_bibliotheque()` compile `linear_model.cpp` si la
bibliothèque est absente ou plus ancienne que le source. Pour compiler à la main :

```powershell
cd src
g++ -O2 -std=c++17 -shared -o linear_model.dll linear_model.cpp                  # Windows
g++ -O2 -std=c++17 -shared -fPIC -o liblinear_model.so linear_model.cpp          # Linux
g++ -O2 -std=c++17 -shared -fPIC -o liblinear_model.dylib linear_model.cpp       # macOS
```

**MLP et RBF (`libPA_V2`)** :

```powershell
cmake -S . -B build
cmake --build build
```

Vérifier que Python charge bien le modèle linéaire :
```powershell
cd python
..\.venv\Scripts\python.exe -c "import outils; outils.charger_bibliotheque()"
```
Tu dois voir `Bibliothèque C++ chargée : linear_model.dll`.

### 2. Préparer le dataset

Placer les images dans `dataset/` (voir plus haut). Au **premier lancement**, la lecture des
5280 images et la création de `cache/` prennent quelques minutes ; ensuite c'est instantané.

> **Si le dataset change** : supprimer le contenu de `cache/` et de `models/`, puis tout relancer.

### 3. Lancer les notebooks et entraîner les modèles

```powershell
.venv\Scripts\python.exe -m jupyter lab
```

1. **`01_Cas_de_tests.ipynb`** : cas de tests du cours (n'a pas besoin du dataset).
2. **`FlorID_Experimentation.ipynb`** : **Kernel → Restart & Run All, en une seule session**.
   Il entraîne les trois modèles, les évalue et les sauvegarde dans `models/`. La comparaison finale
   (partie D) a besoin que les parties A, B et C aient toutes tourné dans la même session.

### 4. Utiliser les modèles sauvegardés

| Fichier | Contenu |
|---|---|
| `models/modele_lineaire/modele_lineaire.bin` | poids du linéaire (écrits et relus par le C++) |
| `models/modele_lineaire/modele_lineaire.npz` | poids, moyenne et écart-type, taille d'image, classes |
| `models/MLP/mlp_tanh.npz` | poids du MLP et métadonnées (classes, taille d'image) |
| `models/RBF/rbf_kmeans_8x8.npz` | centres, poids, γ, K, classes, taille d'image |

**Préparer une nouvelle image** : RGB → 64 × 64 (BOX) → 8 × 8 par moyenne de blocs → divisé par 255,
puis prétraitement du modèle (linéaire : `(x − mu) / sd` avec les valeurs du `.npz` ; MLP et RBF :
`2x − 1`). La classe prédite est l'**argmax** des scores.

> **Application (`app/`)** : *à compléter par l'équipe : commande de lancement.*

---

## Tester : les 11 cas de tests du cours

`01_Cas_de_tests.ipynb` passe les 11 cas (6 de classification, 5 de régression) aux trois modèles.
Un cas est réussi si la précision atteint **95 %** (classification) ou si l'erreur quadratique
moyenne est inférieure à **0,05** (régression).

| | Linéaire brut | Linéaire + transformation | MLP | RBF naïf | RBF K-means |
|---|---|---|---|---|---|
| Cas réussis sur 11 | 6 | 11 | 11 | 7 | 10 |

- Le **linéaire** échoue tel quel sur XOR, Cross, Multi Cross et les régressions non linéaires,
  et réussit dès qu'on ajoute des colonnes calculées (x₁·x₂, x², grille de gaussiennes).
- Le **MLP** réussit les 11 cas avec une architecture adaptée à chacun.
- Le **RBF K-means** échoue sur Multi Cross ; le **RBF naïf** n'a pas pu être entraîné sur 4 cas de classification.

---

## Les notebooks

| Notebook | Contenu |
|---|---|
| **`01_Cas_de_tests.ipynb`** | Les **11 cas de tests**, frontières de décision, surfaces de régression et tableau récapitulatif. |
| **`FlorID_Experimentation.ipynb`** | **A.** Linéaire : pas et élan, taille d'image et algorithme, quantité de données, déséquilibre des classes, évaluation. **B.** MLP : pas α, nombre de neurones cachés, courbe d'apprentissage. **C.** RBF : naïf contre K-means, effet de K et γ, stabilité selon la graine. **D.** Comparaison : précision, écart train / test, matrices de confusion, précision par classe. |

---

## Hyperparamètres retenus

| Modèle | Réglages | Partie du notebook |
|---|---|---|
| **Linéaire** | pseudo-inverse (garde-fou 1e-8), images 8 × 8, standardisation. Rosenblatt étudié avec pas 0,001, élan 0, 40 époques | A |
| **MLP** | `[192, 16, 3]`, activation `tanh`, α = 0,008, 56 époques, graine 0 | B |
| **RBF K-means** | K = 180 centres, γ = 0,005, graine 7 | C |
| **RBF naïf** | `N_NAIVE = 1000` images, γ = 0,005 | C |

**Pourquoi le RBF naïf est limité à 1000 images ?** Il place un centre sur **chaque** exemple : le
calcul des poids inverse une matrice dense N × N (coût en O(N³)). Le RBF K-means résume les données
par K prototypes et peut utiliser les 4224 images.

**Multi-classe** : le MLP est **nativement** multi-classe (3 neurones de sortie, cibles +1 / −1,
puis argmax). Le linéaire apprend 3 scores (un par fleur, cibles +1 / −1) et le RBF entraîne un
classifieur binaire par fleur (**un-contre-tous**) : dans les deux cas, la classe prédite est
l'argmax des scores.

---

## Notes techniques

- **Convention des poids (linéaire)** : tableau de taille `n_out × (n_in + 1)` ; pour la sortie `k`,
  `w[k*(n_in+1)]` est le biais. Les matrices sont passées **aplaties ligne par ligne** (row-major).
- **Aucune exception ne traverse `extern "C"`** : les fonctions qui allouent renvoient `nullptr` ou
  un code d'erreur (`train_pseudo_inverse` : 0 = OK, −1 = matrice singulière, −2 = mémoire insuffisante).
- **Pseudo-inverse** : élimination de Gauss-Jordan avec pivot partiel sur `[XᵀX | XᵀY]`, plus un
  « garde-fou » de 1e-8 sur la diagonale pour rester calculable quand les points sont alignés
  (cas *Linear Tricky 3D*). Ce n'est pas un réglage du modèle.
- **Rosenblatt** : pas d'apprentissage et élan ; l'erreur est recomptée à la fin de chaque époque
  avec les poids définitifs, et l'entraînement s'arrête dès que tout est bien classé.
- **Mémoire** : le C++ renvoie un pointeur opaque (`create_*_model`) libéré par `delete_*_model` ;
  côté Python, `close()` ou `__del__` s'en charge.
- **Non-convexité du MLP** : sur les cas type XOR, la descente de gradient peut se coincer dans un
  minimum local selon l'initialisation. Les cas de tests relancent l'entraînement avec plusieurs
  graines jusqu'à réussite.
- **Méthode** : le linéaire est réglé sur une **validation** (20 % du train) et le test sert à
  l'évaluation finale. Pour le MLP et le RBF, les courbes d'hyperparamètres montrent aussi la
  précision de test, à titre illustratif.
- **À ignorer par Git** (recommandé) : `dataset/`, `cache/`, `build/`, `.venv/`, `.idea/` et les
  bibliothèques compilées (`*.dll`, `*.so`, `*.dylib`).

---

## Limites

- Les modèles reçoivent des pixels réduits à 8 × 8 : la forme, la position et les détails sont perdus.
  La couleur domine, d'où les confusions autour de la jonquille.
- La déduplication faite à 64 × 64 n'exclut pas les quasi-doublons.
- Les scores bruts ne sont pas des probabilités.
- Perspectives : descripteurs de forme ou de texture, réseaux convolutifs.

---

## Dépannage

| Erreur | Cause probable |
|---|---|
| `g++ est introuvable` | compilateur absent du `PATH` (redémarrer le terminal ou l'IDE) |
| `Permission denied` à la compilation | un noyau Jupyter a verrouillé la DLL : le fermer, puis recompiler |
| `libPA_V2 introuvable` | bibliothèque CMake non compilée, ou hors des dossiers listés plus haut |
| `Bibliothèque introuvable` | dossier du C++ mal nommé (`src` ou `cpp`, voir `CPP_DIR` dans `python/outils.py`) |
| `Dataset introuvable` / `Aucune image trouvée` | `dataset/` absent de la racine, ou images hors de `<classe>/train` et `test` |
| `ModuleNotFoundError` | `pip install` oublié ou mauvais noyau sélectionné |
| tableau final (partie D) incomplet | notebook non relancé en une seule session (Restart & Run All) |
