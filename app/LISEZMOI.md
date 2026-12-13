<!-- Nadine Zerguine -->

# FlorID : application de reconnaissance de fleurs

FlorID est une petite application client / serveur :
- le **serveur** (`serveur.py`, Flask) charge les modèles déjà entraînés et répond aux requêtes ;
- le **client** (`index.html`) est la page web : on choisit un modèle et une photo, et le serveur renvoie la fleur reconnue.

Elle ne connaît que 3 fleurs : **jasmin**, **jonquille** et **tournesol**.

## Lancer l'application

Depuis le dossier du projet (`PA`), dans un terminal :

```bash
# 1. compiler la librairie C++ (une seule fois, ou après un changement dans src/)
cmake -S . -B build
cmake --build build

# 2. installer les paquets Python (une seule fois)
pip install flask pillow numpy

# 3. lancer le serveur
python app/serveur.py
```

Puis ouvrir dans le navigateur : http://127.0.0.1:5002

Pour arrêter le serveur : `Ctrl+C` dans le terminal.

## Les modèles

Le serveur ne propose dans la page que les modèles dont le fichier existe :

| Modèle | Fichier | Fait par |
|---|---|---|
| Linear Model | `models/modele_lineaire/modele_lineaire.npz` | Assia |
| MLP | `models/MLP/mlp_tanh.npz` | Nadine |
| RBF | `models/RBF/rbf_kmeans.npz` | Aya |

Les fichiers de Assia (partie A) et de Nadine (partie B) sont créés par `notebooks/02_Experimentation.ipynb` ; celui du RBF a été enregistré par Aya (le notebook n'y touche pas). Si un modèle manque, il n'apparaît pas dans la page.

## Si ça ne marche pas

- **« libPA_V2 introuvable »** : la compilation n'a pas été faite, voir l'étape 1.
- **« Address already in use »** : le port 5002 est pris par un ancien serveur. Pour l'arrêter : `lsof -ti :5002 | xargs kill` (Mac / Linux). Sinon, changer `PORT` en haut de `serveur.py`.
- **Un modèle n'est pas dans la liste** : son fichier `.npz` n'existe pas encore (voir le tableau ci-dessus).
- **Résultat faux** : les scores affichés ne sont pas des probabilités, et une photo d'une autre fleur donnera forcément une mauvaise réponse.
