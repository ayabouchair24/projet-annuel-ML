# Nadine Zerguine

# Serveur de l'API (Flask) : il héberge les modèles pré-entraînés et envoie la page web index.html (le client).
# - MLP : mlp_wrapper.py et images_utils.py (même prétraitement qu'à l'entraînement)
# - Modèle linéaire : code d'Assia (src/linear_model.cpp et python/linear_model.py), poids dans models/modele_lineaire/modele_lineaire.npz
# - RBF : fichier models/RBF/rbf_kmeans.npz exporté par le notebook d'Aya (centres + poids, calcul en numpy)
# Un modèle dont le fichier n'existe pas encore n'est pas proposé dans la page.
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory

BASE = Path(__file__).resolve().parent
RACINE = BASE.parent
MODELES = RACINE / "models"
PORT = 5002

# le fichier de chaque modèle
FICHIERS = {"Linear Model": MODELES / "modele_lineaire" / "modele_lineaire.npz",
            "MLP": MODELES / "MLP" / "mlp_tanh.npz",
            "RBF": MODELES / "RBF" / "rbf_kmeans.npz"}

sys.path.insert(0, str(RACINE / "python"))
import images_utils as iu
import mlp_wrapper as mw
import linear_model as lm
from mlp_wrapper import MLP

# ---------- La bibliothèque C++ (on prend la première qui existe) ----------
CHEMINS = [BASE / "libPA_V2.dll",
           RACINE / "build" / "libPA_V2.dylib",
           RACINE / "build" / "libPA_V2.so",
           RACINE / "build" / "libPA_V2.dll"]
chemin_lib = None
for c in CHEMINS:
    if c.exists():
        chemin_lib = c
        break
if chemin_lib is None:
    raise FileNotFoundError("libPA_V2 introuvable : compile le projet avec CMake (voir LISEZMOI.md)")

mw.load_library(str(chemin_lib))

# ---------- MLP : chargé une seule fois, au premier appel ----------
modele_mlp = None


def predire_mlp(image):
    global modele_mlp
    if modele_mlp is None:
        modele_mlp = MLP.load(FICHIERS["MLP"])
    taille = modele_mlp.meta["taille_image"]
    x = iu.preprocess_image(image, taille)
    scores = modele_mlp.predict(x)[0]
    classes = modele_mlp.meta["classes"]
    return classes[int(np.argmax(scores))], scores, classes


# ---------- Modèle linéaire (code d'Assia : python/linear_model.py + src/linear_model.cpp) ----------
modele_lineaire = None


def predire_lineaire(image):
    global modele_lineaire
    if modele_lineaire is None:
        with np.load(FICHIERS["Linear Model"]) as data:
            modele_lineaire = {"poids": data["w"].copy(), "mu": data["mu"].copy(), "sd": data["sd"].copy(),
                               "classes": [str(c) for c in data["classes"]], "taille": int(data["size"])}
        lm_lib = lm.load_library(str(RACINE / "src"))
        modele_lineaire["modele"] = lm.LinearModel(len(modele_lineaire["mu"]), len(modele_lineaire["classes"]), lib=lm_lib)
        modele_lineaire["modele"].set_weights(modele_lineaire["poids"])
    m = modele_lineaire

    # même prétraitement que le notebook d'Assia : 64x64, moyenne par blocs, pixels entre 0 et 1, standardisés
    taille = m["taille"]
    image = image.convert("RGB").resize((64, 64), Image.Resampling.BOX)
    x = np.asarray(image, dtype=np.float64)
    f = 64 // taille
    x = x.reshape(taille, f, taille, f, 3).mean(axis=(1, 3))
    x = (x / 255.0).reshape(1, -1)
    x = (x - m["mu"]) / m["sd"]
    scores = m["modele"].predict_scores(x)[0]
    return m["classes"][int(np.argmax(scores))], scores, m["classes"]


# ---------- RBF (fichier rbf_kmeans.npz du notebook d'Aya) ----------
# Le fichier contient, pour chaque classe (un contre tous) : les centres et les poids.
# Score d'une classe = somme sur les centres de poids * exp(-gamma * distance au carré).
modele_rbf = None


def predire_rbf(image):
    global modele_rbf
    if modele_rbf is None:
        with np.load(FICHIERS["RBF"]) as data:
            modele_rbf = {"centres": data["centers"].copy(),
                          "poids": data["weights"].copy(),
                          "gamma": float(data["gamma"]),
                          "classes": [str(c) for c in data["classes"]],
                          "taille": tuple(int(v) for v in data["image_size"])}
    m = modele_rbf

    # même prétraitement que dans le notebook d'Aya : gris, 32x32, pixels entre 0 et 1
    image = image.convert("L").resize(m["taille"])
    x = np.asarray(image, dtype=np.float64).flatten() / 255.0

    scores = []
    for c in range(len(m["classes"])):
        distances = np.sum((m["centres"][c] - x) ** 2, axis=1)
        scores.append(float(np.dot(m["poids"][c], np.exp(-m["gamma"] * distances))))
    return m["classes"][int(np.argmax(scores))], np.array(scores), m["classes"]


# ---------- L'API ----------
app = Flask(__name__)

FONCTIONS = {"Linear Model": predire_lineaire, "MLP": predire_mlp, "RBF": predire_rbf}


@app.route("/")
def accueil():
    # la page web (le client) est servie par le serveur
    return send_from_directory(BASE, "index.html")


@app.route("/modeles")
def liste_modeles():
    # seulement les modèles dont le fichier existe
    return jsonify({"modeles": [nom for nom in FONCTIONS if FICHIERS[nom].exists()]})


@app.route("/predict", methods=["POST"])
def predict():
    nom = request.form.get("modele", "MLP")
    fichier = request.files.get("image")
    if fichier is None:
        return jsonify({"erreur": "aucune image reçue"}), 400
    if nom not in FONCTIONS:
        return jsonify({"erreur": "modèle inconnu : " + nom}), 400
    if not FICHIERS[nom].exists():
        return jsonify({"erreur": "le modèle " + nom + " n'est pas encore disponible"}), 404

    try:
        image = Image.open(fichier.stream)
        image.load()
    except Exception:
        return jsonify({"erreur": "ce fichier n'est pas une image lisible"}), 400

    try:
        classe, scores, classes = FONCTIONS[nom](image)
    except Exception as e:
        return jsonify({"erreur": str(e)}), 500

    return jsonify({"modele": nom, "classe": classe, "classes": classes,
                    "scores": [float(s) for s in scores]})


if __name__ == "__main__":
    app.run(port=PORT)
