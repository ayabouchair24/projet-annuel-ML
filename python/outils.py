"""
outils.py (Assia) : fonctions communes aux notebooks du modèle linéaire.

Tout le calcul d'apprentissage (initialisation, Rosenblatt, pseudo-inverse, prédiction,
sauvegarde) est fait par la bibliothèque C++ (cpp/linear_model.cpp). Ce fichier ne fait que :
  - compiler / charger cette bibliothèque,
  - lire et préparer les images (réduction, normalisation, découpage),
  - évaluer (précision, matrice de confusion) et tracer.
"""
import os
import platform
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from linear_model import LinearModel, load_library, one_hot_pm1

RACINE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CPP_DIR = os.path.join(RACINE, "src")
CACHE_DIR = os.path.join(RACINE, "cache")
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# ---------------------------------------------------------------------------
# 1. Bibliothèque C++
# ---------------------------------------------------------------------------
_LIB = None


def charger_bibliotheque():
    """Compile cpp/linear_model.cpp si nécessaire, puis charge la bibliothèque (une seule fois)."""
    global _LIB
    if _LIB is not None:
        return _LIB
    nom = {"Windows": "linear_model.dll", "Darwin": "liblinear_model.dylib"}.get(platform.system(), "liblinear_model.so")
    source, sortie = os.path.join(CPP_DIR, "linear_model.cpp"), os.path.join(CPP_DIR, nom)
    if os.path.exists(sortie) and os.path.getmtime(sortie) >= os.path.getmtime(source):
        print("Bibliothèque déjà compilée :", nom)
    else:
        option = "-static" if platform.system() == "Windows" else "-fPIC"
        cmd = ["g++", "-O2", "-std=c++17", "-shared", option, "-o", sortie, source]
        print("Compilation :", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True)
        except FileNotFoundError:
            raise SystemExit("g++ est introuvable : installez un compilateur C++ (voir le README).")
    _LIB = load_library(CPP_DIR)
    print("Bibliothèque C++ chargée :", nom)
    return _LIB


# ---------------------------------------------------------------------------
# 2. Lecture du dataset
# ---------------------------------------------------------------------------
def trouver_dataset():
    for d in [os.path.join(RACINE, "dataset"), "../dataset", "dataset", "/content/flower_dataset"]:
        if os.path.isdir(d):
            return d
    raise FileNotFoundError("Dataset introuvable : placez-le dans <projet>/dataset (voir le README).")


def _dossiers(d):
    return sorted(x for x in os.listdir(d) if not x.startswith(".") and os.path.isdir(os.path.join(d, x)))


def lister_images(dataset_dir):
    """Renvoie (noms des classes, liste de (chemin, numéro de classe, "train" ou "test")).
    Deux organisations : dataset/<classe>/{train,test}"""
    top = _dossiers(dataset_dir)
    if {"train", "test"} <= set(top):
        classes = _dossiers(os.path.join(dataset_dir, "train"))
        dossier = lambda c, p: os.path.join(dataset_dir, p, c)
    else:
        classes = top
        dossier = lambda c, p: os.path.join(dataset_dir, c, p)
    items = []
    for p in ["train", "test"]:
        for num, c in enumerate(classes):
            for f in sorted(os.listdir(dossier(c, p))):
                if f.lower().endswith(IMG_EXT) and not f.startswith("."):
                    items.append((os.path.join(dossier(c, p), f), num, p))
    return classes, items


def stratifie(y, frac, seed=0):
    """Tirage au hasard dans chaque classe : (positions du premier groupe, du second groupe)."""
    r = np.random.default_rng(seed)
    a_, b_ = [], []
    for c in np.unique(y):
        ids = r.permutation(np.where(y == c)[0])
        a = int(round(frac * len(ids)))
        a_ += list(ids[:a]); b_ += list(ids[a:])
    return r.permutation(np.array(a_)), r.permutation(np.array(b_))


class Donnees:
    """Le dataset prêt à l'emploi.
       imgs   : images réduites (n, 64, 64, 3) en uint8     labels : numéro de classe     classes : noms
       idx_tr / idx_te : entraînement / test (découpage du dataset, utilisé tel quel)
       idx_fit / idx_va : l'entraînement coupé en ajustement (80 %) et validation (20 %)"""

    def __init__(self, dataset_dir=None, base=64):
        self.dataset_dir = dataset_dir or trouver_dataset()
        classes, items = lister_images(self.dataset_dir)
        if not items:
            raise FileNotFoundError(f"Aucune image trouvée dans {os.path.abspath(self.dataset_dir)}")
        os.makedirs(CACHE_DIR, exist_ok=True)
        cache = os.path.join(CACHE_DIR, f"dataset_{base}_{len(items)}.npz")   # le nombre d'images est dans le nom
        if os.path.exists(cache):
            d = np.load(cache)
            self.imgs, self.labels, self.parts = d["imgs"], d["labels"], d["parts"]
            print("Chargé depuis le cache :", os.path.basename(cache))
        else:
            self.imgs = np.stack([np.asarray(Image.open(p).convert("RGB").resize((base, base), Image.Resampling.BOX),
                                             dtype=np.uint8) for p, _, _ in items])
            self.labels = np.array([c for _, c, _ in items])
            self.parts = np.array([p for _, _, p in items])
            np.savez_compressed(cache, imgs=self.imgs, labels=self.labels, parts=self.parts)
        self.classes = list(classes)
        self.K = len(self.classes)
        self.idx_tr = np.where(self.parts == "train")[0]
        self.idx_te = np.where(self.parts == "test")[0]
        a, b = stratifie(self.labels[self.idx_tr], 0.8, seed=1)
        self.idx_fit, self.idx_va = self.idx_tr[a], self.idx_tr[b]

    def features(self, size):
        """Images réduites à size x size (moyenne de blocs), pixels dans [0,1], aplaties : (n, size*size*3)."""
        f = self.imgs.shape[1] // size
        red = self.imgs.reshape(len(self.imgs), size, f, size, f, 3).mean(axis=(2, 4))
        return (red / 255.0).reshape(len(self.imgs), -1)


# ---------------------------------------------------------------------------
# 3. Prétraitement
# ---------------------------------------------------------------------------
def standardiser(F, idx_ref):
    """Centre et réduit avec la moyenne / l'écart-type des exemples idx_ref (jamais ceux du test)."""
    mu, sd = F[idx_ref].mean(axis=0), F[idx_ref].std(axis=0) + 1e-8
    return (F - mu) / sd, mu, sd


def reequilibrer(idx, labels, seed=0):
    """Garde le même nombre d'images dans chaque classe (sous-échantillonnage)."""
    r = np.random.default_rng(seed)
    n = min(np.bincount(labels[idx]))
    return np.concatenate([r.choice(idx[labels[idx] == c], n, replace=False) for c in np.unique(labels[idx])])


def sous_echantillon(idx, labels, frac, seed=0):
    """Garde la fraction frac des images de chaque classe."""
    r = np.random.default_rng(seed)
    out = []
    for c in np.unique(labels[idx]):
        ids = idx[labels[idx] == c]
        out.append(r.choice(ids, max(1, int(round(frac * len(ids)))), replace=False))
    return np.concatenate(out)


# ---------------------------------------------------------------------------
# 4. Évaluation
# ---------------------------------------------------------------------------
def precision(m, X, y):
    return float(np.mean(m.predict_class(X) == y))


def matrice_confusion(y_true, y_pred, K):
    M = np.zeros((K, K), dtype=int)
    for t, p in zip(y_true, y_pred):
        M[t, p] += 1
    return M


def rapport(nom, y_true, y_pred, classes):
    """Affiche la précision globale et les bonnes réponses par classe ; renvoie la matrice de confusion."""
    M = matrice_confusion(y_true, y_pred, len(classes))
    ok = M.diagonal() / M.sum(axis=1)
    print(f"{nom} : précision globale = {np.mean(y_true == y_pred):.1%} | bonnes réponses par classe = "
          + ", ".join(f"{classes[i]} {ok[i]:.0%}" for i in range(len(classes))))
    return M


def tracer_confusion(ax, M, classes, titre):
    K = len(classes)
    ax.imshow(M, cmap="Blues")
    ax.set_xticks(range(K)); ax.set_xticklabels(classes, rotation=20)
    ax.set_yticks(range(K)); ax.set_yticklabels(classes)
    ax.set_xlabel("prédit"); ax.set_ylabel("réel"); ax.set_title(titre, fontsize=10)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, M[i, j], ha="center", va="center", color="w" if M[i, j] > M.max() / 2 else "k")


def entrainer_par_epoch(lib, Xtr, ytr, K, Xva=None, yva=None, epochs=40, lr=0.001, seed=0):
    """Rosenblatt (une sortie par classe) entraîné une epoch à la fois, pour tracer la précision
    d'entraînement (1 - Ein) et, si on fournit une validation, celle de validation.
    
    Sur des données non séparables Rosenblatt oscille : on garde les poids de l'epoch où la précision
    d'ENTRAÎNEMENT est la meilleure (la validation n'intervient pas dans ce choix).
    Renvoie (modèle, précisions train, précisions validation, numéro de la meilleure epoch)."""
    m = LinearModel(Xtr.shape[1], K, seed=seed, lib=lib)
    Ytr = one_hot_pm1(ytr, K)
    tr_acc, va_acc, best = [], [], (-1.0, None, 0)
    for e in range(epochs):
        m.fit_rosenblatt(Xtr, Ytr, lr=lr, momentum=0.0, epochs=1, seed=seed + e)
        tr_acc.append(precision(m, Xtr, ytr))
        if Xva is not None:
            va_acc.append(precision(m, Xva, yva))
        if tr_acc[-1] > best[0]:
            best = (tr_acc[-1], m.get_weights().copy(), e + 1)
    m.set_weights(best[1])
    return m, tr_acc, va_acc, best[2]
