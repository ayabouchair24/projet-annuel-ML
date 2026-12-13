# Fichier de Nadine Zerguine : prétraitement d'une image pour le MLP (utilisé par app/serveur.py)
import numpy as np
from PIL import Image


def preprocess_image(image, taille):
    """Image -> vecteur de taille*taille*3 valeurs entre -1 et 1 (même prétraitement qu'à l'entraînement du MLP)."""
    im = image if isinstance(image, Image.Image) else Image.open(image)
    im.draft("RGB", (max(taille, 256), max(taille, 256)))      # lecture rapide des grandes images JPEG
    im = im.convert("RGB").resize((taille, taille), Image.BOX)
    X = np.asarray(im, dtype=np.float64).reshape(1, -1) / 255.0
    return X * 2.0 - 1.0
