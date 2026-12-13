"""
Assia
cas_de_tests.py : fonctions utilisées par les notebooks de cas de tests du modèle linéaire
(cas de tests de classification / régression et étude de la convergence).
L'entraînement est fait par la bibliothèque C++ ; ici on prépare, on mesure et on trace.
"""
import time
import numpy as np
import matplotlib.pyplot as plt
from linear_model import LinearModel
from outils import charger_bibliotheque


def LIB():
    return charger_bibliotheque()


def linear_multiple(seed=42):
    """Deux nuages de 50 points séparables (cas « Linear Multiple »). Cibles +1 / -1."""
    rng = np.random.default_rng(seed)
    X = np.concatenate([rng.random((50, 2)) * 0.9 + np.array([1, 1]),
                        rng.random((50, 2)) * 0.9 + np.array([2, 2])])
    Y = np.concatenate([np.ones((50, 1)), -np.ones((50, 1))])
    return X, Y


RESULTS = []   # tableau récapitulatif (rempli au fil des cas de test)

def train_model(Phi, Y, algo="rosenblatt", lr=0.01, momentum=0.0, epochs=500, garde_fou=1e-8, seed=0):
    # Entraîne un modèle linéaire C++ ; renvoie (modèle, historique d'erreur par epoch ou None)
    m = LinearModel(Phi.shape[1], Y.shape[1], seed=seed, lib=LIB())
    if algo == "rosenblatt":
        hist = m.fit_rosenblatt(Phi, Y, lr=lr, momentum=momentum, epochs=epochs, seed=seed)
    else:
        m.fit_pseudo_inverse(Phi, Y, garde_fou=garde_fou)
        hist = None
    return m, hist

def accuracy(m, Phi, Y):
    pred = m.predict_class(Phi)
    true = Y[:, 0] if Y.shape[1] == 1 else np.argmax(Y, axis=1)
    return float(np.mean(pred == true))

def mse(m, Phi, y):
    return float(np.mean((m.predict_regression(Phi) - y) ** 2))

def plot_decision(ax, m, phi, X, Y, title):
    pad = 0.2
    g0 = np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, 250)
    g1 = np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, 250)
    xx, yy = np.meshgrid(g0, g1)
    grid = np.c_[xx.ravel(), yy.ravel()]
    pred = m.predict_class(phi(grid)).reshape(xx.shape)
    ax.pcolormesh(xx, yy, pred, shading="auto", alpha=0.25, cmap="coolwarm")
    lab = Y[:, 0] if Y.shape[1] == 1 else np.argmax(Y, axis=1)
    ax.scatter(X[:, 0], X[:, 1], c=lab, cmap="coolwarm", edgecolors="k", s=25)
    ax.set_title(title, fontsize=10)

identity = lambda X: X

def run_classification(name, X, Y, phi=None, phi_name="", algo="rosenblatt",
                       lr=0.01, momentum=0.0, epochs=500, seed=0):
    # Entraîne sur X brut, puis (si phi fourni) sur phi(X) ; trace les frontières et les courbes d'erreur.
    variants = [("modèle linéaire brut", identity)]
    if phi is not None:
        variants.append((f"avec transformation ({phi_name})", phi))
    fig, axes = plt.subplots(1, len(variants) + (1 if algo == "rosenblatt" else 0),
                             figsize=(5 * (len(variants) + (1 if algo == "rosenblatt" else 0)), 4.2))
    axes = np.atleast_1d(axes)
    hists = []
    for ax, (vname, f) in zip(axes, variants):
        Phi = f(X)
        t0 = time.time()
        m, h = train_model(Phi, Y, algo, lr, momentum, epochs, seed=seed)
        dt = time.time() - t0
        acc = accuracy(m, Phi, Y)
        plot_decision(ax, m, f, X, Y, f"{name}\n{vname} : précision = {acc:.1%}")
        RESULTS.append(dict(type="classification", cas=name, variante=vname, algo=algo,
                            metrique="précision", valeur=acc, epochs=None if h is None else len(h)))
        hists.append((vname, h))
        print(f"{name:<22} | {vname:<45} | précision = {acc:6.1%} | "
              + (f"epochs = {len(h):>4}" if h is not None else "résolution directe") + f" | {dt*1000:.0f} ms")
    if algo == "rosenblatt":
        ax = axes[-1]
        for vname, h in hists:
            ax.plot(np.arange(1, len(h) + 1), h, label=vname)
        ax.set_xlabel("epoch"); ax.set_ylabel("fraction d'exemples mal classés")
        ax.set_title("Convergence de Rosenblatt", fontsize=10); ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()

def run_regression(name, X, y, phi=None, phi_name="", garde_fou=1e-8):
    variants = [("modèle linéaire brut", identity)]
    if phi is not None:
        variants.append((f"avec transformation ({phi_name})", phi))
    dim = X.shape[1]
    fig = plt.figure(figsize=(5.5 * len(variants), 4.2))
    for i, (vname, f) in enumerate(variants):
        Phi = f(X)
        m, _ = train_model(Phi, y.reshape(-1, 1), "pseudo", garde_fou=garde_fou)
        err = mse(m, Phi, y)
        RESULTS.append(dict(type="régression", cas=name, variante=vname, algo="pseudo-inverse",
                            metrique="EQM", valeur=err, epochs=None))
        print(f"{name:<24} | {vname:<45} | EQM = {err:.3e}")
        if dim == 1:
            ax = fig.add_subplot(1, len(variants), i + 1)
            xs = np.linspace(X.min() - 0.5, X.max() + 0.5, 200).reshape(-1, 1)
            ax.plot(xs[:, 0], m.predict_regression(f(xs)), "r-", label="modèle")
            ax.scatter(X[:, 0], y, c="b", zorder=3, label="données")
            ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend()
        else:
            ax = fig.add_subplot(1, len(variants), i + 1, projection="3d")
            g0 = np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 30)
            g1 = np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 30)
            xx, yy = np.meshgrid(g0, g1)
            zz = m.predict_regression(f(np.c_[xx.ravel(), yy.ravel()])).reshape(xx.shape)
            ax.plot_surface(xx, yy, zz, alpha=0.4, color="tab:red")
            ax.scatter(X[:, 0], X[:, 1], y, c="b", s=40)
            ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("y")
        ax.set_title(f"{name}\n{vname}\nEQM = {err:.2e}", fontsize=9)
    plt.tight_layout(); plt.show()
