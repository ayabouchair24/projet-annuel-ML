
from pathlib import Path
from PIL import Image
import hashlib
import shutil
from collections import defaultdict


# ============================================================
# 1. Configuration des chemins
# ============================================================

RACINE = Path(__file__).resolve().parent.parent

DATASET = RACINE / "dataset"
SAUVEGARDE = RACINE / "doublons_dataset"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

groupes = defaultdict(list)

if not DATASET.is_dir():
    raise FileNotFoundError(f"Dataset introuvable : {DATASET}")


# ============================================================
# 2. Analyse des images du dataset
# ============================================================

print("Analyse du dataset en cours...")
print("Dataset :", DATASET)

erreurs = []

for chemin in sorted(DATASET.rglob("*")):

    if not chemin.is_file():
        continue

    if chemin.suffix.lower() not in EXTENSIONS:
        continue

    try:
        with Image.open(chemin) as img:

            # Même prétraitement que dans les notebooks
            img = img.convert("RGB")
            img = img.resize((64, 64), Image.Resampling.BOX)

            # Calcul de l'empreinte numérique de l'image
            empreinte = hashlib.sha256(
                img.tobytes()
            ).hexdigest()

        groupes[empreinte].append(chemin)

    except Exception as e:
        erreurs.append(chemin)
        print(f"Erreur de lecture : {chemin} : {e}")


# ============================================================
# 3. Identification des doublons
# ============================================================

doublons = []
conflits = []

for chemins in groupes.values():

    if len(chemins) < 2:
        continue

    classes = {
        p.relative_to(DATASET).parts[0]
        for p in chemins
    }

    # Les images identiques appartenant à des classes
    # différentes nécessitent une vérification manuelle.
    if len(classes) > 1:
        conflits.append(chemins)
        continue

    # Priorité aux images du test afin d'éviter
    # une fuite de données entre le train et le test.
    chemins.sort(
        key=lambda p: (
            p.relative_to(DATASET).parts[1] != "test",
            "copie" in p.stem.lower() or "(1)" in p.stem,
            str(p)
        )
    )

    original = chemins[0]

    for doublon in chemins[1:]:

        doublons.append(doublon)

        print("\n----------------------------------------")
        print("Image conservée :")
        print(original.relative_to(DATASET))

        print("Doublon détecté :")
        print(doublon.relative_to(DATASET))


# ============================================================
# 4. Bilan avant nettoyage
# ============================================================

nombre_images = sum(map(len, groupes.values()))

doublons_train = sum(
    1 for p in doublons
    if p.relative_to(DATASET).parts[1] == "train"
)

doublons_test = sum(
    1 for p in doublons
    if p.relative_to(DATASET).parts[1] == "test"
)

print("\n========== BILAN AVANT NETTOYAGE ==========")

print("Images analysées :", nombre_images)
print("Doublons dans le train :", doublons_train)
print("Doublons dans le test :", doublons_test)
print("Total des doublons à retirer :", len(doublons))
print("Conflits de classes :", len(conflits))
print("Erreurs de lecture :", len(erreurs))

if nombre_images > 0:
    taux = len(doublons) / nombre_images * 100
    print(f"Taux de doublons : {taux:.2f} %")


# ============================================================
# 5. Affichage des conflits de classes
# ============================================================

for groupe in conflits:

    print("\nConflit de classes à vérifier manuellement :")

    for chemin in groupe:
        print(chemin.relative_to(DATASET))


# ============================================================
# 6. Nettoyage avec confirmation
# ============================================================

nombre_deplaces = 0

if doublons:

    confirmation = input(
        "\nDéplacer les doublons ? (oui/non) : "
    )

    if confirmation.strip().lower() == "oui":

        for chemin in doublons:

            # Conservation de la structure originale
            destination = (
                SAUVEGARDE / chemin.relative_to(DATASET)
            )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            # Éviter d'écraser une sauvegarde existante
            if destination.exists():
                print(f"Destination déjà existante : {destination}")
                continue

            try:
                shutil.move(str(chemin), str(destination))

                nombre_deplaces += 1

                print(
                    f"Déplacé : {chemin.relative_to(DATASET)}"
                )

            except Exception as e:
                print(f"Erreur de déplacement : {chemin} : {e}")

        print("\nNettoyage terminé.")
        print("Images déplacées :", nombre_deplaces)
        print("Dossier de sauvegarde :", SAUVEGARDE)

    else:
        print("\nNettoyage annulé.")
        print("Aucune image déplacée.")

else:
    print("\nAucun doublon à retirer automatiquement.")


# ============================================================
# 7. Comptage des images restantes
# ============================================================

print("\n========== DATASET FINAL ==========")

total_train = 0
total_test = 0

for classe in sorted(DATASET.iterdir()):

    if not classe.is_dir() or classe.name.startswith("."):
        continue

    print(f"\nClasse : {classe.name}")

    for partie in ["train", "test"]:

        dossier = classe / partie

        nombre = sum(
            1 for p in dossier.rglob("*")
            if p.is_file()
            and p.suffix.lower() in EXTENSIONS
        )

        print(f"  {partie} : {nombre} images")

        if partie == "train":
            total_train += nombre
        else:
            total_test += nombre

total = total_train + total_test

print("\n========== RÉCAPITULATIF ==========")

print("Total train :", total_train)
print("Total test :", total_test)
print("Total dataset :", total)
print("Images déplacées :", nombre_deplaces)

print("\nAnalyse terminée.")
