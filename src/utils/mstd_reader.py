import csv
import matplotlib.pyplot as plt


def lire_fichier_mstd(fichier):
    donnees = []

    with open(fichier, "r") as file:
        lecteur_csv = csv.reader(file, delimiter=" ", skipinitialspace=True)

        for ligne in lecteur_csv:
            # Ignorer les lignes de commentaire
            if ligne[0].startswith("#"):
                continue

            # Convertir les valeurs en float et les ajouter à la liste des données
            ligne_flottante = [float(valeur) for valeur in ligne]
            donnees.append(ligne_flottante)

    return donnees


# Exemple d'utilisation
fichier = "./data/results/.mstd"
donnees = lire_fichier_mstd(fichier)

# Afficher les données lues
# for ligne in donnees:
#     print(ligne)


def tracer_courbes_par_ligne(
    donnees, materiau, composante_x, composante_y, nb_materiaux
):
    """
    Trace la courbe (x-y) pour un matériau et des tenseurs contrainte déformation donnés

    :param donnees: Liste des données lues à partir du fichier.
    :param materiau: Indice du matériau (commence à 0).
    :param composante_x: Composante à tracer en abscisse
    :param composante_y: Composante à tracer en ordonnée
    :param composantes: Contrainte: s, déformation: e. Example contrainte xx : sxx. Déformation yz: eyz
    :param nb_materiaux: Nombre total de matériaux.
    """
    # Dictionnaire pour mapper les composantes aux indices de colonnes
    colonnes = {
        "sxx": 1,
        "syy": 2,
        "szz": 3,
        "sxy": 4,
        "sxz": 5,
        "syz": 6,
        "exx": 7,
        "eyy": 8,
        "ezz": 9,
        "exy": 10,
        "exz": 11,
        "eyz": 12,
    }

    noms = {
        "sxx": "Contrainte xx",
        "syy": "Contrainte yy",
        "szz": "Contrainte zz",
        "sxy": "Contrainte xy",
        "sxz": "Contrainte xz",
        "syz": "Contrainte yz",
        "exx": "Déformation xx",
        "eyy": "Déformation yy",
        "ezz": "Déformation zz",
        "exy": "Déformation xy",
        "exz": "Déformation xz",
        "eyz": "Déformation yz",
        "s": "Contrainte",
        "e": "Déformation",
    }

    if (composante_x or composante_y) not in colonnes:
        raise ValueError(
            "Composante invalide. Choisissez parmi 'sxx', 'syy', 'szz', 'sxy', 'sxz', 'syz',"
            "exx, eyy, ezz, exy, exz, eyz."
        )

    # Extraire les données pour le matériau et la composante spécifiés
    donnee_x = [
        donnees[i][colonnes[composante_x]]
        for i in range(materiau, len(donnees), nb_materiaux)
    ]
    donnee_y = [
        donnees[i][colonnes[composante_y]]
        for i in range(materiau, len(donnees), nb_materiaux)
    ]

    # Tracer la courbe
    plt.figure(figsize=(10, 6))
    plt.plot(
        donnee_x,
        donnee_y,
        label=f"Matériau {materiau} - {composante_x} - {composante_y}",
    )
    plt.xlabel(noms[composante_x])
    plt.ylabel(noms[composante_y])
    plt.title(
        f"Courbe {noms[composante_y[0]]} {noms[composante_x[0]]} pour le matériau {materiau}"
    )
    plt.legend()
    plt.grid(True)
    plt.show()


# Exemple d'utilisation
tracer_courbes_par_ligne(
    donnees, materiau=0, composante_x="sxx", composante_y="syy", nb_materiaux=2
)
