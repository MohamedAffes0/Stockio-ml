"""
Numerical encoding of the customer profile (excluding gender), shared by the models.
"""

OCCUPATIONS = ["etudiant", "employe", "fonctionnaire", "independant", "ouvrier", "sans_emploi", "retraite", "autre"]
INCOME = {"faible": 0, "moyen": 1, "eleve": 2}
EDUCATION = {"primaire": 0, "secondaire": 1, "baccalaureat": 2, "licence": 3, "master": 4, "doctorat": 5}
# Region (0 north, 1 central, 2 south) for each governorate: climate affects summer and winter purchases.
REGION = {
    **{g: 0 for g in ["Tunis", "Ariana", "Ben Arous", "Manouba", "Nabeul", "Zaghouan", "Bizerte", "Béja", "Jendouba", "Le Kef", "Siliana"]},
    **{g: 1 for g in ["Sousse", "Monastir", "Mahdia", "Sfax", "Kairouan", "Kasserine", "Sidi Bouzid"]},
    **{g: 2 for g in ["Gabès", "Médenine", "Tataouine", "Gafsa", "Tozeur", "Kébili"]},
}
