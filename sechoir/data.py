"""Chargement des deux jeux de données séchoir de la base DaISy (KU Leuven)."""

from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Colonnes, à partir de 0, d'après les fiches DaISy.
# 96-016 : 0 = numéro de mesure, 1 = débit de combustible, 2 = vitesse du ventilateur,
#          3 = débit de matière, 4 = température sèche, 5 = température humide, 6 = humidité.
# 96-006 : 0 = tension de chauffe, 1 = température de l'air.
DATASETS = {
    "96-016": {"file": "dryer_96-016.dat", "target": 4, "inputs": [1, 2, 3], "rows": 867},
    "96-006": {"file": "dryer_96-006.dat", "target": 1, "inputs": [0], "rows": 1000},
}


def load(name, data_dir=DATA_DIR):
    """Renvoie (y, u) : la température, et les commandes (une colonne par commande)."""
    spec = DATASETS[name]
    table = np.loadtxt(Path(data_dir) / spec["file"])
    if len(table) != spec["rows"]:
        raise ValueError(f"{name} : {len(table)} lignes lues, {spec['rows']} attendues")
    return table[:, spec["target"]], table[:, spec["inputs"]]


def split_index(n, train_share=0.7):
    """Coupure chronologique : le passé pour apprendre, le futur pour tester."""
    return int(n * train_share)
