"""Télécharge les données depuis la base DaISy : python -m sechoir.download"""

import gzip
import hashlib
import time
from urllib.request import urlopen

from sechoir.data import DATA_DIR, DATASETS

BASE = "https://ftp.esat.kuleuven.be/pub/SISTA/data/"
SOURCES = {
    "96-016": ("process_industry/dryer2.dat.gz",
               "0b3a3d6341212c9919a60a8ac06c1bd6069f055f4d72bc27da767f66a47cafc1"),
    "96-006": ("mechanical/dryer.dat.gz",
               "adcb2f5a1d9e174d08dd49f7f037626745b5e69cbda0bc1e8dca2a7c687d4538"),
}


def fetch(url, attempts=5):
    """Le serveur coupe parfois la connexion : on réessaie avant d'abandonner."""
    for attempt in range(1, attempts + 1):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except OSError:
            if attempt == attempts:
                raise
            time.sleep(2 * attempt)


def main():
    DATA_DIR.mkdir(exist_ok=True)
    for name, (path, checksum) in SOURCES.items():
        content = gzip.decompress(fetch(BASE + path))
        if hashlib.sha256(content).hexdigest() != checksum:
            raise ValueError(f"{name} : le fichier a changé depuis l'écriture du projet")
        (DATA_DIR / DATASETS[name]["file"]).write_bytes(content)
        print(name, "téléchargé")


if __name__ == "__main__":
    main()
