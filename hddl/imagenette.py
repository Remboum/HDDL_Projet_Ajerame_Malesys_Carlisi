"""Imagenette (160 px) : téléchargement dans data/ et noms des classes.

    .venv/bin/python -m hddl.imagenette     # télécharge et décompresse si besoin
"""
import tarfile
import urllib.request
from pathlib import Path

URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
DATA = Path(__file__).resolve().parent.parent / "data"
ROOT = DATA / "imagenette2-160"  # contient train/<wnid>/ et val/<wnid>/

# Nom lisible -> dossier (wnid)
CLASSES = {
    "tench": "n01440764", "springer": "n02102040", "cassette_player": "n02979186",
    "chain_saw": "n03000684", "church": "n03028079", "french_horn": "n03394916",
    "garbage_truck": "n03417042", "gas_pump": "n03425413", "golf_ball": "n03445777",
    "parachute": "n03888257",
}
NAMES = {wnid: name for name, wnid in CLASSES.items()}


def download():
    """Télécharge et décompresse Imagenette dans data/ (une seule fois). Renvoie ROOT."""
    if ROOT.is_dir():
        return ROOT
    DATA.mkdir(exist_ok=True)
    archive = DATA / "imagenette2-160.tgz"
    print("Téléchargement d'Imagenette (environ 95 Mo)...", flush=True)
    urllib.request.urlretrieve(URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(DATA, filter="data")
    archive.unlink()
    return ROOT


if __name__ == "__main__":
    print(download())
