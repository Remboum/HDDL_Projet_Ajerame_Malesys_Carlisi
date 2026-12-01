"""Télécharge Imagenette (160 px) et copie 40 images de camions poubelles dans mes_images/."""
import tarfile
import urllib.request
from pathlib import Path

URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
archive = Path("imagenette2-160.tgz")
dossier = Path("mes_images")
dossier.mkdir(exist_ok=True)

if not archive.exists():
    print("Téléchargement en cours (une centaine de Mo)...")
    partiel = Path("imagenette.part")
    urllib.request.urlretrieve(URL, partiel)
    partiel.replace(archive)

with tarfile.open(archive) as tar:
    images = [m for m in tar.getmembers()
              if m.isfile() and "/val/n03417042/" in m.name][:40]
    for m in images:
        (dossier / Path(m.name).name).write_bytes(tar.extractfile(m).read())

print(f"{len(images)} images copiées dans {dossier}/")