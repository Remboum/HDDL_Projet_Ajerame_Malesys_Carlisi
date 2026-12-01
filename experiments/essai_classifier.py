"""Essai : garbage truck vs gas pump sur Imagenette, entraîné depuis zéro.

    .venv/bin/python -m experiments.essai_classifier     (depuis la racine du repo)
"""
from pathlib import Path

from hddl import classifier as clf
from hddl import imagenette

CLASSES = [imagenette.CLASSES["garbage_truck"], imagenette.CLASSES["gas_pump"]]
ROOT = imagenette.download()

train_loader = clf.make_loader(ROOT / "train", CLASSES, shuffle=True)
test_loader = clf.make_loader(ROOT / "val", CLASSES)
print(len(train_loader.dataset), "images train,", len(test_loader.dataset), "images test")

model = clf.train(clf.build_model(len(CLASSES)), train_loader, epochs=5)

cm = clf.confusion_matrix(model, test_loader)
print([imagenette.NAMES[c] for c in CLASSES])
print(cm, "accuracy test", clf.accuracy(cm))

Path("runs").mkdir(exist_ok=True)
clf.save(model, "runs/truck_vs_pump.pt", CLASSES)
reloaded, _ = clf.load("runs/truck_vs_pump.pt")
assert (clf.confusion_matrix(reloaded, test_loader) == cm).all()
print("Sauvegarde / rechargement OK")
