"""Entraîner + évaluer sur Imagenette en un appel (pratique dans un notebook).

    from hddl.experiment import train_imagenette
    from hddl.viz import plot_confusion, plot_history

    res = train_imagenette(epochs=10)                     # les 10 classes
    res = train_imagenette(["garbage_truck", "gas_pump"], epochs=5)
    plot_history(res["history"])                          # train vs validation
    plot_confusion(res["cm"], res["names"])               # sur le test

Données :
    train/ d'Imagenette -> 90 % entraînement + 10 % validation (choix du meilleur epoch)
    val/   d'Imagenette -> TEST, utilisé une seule fois à la fin
"""
from . import classifier as clf
from . import imagenette
from . import visda


def train_visda(classes=("car", "truck"), n_real=None, synth_ratio=0.0, epochs=5,
                image_size=128, batch_size=64, lr=1e-3, arch="resnet18", seed=0,
                save_to=None, checkpoint=None):
    """VisDA : train = n_real réelles (+ synth_ratio * n_real synthétiques) par classe.

    classes : "all" (les 12), un nombre (les n premières) ou une liste de noms.
    Validation et test : réel uniquement, toujours les mêmes images quelle que soit `seed`
    (seed ne change que les images de train tirées, l'initialisation et l'ordre des batchs).
    Renvoie un dict : model, cm (test), names, history, val_acc, test_acc, test_bal_acc, n_train.

        res = train_visda(["car", "truck"], n_real=100)                  # réel seul
        res = train_visda(["car", "truck"], n_real=100, synth_ratio=2)   # + 200 synth/classe
    """
    names = visda.select_classes(classes)
    clf.set_seed(seed)
    splits = visda.real_splits(names)
    train_samples = visda.make_train(names, n_real, synth_ratio, seed, splits)
    load = lambda samples, shuffle=False: clf.loader_from_samples(
        samples, names, image_size, batch_size, shuffle, seed)
    train_loader = load(train_samples, shuffle=True)
    val_loader = load(visda.to_samples(splits["val"], names))
    test_loader = load(visda.to_samples(splits["test"], names))
    print(f"{len(names)} classes : {len(train_samples)} train (synth_ratio={synth_ratio}), "
          f"{len(val_loader.dataset)} validation réelle, {len(test_loader.dataset)} test réel")

    model = clf.build_model(len(names), arch, pretrained=False)
    model, history = clf.train(model, train_loader, val_loader, epochs=epochs, lr=lr,
                               checkpoint=checkpoint)
    cm = clf.confusion_matrix(model, test_loader)
    test_acc = clf.accuracy(cm)
    test_bal_acc = clf.balanced_accuracy(cm)
    print(f"test (réel) : accuracy {test_acc:.3f}, balanced accuracy {test_bal_acc:.3f}")
    if save_to:
        clf.save(model, save_to, names, arch)
    return {"model": model, "cm": cm, "names": names, "history": history,
            "val_acc": max(h["val_acc"] for h in history), "test_acc": test_acc,
            "test_bal_acc": test_bal_acc, "n_train": len(train_samples)}


def train_imagenette(classes=None, epochs=5, image_size=128, batch_size=64, lr=1e-3,
                     val_fraction=0.1, arch="resnet18", pretrained=False, seed=0,
                     save_to=None):
    """Renvoie un dict : model, cm (test), names, history, val_acc (meilleure), test_acc.

    classes : None (les 10 classes) ou liste de noms lisibles ("gas_pump", ...).
    seed    : même seed = même découpage train/val, même initialisation, même résultat.
    save_to : chemin .pt pour sauvegarder le modèle (optionnel).
    """
    names = list(imagenette.CLASSES) if classes is None else list(classes)
    wnids = [imagenette.CLASSES[n] for n in names]
    root = imagenette.download()

    clf.set_seed(seed)
    train_loader, val_loader = clf.make_train_val_loaders(
        root / "train", wnids, image_size, batch_size, val_fraction, seed)
    test_loader = clf.make_loader(root / "val", wnids, image_size, batch_size)
    print(f"{len(names)} classes : {len(train_loader.dataset)} train, "
          f"{len(val_loader.dataset)} validation, {len(test_loader.dataset)} test")

    model = clf.build_model(len(names), arch, pretrained)
    model, history = clf.train(model, train_loader, val_loader, epochs=epochs, lr=lr)
    cm = clf.confusion_matrix(model, test_loader)
    test_acc = clf.accuracy(cm)
    print(f"accuracy test : {test_acc:.3f}")
    if save_to:
        clf.save(model, save_to, wnids, arch)
    return {"model": model, "cm": cm, "names": names, "history": history,
            "val_acc": max(h["val_acc"] for h in history), "test_acc": test_acc}
