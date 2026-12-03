"""Les 12 classes sur toutes les images, puis envoi des modèles sur Hugging Face.

    .venv/bin/python experiments/train_full.py mon-pseudo/hddl-visda

1. visda_full_real.pt        : tout le réel de real_train
2. visda_full_real_synth.pt  : tout le réel de real_train + tout le synthétique
Validation et test restent à part, sinon l'évaluation ne voudrait plus rien dire.

Interrompu (batterie, veille...) ? Relancer la même commande : reprise à la dernière epoch finie.
"""
import sys

from hddl import hub
from hddl.experiment import train_visda

RUNS = {  # nom -> (synth_ratio, epochs) ; 5 fois plus d'images avec le synthétique
    "visda_full_real": (0, 20),
    "visda_full_real_synth": ("all", 10),
}

if __name__ == "__main__":
    repo = sys.argv[1] if len(sys.argv) > 1 else None
    hub.RUNS.mkdir(exist_ok=True)
    for name, (synth_ratio, epochs) in RUNS.items():
        path = hub.RUNS / f"{name}.pt"
        if path.is_file():
            print(f"{path.name} existe déjà : pas réentraîné")
        else:
            print(f"=== {name}", flush=True)
            res = train_visda("all", n_real=None, synth_ratio=synth_ratio, epochs=epochs,
                              save_to=path, checkpoint=hub.RUNS / f"{name}.ckpt")
            for i, c in enumerate(res["names"]):
                print(f"  {c:<12} {res['cm'][i, i] / res['cm'][i].sum():.1%}")
        if repo:
            try:
                print("envoyé :", hub.push(path, repo), flush=True)
            except Exception as e:  # hors ligne : le modèle reste dans runs/, relancer plus tard
                print(f"PAS envoyé ({type(e).__name__}) : {path.name} reste dans runs/", flush=True)
