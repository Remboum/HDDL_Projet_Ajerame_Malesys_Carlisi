"""Partager les modèles entraînés (runs/*.pt) sur Hugging Face.

Une seule fois par machine, dans un terminal, avec un token « write » créé sur
https://huggingface.co/settings/tokens :
    .venv/bin/hf auth login

    from hddl import hub
    hub.push("runs/visda_all_real.pt", "mon-pseudo/hddl-visda")          # envoie
    model, classes = hub.load("visda_all_real.pt", "mon-pseudo/hddl-visda")  # recharge
    model, classes = hub.load("visda_all_real.pt")                       # depuis runs/

Un même dépôt peut contenir plusieurs .pt. Renvoyer un fichier du même nom crée une
nouvelle version, l'ancienne reste dans l'historique du dépôt.
"""
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from . import classifier as clf

RUNS = Path(__file__).resolve().parent.parent / "runs"


def push(path, repo_id, private=True):
    """Envoie un .pt sur Hugging Face (crée le dépôt si besoin). Renvoie son URL.

    private ne compte qu'à la création : un dépôt existant garde sa visibilité.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    api = HfApi()
    url = api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_file(path_or_fileobj=path, path_in_repo=path.name, repo_id=repo_id)
    return str(url)


def load(filename, repo_id=None, device=clf.DEVICE):
    """Renvoie (modèle en mode eval, classes), depuis Hugging Face ou runs/ si repo_id=None."""
    path = hf_hub_download(repo_id, filename) if repo_id else RUNS / filename
    return clf.load(path, device)
