#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
trap 'echo; echo "ECHEC : copiez les dernières lignes ci-dessus et envoyez-les."' ERR

echo "=== 1/4 Installation de uv ==="
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh

echo "=== 2/4 Python 3.11 et environnement .venv ==="
[ -x .venv/bin/python ] || uv venv --seed --python 3.11 .venv

echo "=== 3/4 TensorFlow 2.15 et Xplique (plusieurs minutes) ==="
.venv/bin/python -m pip install "tensorflow==2.15.*" xplique matplotlib pillow

echo "=== 4/4 Vérification des imports ==="
.venv/bin/python -c "import tensorflow as tf, xplique, xplique.attributions, xplique.metrics, xplique.concepts; print('TensorFlow', tf.__version__, '- Xplique importé correctement')"

mkdir -p mes_images
if [ -z "$(find mes_images -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) -print -quit)" ]; then
    echo; echo "Installation terminée. Mettez des images dans mes_images puis relancez ce script."
elif [ ! -f test_xplique.py ]; then
    echo "test_xplique.py est introuvable : placez-le à côté de ce script."
else
    echo "=== Lancement du test ==="
    .venv/bin/python test_xplique.py --images mes_images
fi
