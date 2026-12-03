#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
trap 'echo; echo "ECHEC : copiez les dernières lignes ci-dessus et envoyez-les."' ERR

echo "=== 1/4 Installation de uv ==="
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh

echo "=== 2/4 Python 3.11 et environnement .venv ==="
[ -x .venv/bin/python ] || uv venv --seed --python 3.11 .venv

echo "=== 3/4 PyTorch, TensorFlow 2.15 et Xplique (plusieurs minutes) ==="
.venv/bin/python -m pip install -r requirements.txt
# Xplique 2 (Holistic CRAFT) demande TensorFlow >= 2.18 mais marche avec notre 2.15 :
# --no-deps évite de réinstaller TensorFlow, Keras et NumPy ("pip check" se plaindra, c'est normal)
.venv/bin/python -m pip install --no-deps xplique==2.0.3
.venv/bin/python -m pip install -e .   # rend le package hddl importable partout

echo "=== 4/4 Vérification des imports ==="
.venv/bin/python -c "import torch, torchvision, tensorflow as tf, xplique, xplique.attributions, xplique.metrics, xplique.concepts; print('TensorFlow', tf.__version__, '- Xplique importé correctement')"

echo "=== Lancement du test Xplique ==="
.venv/bin/python xplique_tests/test_xplique.py
