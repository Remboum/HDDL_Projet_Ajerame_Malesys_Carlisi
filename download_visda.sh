#!/usr/bin/env bash
# Télécharge VisDA-2017 : data/train/ (synthétique) et data/validation/ (réel).
set -euo pipefail
mkdir -p data
cd data
for part in train validation; do
    wget -c "http://csr.bu.edu/ftp/visda17/clf/$part.tar"
    tar -xf "$part.tar"
done
