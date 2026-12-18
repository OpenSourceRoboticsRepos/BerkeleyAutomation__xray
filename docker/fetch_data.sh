#!/bin/bash
# Download the X-Ray dataset (8.3 GB) and pre-trained model (247 MB) linked from the project
# website (https://sites.google.com/berkeley.edu/x-ray) into <dir>/dataset and <dir>/models/xray_model.
# The Google Drive ids in scripts/download_*.sh are dead (404).
set -euo pipefail
DIR=${1:?usage: fetch_data.sh <dir>}
mkdir -p "$DIR"
cd "$DIR"
gd() { curl -fL -o "$2" "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t"; }
gd 1RV815Es-WMNHTAp8WCi0sg4U5ziBLFKd xray_model.zip
mkdir -p models && unzip -q -o xray_model.zip -d models && rm xray_model.zip
gd 1OX80V4CAj0BLbedZyJYBP0lRV1gx73rZ dataset.zip
# only the network inputs/labels are needed (color_ims, ~4 GB more, are skipped)
unzip -q -o dataset.zip 'images/combo_ims/*' 'images/dist_ims/*' 'images/*.npy' && rm dataset.zip
mv images dataset
ls "$DIR" "$DIR/models"
