#!/bin/bash
# Train the X-Ray occupancy network with the upstream tools/train.py.
# Env: DATASET (/dataset), OUT (/out), NAME (xray_retrain), RATIOS ("[1, 2, 3, 5, 10]"), EPOCHS (40),
#      BATCH (16), LR (1e-4), WORKERS (8), MAX_IND (0 = all), AMP (1 = --amp)
set -e
DATASET=${DATASET:-/dataset}; OUT=${OUT:-/out}; NAME=${NAME:-xray_retrain}
RATIOS=${RATIOS:-[1, 2, 3, 5, 10]}; EPOCHS=${EPOCHS:-40}; BATCH=${BATCH:-16}; LR=${LR:-1e-4}
WORKERS=${WORKERS:-8}; MAX_IND=${MAX_IND:-0}; AMP=${AMP:-1}
mkdir -p "$OUT"
cat > "$OUT/train_$NAME.yaml" <<YAML
model:
  name: $NAME
  path: $OUT
  ratios: $RATIOS
  epochs: $EPOCHS
  device: cuda:0
  batch_size: $BATCH
  lr: $LR
  momentum: 0.99
  weight_decay: 0.0005
dataset:
  num_workers: $WORKERS
  path: $DATASET
  imgs: 'combo_ims'
  lbls: 'dist_ims'
  mean: [180.614705, 180.614705, 0.0624726135]
  max_ind: $MAX_IND
YAML
cd /opt/xray
ARGS=(--config "$OUT/train_$NAME.yaml")
[ "$AMP" = 1 ] && ARGS+=(--amp)
[ -d "$OUT/$NAME" ] && ARGS+=(--resume)
python3 tools/train.py "${ARGS[@]}"
