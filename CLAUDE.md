# CLAUDE.md

## What this is

X-Ray (Danielczuk et al., IROS 2020): mechanical search for an occluded object by minimizing
the support of a learned occupancy distribution. This repository contains only the
**occupancy-distribution network** part of the paper: a torchvision `fcn_resnet50` that takes
an "augmented depth image" (channels: target modal mask, depth, depth, stored as an RGB PNG)
and predicts one occupancy-distribution channel per target aspect ratio. The mechanical-search
policy (simulation of heaps, grasping/pushing, physical robot) is not in this repository.

## Layout

- `xray/model.py`: `XrayModel`, thin wrapper around `fcn_resnet50(num_classes=len(ratios))`.
- `xray/dataset.py`: `XrayDataset`; reads `<root>/{train,test}_indices.npy`,
  `<root>/<imgs>/image_{idx:06d}_{ratio:02d}.png` and the label in `<root>/<lbls>/` with the same name.
- `xray/utils.py`: transforms, zoom, metrics (`label_accuracy_values/scores`: accuracy, balanced
  accuracy, IoU with positive threshold 25.5/255 = 0.1 and tolerance 51/255 = 0.2, as in the paper).
- `tools/train.py`: SGD + MSE training, validation on the test split every epoch, saves
  `checkpoint.pth.tar` / `model_best.pth.tar` (best IoU) and `log.csv`.
- `tools/benchmark.py`: evaluates `model_best.pth.tar` on the test split, prints
  `N | Loss | Acc | Bal-Acc | IoU` and writes `results.yaml` plus visualizations.
- `cfg/*.yaml`: configs. Note: at HEAD (commit "sss", 2023) `cfg/train.yaml` points to a
  third-party dataset path; the docker configs are the usable ones.
- `scripts/download_*.sh`: original Google Drive links (dead, 404). The project website
  (sites.google.com/berkeley.edu/x-ray) links newer Drive files: `dataset.zip` (8.3 GB) and
  `xray_model.zip` (247 MB).

## Build / run

Upstream: `docker build -t xray .` (CUDA 11.1, torch 1.9.0+cu111). Replication files live in
`docker/` (see `docker/Dockerfile.demo` header for the exact commands).

## Docker (replication)

The upstream Dockerfile no longer builds (expired NVIDIA apt key). `docker/Dockerfile.demo`
(Ubuntu 20.04 + torch 1.9.0+cu111 wheel, pinned numpy/ruamel.yaml) is the working image.
Data and model are mounted, not baked in:

- `docker/fetch_data.sh <data>`: downloads `<data>/dataset` (combo_ims, dist_ims, split indices)
  and `<data>/models/xray_model`.
- `docker/run_demo.sh` (default CMD): upstream `tools/benchmark.py` plus
  `docker/eval_per_ratio.py` (balanced accuracy / IoU per aspect ratio, Table I test column);
  prints `[demo] RESULT: PASS|FAIL`. `MAX_IND=<n>` restricts to heap indices < n for a quick run.
- `docker/train.sh`: writes a config from env vars (RATIOS, EPOCHS, BATCH, LR, MAX_IND, ...) and
  runs `tools/train.py --amp` (resumes automatically if the output folder exists). Evaluate a
  trained folder with `docker/eval_per_ratio.py --model <out>/<name>`.
- Dataset facts: 25,000 heaps x 5 target aspect ratios (1, 2, 3, 5, 10), 384x512 PNGs;
  train/test split 19,929 / 4,945 heaps. Fits batch 16 with AMP in 16 GB VRAM (~23 img/s on an
  RTX 3080 Laptop).
