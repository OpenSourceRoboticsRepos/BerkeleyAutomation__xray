---
venue: IROS
year: 2020
repo: BerkeleyAutomation__xray
url: https://github.com/BerkeleyAutomation/xray
commit: 58d1248
paper: "X-Ray: Mechanical Search for an Occluded Object by Minimizing Support of Learned Occupancy Distributions"
languages: Python
ros: none
upstream_docker: Dockerfile broken (apt-get update fails on the rotated NVIDIA CUDA repo key NO_PUBKEY A4B469963BF863CC)
replication_files: CLAUDE.md, docker/Dockerfile.demo, docker/run_demo.sh, docker/eval_per_ratio.py, docker/train.sh, docker/fetch_data.sh
base_image: ubuntu:20.04
gpu_required: "yes"
data: downloaded released dataset (dataset.zip 8.3 GB; 3.9 GB of combo/dist images used) and pre-trained model (247 MB) via the project website's Google Drive links
demo: upstream tools/benchmark.py plus per-aspect-ratio balanced accuracy / IoU of the released occupancy model on the released test split
run_command: docker build -f docker/Dockerfile.demo -t osrr/berkeleyautomation__xray:demo . && docker/fetch_data.sh <data> && docker run --rm --gpus all --shm-size=8g -v <data>/dataset:/dataset:ro -v <data>/models:/models:ro osrr/berkeleyautomation__xray:demo
result: success
result_detail: "released model on the full test split (4,945 heaps x 5 ratios): bal-acc 0.977-0.981, IoU 0.904-0.921 per ratio vs paper Table I 97-98% / 0.87-0.91, [demo] RESULT: PASS; reduced 1:1 retraining (AMP) hit NaN loss in epoch 9 after 70 min, best epoch-6 checkpoint: bal-acc 0.958, IoU 0.838 on 1,895 test heaps (released model on the same heaps 0.977 / 0.918; paper 98% / 0.91)"
fixes: Google Drive ids in scripts/download_*.sh dead (404), newer links from the project website; Dockerfile rebuilt on ubuntu:20.04 + torch 1.9.0+cu111 wheel (NVIDIA apt key); numpy 1.23.5 (np.int); ruamel.yaml<0.18 (autolab_core YamlConfig uses removed yaml.load); per-ratio evaluation script and benchmark/train config generation written
image_size: 5.9 GB
build_minutes: 12
work_minutes: 110
date: "2026-12-18"
---

## Summary

The repository contains the occupancy-distribution part of X-Ray: an FCN-ResNet50 that maps an
augmented depth image (target modal mask + depth) to one occupancy-distribution channel per target
aspect ratio, with training (`tools/train.py`) and benchmarking (`tools/benchmark.py`) scripts.
The mechanical-search policy itself (simulated heaps, push/grasp actions, physical ABB YuMi
experiments, Table II) is not in the repository and is not covered.

The download scripts' Google Drive files are gone (404, also reported in upstream issue #3), but
the project website links new Drive copies of the dataset (25,000 heaps x 5 aspect ratios) and the
pre-trained model. The upstream Dockerfile fails on the expired NVIDIA apt key; a replacement image
on Ubuntu 20.04 with the same torch 1.9.0+cu111 stack works after pinning numpy and ruamel.yaml.
The released model, evaluated on the full released test split with the repository's own metric
code (thresholds 0.1 / 0.2 as in the paper), reproduces the paper's Table I test column:
balanced accuracy 97.7-98.1% and IoU 0.904-0.921 per aspect ratio (paper: 97-98%, 0.87-0.91).
A reduced retraining of a single 1:1-ratio network with the upstream `tools/train.py --amp` learned
the task (validation IoU 0.41 after epoch 0, 0.84 at epoch 6) but crashed with a NaN loss in epoch 9
of 20 after 70 min; its best checkpoint (epoch 6) reaches balanced accuracy 0.958 and IoU 0.838,
below the paper's 98% / 0.91 for 1:1, as expected from 7 of the paper's 40 epochs. The paper's
claim is reproduced with the released weights; retraining to the paper's level was not shown.

## Repository

- `xray/model.py` (`fcn_resnet50(num_classes=len(ratios))`), `xray/dataset.py`, `xray/utils.py`
  (transforms and the accuracy / balanced accuracy / IoU metrics).
- `tools/train.py`, `tools/benchmark.py`, `tools/test_real.py` (PhoXi camera), `cfg/*.yaml`.
- HEAD is a 2023 commit "sss" by a third party that changed `cfg/train.yaml` to a private path;
  the code is otherwise the release.
- Released model `xray_model`: one network for all five ratios (1, 2, 3, 5, 10), config lr 1e-4,
  batch 48, 100 epochs, best checkpoint at epoch 22. The paper instead describes one network per
  ratio trained for 40 epochs at lr 1e-5 on 8,000 / 2,000 train / test images.
- Released dataset: `combo_ims` (inputs), `dist_ims` (labels), `color_ims`, train/test indices
  (19,929 / 4,945 heaps), 384x512 PNGs.

## Steps

1. Upstream `docker build .` (nvidia/cudagl:11.1-devel-ubuntu20.04): fails at `apt-get update`:
   `NO_PUBKEY A4B469963BF863CC` for the NVIDIA CUDA repo.
2. `scripts/download_dataset.sh` / `download_weights.sh` ids return 404. The project website
   (sites.google.com/berkeley.edu/x-ray) links `dataset.zip` (id 1OX80V4CAj0BLbedZyJYBP0lRV1gx73rZ,
   8.3 GB) and `xray_model.zip` (id 1RV815Es-WMNHTAp8WCi0sg4U5ziBLFKd, 247 MB); both download with
   curl from `drive.usercontent.google.com` with `confirm=t` (`docker/fetch_data.sh`).
3. `docker/Dockerfile.demo`: ubuntu:20.04, Python 3.8, torch 1.9.0+cu111 / torchvision 0.10.0+cu111
   wheels (they bundle CUDA and cuDNN, so the CUDA base image is not needed; sm_86 works), pinned
   upstream requirements, ImageNet ResNet-50 backbone weights cached in the image (fcn_resnet50
   downloads them at construction), non-root user.
4. First demo run: `AttributeError: "load()" has been removed` from ruamel.yaml 0.18 inside
   `autolab_core.YamlConfig`; pinned `ruamel.yaml<0.18`. numpy pinned to 1.23.5 for `np.int` in
   `utils.cv2_clipped_zoom`.
5. `tools/benchmark.py` reports only pooled metrics, so `docker/eval_per_ratio.py` computes the same
   metrics (`utils.label_accuracy_values/scores`) per aspect ratio for comparison with Table I.
6. Quick demo (`MAX_IND=1000`, 1,025 samples): pooled bal-acc 0.989, IoU 0.934, PASS in 70 s.
7. Full test split (24,725 samples, ~10 min): results below.
8. Training speed test: batch 16 with AMP uses up to 15.3 GB VRAM and runs ~1.25 it/s (~20 img/s)
   on the RTX 3080 Laptop. Validation BN statistics are unstable for the first iterations (valid
   loss 3e11 after 50 iterations) and stabilize with training.
9. Reduced retraining launched: one 1:1-ratio network (`RATIOS=[1]`), heaps with index < 10,000
   (7,989 train / ~2,000 test, the paper's split sizes), 20 epochs (paper: 40), batch 16, AMP,
   lr 1e-4 (released config; paper text says 1e-5), ImageNet backbone. ~7.5 min/epoch, ~2.5 h.
10. The run stopped after 70 min in epoch 9 (batch 129/500): `tools/train.py` line 170
    `ValueError: loss is nan while training`. With `--amp` the fp16 forward produced a NaN loss;
    the upstream check raises before `GradScaler` can skip the step. Validation (test heaps < 10,000)
    had peaked at epoch 6 and oscillated afterwards (IoU 0.80, 0.84, 0.78, 0.79 at epochs 5-8),
    which suggests lr 1e-4 with momentum 0.99 is at the edge of stability. Resuming without AMP for
    the remaining 11 epochs would have taken more than the remaining budget (fp32 is slower), so
    the best checkpoint (epoch 6) was evaluated instead.

## Result

Released model, full released test split (`docker/eval_per_ratio.py`):

```
 ratio      N     Acc  BalAcc    IoU
   1:1   4945   0.993   0.977  0.916
   2:1   4945   0.994   0.980  0.921
   3:1   4945   0.993   0.978  0.915
   5:1   4945   0.994   0.981  0.918
  10:1   4945   0.994   0.978  0.904
   all  24725   0.994   0.979  0.915
[eval] RESULT: bal_acc=0.979 iou=0.915
```

Paper Table I (test column, separate networks): 1:1 98% / 0.91, 2:1 97% / 0.90, 5:1 97% / 0.90,
10:1 97% / 0.87. The released joint model matches or slightly exceeds these.

Default demo (subset, `MAX_IND=1000`):

```
|  N   | Loss | Acc  | Bal-Acc | IoU  |
| 1040 | 39.7 | 0.99 |   0.99  | 0.93 |
[demo] RESULT: PASS (bal_acc=0.989, iou=0.934; paper test: 0.97-0.98 / 0.87-0.91)
```

### Training

Reduced 1:1 retraining (planned 20 epochs, 7,989 train / 1,895 test heaps with index < 10,000).
Validation per epoch from `log.csv` (loss, acc, bal-acc, IoU):

```
epoch 0: 49.9  0.934  0.751  0.412
epoch 1: 33.8  0.942  0.759  0.461
epoch 2: 33.2  0.959  0.896  0.583
epoch 3: 19.9  0.980  0.937  0.790
epoch 4: 17.5  0.982  0.940  0.800
epoch 5: 17.2  0.982  0.939  0.796
epoch 6: 14.0  0.986  0.958  0.838   <- model_best
epoch 7: 21.3  0.979  0.945  0.775
epoch 8: 18.3  0.980  0.935  0.786
epoch 9: ValueError: loss is nan while training (batch 129/500, 70 min)
```

`docker/eval_per_ratio.py --max-ind 10000` on the same 1,895 test heaps (1:1 target):

```
retrained (epoch 6):      1:1   1895   0.986   0.958  0.838
released (joint model):   1:1   1895   0.993   0.977  0.918
paper Table I (1:1):                         98%    0.91
```

The retrained network learns the occupancy distribution but after 7 effective epochs (paper: 40)
stays ~2 points of balanced accuracy and 0.08 IoU below the paper and the released model.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/BerkeleyAutomation__xray.git
cd BerkeleyAutomation__xray
docker build -f docker/Dockerfile.demo -t osrr/berkeleyautomation__xray:demo .
docker/fetch_data.sh <data>          # 8.3 GB download, ~4 GB extracted
docker run --rm --gpus all --shm-size=8g -v <data>/dataset:/dataset:ro -v <data>/models:/models:ro \
  osrr/berkeleyautomation__xray:demo                     # add -e MAX_IND=1000 for a 1-minute run
# reduced retraining of a 1:1 network (~2.5 h on an RTX 3080 Laptop)
docker run --rm --gpus all --shm-size=8g -v <data>/dataset:/dataset:ro -v <out>:/out \
  -e NAME=ratio1 -e RATIOS="[1]" -e EPOCHS=20 -e MAX_IND=10000 -e BATCH=16 \
  osrr/berkeleyautomation__xray:demo bash /opt/xray/docker/train.sh
docker run --rm --gpus all -v <data>/dataset:/dataset:ro -v <out>:/out osrr/berkeleyautomation__xray:demo \
  python3 docker/eval_per_ratio.py --model /out/ratio1 --dataset /dataset --max-ind 10000
```

## Limitations / notes

- Only the occupancy-distribution network is covered. The X-Ray mechanical-search policy, the
  simulation benchmark (Table II) and the physical experiments are not in the repository.
- The lid / domino / flute generalization test sets of Table I are not released; only the box
  test split was evaluated.
- The released model is a single network for five ratios, while the paper reports separate networks;
  the dataset split may also differ from the paper's 8,000 / 2,000 per ratio (released: 19,929 /
  4,945 heaps).
- GPU required for practical use (CPU inference works with torch but was not timed).
- Training with `--amp` (as the README suggests) can hit a NaN loss that `tools/train.py` turns into
  a fatal error; resuming with `--resume` without `--amp`, or a lower learning rate (the paper says
  1e-5), would avoid it. Not tried here for time.
- The upstream Dockerfile is left unchanged; `docker/Dockerfile.demo` replaces it.
