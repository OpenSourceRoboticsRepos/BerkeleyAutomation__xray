"""Per-aspect-ratio evaluation of an X-Ray occupancy model (replication helper).

Uses the repository's own dataset class, model wrapper and metric functions
(xray.utils.label_accuracy_values / label_accuracy_scores, thresholds 0.1 and 0.2
as in the paper) and reports balanced accuracy and IoU for each target aspect
ratio separately, plus all ratios pooled, so the numbers can be compared with
Table I of the paper (test-set column).

Usage:
  python3 eval_per_ratio.py --model <dir with model_best.pth.tar and <name>.yaml>
                            --dataset <dataset root> [--max-ind N] [--batch-size B]
"""

import argparse
import os.path as osp

import numpy as np
import torch
import tqdm
from autolab_core import YamlConfig

from xray import XrayDataset, XrayModel, utils

MEAN = [180.614705, 180.614705, 0.0624726135]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-ind", type=int, default=0, help="only use image indices < N (0 = all)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    name = osp.basename(osp.normpath(args.model))
    ratios = list(YamlConfig(osp.join(args.model, f"{name}.yaml"))["model"]["ratios"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = XrayModel(ratios=ratios).to(device)
    ckpt = torch.load(osp.join(args.model, "model_best.pth.tar"), map_location=device)
    model.load(ckpt["model_state_dict"])
    model.eval()
    print(f"[eval] model={name} ratios={ratios} epoch={ckpt.get('epoch')} best_iou={ckpt.get('best_mean_iou')}")

    dataset = XrayDataset(args.dataset, args.split, "combo_ims", "dist_ims", ratios, MEAN, max_ind=args.max_ind)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    print(f"[eval] {args.split} samples: {len(dataset)}")

    sums = {r: np.zeros(5) for r in range(len(ratios))}
    mse = {r: [] for r in range(len(ratios))}
    with torch.no_grad():
        for imgs, lbls, rat in tqdm.tqdm(loader, ncols=80):
            score = model(imgs.to(device).float())["out"]
            pred = score[range(len(imgs)), rat.to(device)].cpu().numpy()
            lbls = lbls.numpy()
            rat = rat.numpy()
            for k in range(len(ratios)):
                sel = rat == k
                if sel.any():
                    sums[k] += np.array(utils.label_accuracy_values(lbls[sel], pred[sel]), dtype=np.float64)
                    mse[k].append(float(np.mean((pred[sel] - lbls[sel]) ** 2)))

    print(f"{'ratio':>6} {'N':>6} {'Acc':>7} {'BalAcc':>7} {'IoU':>6}")
    total = np.zeros(5)
    for k, r in enumerate(ratios):
        if sums[k][4] == 0:
            continue
        total += sums[k]
        acc, bal, iou = utils.label_accuracy_scores(*sums[k])
        n = int(round(sums[k][4] / (lbls.shape[-1] * lbls.shape[-2])))
        print(f"{str(r) + ':1':>6} {n:>6} {acc:7.3f} {bal:7.3f} {iou:6.3f}")
    acc, bal, iou = utils.label_accuracy_scores(*total)
    print(f"{'all':>6} {len(dataset):>6} {acc:7.3f} {bal:7.3f} {iou:6.3f}")
    print(f"[eval] RESULT: bal_acc={bal:.3f} iou={iou:.3f}")


if __name__ == "__main__":
    main()
