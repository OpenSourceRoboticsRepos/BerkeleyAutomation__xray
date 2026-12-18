#!/bin/bash
# Benchmark the released X-Ray occupancy model on the released test split.
# Env: DATASET (default /dataset), MODEL (default /models/xray_model), MAX_IND (default 0 = all),
#      OUT_DIR (output directory for the upstream benchmark visualizations).
set -o pipefail
DATASET=${DATASET:-/dataset}
MODEL=${MODEL:-/models/xray_model}
MAX_IND=${MAX_IND:-0}
OUT_DIR=${OUT_DIR:-$(mktemp -d)}
mkdir -p "$OUT_DIR"
cd /opt/xray || exit 1

python3 -c "import torch; print('[demo] torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# 1) upstream tools/benchmark.py (pooled over all ratios), config generated on the fly
cat > "$OUT_DIR/benchmark.yaml" <<YAML
output_dir: $OUT_DIR/benchmark
scale: 1
model:
  path: $MODEL
  device: cuda:0
  batch_size: 16
dataset:
  path: $DATASET
  imgs: 'combo_ims'
  lbls: 'dist_ims'
  mean: [180.614705, 180.614705, 0.0624726135]
  max_ind: $MAX_IND
viz: 1
viz_block: 1
viz_interval: 50
YAML
python3 tools/benchmark.py --config "$OUT_DIR/benchmark.yaml" || { echo "[demo] RESULT: FAIL (benchmark.py)"; exit 1; }

# 2) per-aspect-ratio metrics (Table I, test column)
python3 docker/eval_per_ratio.py --model "$MODEL" --dataset "$DATASET" --max-ind "$MAX_IND" | tee "$OUT_DIR/per_ratio.txt" \
  || { echo "[demo] RESULT: FAIL (eval_per_ratio.py)"; exit 1; }

# PASS if pooled balanced accuracy >= 0.90 and IoU >= 0.75 (paper: 97-98% / 0.87-0.91)
python3 - "$OUT_DIR/per_ratio.txt" <<'PY'
import re, sys
line = [l for l in open(sys.argv[1]) if "RESULT:" in l][-1]
bal, iou = map(float, re.findall(r"=([0-9.]+)", line))
ok = bal >= 0.90 and iou >= 0.75
print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'} (bal_acc={bal:.3f}, iou={iou:.3f}; paper test: 0.97-0.98 / 0.87-0.91)")
sys.exit(0 if ok else 1)
PY
