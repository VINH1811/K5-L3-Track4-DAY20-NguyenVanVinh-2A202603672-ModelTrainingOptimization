#!/usr/bin/env bash
# Một run = train + lưu log (runs/<tên>/training.log) + đo trên val.
#   bash tools_extra/run.sh base_s0 seed=0                                 # baseline
#   FLAGS="--schedule wsd --decay 0.2" bash tools_extra/run.sh wsd_s0 seed=0   # cờ của tools/train.py
#   bash tools_extra/run.sh hsv_s0 seed=0 hsv_v=0.6                        # key=value đứng sau nên ghi đè cấu hình chung
# Cấu hình chung của mọi run: yolo26n, 30 epoch, imgsz 640, batch 16, AdamW lr0=0.002, workers=0.
set -euo pipefail
PY=${PY:-.venv/bin/python}
DATA=${DATA:-data/ppe/data.yaml}
NAME=$1; shift
LOG=$(mktemp)
# shellcheck disable=SC2086
$PY tools/train.py --name "$NAME" ${FLAGS:-} data=$DATA epochs=${EPOCHS:-30} imgsz=640 batch=16 \
    optimizer=AdamW lr0=0.002 workers=0 "$@" 2>&1 | tee "$LOG" | grep -E "optimizer:|done in|Error" || true
cp "$LOG" "runs/$NAME/training.log"; rm -f "$LOG"
$PY tools/evaluate.py "runs/$NAME" --data "$DATA" --workers 0 ${PREVIEW:+--preview} 2>&1 | tail -1
