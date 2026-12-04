"""Bonus: export model chốt sang ONNX (FP32) và OpenVINO INT8, đo ms/ảnh và mAP/recall trên VAL (không đụng test).

    python tools_extra/export_bench.py runs/y26s_s0 [data.yaml]
INT8 hiệu chỉnh (calibration) bằng ảnh val qua NNCF. Mọi biến thể đo trên CPU, batch 1, để so công bằng;
thêm một dòng PyTorch trên GPU để tham chiếu. Ghi runs/<run>/eval_val_export.json.
"""
import json
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

run = Path(sys.argv[1])
data = sys.argv[2] if len(sys.argv) > 2 else "data/ppe/data.yaml"
imgsz = yaml.safe_load((run / "args.yaml").read_text()).get("imgsz", 640)
pt = run / "weights" / "best.pt"

onnx_path = YOLO(str(pt)).export(format="onnx", imgsz=imgsz, dynamic=False, simplify=True)
int8_path = YOLO(str(pt)).export(format="openvino", imgsz=imgsz, int8=True, data=data)

variants = [("pytorch_fp32_gpu", str(pt), 0), ("pytorch_fp32_cpu", str(pt), "cpu"),
            ("onnx_fp32_cpu", onnx_path, "cpu"), ("openvino_int8_cpu", int8_path, "cpu")]
out = {"run": run.name, "split": "val", "imgsz": imgsz, "batch": 1, "results": []}
for name, path, device in variants:
    m = YOLO(path, task="detect")
    r = m.val(data=data, split="val", imgsz=imgsz, batch=1, device=device, workers=0, plots=False,
              verbose=False, project=str(run.parent / "_val"), name=f"{run.name}_{name}", exist_ok=True)
    row = {"variant": name, "map50_95": round(float(r.box.map), 4), "map50": round(float(r.box.map50), 4),
           "precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4),
           "ms_per_img_inference": round(float(r.speed["inference"]), 2),
           "ms_per_img_total": round(float(sum(r.speed.values())), 2),
           "size_mb": round(sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 2**20
                            if Path(path).is_dir() else Path(path).stat().st_size / 2**20, 1)}
    out["results"].append(row)
    print(row)
(run / "eval_val_export.json").write_text(json.dumps(out, indent=1))
