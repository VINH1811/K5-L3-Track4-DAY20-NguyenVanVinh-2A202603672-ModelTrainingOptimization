"""AP theo lớp trên val (cho mục Chẩn đoán): python tools_extra/per_class.py runs/base_s0 [data.yaml]"""
import json, sys
import yaml
from pathlib import Path
from ultralytics import YOLO
run = Path(sys.argv[1]); data = sys.argv[2] if len(sys.argv) > 2 else "data/ppe/data.yaml"
imgsz = yaml.safe_load((run / "args.yaml").read_text()).get("imgsz", 640)
m = YOLO(str(run / "weights" / "best.pt"))
r = m.val(data=data, split="val", imgsz=imgsz, conf=0.001, workers=0, plots=False, verbose=False,
          project=str(run.parent / "_val"), name=f"{run.name}_perclass", exist_ok=True)
names = r.names; out = []
nt = r.nt_per_class if hasattr(r, "nt_per_class") else None
for i, c in enumerate(r.ap_class_index):
    out.append({"lop": names[int(c)], "so_hop_val": int(nt[int(c)]) if nt is not None else None,
                "ap50_95": round(float(r.box.maps[int(c)]), 3), "ap50": round(float(r.box.ap50[i]), 3),
                "p": round(float(r.box.p[i]), 3), "r": round(float(r.box.r[i]), 3)})
out.sort(key=lambda x: x["ap50_95"])
(run / "eval_val_per_class.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
for x in out: print(x)
