"""Tạo data yaml chỉ dùng một phần tập train (cho learning curve); val/test giữ nguyên.

    python tools_extra/subset.py data/ppe/data.yaml 0.25 data/ppe/lc25.yaml
Lấy mẫu cố định (seed 0) theo tên ảnh; các phân số lồng nhau (25% nằm trong 50%).
"""
import random
import sys
from pathlib import Path

import yaml

src, frac, out = Path(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])
cfg = yaml.safe_load(src.read_text())
root = Path(cfg["path"])
imgs = sorted((root / cfg["train"]).glob("*.jpg"))
random.Random(0).shuffle(imgs)
keep = sorted(imgs[: round(len(imgs) * frac)])
lst = out.with_suffix(".txt")
lst.write_text("".join(f"{p}\n" for p in keep))
cfg["train"] = str(lst.resolve())
out.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
print(f"{out}: {len(keep)}/{len(imgs)} ảnh train")
