"""Gom ảnh cùng nguồn (dHash 64 bit, Hamming <= 4) thành nhóm rồi tạo thư mục nguồn có tiền tố nhóm,
để tools/prepare_data.py --group "^(g\\d+)_" giữ trọn mỗi nhóm trong một tập.

    python tools_extra/group_split.py data/construction-ppe data_src/ppe_grouped
    python tools/prepare_data.py --source data_src/ppe_grouped --name ppe --group "^(g\\d+)_"
"""
import itertools
import shutil
import sys
from pathlib import Path

import yaml
from PIL import Image

src, dst = Path(sys.argv[1]), Path(sys.argv[2])


def dhash(p):
    g = Image.open(p).convert("L").resize((9, 8), Image.BILINEAR)
    px = list(g.getdata())
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = (bits << 1) | (px[r * 9 + c + 1] > px[r * 9 + c])
    return bits


imgs = sorted((p for sp in ("train", "val", "test") for p in (src / "images" / sp).glob("*.jpg")), key=lambda p: p.name)
h = {p: dhash(p) for p in imgs}
parent = {p: p for p in imgs}


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for a, b in itertools.combinations(imgs, 2):
    if bin(h[a] ^ h[b]).count("1") <= 4:
        parent[find(a)] = find(b)

roots = sorted({find(p) for p in imgs}, key=lambda p: p.name)
gid = {r: i for i, r in enumerate(roots)}
if dst.exists():
    shutil.rmtree(dst)
(dst / "images").mkdir(parents=True)
(dst / "labels").mkdir(parents=True)
for p in imgs:
    name = f"g{gid[find(p)]:04d}_{p.stem}"
    shutil.copy2(p, dst / "images" / f"{name}.jpg")
    lab = src / "labels" / p.parent.name / f"{p.stem}.txt"
    (dst / "labels" / f"{name}.txt").write_text(lab.read_text() if lab.exists() else "")
names = yaml.safe_load((src / "data.yaml").read_text())["names"]
(dst / "classes.txt").write_text("\n".join(names[i] for i in sorted(names)) + "\n")
groups = {}
for p in imgs:
    groups.setdefault(find(p), []).append(p.name)
print(f"{len(imgs)} ảnh -> {len(roots)} nhóm; nhóm > 1 ảnh: {[len(v) for v in groups.values() if len(v) > 1]}")
