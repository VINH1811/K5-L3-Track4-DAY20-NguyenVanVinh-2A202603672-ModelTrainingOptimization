"""Kiểm rò rỉ giữa train/val/test: SHA-256 (trùng tuyệt đối) và dHash 64 bit (gần trùng, Hamming <= 4).

    python tools_extra/check_leak.py data/ppe
"""
import hashlib
import itertools
import sys
from pathlib import Path

from PIL import Image

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/ppe")


def dhash(p):
    g = Image.open(p).convert("L").resize((9, 8), Image.BILINEAR)
    px = list(g.getdata())
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = (bits << 1) | (px[r * 9 + c + 1] > px[r * 9 + c])
    return bits


items = []
for sp in ("train", "val", "test"):
    for p in sorted((root / "images" / sp).glob("*")):
        items.append((sp, p.name, hashlib.sha256(p.read_bytes()).hexdigest(), dhash(p)))
exact = [(a, b) for a, b in itertools.combinations(items, 2) if a[2] == b[2] and a[0] != b[0]]
near = [(a, b, bin(a[3] ^ b[3]).count("1")) for a, b in itertools.combinations(items, 2)
        if a[0] != b[0] and bin(a[3] ^ b[3]).count("1") <= 4]
print(f"{len(items)} ảnh | trùng SHA khác tập: {len(exact)} | gần trùng dHash<=4 khác tập: {len(near)}")
for a, b, d in near[:20]:
    print(f"  {a[0]}/{a[1]}  ~  {b[0]}/{b[1]}  (Hamming {d})")
