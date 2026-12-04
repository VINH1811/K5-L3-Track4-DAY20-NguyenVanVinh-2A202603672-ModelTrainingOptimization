# Nguyễn Văn Vinh · MSSV 2A202603672 · Lab N20

## 1. Bài toán và dữ liệu

Bài toán là phát hiện đồ bảo hộ trên công trường bằng YOLO (Ultralytics 8.4.226). Dữ liệu là `construction-ppe` (1.000 ảnh, 12 lớp, license CC BY 4.0), tải bằng `tools/prepare_data.py`. Các lớp gồm helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift, no_vest.

Metric chính là **mAP50-95 trên val**, metric phụ là **recall**.

**Chia dữ liệu theo nguồn, không chia ngẫu nhiên từng ảnh:**
- `tools_extra/group_split.py` gom các ảnh gần trùng (dHash 64 bit, Hamming ≤ 4) thành nhóm. Kết quả là 998 nhóm. Có một nhóm 3 ảnh cùng camera CCTV ở cửa ra vào, và nhóm này từng nằm rải ở nhiều split trong bản gốc.
- Sau đó `prepare_data.py --group "^(g\d+)_"` giữ trọn mỗi nhóm trong một split.
- Kết quả: train 601, val 200, test 199 ảnh.
- `tools_extra/check_leak.py data/ppe`: 0 cặp trùng SHA-256 khác tập, 0 cặp gần trùng dHash ≤ 4 khác tập.

**Người dùng** là giám sát an toàn công trường. Với họ, **bỏ sót** một vi phạm (no_helmet, no_goggle, no_vest…) đắt hơn báo nhầm. Một cảnh báo sai chỉ tốn vài giây nhìn lại, còn một vi phạm bị bỏ sót có thể thành tai nạn. Vì vậy recall là metric phụ bắt buộc phải theo dõi, và ngưỡng ở mục 6 được chọn theo recall.

## 2. Baseline

**Cấu hình:**
- Model: `yolo26n.pt` (pretrained COCO).
- 30 epoch, imgsz 640, batch 16 (Ultralytics tích lũy gradient đến nbs=64), mosaic mặc định, close_mosaic 10.
- Optimizer: dòng `optimizer:` trong log ghi `AdamW(lr=0.002, momentum=0.937)`. Đã đặt `optimizer=AdamW lr0=0.002` để tránh chế độ `auto` tự đổi LR.
- **LR thật sự** (cột `lr/pg0` trong `results.csv`): warmup 3 epoch lên đỉnh khoảng 0.00185, sau đó giảm tuyến tính (lrf=0.01) về khoảng 0.0001 ở epoch 30. Xem panel LR trong hình ở mục 3.
- Thiết bị: NVIDIA A30 dùng chung với tiến trình khác, `workers=0` vì `/dev/shm` chỉ có 64 MB.
- Thời gian: 10,8 / 17,9 / 13,3 phút cho seed 0/1/2. Thời gian dao động do GPU dùng chung, nên cột "Phút" chỉ để ước lượng chi phí.

| Run | mAP50-95 | mAP50 | Precision | Recall |
|---|---:|---:|---:|---:|
| base_s0 | 0.5138 | 0.7347 | 0.8613 | 0.6727 |
| base_s1 | 0.5128 | 0.7422 | 0.8429 | 0.6886 |
| base_s2 | 0.5103 | 0.7302 | 0.8510 | 0.6748 |

Precision và recall ở đây được tính tại ngưỡng mà Ultralytics chọn theo F1. Lệnh chạy lại: `bash tools_extra/run.sh base_s0 seed=0` (chi tiết ở mục 9).

## 3. Chẩn đoán

![Đường cong các run seed 0](runs/n20_curves.png)

**Đọc đường cong của `base_s0`:**
- Train loss và val loss cùng giảm đến epoch cuối, và khoảng cách giữa hai đường nhỏ. Như vậy **không overfit**.
- mAP val vẫn tăng (+0.011 trong 7 epoch cuối) và best nằm ở 2 epoch cuối. `tools/plots.py` kết luận "still climbing".
- Kết luận: **chưa hội tụ / underfit**. Pipeline không hỏng: mAP tăng đều, LR đúng như cấu hình, không có loss NaN.
- Precision (0.86) cao hơn hẳn recall (0.67), nghĩa là lỗi chủ yếu là **bỏ sót**.

AP50-95 theo lớp (`tools_extra/per_class.py`, lưu ở `runs/base_s0/eval_val_per_class.json`):

| Lớp | AP50-95 | Ghi chú |
|---|---:|---|
| no_goggle | 0.077 | recall 0.14, 67 hộp val |
| no_helmet | 0.345 | |
| no_gloves | 0.394 | |
| no_vest | 0.464 | |
| no_boots | 0.494 | |
| Person | 0.768 | |

Các lớp "no_*" đều yếu, mà đó lại là các lỗi đắt nhất với người dùng. no_goggle là lớp ít mẫu nhất trong train (203 hộp) và là vật nhỏ: chỉ vùng mắt, vài chục pixel ở ảnh 640.

![Ảnh lỗi trên val: trái là nhãn, phải là dự đoán base_s0](figures/loi_val_base_s0.jpg)

**Ảnh lỗi trên val** (`val_batch0`, trái là nhãn, phải là dự đoán):
- `g0571`, `g0367` (hai người đứng cạnh nhau), `g0809` và `g0671`: **no_goggle bị bỏ sót hoàn toàn**. Mặt người nhỏ và nhìn nghiêng.
- `g0809`: model còn đoán "goggles" ở chỗ nhãn là no_goggle, tức là nhầm giữa có và không có kính.
- Các hộp nhỏ (gloves/boots) bị nhiều hộp chồng nhau và tự tin thấp (0.3–0.4).

**Giả thuyết kiểm được:**
- **H1 (chưa hội tụ):** thêm epoch thì mAP tăng → `ep60`.
- **H2 (LR giảm quá sớm):** với lịch tuyến tính, LR đã còn một nửa ở epoch 15. Giữ LR cao lâu hơn rồi mới giảm (WSD) thì tận dụng tốt hơn cùng số epoch → `wsd`.
- **H3 (vật nhỏ):** tăng độ phân giải vào từ 640 lên 800 thì recall các lớp nhỏ (no_goggle, gloves, boots) tăng → `img800`.
- **H4 (thiếu năng lực model):** model n bị underfit cả trên train (train loss còn cao, gap nhỏ), nên model lớn hơn (yolo26s) sẽ giảm loss train và tăng mAP val → `y26s`.

## 4. Thí nghiệm

Metric chính là mAP50-95 trên val, metric phụ là recall trên val (tại ngưỡng F1 tốt nhất của Ultralytics). Mỗi run chỉ đổi **một** yếu tố so với `base`, mọi thứ khác giữ nguyên. Kế hoạch ngân sách gồm hai bước:
1. **Sàng lọc:** chạy 4 kỹ thuật với seed 0.
2. **Xác nhận:** chạy 3 seed cho hai kỹ thuật dẫn đầu mà chi phí huấn luyện không tăng nhiều (`img800`, `y26s`).

`ep60` tốn gấp đôi thời gian nên chỉ dừng ở bước sàng lọc.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | Metric chính trên val | Metric phụ trên val | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — | — | 0.5138 | 0.6727 | 10.8 | baseline |
| base_s1 | — (seed 1) | — | 0.5128 | 0.6886 | 17.9 | baseline |
| base_s2 | — (seed 2) | — | 0.5103 | 0.6748 | 13.3 | baseline |
| wsd_s0 | lịch LR WSD (`--schedule wsd --decay 0.2`) | H2 | 0.5128 | 0.6790 | 13.0 | **thất bại**, ≈ 0 (−0.001) |
| ep60_s0 | 60 epoch thay vì 30 | H1 | 0.5302 | 0.6901 | 26.9 | có ích (+0.016), nhưng chi phí ×2,5 và chỉ có 1 seed |
| img800_s0 | imgsz 800 | H3 | 0.5392 | 0.7193 | 15.1 | có ích |
| img800_s1 | imgsz 800 (seed 1) | H3 | 0.5385 | 0.7010 | 16.5 | có ích |
| img800_s2 | imgsz 800 (seed 2) | H3 | 0.5426 | 0.7140 | 17.6 | có ích |
| y26s_s0 | model yolo26s thay vì yolo26n | H4 | 0.5761 | 0.7463 | 13.4 | **tốt nhất** |
| y26s_s1 | yolo26s (seed 1) | H4 | 0.5728 | 0.7376 | 13.6 | tốt nhất |
| y26s_s2 | yolo26s (seed 2) | H4 | 0.5736 | 0.7411 | 13.5 | tốt nhất |
| y26s-lc25_s0 | yolo26s, chỉ 25% train (150 ảnh) | learning curve | 0.4820 | 0.6460 | 6.5 | bonus |
| y26s-lc50_s0 | yolo26s, chỉ 50% train (300 ảnh) | learning curve | 0.5380 | 0.6990 | 9.2 | bonus |

**Vì sao có tác dụng hoặc không:**
- **wsd thất bại.** Đường cong cho thấy với WSD, mAP đi ngang ở LR 0.002 suốt 25 epoch. Toàn bộ phần tăng chỉ đến trong 5 epoch giảm LR cuối (+0.031 trong 7 epoch cuối), và về đích đúng bằng baseline. Như vậy vấn đề không nằm ở hình dạng lịch LR. Với cùng 30 epoch, tổng "lượng học" của hai lịch gần như nhau. H2 bị bác bỏ ở ngân sách này.
- **ep60 khẳng định H1.** mAP tăng đến khoảng epoch 50 rồi phẳng ("looks converged"). Tuy vậy, mức +0.016 tốn thêm khoảng 16 phút GPU, và chỉ có 1 seed nên chưa đủ để kết luận.
- **img800 khẳng định H3.** Recall tăng ở cả 3 seed. no_goggle tăng AP50-95 từ 0.077 lên 0.108 và recall từ 0.14 lên 0.29; gloves/boots tăng khoảng 0.04. Đổi lại, thời gian train tăng khoảng 1,4 lần và suy luận chậm hơn (số pixel ×1,56).
- **y26s khẳng định H4.**
  - Train box loss ở epoch 30 là 0.98, so với 1.15 của base, và val loss cũng thấp hơn. Như vậy model lớn khớp dữ liệu tốt hơn mà chưa overfit.
  - Mọi lớp đều tăng. no_goggle tăng từ 0.077 lên 0.161 (recall 0.37), no_helmet từ 0.345 lên 0.410, no_gloves từ 0.394 lên 0.470.
  - Thời gian train tương đương base trên GPU này. Chi phí nằm ở suy luận: khoảng 9,5M so với 2,4M tham số (xem bonus export ở mục 8).
- **Run lỗi `runs/_loi_oom_y26s_s0`:** lần chạy y26s đầu tiên bị `torch.OutOfMemoryError` ở epoch 2 vì GPU bị tiến trình khác chiếm khoảng 6,5 GB. Run này được giữ lại làm bằng chứng và **không dùng** trong bất kỳ so sánh nào. Nó được chạy lại với `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, cùng batch 16, nên không có yếu tố gây nhiễu.

## 5. So sánh công bằng

Ghép cặp theo seed 0/1/2: cùng thứ tự dữ liệu và cùng khởi tạo head. Output của `tools/compare.py` được lưu trong `runs/compare_*.json`.

```
$ python tools/compare.py --a "runs/base_s*" --b "runs/y26s_s*" --metric map50_95
  seed 0:  A 0.5138  B 0.5761  B-A +0.0623
  seed 1:  A 0.5128  B 0.5728  B-A +0.0600
  seed 2:  A 0.5103  B 0.5736  B-A +0.0634
mean B-A +0.0619   [min, max] of 3 paired differences [+0.0600, +0.0634]   sign-flip p = 0.250 (smallest possible with n=3: 0.250)

$ python tools/compare.py --a "runs/base_s*" --b "runs/y26s_s*" --metric recall
  seed 0:  A 0.6727  B 0.7463  B-A +0.0735
  seed 1:  A 0.6886  B 0.7376  B-A +0.0490
  seed 2:  A 0.6748  B 0.7411  B-A +0.0663
mean B-A +0.0630   [min, max] of 3 paired differences [+0.0490, +0.0735]

$ python tools/compare.py --a "runs/base_s*" --b "runs/img800_s*" --metric map50_95
mean B-A +0.0278   [min, max] [+0.0254, +0.0324]      (recall: mean +0.0327, [+0.0124, +0.0466])

$ python tools/compare.py --a "runs/img800_s*" --b "runs/y26s_s*" --metric map50_95
mean B-A +0.0341   [min, max] [+0.0310, +0.0369]      (recall: mean +0.0302, [+0.0270, +0.0367])
```

![mAP50-95 val theo run](runs/val_bars.png)

**Đọc kết quả:**
- Khoảng min–max của y26s so với base **không cắt 0** ở cả hai metric. Mức chênh (+0.06) lớn gấp khoảng 15–20 lần độ dao động giữa các seed của baseline (0.510–0.514).
- Recall cũng tăng ở mọi cặp, nên mAP không được đổi lấy bằng cách hy sinh recall.
- y26s cũng hơn img800 ở mọi cặp.
- Với 3 seed, p nhỏ nhất có thể đạt là 0.25. Vì vậy đây là bằng chứng **về chiều và độ lớn** trên val 200 ảnh của một nguồn dữ liệu, chưa phải "chứng minh".
- wsd và ep60 chỉ có 1 seed, nên chưa đủ bằng chứng để nói chúng tốt hay xấu. Việc wsd ≈ base **không có nghĩa là bằng nhau**.

Cấu hình được chốt theo val. Run dùng cho triển khai và test là **y26s_s0**, vì có mAP val cao nhất trong 3 seed. Run này được chọn trên val, không nhìn test.

Baseline: base
Cấu hình chốt: y26s

## 6. Ngưỡng

![Precision/recall theo ngưỡng trên val (y26s_s0)](runs/y26s_s0/threshold.png)

**Quy tắc:** chọn ngưỡng cao nhất mà vẫn đạt **recall ≥ 0.80 trên val** (`tools/calibrate.py runs/y26s_s0 --rule recall --target 0.8`). Lý do là với giám sát an toàn, bỏ sót vi phạm đắt hơn báo nhầm (mục 1).

| Quy tắc (trên val) | Ngưỡng | Precision | Recall |
|---|---:|---:|---:|
| F1 tốt nhất | 0.36 | 0.89 | 0.74 |
| recall ≥ 0.75 | 0.32 | 0.86 | 0.75 |
| **recall ≥ 0.80 (chốt)** | **0.150** | **0.748** | **0.800** |
| mặc định thư viện | 0.25 | 0.823 | 0.769 |

Ngưỡng **0.15** đổi khoảng 7 điểm precision lấy 3 điểm recall so với mặc định 0.25. Nói cách khác, cứ khoảng 4 cảnh báo thì có 1 cảnh báo sai, và giám sát viên nhìn lại rất nhanh. Người dùng ở mục 1 nên dùng 0.15. Nếu họ phàn nàn bị báo nhầm nhiều, có thể lên 0.25. Ngưỡng được lưu ở `runs/y26s_s0/threshold.json` (`chosen.conf = 0.1502`).

## 7. Test (một lần)

Model và ngưỡng đã được chốt trên val trước khi chạm test. Test chỉ chạy **1 lần**: `runs/TEST_LOG.txt` có đúng một dòng `y26s_s0 threshold=0.1502`. Lệnh:
`python tools/evaluate.py runs/y26s_s0 --data data/ppe/data.yaml --split test --final --workers 0`

| y26s_s0 | mAP50-95 | mAP50 | Precision @0.15 | Recall @0.15 |
|---|---:|---:|---:|---:|
| val (200 ảnh) | 0.5761 | 0.8035 | 0.748 | 0.800 |
| **test (199 ảnh, 3.016 hộp)** | **0.5712** | **0.7990** | **0.724** | **0.794** |

Test chỉ thấp hơn val khoảng 0.005 mAP50-95, và recall vẫn gần mức 0.80. Chênh nhỏ như vậy là hợp lý vì hai lý do:
- Test được chia theo nhóm nguồn nên không rò rỉ.
- Val chỉ được dùng để chọn trong số 5 cấu hình và 1 ngưỡng, nên mức "lạc quan do chọn trên val" là nhỏ.

Không có thay đổi nào được thực hiện sau khi xem test.

## 8. Hạn chế và bước tiếp

**Hạn chế:**
- Chỉ có 3 seed (p nhỏ nhất 0.25). wsd và ep60 chỉ có 1 seed.
- Val chỉ có 200 ảnh của một nguồn, và đã bị dùng để chọn nhiều lần (cấu hình, seed, ngưỡng).
- no_goggle vẫn rất yếu (AP 0.16, 67 hộp val), nên recall 0.80 là trung bình các lớp, che đi lớp yếu nhất.
- Chưa thử tổ hợp y26s + img800 + 60 epoch.
- GPU dùng chung nên số phút chỉ mang tính tương đối.

**Bonus đã làm:**
- **3 seed** cho base, img800 và y26s.
- **Tune có ngân sách:** sàng lọc 4 kỹ thuật với seed 0, rồi xác nhận 2 kỹ thuật bằng 3 seed.
- **Learning curve** của yolo26s, seed 0:

  | Số ảnh train | mAP50-95 val |
  |---:|---:|
  | 150 | 0.482 |
  | 300 | 0.538 |
  | 601 | 0.576 |

  ![Learning curve yolo26s](figures/learning_curve.png)

  Mỗi lần gấp đôi dữ liệu còn tăng khoảng +0.04 đến +0.06 và chưa bão hoà, nên thêm ảnh có nhãn vẫn đáng giá.
- **Export và đo tốc độ** (`tools_extra/export_bench.py`, đo trên val, batch 1, lưu ở `runs/y26s_s0/eval_val_export.json`):

  | Biến thể | Thiết bị | mAP50-95 | Recall | ms/ảnh (suy luận) | MB |
  |---|---|---:|---:|---:|---:|
  | PyTorch FP32 | A30 GPU | 0.5765 | 0.744 | 12.1 | 19.4 |
  | PyTorch FP32 | CPU | 0.5765 | 0.744 | 96.9 | 19.4 |
  | ONNX FP32 (onnxruntime) | CPU | 0.5778 | 0.747 | 107.1 | 36.4 |
  | **OpenVINO INT8** (NNCF, hiệu chỉnh bằng ảnh val) | CPU | **0.5702** | **0.738** | **27.1** | **10.0** |

  INT8 nhanh hơn PyTorch CPU khoảng 3,6 lần và nhẹ hơn 2 lần, đổi lại mAP chỉ giảm 0.006 và recall giảm 0.006. Với camera công trường chạy CPU, đây là lựa chọn hợp lý; trước khi triển khai cần kiểm lại recall của lớp no_goggle sau INT8. Recall trong bảng tính ở ngưỡng F1 của Ultralytics, nên khác cột recall @0.15. ONNX CPU không nhanh hơn PyTorch CPU trên máy này. CPU dùng chung nên số ms chỉ mang tính tương đối.

**Nếu có thêm 500 ảnh có nhãn:** learning curve cho thấy dữ liệu vẫn là đòn bẩy lớn nhất. Tôi sẽ ưu tiên ảnh có người **không đeo kính hoặc mũ**, chụp gần và nhìn nghiêng, để kéo các lớp no_goggle và no_helmet.

**Nếu có thêm 20 giờ GPU:**
1. Chạy 5 seed trở lên cho y26s và cho tổ hợp y26s + img800 + 60 epoch, để có CI bootstrap.
2. Thử yolo26m.
3. Thử loss có trọng số theo lớp hoặc oversampling cho các lớp no_*.
4. Chọn ngưỡng riêng cho từng lớp trên val.

## 9. Cách chạy lại

Môi trường: Python 3.13.5, torch 2.15.0+cu132, ultralytics 8.4.226, NVIDIA A30 (24 GB, dùng chung). Mọi run dùng `workers=0` vì `/dev/shm` chỉ có 64 MB; nếu máy có `/dev/shm` lớn thì có thể bỏ. Mã tự viết nằm trong `tools_extra/`. `tools/evaluate.py` chỉ được thêm cờ `--workers`.

```bash
pip install -r requirements.txt
# 1. Dữ liệu: tải construction-ppe, gom ảnh gần trùng thành nhóm, chia theo nhóm, kiểm rò rỉ
python tools/prepare_data.py --source construction-ppe
python tools_extra/group_split.py data/construction-ppe data_src/ppe_grouped
python tools/prepare_data.py --source data_src/ppe_grouped --name ppe --group "^(g\d+)_"
python tools_extra/check_leak.py data/ppe            # 0 trùng SHA, 0 gần trùng khác tập

# 2. Baseline + kỹ thuật (run.sh = train.py + lưu training.log + evaluate.py trên val)
#    cấu hình chung: yolo26n, 30 epoch, imgsz 640, batch 16, AdamW lr0=0.002, workers=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PREVIEW=1 bash tools_extra/run.sh base_s0 seed=0
FLAGS="--schedule wsd --decay 0.2" bash tools_extra/run.sh wsd_s0 seed=0
EPOCHS=60 bash tools_extra/run.sh ep60_s0 seed=0
for s in 0 1 2; do
  [ $s = 0 ] || bash tools_extra/run.sh base_s$s seed=$s
  bash tools_extra/run.sh img800_s$s seed=$s imgsz=800
  bash tools_extra/run.sh y26s_s$s seed=$s model=yolo26s.pt
done

# 3. Chẩn đoán, so sánh
python tools/plots.py runs/base_s0 runs/wsd_s0 runs/img800_s0 runs/ep60_s0 runs/y26s_s0 --out runs/n20_curves.png
python tools/plots.py runs/base_s* runs/wsd_s0 runs/ep60_s0 runs/img800_s* runs/y26s_s? --bars --out runs/val_bars.png
python tools_extra/per_class.py runs/base_s0          # tương tự cho img800_s0, y26s_s0
for b in img800 y26s; do for m in map50_95 recall; do
  python tools/compare.py --a "runs/base_s*" --b "runs/${b}_s*" --metric $m; done; done
python tools/compare.py --a "runs/img800_s*" --b "runs/y26s_s*" --metric map50_95

# 4. Ngưỡng trên val, rồi test MỘT lần
python tools/calibrate.py runs/y26s_s0 --rule recall --target 0.8
python tools/evaluate.py runs/y26s_s0 --data data/ppe/data.yaml --split test --final --workers 0

# 5. Bonus: learning curve + export
python tools_extra/subset.py data/ppe/data.yaml 0.25 data/ppe/lc25.yaml
python tools_extra/subset.py data/ppe/data.yaml 0.50 data/ppe/lc50.yaml
DATA=data/ppe/lc25.yaml bash tools_extra/run.sh y26s-lc25_s0 seed=0 model=yolo26s.pt
DATA=data/ppe/lc50.yaml bash tools_extra/run.sh y26s-lc50_s0 seed=0 model=yolo26s.pt
pip install onnx onnxruntime onnxslim openvino nncf
python tools_extra/export_bench.py runs/y26s_s0
```
