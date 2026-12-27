# aligndet-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) **căn chỉnh
hình học thích ứng theo thang cho phát hiện vật thể IoU cao: vì sao một
đường hồi quy dùng chung cho mọi thang thua ở ngưỡng IoU 0,75, expert
theo thang thắng ở đâu, và chính nó gãy ở đâu (routing sai, cân bằng
tải, sàn lỗi cascade)** — lấy cảm hứng từ paper *AlignDet: Adaptive
Geometric Alignment for High-IoU Object Detection* (Yihao Yang,
Shuxiao Li, arXiv:2612.39426, nộp 23/12/2026,
https://arxiv.org/abs/2612.39426).

> **Phạm vi trung thực:** lab này chỉ đọc abstract của paper. Nó
> **không** tái lập Cascade R-CNN/APAN/CERHead, COCO val2017 (baseline
> 38,2% AP, 41,4% AP75 → AlignDet 43,6% AP, 48,1% AP75, +11,3 APL),
> PASCAL VOC mAP 77,5% → 80,5%, hay DIOR AP50 77,8% → 82,3% của tác
> giả. Hai nút thắt abstract nêu — lệch đặc trưng xuyên thang ở neck
> và cascade head không nhạy thang — được lab kiểm tra định tính bằng
> một quần thể tự hình thức hoá, mọi tham số ghi rõ trong code.

## Mô hình

- Vật thể vuông cạnh `s ∈ {2, 4, 8, 16, 32}`, trọng số quần thể
  1/10, 1/5, 3/10, 1/4, 3/20. IoU exact cho hộp dự đoán lệch tâm,
  co giãn, méo tỉ lệ khung; chỉ số pass50/pass75 (tỉ lệ khối lượng
  đạt IoU ≥ 1/2, ≥ 3/4), mean IoU, trung bình qua 10 ngưỡng COCO
  0,50:0,05:0,95, và AP thật theo thứ hạng điểm (10 GT).
- **Lỗi tuyệt đối vs tương đối:** head dùng chung cho lỗi tâm `e`
  cố định theo pixel; expert theo thang cho lỗi tỉ lệ `e = s/16`
  hay `s/8`. **Lượng tử hoá lưới** (stride neck / bước hồi quy):
  tâm bị snap vào lưới bước `g`, census pha đều trong một ô.
  **Cascade:** `e ← r·e + q` với sàn lỗi `q` tuyệt đối (dùng chung)
  hay tỉ lệ (expert). **Phân bổ ngân sách** tinh chỉnh cho từng
  thang bằng DP exact đối chiếu brute-force 4^5 và greedy thiển cận.
  **Routing expert** đúng với xác suất `p`, sai thì lỗi gấp 4;
  **cân bằng tải** expert theo phân phối thang tự nhiên; census lỗi
  kết hợp 81 tổ hợp lệch/co giãn/méo khung.

## Phát hiện chính (exact)

- **Lỗi tuyệt đối giết vật nhỏ, lỗi tương đối thì không.** Lệch tâm
  `e=1` cả hai trục: IoU = 1/7 (s=2), 9/23 (s=4), 49/79 (s=8),
  225/287 (s=16), 961/1087 (s=32) — cùng một pixel lỗi trải từ
  vô dụng tới gần hoàn hảo. Quần thể: pass50 7/10, pass75 2/5.
  Lỗi tương đối `e=s/16` cho IoU 225/287 ở **mọi** thang: pass75 = 1.
  Nhưng `e=s/8` cho IoU 49/79 mọi thang: pass50 = 1, **pass75 = 0** —
  thích ứng theo thang mà độ chính xác tương đối không đủ thì chỉ
  dời vách đứng từ thang nhỏ sang toàn bộ quần thể.
- **Ngưỡng 0,75 đòi hỏi độ chính xác gấp ~2,5 lần ngưỡng 0,50.**
  Dung sai lệch tâm hai trục tối đa: 0,183·s cho IoU ≥ 1/2 so
  0,074·s cho IoU ≥ 3/4 (tìm kiếm lưới exact); một trục: s/3 so s/7.
  Co giãn tâm cố định: hệ số 9/8 cho IoU 64/81, 7/8 cho 49/64 —
  thu nhỏ hại hơn phóng to cùng tỉ lệ. Méo khung giữ diện tích:
  IoU = 1/(2t−1), t=7/6 chạm đúng 3/4, t=3/2 chạm đúng 1/2.
- **Lưới lượng tử hoá: thích ứng thô thua dùng chung mịn.** Bước
  dùng chung g=4: pass75 quần thể 33/80, vật s=2 pass50 = 0. g=1:
  pass75 7/8. Thích ứng g=s/4: pass75 3/4 ở mọi thang — **thua**
  g=1 dùng chung, vì vật lớn bị làm thô đi. g=s/8: pass75 = 1.
  Lai `g=min(1, s/8)` giữ mean IoU cao nhất (0,9113). Bài học:
  expert theo thang chỉ thắng khi bước của nó mịn hơn lưới chung
  ở thang nó phụ trách.
- **Sàn lỗi cascade quyết định thang nào sống được.** `e ← e/2 + q`,
  xuất phát e=s/2: sàn dùng chung q=1/2 (điểm cố định e=1) thì
  s ∈ {2,4,8} **không bao giờ** đạt IoU 3/4 dù thêm bao nhiêu
  stage; s=16 cần 6 stage, s=32 cần 4. Sàn expert q=s/32 (điểm cố
  định s/16): mọi thang đạt ở đúng 6 stage. Co nhanh r=1/4: 2
  stage. Co chậm r=3/4 dù sàn mịn q=s/64: 13 stage — tốc độ co
  quan trọng hơn sàn khi số stage bị giới hạn (cascade thật chỉ
  có ~3 stage).
- **Ngân sách tinh chỉnh tối ưu bỏ rơi vật nhỏ nhất.** Mức tinh
  chỉnh mua được theo thang (chi phí 0/1/3/6 → lỗi tuyệt đối
  1, 3/4, 1/2, 1/4), DP exact: ngân sách 3 mở khoá s=8
  (pass75 2/5 → 7/10), ngân sách 9 mở khoá s=4 (→ 9/10), và
  **không ngân sách nào** đưa s=2 qua 3/4 (lỗi 1/4 vẫn cho IoU
  49/79) — trần pass75 là 9/10. Greedy thiển cận theo lợi ích
  biên tức thời **không mua gì cả** ở mọi ngân sách: mọi bước
  đầu tiên đều có lợi ích pass75 bằng 0 vì phải mua hai bước mới
  qua ngưỡng. Phân bổ cho định vị IoU cao là bài toán ngưỡng,
  không phải bài toán biên.
- **Routing expert phải đúng hơn 70% mới thắng head chung — và
  ~94% mới thắng về mean IoU.** Expert đúng route cho e=s/16,
  sai route e=s/4 (IoU 9/23): pass75 của expert đúng bằng xác
  suất route đúng `p`. Head dùng chung cùng dung lượng (e=1/2
  mọi thang) có pass75 7/10, mean IoU 0,7604. Hoà vốn pass75 ở
  p=7/10, nhưng ở p=9/10 mean IoU expert 0,7447 vẫn thua head
  chung; hoà vốn mean IoU ở p ≈ 0,9399. Chấm expert bằng pass75
  và bằng mean IoU cho hai kết luận khác nhau về cùng một gating.
- **Cân bằng tải hoàn hảo tự nó gây route sai.** Tải tự nhiên của
  4 expert (bin 2–4, 8, 16, 32) là 3/10, 3/10, 1/4, 3/20; ép mọi
  expert về đúng 1/4 buộc tối thiểu **1/10** proposal bị route
  khỏi expert tự nhiên của nó (khoảng cách biến thiên toàn phần),
  đúng bằng phần tràn trên sức chứa 1/4. Expert sụp đổ hoàn toàn
  (mọi proposal một expert) cần dời 3/4. Mean-probability load
  balancing loss ngăn sụp đổ nhưng không xoá được 1/10 này khi
  phân phối thang lệch.
- **Tỉ lệ khung là thang ẩn.** Diện tích cố định 64, lệch (1,1):
  khung 1 cho IoU 49/79, khung 2 (16×4) 45/83, khung 4 (32×2)
  31/97, khung 8 (64×1) **0**. Cạnh ngắn quyết định, không phải
  diện tích: expert chỉ theo thang diện tích vẫn mù trước vật
  dài mảnh.
- **AP: tinh chỉnh IoU thắng thứ hạng điểm.** 10 detection xếp
  theo điểm, IoU 0,90 → 0,45: AP50 9/10, AP75 2/5, mean AP 9/20.
  Cộng 1/10 IoU mọi detection (tinh chỉnh): AP50 1, AP75 3/5,
  mean AP 16/25. Xáo trộn thứ hạng điểm kề nhau: AP50 không đổi,
  AP75 2/5 → 19/50, mean AP 0,4500 → 0,4421. Khoảng cách
  AP50–AP75 trong abstract (57,0% so 41,4%) là khoảng cách định
  vị, không phải khoảng cách xếp hạng.
- **Lỗi kết hợp cộng dồn qua ngưỡng.** Census 81 tổ hợp
  (lệch 0, s/16, s/8 mỗi trục × co giãn 7/8, 1, 9/8 × méo khung
  1, 7/6, 4/3): pass50 81/81 nhưng pass75 chỉ 18/81, mean IoU
  0,6715. Từng yếu tố riêng lẻ ở mức vừa đều qua 3/4
  (lệch s/16: 225/287; co giãn 9/8: 64/81; méo 7/6: đúng 3/4),
  kết hợp thì không.

## Chạy

```bash
python3 -m unittest discover -s tests   # 29 test
python3 benchmarks/run_benchmarks.py    # 10 bảng exact, <1 giây
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact rational (`Fraction`, stdlib-only) simulation of scale-adaptive
high-IoU box refinement, inspired by AlignDet (arXiv:2612.39426;
abstract only — no COCO/VOC/DIOR numbers reproduced). Absolute centre
error destroys small objects (e=1 gives IoU 1/7 at side 2 vs 961/1087
at side 32) while relative error is scale-invariant, but e=s/8 passes
IoU 0.50 everywhere and 0.75 nowhere. Coarse adaptive quantization
(g=s/4, pass75 3/4) loses to a fine shared grid (g=1, pass75 7/8).
A shared cascade error floor makes small scales unreachable at IoU
0.75 at any depth; an expert floor equalises stages across scales.
Optimal refinement-budget allocation (exact DP) unlocks middle scales
first and can never save the smallest, while myopic greedy buys
nothing. Expert routing must exceed 70% accuracy to beat a
capacity-matched shared head on pass75 and ~94% on mean IoU; perfect
load balancing itself forces 1/10 of proposals off their natural
expert under a skewed scale distribution.
