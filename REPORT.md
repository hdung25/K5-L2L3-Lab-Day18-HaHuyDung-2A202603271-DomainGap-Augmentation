# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603271
Link fork GitHub: https://github.com/hdung25/K5-L2L3-Lab-Day18-HaHuyDung-2A202603271-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Laptop cá nhân, GPU NVIDIA GeForce RTX 3050 Laptop 4 GB (CUDA, torch 2.11 + ultralytics 8.4.214, Python 3.11). Mỗi lượt 400 bước ở 480 px mất khoảng 3 phút, lượt 1200 bước ở 640 px mất khoảng 7–8 phút.

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả lệnh `labels` sau khi rà từng ảnh (phóng to và tăng tương phản những vùng tối hoặc vật nhỏ):

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test (24 ảnh, `test_real`) | 110 | 27 | 125 | 5 | 7 | 13 |
| train (30 ảnh, `real_train`) | 140 | 14 | 146 | 0 | 8 | 31 |

Tôi gặp bốn kiểu lỗi chính của YOLO26x. Thứ nhất, lỗi nhiều nhất là model gán `car` cho **nắp capo của chính xe quay** ở đáy ảnh (box rộng khoảng y = 266–300): 28 box loại này ở tập train (ví dụ `r047`, `r054`, `r061`, `r064`, `r068`) và 2 box ở tập test (`r019`, `r030`). Nếu giữ lại, model sẽ học rằng mép dưới ảnh luôn là ô tô. Thứ hai, model gán `person` cho **người đang đạp xe**, trái quy tắc lớp, nên tôi xóa ở `r011` (hai người đạp xe trên vỉa hè), `r014`, `r018`, `r025`, `r029`, `r031`, `r033`, `r034`. Thứ ba là **gán thừa vật không phải xe**: biển báo xanh ở `r031`, box trùng lặp nằm trong box khác ở `r028`, bụi cây tối màu ở `r077`. Thứ tư là **bỏ sót**: người áo trắng đứng cạnh nhóm người ở `r011`, người đi bộ trong bóng tối ở `r015` và `r027`, xe tối màu trong bãi đỗ ở `r012`, xe tải thùng sau bụi cây ở `r053`, SUV đỗ bên phải ở `r064`, và nhóm người đi bộ ở `r058` (thêm hai người, nới một box vốn chỉ bao phần chân lên thành cả người).

Trường hợp khó quyết định nhất là người đi bộ có **đầu đã bị làm mờ** (ô xám che mặt) ở `r024`, `r025`, `r026`. Nhãn gán sẵn cắt box ngay dưới ô xám. Tôi chọn nới box lên trên để bao cả phần đầu, vì quy tắc yêu cầu box sát phần nhìn thấy của *người*, và đầu vẫn là một phần của người dù đã bị làm mờ. Một trường hợp khó khác là chiếc xe điện kiểu xe golf, khung hở ở `r063`. Nó không thuộc danh sách ô tô con, SUV, bán tải, van hay xe tải, nên tôi xóa. Người dắt xe đạp nhưng đang đứng ở `r012` thì tôi vẫn giữ là `person`, vì người đó không ngồi trên xe.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 70.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 46.4 | 63.9 | 28.9 | 92.3 |
| synth_only | 26.7 | 41.0 | 12.4 | 97.0 |

Model `synth_only` gần như hoàn hảo trên ảnh mô phỏng (97.0) nhưng chỉ đạt 26.7 trên ảnh thật, gap 70.3 điểm. Ở ngưỡng 0,25 nó chỉ tìm được 31/110 car và 4/27 person, dù precision vẫn cao (79.5): model ít đoán sai, nhưng không nhận ra phần lớn vật trong ảnh thật. Trong `synth_only_misses.jpg`, ở `r011` chiếc xe tải thùng màu trắng ở giữa đường bị bỏ sót (khung đỏ). Simulator không có loại xe này, chỉ có xe buýt CARLA không gán nhãn và ô tô con, nên model chưa từng thấy một "car" có dạng khối hộp cao. Ở `r015`, cả bốn người đứng thành nhóm trên vỉa hè tối và hai chiếc xe trắng đỗ sát mép phải đều bị bỏ sót. Ở `r028` và `r032`, các xe nhỏ ở xa trong bãi đỗ cũng bị bỏ sót.

Khác biệt rõ nhất giữa hai domain nằm ở **mật độ và kích thước vật thể**. Tôi đo trên nhãn: ảnh thật có trung bình khoảng 4,6 car mỗi ảnh, car cao trung vị chỉ khoảng 19 px, person khoảng 31–40 px. Ảnh synth có dưới 1 car mỗi ảnh (217/448 ảnh không có car), còn person cao trung vị 70 px và thường đứng một mình trước một xe buýt lớn. Ngoài ra ảnh synth có màu phẳng, sạch, không có lóa kính chắn gió và capo xe. Một nửa (224 ảnh) là cảnh đêm hoặc sương, trong khi 24 ảnh test thật đều chụp ban ngày. Một chi tiết đáng chú ý là `real_only` vẫn đạt 92.3 trên ảnh synth nhờ trọng số COCO đã có sẵn: chuyển từ thật sang mô phỏng dễ hơn nhiều so với chiều ngược lại.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tôi giữ nguyên seed 0 và mỗi lượt chỉ đổi một yếu tố so với lượt trước. Mọi số dưới đây là AP50 trên 24 ảnh `test_real`.

| # | Lượt | Đổi gì so với lượt trước | AP50 thật | car | person | Quyết định |
|---|---|---|---:|---:|---:|---|
| 1 | mix200 | real_only + 200 synth ngẫu nhiên | 49.6 | 66.0 | 33.2 | Có ích (+3.2), thử ít synth hơn |
| 2 | mix100 | synth 200 → 100 | 48.3 | 66.1 | 30.5 | Tương đương, giữ 100 cho nhanh, lọc thêm |
| 3 | mix100_day | lọc `night: 0` (100 ảnh ban ngày) | 50.3 | 62.4 | 38.3 | Tốt nhất đến lúc này, làm nền |
| 4 | mix100_day_flip | + `fliplr` 0.5 | 48.2 | 65.7 | 30.6 | Không tách được khỏi nhiễu |
| 5 | mix100_day_simple | + HSV, translate 0.1, scale 0.5 | 53.8 | 67.4 | 40.1 | Giữ augmentation đơn giản |
| 6 | mix100_day_mosaic | + mosaic 1.0 (nâng cao) | 50.2 | 68.3 | 32.1 | Bỏ mosaic |
| 7 | mix100_day_style | + offline `style: hist` cho synth (nâng cao) | 54.3 | 68.3 | 40.3 | Giữ |
| 8 | style_paste | + `paste_car` 4, `paste_person` 2 | 50.0 | 65.0 | 35.1 | Bỏ dán vật thể |
| 9 | style_real3 | lượt 7 với `real: 3` | 54.8 | 68.6 | 40.9 | Giữ |
| 10 | style_real3_long | iterations 400 → 1200 | 53.1 | 70.3 | 35.9 | Car tăng, person giảm, thử thêm 640 |
| 11 | style_real3_long640 | imgsz 480 → 640 | **62.5** | **79.2** | 45.9 | **Cấu hình chọn** |
| 12 | final_freeze0 | freeze 10 → 0 | 59.2 | 69.8 | 48.6 | Không tốt hơn, giữ freeze 10 |
| 13 | ablation_real640 | lượt 11 bỏ toàn bộ synth | 61.0 | 73.1 | 49.0 | Đối chứng |
| 14 | best_seed1 | lượt 11 với `--seed 1` | 58.7 | 75.0 | 42.4 | Đo dao động |

**Chọn lọc và trộn synthetic.** Lượt 1 thêm 200 ảnh synth chọn ngẫu nhiên và nâng AP50 từ 46.4 lên 49.6, chủ yếu nhờ person (28.9 → 33.2). Điều này hợp lý vì tập train thật chỉ có 14 box person. Lượt 2 giảm còn 100 ảnh (thử hai số lượng khác nhau) và cho kết quả tương đương (48.3), nên tôi giữ 100 để ảnh thật chiếm tỉ trọng lớn hơn. Ở lượt 3, tôi lọc bằng `synth.night = 0`, vì cả 24 ảnh test thật đều chụp ban ngày. Trong dữ liệu, ảnh sương mù chỉ xuất hiện ở cảnh đêm, nên bộ lọc này loại luôn cả sương. Bộ lọc cho person tăng lên 38.3 và AP50 lên 50.3. Tôi kiểm `datasets/mix100_day/train.txt`: 30 ảnh thật đứng đầu, tiếp theo là 100 ảnh lấy từ 224 ảnh ban ngày (cả `m*`, `train-s-*`, `val-s-*`). Tôi không lọc `min_car`, vì 116 ảnh ban ngày có car vẫn quá ít so với 100 ảnh cần lấy mà còn đa dạng person.

**Augmentation đơn giản.** Lượt 4 chỉ bật lật ngang và AP50 giảm 2.1, nhưng mức giảm này nằm trong khoảng dao động do seed (xem lượt 14), nên tôi chưa kết luận lật ngang có hại. Lượt 5 thêm HSV, dịch và thu phóng, đưa AP50 lên 53.8. Trong `mix100_day_simple_batch.jpg`, ảnh bị thu nhỏ hoặc phóng to và dịch vị trí, box vẫn bám đúng người và xe. Thu phóng tạo ra person synth nhỏ hơn, gần với cỡ person thật. Đây là lượt "chỉ dùng augmentation đơn giản" mà bài yêu cầu.

**Augmentation nâng cao.** Mosaic (lượt 6) làm person tụt còn 32.1. Trong `mix100_day_mosaic_batch.jpg`, ảnh thật như `r059` bị thu nhỏ trong ô ghép, các xe vốn cao chừng 15–20 px còn khoảng 8–10 px, và một số ô ghép lặp lại cùng một ảnh synth. Với ảnh test thật mà vật đã rất nhỏ, mosaic kết hợp scale đẩy dữ liệu train ra xa phân bố cỡ vật của tập test. Đổi phong cách bằng histogram matching (lượt 7, 100 bản sao synth) nhích lên 54.3. Trong `mix100_day_style_augmented.jpg`, ảnh synth sau biến đổi tối hơn và tương phản mạnh hơn, giống ảnh chụp thật ngược sáng; vị trí vật không đổi nên box giữ nguyên. Tuy vậy, trời và xe buýt trắng có nhiễu hạt và bị cháy sáng. Dán vật thể (lượt 8) giảm còn 50.0 và precision tụt còn 66.4. Trong `style_paste_augmented.jpg`, xe dán vào nằm đè lên xe buýt, lơ lửng sai phối cảnh và to hơn xe thật ở cùng độ sâu. Model học từ các mẫu phi thực tế này nên đoán sai nhiều hơn, vì vậy tôi bỏ phép này.

**Cấu hình train.** Lặp ảnh thật ba lần (lượt 9) vì trước đó ảnh thật chỉ chiếm 13% số lượt ảnh; kết quả nhích lên 54.8 và recall tăng từ 53.3 lên 58.4. Tăng lên 1200 bước ở 480 px (lượt 10) làm car tăng (70.3) nhưng person giảm, nên tôi giả thuyết rằng điểm nghẽn là độ phân giải chứ không phải số bước. Lượt 11 tăng imgsz lên 640 và AP50 nhảy lên 62.5 (car 79.2), xác nhận giả thuyết: car cao khoảng 19 px chỉ chiếm 2–3 ô trên lưới stride 8 ở 480 px. Mở băng toàn bộ backbone (lượt 12) không giúp ích (59.2): với khoảng 290 ảnh, train cả backbone dễ quên đặc trưng COCO.

**Đối chứng.** Lượt 13 giữ nguyên lượt 11 nhưng bỏ toàn bộ synth và đạt 61.0, chỉ thấp hơn 1.5 điểm. Lượt 14 chạy lại đúng cấu hình lượt 11 với seed 1 và cho 58.7, tức hai lần chạy cùng cấu hình lệch nhau 3.8 điểm. Vì vậy phần cải thiện chính đến từ cấu hình train (640 px, nhiều bước, lặp ảnh thật, augmentation đơn giản). Riêng synth đóng góp chủ yếu ở **precision**: lượt 11 có 12 car FP và 13 person FP, so với 18 và 21 ở bản không synth, trong khi số car tìm đúng như nhau (76/110). Bù lại, bản không synth tìm được nhiều person hơn (16 so với 14).

Tôi không sửa `scripts/augment.py` và chỉ dùng các phép có sẵn.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 46.4 | 63.9 | 28.9 | 51.8 | 70.3 | 92.3 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 26.7 | 41.0 | 12.4 | 25.5 | 79.5 | 97.0 |
| style_real3_long640 | 90+100+100 | 1200 | 640 | 10 | 62.5 | 79.2 | 45.9 | 65.7 | 78.3 | 99.8 |
| ablation_real640 | 90+0+0 | 1200 | 640 | 10 | 61.0 | 73.1 | 49.0 | 67.2 | 70.2 | 94.6 |
| final_freeze0 | 90+100+100 | 1200 | 640 | 0 | 59.2 | 69.8 | 48.6 | 61.3 | 80.8 | 99.8 |
| best_seed1 | 90+100+100 | 1200 | 640 | 10 | 58.7 | 75.0 | 42.4 | 63.5 | 74.4 | 97.9 |
| style_real3 | 90+100+100 | 400 | 480 | 10 | 54.8 | 68.6 | 40.9 | 58.4 | 72.1 | 100.0 |
| mix100_day_style | 30+100+100 | 400 | 480 | 10 | 54.3 | 68.3 | 40.3 | 53.3 | 76.0 | 99.8 |
| mix100_day_simple | 30+100+0 | 400 | 480 | 10 | 53.8 | 67.4 | 40.1 | 52.6 | 74.2 | 100.0 |
| style_real3_long | 90+100+100 | 1200 | 480 | 10 | 53.1 | 70.3 | 35.9 | 56.9 | 75.0 | 100.0 |
| mix100_day | 30+100+0 | 400 | 480 | 10 | 50.3 | 62.4 | 38.3 | 51.1 | 72.2 | 100.0 |
| mix100_day_mosaic | 30+100+0 | 400 | 480 | 10 | 50.2 | 68.3 | 32.1 | 53.3 | 74.5 | 100.0 |
| style_paste | 30+100+100 | 400 | 480 | 10 | 50.0 | 65.0 | 35.1 | 51.8 | 66.4 | 100.0 |
| mix200 | 30+200+0 | 400 | 480 | 10 | 49.6 | 66.0 | 33.2 | 51.8 | 71.7 | 99.8 |
| mix100 | 30+100+0 | 400 | 480 | 10 | 48.3 | 66.1 | 30.5 | 52.6 | 75.8 | 98.0 |
| mix100_day_flip | 30+100+0 | 400 | 480 | 10 | 48.2 | 65.7 | 30.6 | 51.1 | 70.7 | 99.8 |

Cấu hình đã chọn: **style_real3_long640** (seed 0). Cấu hình gồm 30 ảnh thật lặp 3 lần, 100 ảnh synth ban ngày (`night: 0`) cộng 100 bản sao synth đổi màu bằng histogram matching theo ảnh train thật, augmentation đơn giản lúc train (fliplr 0.5, HSV, translate 0.1, scale 0.5), 1200 bước, imgsz 640, freeze 10. Cấu hình này đạt AP50 thật **62.5**, cao hơn `real_only` (46.4) **+16.1 điểm**, gồm car +15.3 và person +17.0. Recall tăng từ 51.8 lên 65.7 và precision từ 70.3 lên 78.3, nghĩa là model tìm được nhiều vật hơn mà không phải đánh đổi bằng nhiều dự đoán sai hơn. Domain gap trên ảnh synth gần như biến mất (99.8). Tôi chọn cấu hình này theo đúng tiêu chí AP50 cao nhất trên 24 ảnh `test_real`.

Kết luận có bằng chứng: (1) gap giữa simulator và ảnh thật rất lớn (70.3 điểm), nên synth không thể thay ảnh thật; (2) trộn một lượng synth vừa phải, đã lọc theo điều kiện giống tập đích (ban ngày), giúp person khi ảnh thật có ít người (+9.4 ở lượt 3); (3) các phép thay đổi cỡ vật theo hướng có hại cho vật nhỏ (mosaic, dán vật sai phối cảnh) làm kết quả xấu đi; (4) yếu tố mạnh nhất là độ phân giải đầu vào 640, vì vật trong ảnh thật rất nhỏ.

Giới hạn của bằng chứng: tập so sánh chỉ có 24 ảnh với 27 person, nên một person tìm đúng hay sai đã làm AP50 person đổi khoảng 3–4 điểm. Cùng một cấu hình chạy hai seed cho 62.5 và 58.7, nên mọi chênh lệch dưới khoảng 4 điểm (lật ngang, style hist, `real: 3`, và cả 1.5 điểm giữa có synth và không synth ở 640 px) đều không phân biệt được với nhiễu. Ngoài ra, tôi so 14 lượt rồi chọn cấu hình cao nhất trên **cùng** 24 ảnh này, nên con số 62.5 bị thiên lệch lạc quan do chọn lọc. Trung bình hai seed của cấu hình chọn là khoảng 60.6, tức khoảng +14 so với `real_only`, và kết quả trên tập chấm riêng của Coach nhiều khả năng sẽ gần mức này hơn. Để kết luận chắc chắn cần chạy nhiều seed cho mỗi cấu hình hoặc có một tập kiểm tra độc lập, không dùng để chọn cấu hình.

---

Công cụ đã dùng: Claude Code (model Claude Opus 5.5 của Anthropic) hỗ trợ đọc mã lab, rà nhãn (phóng to từng vùng ảnh để quyết định giữ, chỉnh, thêm, xóa box rồi ghi XML theo định dạng CVAT 1.1), viết cấu hình thử nghiệm, chạy train trên GPU máy cá nhân và soạn báo cáo này.
