# Báo cáo Day 18

Mã số: 2A202603134
Link fork GitHub: https://github.com/Bangpham006/K5-L2L3-Lab-Day18-PhamCongBang-2A202603134-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân, NVIDIA GeForce RTX 3050 Ti Laptop GPU

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Khi chạy `python scripts/lab.py labels`, tập `test_real` có 106 `car` và 27 `person`, so với nhãn gán sẵn đã giữ nguyên 133, chỉnh 0, thêm 0 và xóa 10 box. Tập `real_train` có 135 `car` và 12 `person`, giữ nguyên 146, chỉnh 0, thêm 1 và xóa 31 box.

Lỗi gặp nhiều nhất của nhãn gán sẵn là nhận nhầm phần phản chiếu bảng điều khiển ở cạnh dưới ảnh thành `car`, rõ nhất ở `r019.jpg`, `r030.jpg`, `r045.jpg` và `r047.jpg`. Ngoài ra còn có lỗi gán người đang đi xe đạp thành `person` ở `r018.jpg` và `r031.jpg`, gán nhầm xe máy ở `r015.jpg` hoặc biển hiệu và thùng rác ở `r067.jpg`, `r077.jpg` thành `car`, cùng một trường hợp sót người đi bộ đứng sát người khác ở `r058.jpg`. Ca khó quyết định là các bóng nhỏ ở xa lẫn vào trụ cột bên đường như trong `r014.jpg` và `r027.jpg`, phải phóng to lên mới phân biệt được là vật cố định bên vỉa hè chứ không phải người đi bộ.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 65.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.0 | 61.1 | 36.8 | 86.9 |
| synth_only | 31.7 | 37.2 | 26.1 | 97.3 |

Mô hình `synth_only` đạt 97.3 trên ảnh mô phỏng nhưng chỉ còn 31.7 trên ảnh thật, chênh 65.6 điểm AP50. Xem `results/synth_only_misses.jpg`, ở ảnh `r028.jpg` mô hình bỏ sót hầu hết xe đỗ và người đi bộ, kể cả xe van trắng lớn ở góc phải. Ở `r015.jpg` mô hình bỏ sót xe bán tải và người đi bộ bên vỉa hè trái, còn ở `r011.jpg` bỏ sót xe tải thùng và nhóm người bên phải. Điểm khác biệt lớn giữa hai tập là ảnh thật có bóng đổ gắt, phản xạ kính xe và nhiều chi tiết nhỏ bị che khuất, trong khi ảnh mô phỏng CARLA có bề mặt mịn và phần lớn ảnh nằm ở điều kiện ban đêm, mưa hoặc sương mù.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Lượt đầu tiên `exp1_mix200` đặt giả thuyết trộn thêm 200 ảnh mô phỏng với `real` bằng 2 sẽ bổ sung mẫu `person` đang rất ít ở tập train thật. Kết quả AP50 thật tăng từ 49.0 lên 59.5, riêng `person` tăng từ 36.8 lên 52.9. Từ kết quả này, lượt `exp2_mix100_clear` thử lọc còn 100 ảnh mô phỏng ban ngày trời quang không mưa không sương để khớp bối cảnh `test_real` hơn, nhưng AP50 thật lại giảm xuống 51.5 vì thiếu số lượng và mất đa dạng ánh sáng tối.

Giữ lại mốc 200 ảnh mô phỏng không lọc, lượt `exp3_simple_aug` bật thêm các phép biến đổi đơn giản `fliplr`, `scale`, `hsv_s` và `hsv_v` với kỳ vọng tăng khả năng tổng quát hóa, nhưng ở 400 bước kết quả chỉ đạt 54.6 do mô hình chưa kịp hội tụ khi ảnh bị thu phóng. Lượt `exp4_adv_mosaic` bật thêm `mosaic` và `mixup` giúp AP50 tăng lại lên 58.6 và lớp `car` đạt 69.3. Lượt `exp5_offline_fda_paste` thử chuyển phong cách ảnh mô phỏng theo tập train thật bằng `fda` và dán thêm xe, người từ simulator, nhưng 400 bước trên 460 ảnh chỉ chạy được 7 epoch nên mới đạt 53.5.

Để giải quyết vấn đề hội tụ và thích nghi đặc trưng ảnh thật, lượt `exp6_unfreeze_iter1200_640` tăng `real` lên 4, dùng 250 ảnh mô phỏng kèm 250 ảnh `fda` và dán vật thể, mở khóa toàn bộ backbone với `freeze` bằng 0, nâng `imgsz` lên 640 và chạy 1200 bước. Kết quả đạt 61.8 AP50 thật, lớp `car` đạt 67.9, `person` đạt 55.7 và Precision lên 84.1. Kiểm tra `results/exp6_unfreeze_iter1200_640_augmented.jpg` và `results/exp6_unfreeze_iter1200_640_batch.jpg`, ảnh mô phỏng sau `fda` có tông màu đường và bầu trời gần ảnh thật hơn, vật thể dán có kích thước hợp lý và box bám sát người với xe. Trong `results/exp6_unfreeze_iter1200_640_misses.jpg` mô hình chỉ còn sót các xe bị che khuất nhiều ở `r028.jpg` và `r015.jpg`.

Ba lượt cuối thử tinh chỉnh thêm từ cấu hình tốt nhất. Lượt `exp7_real6_all_fda_paste_1600` tăng `real` lên 6, giảm `synth` xuống 120 và áp dụng `offline` lên toàn bộ ảnh, giúp `car` đạt 70.8 nhưng `person` tụt xuống 42.4 do lặp lại quá nhiều 12 nhãn người ít ỏi của tập thật. Lượt `exp8_synth350_fda_1600` tăng `synth` lên 350 làm tỉ lệ ảnh thật quá thấp khiến AP50 giảm còn 50.0. Lượt `exp9_hist_1600` đổi `fda` sang `hist` với 1600 bước nhưng chỉ đạt 57.5 do khớp histogram làm độ tương phản bị gắt hơn.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.0 | 61.1 | 36.8 | 51.9 | 74.2 | 86.9 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.7 | 37.2 | 26.1 | 24.8 | 76.7 | 97.3 |
| exp6_unfreeze_iter1200_640 | 120+250+250 | 1200 | 640 | 0 | 61.8 | 67.9 | 55.7 | 55.6 | 84.1 | 99.7 |
| exp1_mix200 | 60+200+0 | 400 | 480 | 10 | 59.5 | 66.1 | 52.9 | 54.9 | 75.3 | 100.0 |
| exp4_adv_mosaic | 60+200+0 | 400 | 480 | 10 | 58.6 | 69.3 | 48.0 | 53.4 | 77.2 | 99.8 |
| exp9_hist_1600 | 150+200+200 | 1600 | 640 | 0 | 57.5 | 68.8 | 46.3 | 54.1 | 81.8 | 97.8 |
| exp7_real6_all_fda_paste_1600 | 180+120+150 | 1600 | 640 | 0 | 56.6 | 70.8 | 42.4 | 54.9 | 80.2 | 99.2 |
| exp3_simple_aug | 60+200+0 | 400 | 480 | 10 | 54.6 | 66.9 | 42.3 | 54.1 | 75.8 | 100.0 |
| exp5_offline_fda_paste | 60+200+200 | 400 | 480 | 10 | 53.5 | 67.8 | 39.2 | 54.1 | 72.7 | 99.8 |
| exp2_mix100_clear | 60+100+0 | 400 | 480 | 10 | 51.5 | 66.2 | 36.8 | 54.9 | 77.7 | 100.0 |
| exp8_synth350_fda_1600 | 90+350+350 | 1600 | 640 | 0 | 50.0 | 66.6 | 33.4 | 52.6 | 78.7 | 99.2 |

Cấu hình được chọn là `exp6_unfreeze_iter1200_640`, đạt 61.8 AP50 thật và tăng 12.8 điểm AP50 so với `real_only`. Giới hạn của việc chọn cấu hình trên cùng 24 ảnh `test_real` là kích thước tập đánh giá nhỏ, đặc biệt lớp `person` chỉ có 27 nhãn, nên kết quả chọn lọc có thể bị bám theo đặc thù của 24 ảnh này và dao động khi đem chấm trên tập ảnh thật khác.
