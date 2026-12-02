# Đếm người ra vào cửa hàng qua cổng

## 1. Ý tưởng
Ứng dụng dùng camera nhìn từ trên cao để phát hiện người và hỗ trợ đếm lượt qua cổng cửa hàng. Video được theo dõi bằng ID; một người được tính khi tâm đối tượng cắt đoạn cổng đã chọn. Chỉ số sản phẩm mong muốn là MAE lượt vào/ra trên mỗi video độc lập; phép đo hiện có đánh giá detection trên ảnh, chưa phải MAE đếm lượt.

## 2. Dữ liệu (data card)
Mô hình được fine-tune trên bộ People-Tracking-and-Counting từ Roboflow: workspace `chus-workspace-7jpkm`, project `people-tracking-and-counting-tpphd`, version 1, tải ở định dạng YOLOv11. Project được truy cập bằng `rf.workspace("chus-workspace-7jpkm").project("people-tracking-and-counting-tpphd")`, sau đó dùng `project.version(1).download("yolov11")`. Cấu hình dataset có train, validation và test; log cho thấy validation và test mỗi tập có 300 ảnh; YAML đặt class 0 là `person`. Dataset ảnh không được commit trong repo. License của version đã tải, cách kiểm tra nhãn và việc chia split theo video/nguồn chưa được xác minh trong artefact hiện có; cần bổ sung nếu có thông tin trước khi nộp.

## 3. Model và train
Đã fine-tune YOLO11n trong Ultralytics 8.4.225 trên Kaggle, CUDA Tesla T4, Python 3.13.16, trong 50 epoch. Checkpoint `models/best.pt` (5.49 MB) được dùng làm model đã chọn; log từng epoch nằm tại `docs/train-log.csv`. Cấu hình class và đường dẫn split được ghi ở `config/data.yaml`; tập validation có 300 ảnh và 6,205 instances. Log ghi precision 0.951, recall 0.943, mAP@0.5 0.981 và mAP@0.5:0.95 0.884 trên validation. Ngưỡng confidence mặc định của app là 0.35; cần ghi lại bằng chứng chọn ngưỡng trên validation nếu đã thử các ngưỡng khác.

## 4. Đo trung thực
Sau lượt validation, đã chạy đánh giá trên split test riêng với checkpoint đã chọn. Kết quả test: Precision = 0.948, Recall = 0.942, mAP50 = 0.980, mAP50-95 = 0.885 trên 300 ảnh và 6,152 instances; tốc độ inference ghi trong log khoảng 3.5 ms/ảnh trên Tesla T4. Toàn bộ output đo được lưu ở `docs/test-metrics.txt`. Đây là metric phát hiện bounding box, không đo sai số số lượt vào/ra trên video. Chưa có log MAE đếm video hoặc phân tích ảnh lỗi test; vì vậy kết quả này chưa xác nhận mục tiêu MAE không quá một lượt/video. Log test hiện dùng nhãn đầu ra `val`, dù đường dẫn dữ liệu trong log là thư mục `/test/`; cần giữ nguyên log và nêu rõ split được truyền vào lệnh đo khi bổ sung command Kaggle.

## 5. App
Demo desktop có chế độ chọn ảnh và video, cho phép chọn hai đầu đoạn cổng cùng một điểm phía trong cửa hàng. Với ảnh, app phát hiện người rồi phân loại TRONG/NGOÀI theo phía đường; ảnh tĩnh không thể xác định chiều di chuyển. Với video, YOLO và ByteTrack duy trì ID; overlay khởi tạo số người phía trong từ frame đầu, tăng khi có người vào và giảm khi người ra. Tổng lượt vào/ra vẫn được hiển thị riêng. Ảnh demo kết quả: `docs/_people_demo.jpg`. Chạy app bằng `python src/demo.py` sau khi cài dependencies và đặt weights đúng vị trí.

## 6. Thử nghiệm thêm (tuỳ chọn)
Chưa ghi nhận thí nghiệm so sánh cấu hình hoặc tracker bổ sung. Log hiện có thể dùng để xem diễn biến metric validation trong 50 epoch; việc so sánh ngưỡng, vị trí vạch hoặc tracker cần dùng cùng validation và giữ nguyên test chưa dùng để chọn cấu hình.

## 7. Hạn chế và bước tiếp
Kết quả test hiện chỉ phản ánh detection trên ảnh, không chứng minh độ chính xác đếm qua video. Góc nhìn từ trên cao, che khuất và người đi sát nhau có thể làm detector bỏ sót hoặc ByteTrack đổi ID; mất track gần cổng có thể khiến số hiện tại lệch. Khi bắt đầu video, số người phía trong được khởi tạo theo detections ở frame đầu, nên cần thấy được vùng cần đếm. Cần xác minh license và quy tắc chia split theo nguồn, ghi lại cách kiểm tra nhãn, rồi đánh giá MAE lượt vào/ra trên video test độc lập và phân tích các lỗi quan sát được.

## 8. Cách chạy lại
Từ gốc repo, cài requirements và chạy giao diện. Weights mặc định cần nằm ở `models/best.pt`; checkpoint trong repo có dung lượng dưới 50 MB. Hướng dẫn chuẩn bị dataset và quy trình Kaggle nằm trong `docs/SETUP.md`.

```powershell
$LabVenv = Join-Path $env:TEMP "ai20k-day18"
python -m venv $LabVenv
$LabPython = Join-Path $LabVenv "Scripts\python.exe"
& $LabPython -m pip install -r requirements.txt
& $LabPython src/demo.py
```
