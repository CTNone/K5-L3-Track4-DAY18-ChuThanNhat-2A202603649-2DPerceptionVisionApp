# Demo đếm người qua cổng

Ứng dụng desktop dùng YOLO11n đã fine-tune để phát hiện người trong ảnh và theo dõi người qua cổng trong video. Người dùng tự chọn đoạn cổng và phía trong cửa hàng. Với video, app hiển thị số người hiện ở phía trong, cộng khi có người đi vào và trừ khi có người đi ra.

![Ảnh demo phát hiện và phân loại người](docs/_people_demo.jpg)

## Chức năng

- **Ảnh:** phát hiện người và gắn nhãn TRONG/NGOÀI theo phía của đoạn cổng đã chọn.
- **Video:** YOLO phát hiện người, ByteTrack gán ID; chỉ tính lượt qua đoạn cổng hữu hạn.
- **Bộ đếm:** số người phía trong được khởi tạo từ frame đầu, tăng khi vào và giảm khi ra. App cũng hiển thị tổng lượt vào và lượt ra.
- **Hiển thị:** khung video tự co vừa màn hình, giữ tỉ lệ khung hình ngang hoặc dọc.

Ảnh tĩnh không thể xác định chiều di chuyển. Số đếm video là kết quả demo, có thể lệch khi người bị che khuất hoặc tracker mất/đổi ID.

## Cài đặt

Cần Python 3.10 trở lên. Trên Windows, nên tạo môi trường ảo ngoài thư mục repo để tránh giới hạn độ dài đường dẫn:

```powershell
$LabVenv = Join-Path $env:TEMP "ai20k-day18"
python -m venv $LabVenv
$LabPython = Join-Path $LabVenv "Scripts\python.exe"
& $LabPython -m pip install -r requirements.txt
```

Weights đã fine-tune được đặt tại `models/best.pt`. Nếu chạy repo khác, đặt checkpoint ở đường dẫn này hoặc chọn file weights trong giao diện.

## Chạy demo

```powershell
& $LabPython src/demo.py
```

1. Chọn **Chọn ảnh…** hoặc **Chọn video…**.
2. Trên ảnh/frame xem trước, bấm hai đầu đoạn cổng.
3. Bấm một điểm ở phía trong cửa hàng rồi chọn **Xác nhận cổng**.
4. Với video, xem số `INSIDE`, `IN`, `OUT` trên khung hình. Nhấn `q` để kết thúc.

`INSIDE` được ước lượng từ người phát hiện ở phía trong trong frame đầu tiên. Nếu video vẫn chậm, có thể giảm `--imgsz` trong lệnh chạy bộ đếm; mặc định là 416 để ưu tiên tốc độ. Tăng lên 512 nếu người trong video nhỏ và khó phát hiện. Khi chạy trực tiếp từ command line, thêm `--save-output` nếu muốn lưu video kết quả tại `runs/counting/output.mp4` (từ repo gốc); mặc định app không ghi file để giảm tải. File output hiện có trong workspace cũng nằm tại đường dẫn này.

## Đánh giá mô hình

Model YOLO11n được fine-tune 50 epoch bằng Ultralytics trên Kaggle. Log train ở [`docs/train-log.csv`](docs/train-log.csv), log validation/test ở [`docs/test-metrics.txt`](docs/test-metrics.txt). Trên split test gồm 300 ảnh, kết quả detection ghi nhận precision 0.948, recall 0.942, mAP50 0.980 và mAP50-95 0.885.

Các chỉ số này đánh giá phát hiện bounding box trên ảnh, chưa phải độ chính xác số lượt vào/ra trên video. Xem thêm [báo cáo](REPORT.md) và [hướng dẫn thiết lập, giới hạn](docs/SETUP.md).

## Cấu trúc chính

```text
config/data.yaml       Cấu hình lớp và các split dữ liệu
models/best.pt         Checkpoint dùng trong demo
src/demo.py            Giao diện desktop chọn ảnh/video và đoạn cổng
src/count_people.py    Theo dõi, đếm lượt và hiển thị video
docs/                  Log, ảnh demo và hướng dẫn thiết lập
REPORT.md              Báo cáo bài làm
```
