# Setup bài toán đếm người qua cổng

## Luồng xử lý

Detector YOLO nhận diện người trong từng frame; ByteTrack gán ID qua các frame.
Trong demo, chọn hai đầu của đoạn cổng rồi chọn một điểm phía trong cửa hàng.
Với video, chỉ đếm khi tâm người cắt qua chính đoạn hữu hạn đó; đi qua phần kéo
dài bên ngoài hai đầu đoạn không tính. Đi từ phía ngoài sang phía trong là vào,
chiều ngược lại là ra. Với ảnh tĩnh, app phân loại người ở mỗi phía của đường
cổng là TRONG hoặc NGOÀI; ảnh tĩnh không thể suy ra lượt đi vào/ra.

## Dữ liệu và Kaggle

Project ID fork bạn cung cấp là `people-tracking-and-counting-tpphd`. Trong
Roboflow, mở project đó và lấy **Workspace ID/slug** từ URL, cùng số **Version**
trong trang Versions. Project ID không phải Version ID: lệnh tải cần cả ba giá trị.
Đừng lưu private API key trong notebook, repo hoặc output cell; thêm khóa mới vào
Kaggle Notebook → Add-ons → Secrets, ví dụ tên secret `ROBOFLOW_API_KEY`.

Ví dụ tải phiên bản YOLOv11 vào Kaggle (điền workspace và version từ project fork):

```python
import os
from kaggle_secrets import UserSecretsClient
from roboflow import Roboflow

api_key = UserSecretsClient().get_secret("ROBOFLOW_API_KEY")
rf = Roboflow(api_key=api_key)
project = rf.workspace("<WORKSPACE_ID>").project("people-tracking-and-counting-tpphd")
dataset = project.version(<VERSION_NUMBER>).download("yolov11")
print(dataset.location)
```

Cài SDK trong notebook bằng `%pip install roboflow`. Dùng `dataset.location` làm
`path` trong YAML hoặc trỏ `data=` trực tiếp tới file YAML Roboflow tải về. Kiểm
tra class names trong YAML; dataset gốc công khai có lớp `pengunjung`, trong khi
fork có thể đã đổi tên/lớp. App hiện đếm class có index `0`, vì vậy cần bảo đảm
class 0 đúng là người.

1. Thu thập/chọn video có góc camera gần với vị trí camera nhìn từ trên xuống.
   Tách train/val/test theo video, ngày quay hoặc cửa hàng; không chia frame ngẫu nhiên.
2. Gán box cho lớp `person` theo định dạng YOLO detection. Cần nhiều người,
   che khuất, ánh sáng và tư thế khác nhau. Soát thủ công toàn bộ nhãn test.
3. Tổ chức dữ liệu như sau và đặt `config/data.yaml` trong Kaggle cùng repo:

   ```text
   dataset/
     images/{train,val,test}/
     labels/{train,val,test}/
   ```

   Với Kaggle Notebook, sửa `path` trong YAML thành đường dẫn tuyệt đối của
   dataset đã attach. Không đưa video/ảnh có thể nhận diện người khác lên repo
   nếu chưa có đồng ý; ghi nguồn và license cho dữ liệu tải về.

4. Cài `ultralytics`, rồi fine-tune detector. Ví dụ trong notebook:

   ```python
   from ultralytics import YOLO
   model = YOLO("yolo11n.pt")  # pretrained khởi tạo, cần fine-tune trên dữ liệu riêng
   model.train(data="/kaggle/working/config/data.yaml", epochs=50, imgsz=640,
               batch=16, project="/kaggle/working/runs", name="gate-person")
   model.val(data="/kaggle/working/config/data.yaml", split="val")
   ```

   Chọn model và `conf` trên val; chỉ đo test sau khi đã chốt chúng. Tải
   `runs/gate-person/weights/best.pt` về `models/best.pt`. Lưu `results.csv`
   thành `docs/train-log.csv`, log đo test thành `docs/test-metrics.txt`.

## Chạy ứng dụng

Tạo môi trường Python 3.10+ ngoài repo trên Windows, cài dependencies và chạy:

```powershell
$LabVenv = Join-Path $env:TEMP "ai20k-day18"
python -m venv $LabVenv
$LabPython = Join-Path $LabVenv "Scripts\python.exe"
& $LabPython -m pip install -r requirements.txt
& $LabPython src/demo.py
```

Giao diện có nút **Chọn ảnh…** và **Chọn video…**; cả hai đều mở ảnh/frame xem
trước để bạn bấm hai đầu đoạn cổng, bấm thêm một điểm phía trong cửa hàng, xem
nhãn phía trong/ngoài rồi bấm **Xác nhận cổng**. Ảnh kết quả phân loại người theo
phía cổng; video đếm lượt qua đoạn cổng. Chọn file weights `.pt` nếu cần.

`--line` nhận tọa độ chuẩn hóa trong khoảng 0..1 (x1,y1,x2,y2), hoặc tọa độ
pixel nếu có giá trị lớn hơn 1. Đặt vạch qua lối đi và chọn `--in-direction`
theo phía trong cửa hàng. Overlay hiển thị số người đang ở phía trong, tổng lượt
vào và tổng lượt ra; số ban đầu được ước lượng từ frame đầu tiên. Khi người đi
vào, số hiện tại tăng; khi đi ra, số giảm nhưng không xuống dưới 0. Nhấn `q`
để dừng. Để giảm lag, video không ghi file đầu ra mặc định; thêm `--save-output`
nếu cần lưu video đã vẽ box vào `runs/counting/output.mp4`. Inference mặc định
ở 416 để ưu tiên tốc độ; dùng `--imgsz 512` nếu người ở xa quá nhỏ và cần tăng
độ chi tiết.

## Giới hạn cần đánh giá

Góc trên cao làm box người có thể bị che, méo phối cảnh và thay đổi kích thước.
Tracker có thể đổi ID khi người đứng lâu, đi sát nhau hoặc rời khung hình gần
vạch. Vì thế cần đo số lượt vào/ra trên các video test hoàn chỉnh, xem lại các
lượt đếm thiếu/thừa, rồi tinh chỉnh vị trí vạch, ngưỡng và tham số tracker.
