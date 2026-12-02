"""Small desktop launcher for image detection and video gate counting."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


class DemoApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("Đếm người qua cổng")
        root.resizable(False, False)
        self.weights = tk.StringVar(value=str(ROOT / "models" / "best.pt"))
        self.confidence = tk.StringVar(value="0.35")
        self.status = tk.StringVar(value="Chọn ảnh để phát hiện người hoặc video để đếm qua cổng.")

        frame = ttk.Frame(root, padding=16)
        frame.grid(sticky="nsew")
        ttk.Label(frame, text="Weights (.pt)").grid(row=0, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.weights, width=48).grid(row=1, column=0, sticky="ew", pady=(3, 10))
        ttk.Button(frame, text="Chọn weights…", command=self.choose_weights).grid(row=1, column=1, padx=(8, 0), pady=(3, 10))
        ttk.Label(frame, text="Confidence").grid(row=2, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.confidence, width=12).grid(row=3, column=0, sticky="w", pady=(3, 10))
        ttk.Label(frame, text="Chiều vào/ra được xác định theo điểm bạn chọn phía trong cửa hàng.").grid(
            row=4, column=0, columnspan=2, sticky="w", pady=(0, 12))
        ttk.Label(frame, text="Ảnh: phân loại người TRONG/NGOÀI theo cổng; video: đếm khi cắt đoạn cổng.").grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(0, 8))
        actions = ttk.Frame(frame)
        actions.grid(row=6, column=0, columnspan=2, sticky="ew")
        ttk.Button(actions, text="Chọn ảnh…", command=self.choose_image).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(actions, text="Chọn video…", command=self.choose_video).grid(row=0, column=1)
        ttk.Label(frame, textvariable=self.status, wraplength=470).grid(row=7, column=0, columnspan=2, sticky="w", pady=(14, 0))

    def choose_weights(self) -> None:
        path = filedialog.askopenfilename(title="Chọn weights YOLO", initialdir=ROOT / "models",
                                          filetypes=(("PyTorch weights", "*.pt"), ("All files", "*.*")))
        if path:
            self.weights.set(path)

    def settings(self) -> tuple[Path, float] | None:
        weights = Path(self.weights.get())
        if not weights.is_file():
            messagebox.showerror("Thiếu weights", f"Không tìm thấy file weights:\n{weights}")
            return None
        try:
            confidence = float(self.confidence.get())
            if not 0 <= confidence <= 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("Confidence không hợp lệ", "Nhập confidence trong khoảng 0 đến 1.")
            return None
        return weights, confidence

    def choose_image(self) -> None:
        path = filedialog.askopenfilename(title="Chọn ảnh", filetypes=(("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp"),))
        if not path:
            return
        settings = self.settings()
        if not settings:
            return
        weights, confidence = settings
        frame = cv2.imread(path)
        if frame is None:
            messagebox.showerror("Không đọc được ảnh", "Không mở được ảnh đã chọn.")
            return
        GatePicker(self.root, frame, lambda gate, inside_side, _direction: self.process_image(
            path, weights, confidence, gate, inside_side
        ))

    def process_image(self, path: str, weights: Path, confidence: float,
                      gate: tuple[float, float, float, float], inside_side: int) -> None:
        self.status.set("Đang phát hiện và phân loại người theo phía cổng…")
        self.root.update_idletasks()
        try:
            frame = cv2.imread(path)
            if frame is None:
                raise ValueError("Không mở được ảnh đã chọn.")
            height, width = frame.shape[:2]
            start = (int(gate[0] * width), int(gate[1] * height))
            end = (int(gate[2] * width), int(gate[3] * height))
            model = YOLO(str(weights))
            result = model.predict(frame, conf=confidence, classes=[0], verbose=False)[0]
            cv2.line(frame, start, end, (0, 220, 255), 3)
            inside_count = outside_count = 0
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().tolist()
                scores = result.boxes.conf.cpu().tolist()
                for box, score in zip(boxes, scores):
                    x1, y1, x2, y2 = map(int, box)
                    center = ((x1 + x2) // 2, (y1 + y2) // 2)
                    cross = ((end[0] - start[0]) * (center[1] - start[1])
                             - (end[1] - start[1]) * (center[0] - start[0]))
                    side = 1 if cross > 0 else -1 if cross < 0 else 0
                    if side == inside_side:
                        inside_count += 1
                        label, color = "TRONG", (50, 220, 80)
                    elif side:
                        outside_count += 1
                        label, color = "NGOAI", (70, 100, 255)
                    else:
                        label, color = "TREN CONG", (0, 220, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{label} {score:.2f}", (x1, max(22, y1 - 7)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, f"TRONG: {inside_count}   NGOAI: {outside_count}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            output = Path(path).with_name(Path(path).stem + "_people_demo.jpg")
            cv2.imwrite(str(output), frame)
            cv2.imshow(f"Trong: {inside_count} | Ngoai: {outside_count} — nhấn phím bất kỳ để đóng", frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            self.status.set(f"Ảnh: trong {inside_count}, ngoài {outside_count}. Kết quả: {output}")
        except Exception as exc:
            messagebox.showerror("Không xử lý được ảnh", str(exc))
            self.status.set("Xử lý ảnh thất bại.")

    def choose_video(self) -> None:
        path = filedialog.askopenfilename(title="Chọn video", filetypes=(("Video", "*.mp4 *.avi *.mov *.mkv *.webm"),))
        if not path:
            return
        settings = self.settings()
        if not settings:
            return
        weights, confidence = settings
        capture = cv2.VideoCapture(path)
        ok, frame = capture.read()
        capture.release()
        if not ok:
            messagebox.showerror("Không đọc được video", "Không lấy được frame đầu tiên của video đã chọn.")
            return
        GatePicker(self.root, frame, lambda gate, _inside_side, direction: self.start_video(
            path, weights, confidence, gate, direction
        ))

    def start_video(self, path: str, weights: Path, confidence: float,
                    gate: tuple[float, float, float, float],
                    direction: str) -> None:
        script = ROOT / "src" / "count_people.py"
        line = ",".join(f"{value:.6f}" for value in gate)
        command = [sys.executable, str(script), path, "--weights", str(weights),
                   "--conf", str(confidence), "--line", line,
                   "--in-direction", direction]
        try:
            subprocess.Popen(command, cwd=ROOT)
            self.status.set("Đã xác nhận cổng và mở bộ đếm. Xem cửa sổ video; nhấn q để kết thúc.")
        except OSError as exc:
            messagebox.showerror("Không mở được bộ đếm video", str(exc))


class GatePicker:
    """Let the user define the gate by clicking its two endpoints on a frame."""

    def __init__(self, parent: tk.Tk, frame, on_confirm) -> None:
        self.frame = frame
        self.on_confirm = on_confirm
        self.height, self.width = frame.shape[:2]
        self.points: list[tuple[int, int]] = []
        scale = min(850 / self.width, 600 / self.height, 1.0)
        self.view_width = max(1, int(self.width * scale))
        self.view_height = max(1, int(self.height * scale))
        self.scale_x = self.width / self.view_width
        self.scale_y = self.height / self.view_height

        self.window = tk.Toplevel(parent)
        self.window.title("Chọn cổng đếm")
        self.window.transient(parent)
        self.window.grab_set()
        ttk.Label(self.window, text=("1) Bấm hai đầu đoạn cổng. 2) Bấm một điểm phía trong cửa hàng.\n"
                                     "Ảnh: phân loại TRONG/NGOÀI. Video: chỉ tính khi cắt đoạn cổng màu vàng.")).pack(
                                         padx=10, pady=(10, 4))
        self.canvas = tk.Canvas(self.window, width=self.view_width, height=self.view_height,
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack(padx=10, pady=4)
        self.photo = None
        self.render()
        self.canvas.bind("<Button-1>", self.add_point)
        controls = ttk.Frame(self.window, padding=(10, 4, 10, 10))
        controls.pack(fill="x")
        self.hint = tk.StringVar(value="Đã chọn 0/3 điểm: cần 2 đầu cổng và 1 điểm phía trong cửa hàng.")
        ttk.Label(controls, textvariable=self.hint).pack(side="left")
        self.confirm_button = ttk.Button(controls, text="Xác nhận cổng", command=self.confirm, state="disabled")
        self.confirm_button.pack(side="right", padx=(6, 0))
        ttk.Button(controls, text="Xóa điểm", command=self.clear).pack(side="right")
        ttk.Button(controls, text="Hủy", command=self.window.destroy).pack(side="right", padx=(0, 6))

    def render(self) -> None:
        rgb = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb).resize((self.view_width, self.view_height))
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        for x, y in self.points:
            px, py = x / self.scale_x, y / self.scale_y
            self.canvas.create_oval(px - 6, py - 6, px + 6, py + 6, fill="#ff3030", outline="white", width=2)
        if len(self.points) == 2:
            a, b = self.points
            self.canvas.create_line(a[0] / self.scale_x, a[1] / self.scale_y,
                                    b[0] / self.scale_x, b[1] / self.scale_y,
                                    fill="#ffd400", width=5)
            self.canvas.create_text((a[0] + b[0]) / (2 * self.scale_x),
                                    (a[1] + b[1]) / (2 * self.scale_y) - 16,
                                    text="ĐOẠN CỔNG — chỉ đoạn vàng được đếm",
                                    fill="#fff200", font=("Segoe UI", 11, "bold"),
                                    anchor="s")
        if len(self.points) == 3:
            a, b, inside = self.points
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            dx, dy = b[0] - a[0], b[1] - a[1]
            sign = 1 if dx * (inside[1] - a[1]) - dy * (inside[0] - a[0]) > 0 else -1
            # Place labels on the indicated store side and its opposite side.
            nx, ny = -dy * sign, dx * sign
            norm = max(1.0, (nx * nx + ny * ny) ** 0.5)
            offset = min(90, max(42, min(self.width, self.height) * 0.13))
            in_xy = (mx + nx / norm * offset, my + ny / norm * offset)
            out_xy = (mx - nx / norm * offset, my - ny / norm * offset)
            in_xy = (min(self.width - 5, max(5, in_xy[0])), min(self.height - 5, max(5, in_xy[1])))
            out_xy = (min(self.width - 5, max(5, out_xy[0])), min(self.height - 5, max(5, out_xy[1])))
            self.canvas.create_oval(inside[0] / self.scale_x - 6, inside[1] / self.scale_y - 6,
                                    inside[0] / self.scale_x + 6, inside[1] / self.scale_y + 6,
                                    fill="#31d158", outline="white", width=2)
            self.canvas.create_text(in_xy[0] / self.scale_x, in_xy[1] / self.scale_y,
                                    text="TRONG CỬA HÀNG • TÍNH VÀO",
                                    fill="#42ff72", font=("Segoe UI", 11, "bold"))
            self.canvas.create_text(out_xy[0] / self.scale_x, out_xy[1] / self.scale_y,
                                    text="PHÍA NGOÀI • TÍNH RA KHI QUA CỔNG",
                                    fill="#ff6b6b", font=("Segoe UI", 10, "bold"))

    def add_point(self, event) -> None:
        x = min(self.width - 1, max(0, int(event.x * self.scale_x)))
        y = min(self.height - 1, max(0, int(event.y * self.scale_y)))
        if len(self.points) == 2:
            start, end = self.points
            cross = ((end[0] - start[0]) * (y - start[1])
                     - (end[1] - start[1]) * (x - start[0]))
            if cross == 0:
                self.hint.set("Điểm phía trong phải nằm lệch khỏi đoạn cổng. Hãy bấm lại một bên.")
                return
        if len(self.points) == 3:
            self.points.clear()
        self.points.append((x, y))
        self.render()
        self.hint.set(f"Đã chọn {len(self.points)}/3 điểm.")
        if len(self.points) == 2:
            self.hint.set("Đã đặt đoạn cổng màu vàng. Bấm điểm thứ ba ở phía trong cửa hàng.")
            self.confirm_button.configure(state="disabled")
        elif len(self.points) == 3:
            self.hint.set("Vàng = đoạn được đếm; xanh = phía trong/vào; đỏ = phía ngoài/ra. Xác nhận cổng.")
            self.confirm_button.configure(state="normal")
        else:
            self.confirm_button.configure(state="disabled")

    def clear(self) -> None:
        self.points.clear()
        self.render()
        self.hint.set("Đã chọn 0/3 điểm: cần 2 đầu cổng và 1 điểm phía trong cửa hàng.")
        self.confirm_button.configure(state="disabled")

    def confirm(self) -> None:
        if len(self.points) != 3:
            return
        start, end, inside = self.points
        values = (start[0] / self.width, start[1] / self.height,
                  end[0] / self.width, end[1] / self.height)
        cross = ((end[0] - start[0]) * (inside[1] - start[1])
                 - (end[1] - start[1]) * (inside[0] - start[0]))
        inside_side = 1 if cross > 0 else -1
        in_direction = "negative-to-positive" if cross > 0 else "positive-to-negative"
        self.window.grab_release()
        self.window.destroy()
        self.on_confirm(values, inside_side, in_direction)


def main() -> None:
    root = tk.Tk()
    DemoApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
