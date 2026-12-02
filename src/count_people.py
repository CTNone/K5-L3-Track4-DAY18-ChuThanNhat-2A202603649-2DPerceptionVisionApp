"""Count tracked people crossing a virtual gate in a video or webcam."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import cv2
from ultralytics import YOLO


def parse_line(value: str, width: int, height: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Parse x1,y1,x2,y2 as normalized coordinates (0..1) or pixels."""
    coords = [float(item.strip()) for item in value.split(",")]
    if len(coords) != 4:
        raise argparse.ArgumentTypeError("--line cần đúng 4 giá trị: x1,y1,x2,y2")
    if all(0 <= item <= 1 for item in coords):
        coords = [coords[0] * width, coords[1] * height,
                  coords[2] * width, coords[3] * height]
    return (int(coords[0]), int(coords[1])), (int(coords[2]), int(coords[3]))


def side_of_line(point: tuple[int, int], start: tuple[int, int], end: tuple[int, int]) -> int:
    cross = (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (point[0] - start[0])
    return 1 if cross > 0 else -1 if cross < 0 else 0


def crossed_gate_segment(previous: tuple[int, int], current: tuple[int, int],
                         start: tuple[int, int], end: tuple[int, int]) -> bool:
    """Return true only when the center motion crosses the finite gate segment."""
    side_before = side_of_line(previous, start, end)
    side_after = side_of_line(current, start, end)
    if not side_before or not side_after or side_before == side_after:
        return False
    # Interpolate the center's intersection with the infinite gate line.
    cross_before = (end[0] - start[0]) * (previous[1] - start[1]) - (end[1] - start[1]) * (previous[0] - start[0])
    cross_after = (end[0] - start[0]) * (current[1] - start[1]) - (end[1] - start[1]) * (current[0] - start[0])
    ratio = cross_before / (cross_before - cross_after)
    ix = previous[0] + ratio * (current[0] - previous[0])
    iy = previous[1] + ratio * (current[1] - previous[1])
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        return False
    projection = ((ix - start[0]) * dx + (iy - start[1]) * dy) / length_squared
    return 0 <= projection <= 1


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Đường dẫn video hoặc chỉ số webcam, ví dụ 0")
    parser.add_argument("--weights", default="models/best.pt", help="Weights YOLO đã fine-tune")
    parser.add_argument("--line", default="0.5,0.9,0.5,0.1",
                        help="Đoạn cổng hữu hạn x1,y1,x2,y2; tọa độ chuẩn hóa 0..1 hoặc pixel")
    parser.add_argument("--conf", type=float, default=0.35, help="Ngưỡng confidence đã chọn trên val")
    parser.add_argument("--imgsz", type=int, default=416,
                        help="Kích thước inference YOLO (416 ưu tiên tốc độ; tăng lên 512 nếu cần chi tiết hơn)")
    parser.add_argument("--in-direction", choices=("negative-to-positive", "positive-to-negative"),
                        default="negative-to-positive", help="Chiều được tính là đi vào")
    parser.add_argument("--output", default="runs/counting/output.mp4", help="Video kết quả")
    parser.add_argument("--save-output", action="store_true",
                        help="Lưu video có box; tắt mặc định để giảm lag khi xem trực tiếp")
    parser.add_argument("--no-display", action="store_true", help="Không mở cửa sổ xem trực tiếp")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    weights = Path(args.weights)
    if not weights.is_file():
        raise SystemExit(f"Không tìm thấy weights: {weights}. Hãy đặt model đã train tại đây hoặc dùng --weights.")
    source: str | int = int(args.source) if args.source.isdecimal() else args.source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Không mở được nguồn video: {args.source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width < 1 or height < 1:
        capture.release()
        raise SystemExit("Không đọc được kích thước video đầu vào.")
    start, end = parse_line(args.line, width, height)
    output = Path(args.output)
    writer = None
    if args.save_output:
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            capture.release()
            raise SystemExit(f"Không tạo được file video đầu ra: {output}")
    model = YOLO(str(weights))
    use_half = False
    try:
        import torch
        use_half = torch.cuda.is_available()
    except ImportError:
        pass
    last_side: dict[int, int] = {}
    last_center: dict[int, tuple[int, int]] = {}
    last_crossing_frame: dict[int, int] = {}
    totals = defaultdict(int)
    inside_now = 0
    occupancy_initialized = False
    frame_number = 0
    crossing_cooldown = max(1, int(fps * 0.5))
    display_size = fit_screen_size(width, height)
    window_name = "People gate counter (q to quit)"
    if not args.no_display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, *display_size)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_number += 1
            result = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=args.conf,
                                 classes=[0], imgsz=args.imgsz, half=use_half, verbose=False)[0]
            cv2.line(frame, start, end, (0, 255, 255), 2)
            if not occupancy_initialized:
                inside_side = (1 if args.in_direction == "negative-to-positive" else -1)
                if result.boxes is not None:
                    initial_boxes = result.boxes.xyxy.cpu().tolist()
                    inside_now = sum(
                        side_of_line(((int(box[0]) + int(box[2])) // 2,
                                      (int(box[1]) + int(box[3])) // 2), start, end) == inside_side
                        for box in initial_boxes
                    )
                occupancy_initialized = True
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().tolist()
                ids = (result.boxes.id.int().cpu().tolist()
                       if result.boxes.id is not None else [None] * len(boxes))
                scores = result.boxes.conf.cpu().tolist()
                for box, track_id, score in zip(boxes, ids, scores):
                    x1, y1, x2, y2 = map(int, box)
                    color = (40, 220, 40) if track_id is not None else (0, 190, 255)
                    label = f"ID {track_id} {score:.2f}" if track_id is not None else f"person {score:.2f}"
                    if track_id is not None:
                        # Bounding-box center is used consistently for gate crossing.
                        center = ((x1 + x2) // 2, (y1 + y2) // 2)
                        side = side_of_line(center, start, end)
                        previous = last_side.get(track_id, side)
                        crossed_segment = track_id in last_center and side and crossed_gate_segment(
                            last_center[track_id], center, start, end
                        )
                        cooldown_elapsed = frame_number - last_crossing_frame.get(track_id, -crossing_cooldown)
                        if crossed_segment and cooldown_elapsed >= crossing_cooldown:
                            into_store = ((previous < side) if args.in_direction == "negative-to-positive"
                                          else (previous > side))
                            if into_store:
                                totals["in"] += 1
                                inside_now += 1
                            else:
                                totals["out"] += 1
                                inside_now = max(0, inside_now - 1)
                            last_crossing_frame[track_id] = frame_number
                        if side:
                            last_side[track_id] = side
                            last_center[track_id] = center
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, max(20, y1 - 7)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            cv2.putText(frame, f"INSIDE: {inside_now}   IN: {totals['in']}   OUT: {totals['out']}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            if writer:
                writer.write(frame)
            if not args.no_display:
                interpolation = cv2.INTER_LINEAR if display_size[0] > width else cv2.INTER_AREA
                display_frame = cv2.resize(frame, display_size, interpolation=interpolation)
                cv2.imshow(window_name, display_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
    print(f"Đang ở trong: {inside_now} | Tổng vào: {totals['in']} | Tổng ra: {totals['out']}")
    if writer:
        print(f"Video kết quả: {output}")


def fit_screen_size(width: int, height: int) -> tuple[int, int]:
    """Fit a video's native aspect ratio within the available screen area."""
    screen_width, screen_height = 1280, 800
    if sys.platform == "win32":
        try:
            import ctypes
            screen_width = ctypes.windll.user32.GetSystemMetrics(0)
            screen_height = ctypes.windll.user32.GetSystemMetrics(1)
        except (AttributeError, OSError):
            pass
    max_width = max(320, int(screen_width * 0.92))
    max_height = max(320, int(screen_height * 0.82))
    scale = min(max_width / width, max_height / height)
    return max(1, int(width * scale)), max(1, int(height * scale))


if __name__ == "__main__":
    main()
