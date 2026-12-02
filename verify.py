"""Kiểm định dạng báo cáo và tệp nộp.

    python verify.py

FAIL: REPORT.md thiếu mục, mục 4 thiếu metric test, thiếu demo hoặc có file nộp quá lớn.
INFO: gợi ý hoàn thiện báo cáo.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent
SECTIONS = ["Ý tưởng", "Dữ liệu", "Model", "Đo trung thực", "App", "Thử nghiệm", "Hạn chế", "Cách chạy"]
DEMO_EXT = {".gif", ".mp4", ".webm", ".mov", ".png", ".jpg", ".jpeg"}
LOCAL_DIRS = {".git", ".venv", "__pycache__", ".ipynb_checkpoints", "runs"}
LOCAL_FILES = {".git", ".DS_Store", ".env"}
NUMBER = r"[+-]?\d+(?:[.,]\d+)?(?!\w|[.,]\d)"
TEST_METRIC = re.compile(rf"^\s*(?:[-*]\s+)?Kết quả test\s*:\s*[^=\n]+?\s*=\s*{NUMBER}", re.I | re.M)
LEGACY_TEST_SUMMARY = re.compile(r"^[ \t]*(?:[-*][ \t]+)?test[ \t]*:[^\n;]+", re.I | re.M)
COMMON_METRIC = re.compile(
    rf"\b(?:accuracy|recall|precision|f1|mAP(?:50(?:-95)?)?|mae|iou|oks|latency)\b"
    rf"\s*(?:[:=]\s*)?{NUMBER}", re.I
)
TEST_CONTEXT = re.compile(r"\b(?:test|chưa thấy|held.?out)\b", re.I)
OTHER_CONTEXT = re.compile(r"\b(?:val(?:idation)?|train|chưa (?:chạy|đo|đánh giá))\b", re.I)
DEMO_LABEL = re.compile(r"^\s*(?:[-*]\s+)?(?:\*\*|\[)?(?:(?:link|xem)\s+)?demo\b", re.I)
URL = re.compile(r"https?://[^\s<>\])]+", re.I)


def sections(text: str) -> dict[str, str]:
    parts = re.split(r"^##\s+", text, flags=re.M)[1:]
    out = {}
    for p in parts:
        head, _, body = p.partition("\n")
        body = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith(">")).strip()
        out[head.strip()] = body
    return out


def submission_files() -> list[Path]:
    if (ROOT / ".git").exists():
        try:
            listed = subprocess.check_output(
                ["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                stderr=subprocess.DEVNULL,
            )
            paths = [ROOT / os.fsdecode(name) for name in set(listed.split(b"\0")) if name]
            return sorted(path for path in paths if path.is_file())
        except (OSError, subprocess.CalledProcessError):
            print("INFO  không đọc được danh sách file từ Git. Chỉ bỏ qua thư mục tạm mặc định.")
    paths = []
    for folder, dirs, names in os.walk(ROOT):
        dirs[:] = [name for name in dirs if name not in LOCAL_DIRS]
        paths.extend(Path(folder) / name for name in names if name not in LOCAL_FILES)
    return sorted(paths)


def demo_links(app: str) -> list[str]:
    links = []
    for line in app.splitlines():
        line = line.strip()
        if DEMO_LABEL.match(line):
            links.extend(URL.findall(line))
        elif URL.fullmatch(line):
            path = re.split(r"[?#]", line, maxsplit=1)[0]
            if Path(path).suffix.lower() in DEMO_EXT:
                links.append(line)
    return links


def demo_files(files: list[Path], app: str) -> list[Path]:
    declared = unquote("\n".join(line for line in app.splitlines() if DEMO_LABEL.match(line)))
    declared = declared.replace("\\", "/").casefold()
    demos = []
    for path in files:
        if (not path.is_relative_to(ROOT / "docs") or path.suffix.lower() not in DEMO_EXT
                or path.is_symlink() or path.stat().st_size == 0):
            continue
        relative = path.relative_to(ROOT)
        name = relative.as_posix().casefold()
        if (path.stem.casefold() == "demo" or relative.parts[1].casefold() == "demo"
                or re.search(rf"(?<![\w/]){re.escape(name)}(?![\w./%-])", declared)):
            demos.append(path)
    return demos


def main() -> int:
    # Keep Vietnamese INFO/FAIL messages printable in legacy Windows consoles.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    fails, infos = [], []
    rp = ROOT / "REPORT.md"
    if not rp.exists():
        print("FAIL  không có REPORT.md")
        return 1
    text = rp.read_text(encoding="utf-8-sig")
    sec = sections(text)
    found = {}
    for name in SECTIONS:
        key = next((h for h in sec if name.lower() in h.lower()), None)
        found[name] = sec.get(key, "") if key else None
        if key is None:
            fails.append(f"REPORT thiếu mục “{name}”")
        elif name != "Thử nghiệm" and len(found[name].split()) < 10:
            fails.append(f"mục “{name}” gần như trống ({len(found[name].split())} từ)")
    if text.lstrip().startswith("# <"):
        fails.append("đặt tên app ở dòng tiêu đề đầu REPORT")
    measure = found.get("Đo trung thực") or ""
    claims = re.split(r"[\n;]|,(?=\s)", measure)
    claims.extend(LEGACY_TEST_SUMMARY.findall(measure))
    legacy_metric = any(
        TEST_CONTEXT.search(claim) and not OTHER_CONTEXT.search(claim) and COMMON_METRIC.search(claim)
        for claim in claims
    )
    if not (TEST_METRIC.search(measure) or legacy_metric):
        fails.append("mục “Đo trung thực” cần metric và giá trị trên test, ví dụ: Kết quả test: Accuracy = 0.87")
    files = submission_files()
    app = found.get("App") or ""
    demos = demo_files(files, app)
    links = demo_links(app)
    if not demos and not links:
        fails.append("không thấy demo: dùng docs/demo.<đuôi file>, docs/demo/ hoặc khai báo Demo: ở mục App")
    if found.get("Cách chạy") is not None and "```" not in text.split("Cách chạy", 1)[-1]:
        infos.append("mục “Cách chạy” nên có khối lệnh ``` để người khác copy")
    if "![" not in measure:
        infos.append("mục 4 nên kèm ảnh nếu có lỗi trên test")
    big = [p for p in files if p.stat().st_size > 50_000_000]
    for p in big:
        fails.append(f"file > 50 MB: {p.relative_to(ROOT)} (để trên Drive / Hugging Face / Release, dán link)")
    for f in fails:
        print("FAIL ", f)
    for i in infos:
        print("INFO ", i)
    status = "CHƯA ĐẠT KIỂM TRA ĐỊNH DẠNG" if fails else "ĐẠT KIỂM TRA ĐỊNH DẠNG"
    print(f"\n{status} · {len(fails)} lỗi, {len(demos)} file demo, {len(links)} link")
    if not fails:
        print("Chạy lại app, mở log và kiểm quyền mở các link trước khi nộp.")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
