"""Xuất notebook marimo sang Jupyter (.ipynb) để mở trên Google Colab.

Giảng viên cho phép dùng Colab thay Molab khi tài khoản Molab còn ở waitlist. Script này
chạy ``marimo export ipynb`` cho từng notebook, giữ output của lần chạy trên máy, rồi chèn
ở đầu một ô khởi tạo. Trên Colab, ô đó tải repo, cài ``requirements.txt`` và chuyển vào
thư mục ``notebooks/`` để các dòng ``from src...`` chạy được. Chạy trên máy (Jupyter), ô đó
chỉ chuyển thư mục làm việc về ``notebooks/``.

File ra nằm ở ``notebooks/colab/<tên>.ipynb``. Link Colab có dạng
``https://colab.research.google.com/github/<owner>/<repo>/blob/main/notebooks/colab/<tên>.ipynb``.

Cần thêm ``nbformat`` (``pip install nbformat``). Chạy từ gốc repo::

    .venv/Scripts/python scripts/export_colab.py 02_orl_faces 04_new_dataset
    .venv/Scripts/python scripts/export_colab.py --no-outputs 01_synthetic

Mặc định notebook được chạy lại để lấy output (``--include-outputs`` của marimo), nên lệnh
mất bằng thời gian Run All của notebook.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/AIVIETNAM-AIO-Heart208/19-Clustering.git"

SETUP_MD = """\
**Chạy notebook này.** Notebook gốc viết bằng marimo (`notebooks/{name}.py`); bản `.ipynb` này
được xuất tự động bằng `scripts/export_colab.py` và giữ output của lần chạy trên máy nhóm.
Trên Colab, chọn *Runtime → Run all*: ô đầu tiên tải repo, cài thư viện trong
`requirements.txt` rồi chạy tiếp các ô bên dưới. Dữ liệu được tải tự động ở lần chạy đầu."""

SETUP_CODE = f"""\
# Ô khởi tạo: trên Colab tải repo và cài thư viện; trên máy chỉ chuyển vào thư mục notebooks/.
import os
import pathlib
import subprocess
import sys

if "google.colab" in sys.modules:
    _repo = pathlib.Path("/content/19-Clustering")
    if not _repo.is_dir():
        subprocess.run(["git", "clone", "--depth", "1", "{REPO_URL}", str(_repo)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(_repo / "requirements.txt")], check=True)
else:
    _here = pathlib.Path.cwd()
    _repo = next(p for p in [_here, *_here.parents] if (p / "src").is_dir() and (p / "notebooks").is_dir())
os.chdir(_repo / "notebooks")
print("Thư mục làm việc:", os.getcwd())"""


def _clean_outputs(nb: nbformat.NotebookNode) -> None:
    """Bỏ output stderr (cảnh báo thư viện, log W&B) và thay đường dẫn máy bằng ``<repo>``.

    Output của lần chạy trên máy chứa đường dẫn tuyệt đối của thư mục repo; bản đăng công
    khai không cần các đường dẫn này.
    """
    roots = {str(ROOT), str(ROOT).replace("\\", "/"), str(ROOT).replace("\\", "\\\\")}
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        kept = []
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream" and out.get("name") == "stderr":
                continue
            if out.get("output_type") == "stream":
                for r in roots:
                    out["text"] = out["text"].replace(r, "<repo>")
            for mime, value in out.get("data", {}).items():
                if isinstance(value, str):
                    for r in roots:
                        value = value.replace(r, "<repo>")
                    out["data"][mime] = value
            kept.append(out)
        cell["outputs"] = kept


def export(name: str, include_outputs: bool) -> Path:
    """Xuất ``notebooks/<name>.py`` thành ``notebooks/colab/<name>.ipynb``.

    Args:
        name: Tên notebook, không có đuôi ``.py``.
        include_outputs: Chạy notebook để giữ output trong file ``.ipynb``.

    Returns:
        Đường dẫn file ``.ipynb`` đã ghi.
    """
    src = ROOT / "notebooks" / f"{name}.py"
    dst = ROOT / "notebooks" / "colab" / f"{name}.ipynb"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / f"{name}.ipynb"
        cmd = [sys.executable, "-m", "marimo", "export", "ipynb", str(src), "-o", str(raw)]
        if include_outputs:
            cmd.append("--include-outputs")
        subprocess.run(cmd, check=True, cwd=ROOT / "notebooks")
        nb = nbformat.read(raw, as_version=4)
    _clean_outputs(nb)
    nb.cells[:0] = [
        nbformat.v4.new_markdown_cell(SETUP_MD.format(name=name)),
        nbformat.v4.new_code_cell(SETUP_CODE),
    ]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["colab"] = {"provenance": []}
    nbformat.validate(nb)
    nbformat.write(nb, dst)
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="+", help="Tên notebook trong notebooks/, ví dụ 02_orl_faces")
    parser.add_argument("--no-outputs", action="store_true", help="Không chạy notebook, chỉ xuất mã")
    args = parser.parse_args()
    for name in args.names:
        path = export(name, include_outputs=not args.no_outputs)
        print(f"Đã ghi {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
