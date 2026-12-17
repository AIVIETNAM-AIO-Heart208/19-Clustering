"""Kiểm SHA-256 của dữ liệu đã tải về ``data/`` với danh sách ``data/SHA256SUMS``.

Chạy từ thư mục gốc repo, sau khi các notebook đã tải dữ liệu::

    python scripts/verify_data.py

Danh sách theo định dạng của ``sha256sum`` (mỗi dòng ``<mã băm> *<đường dẫn>``), nên trên
Git Bash cũng kiểm được bằng ``sha256sum -c data/SHA256SUMS``.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    lines = (ROOT / "data" / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    missing, wrong = [], []
    for line in filter(None, (s.strip() for s in lines)):
        expected, name = line.split(maxsplit=1)
        path = ROOT / name.lstrip("*")
        if not path.exists():
            missing.append(name)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            wrong.append(name)
    print(f"{len(lines) - len(missing) - len(wrong)}/{len(lines)} file khớp SHA-256.")
    for name in missing:
        print(f"Thiếu: {name}")
    for name in wrong:
        print(f"Sai mã băm: {name}")
    return 1 if missing or wrong else 0


if __name__ == "__main__":
    sys.exit(main())
