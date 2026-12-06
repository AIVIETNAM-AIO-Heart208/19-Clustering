"""Hiển thị bảng trong notebook dưới dạng Markdown.

Bảng ``mo.ui.table`` của marimo không hiện khi notebook được xuất sang Jupyter để mở trên
Colab. Bảng Markdown hiện được ở cả marimo, Jupyter, Colab và GitHub.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

__all__ = ["md_table"]


def _cell(value: object) -> str:
    if isinstance(value, float):
        text = f"{value:.4f}"
    else:
        text = str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def md_table(rows: Iterable[Mapping[str, object]], columns: list[str] | None = None) -> str:
    """Đổi danh sách dict thành bảng Markdown.

    Args:
        rows: Các hàng, mỗi hàng là một dict từ tên cột sang giá trị. Số thực được làm tròn
            4 chữ số.
        columns: Thứ tự cột; mặc định lấy theo khóa của hàng đầu tiên rồi thêm khóa mới
            xuất hiện ở các hàng sau.

    Returns:
        Chuỗi Markdown; chuỗi rỗng nếu không có hàng nào.
    """
    rows = list(rows)
    if not rows:
        return ""
    if columns is None:
        columns = list(dict.fromkeys(k for r in rows for k in r))
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    lines += ["| " + " | ".join(_cell(r.get(c, "")) for c in columns) + " |" for r in rows]
    return "\n".join(lines)
