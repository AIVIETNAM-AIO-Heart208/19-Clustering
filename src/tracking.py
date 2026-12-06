"""Quy ước ghi thực nghiệm lên Weights & Biases cho cả nhóm.

Mỗi lần chạy một phương pháp trên một bộ dữ liệu với một seed là một run:

- ``project``: ``WANDB_PROJECT`` hoặc ``cdc-clustering``; ``entity`` lấy từ ``WANDB_ENTITY``.
- ``group`` = tên bộ dữ liệu, ``job_type`` = tên phương pháp, để lọc và so sánh trên web.
- ``name`` = ``<notebook>/<dataset>/<method>/seed<seed>``.
- ``config``: ``notebook``, ``dataset``, ``method``, ``seed``, ``params`` (tham số phương
  pháp) và ``env`` (phiên bản Python, thư viện, hệ điều hành, commit git).
- ``summary``: ``ACC``, ``NMI``, ``ARI``, ``n_clusters``, cộng thêm ``paper/<độ đo>`` và
  ``deviation/<độ đo>`` khi có số liệu bài báo để so sánh.

Khi máy chưa đăng nhập W&B, run tự chuyển sang chế độ offline và lưu ở ``wandb/``; đồng bộ
lên sau bằng ``wandb sync wandb/offline-run-*``.
"""

from __future__ import annotations

import os
import platform
import subprocess
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

import numpy as np

from .metrics import evaluate, relative_deviation

__all__ = [
    "DEFAULT_PROJECT",
    "environment_info",
    "log_figure",
    "log_paper_comparison",
    "log_result",
    "log_table",
    "tracked_run",
]

DEFAULT_PROJECT = "cdc-clustering"
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PACKAGES = ("numpy", "scipy", "scikit-learn", "umap-learn", "matplotlib", "marimo", "wandb")


def environment_info() -> dict[str, str]:
    """Thông tin môi trường để ghi vào config, phục vụ phân tích sai lệch.

    Returns:
        Dict gồm phiên bản Python, hệ điều hành, phiên bản các thư viện chính (``"n/a"``
        nếu chưa cài) và commit git hiện tại (``"n/a"`` nếu không đọc được).
    """
    info = {"python": platform.python_version(), "os": platform.platform()}
    for pkg in _PACKAGES:
        try:
            info[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            info[pkg] = "n/a"
    try:
        info["git_commit"] = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_REPO_ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        info["git_commit"] = "n/a"
    return info


def _resolve_mode(mode: str | None) -> str:
    """Chọn chế độ chạy: tham số, rồi ``WANDB_MODE``, rồi online nếu đã đăng nhập.

    Args:
        mode: ``"online"``, ``"offline"``, ``"disabled"`` hoặc ``None`` để tự chọn.

    Returns:
        Chế độ dùng cho ``wandb.init``.
    """
    if mode:
        return mode
    if os.environ.get("WANDB_MODE"):
        return os.environ["WANDB_MODE"]
    if os.environ.get("WANDB_API_KEY"):
        return "online"
    import netrc

    for name in ("_netrc", ".netrc"):
        path = Path.home() / name
        try:
            if path.exists() and netrc.netrc(path).authenticators("api.wandb.ai"):
                return "online"
        except (netrc.NetrcParseError, OSError):
            pass
    # Chỉ dùng ASCII: console Windows mặc định (cp1252) không in được tiếng Việt có dấu.
    print("W&B: not logged in, saving run offline in wandb/ (upload later with `wandb sync`).")
    return "offline"


@contextmanager
def tracked_run(
    notebook: str,
    dataset: str,
    method: str,
    params: dict | None = None,
    seed: int | None = None,
    tags: list[str] | None = None,
    mode: str | None = None,
):
    """Mở một run W&B theo quy ước nhóm và luôn đóng run khi ra khỏi khối ``with``.

    Ví dụ::

        with tracked_run("01_synthetic", "DS2", "DBSCAN", {"eps": 0.8, "min_samples": 4}) as run:
            log_result(run, y, labels)

    Args:
        notebook: Tên notebook, ví dụ ``"02_orl_faces"``.
        dataset: Tên bộ dữ liệu, ví dụ ``"ORL"``.
        method: Tên phương pháp, ví dụ ``"CDC"``, ``"K-means"``.
        params: Tham số phương pháp và tiền xử lý.
        seed: Seed của lần chạy, nếu có.
        tags: Nhãn bổ sung.
        mode: Chế độ W&B; ``None`` để tự chọn (xem :func:`_resolve_mode`).

    Yields:
        Đối tượng ``wandb.Run``.
    """
    import wandb

    run = wandb.init(
        project=os.environ.get("WANDB_PROJECT", DEFAULT_PROJECT),
        entity=os.environ.get("WANDB_ENTITY") or None,
        group=dataset,
        job_type=method,
        name=f"{notebook}/{dataset}/{method}" + (f"/seed{seed}" if seed is not None else ""),
        tags=tags,
        config={
            "notebook": notebook,
            "dataset": dataset,
            "method": method,
            "seed": seed,
            "params": params or {},
            "env": environment_info(),
        },
        mode=_resolve_mode(mode),
        dir=str(_REPO_ROOT),
        reinit="finish_previous",
    )
    try:
        yield run
    finally:
        run.finish()


def log_result(run, y_true, y_pred, extra: dict | None = None) -> dict[str, float]:
    """Tính ACC, NMI, ARI, số cụm và ghi vào summary của run.

    Nếu ``y_pred`` có nhãn ``-1`` (nhiễu DBSCAN), độ đo được chấm với mỗi điểm nhiễu là một
    cụm riêng; ``n_clusters`` chỉ đếm cụm thật và có thêm ``noise_fraction``.

    Args:
        run: Run W&B đang mở.
        y_true: Nhãn thật.
        y_pred: Nhãn dự đoán, có thể chứa ``-1``.
        extra: Giá trị bổ sung, ví dụ ``{"runtime_s": 1.2}``.

    Returns:
        Dict các độ đo đã ghi.
    """
    from .baselines import noise_as_singletons

    y_pred = np.asarray(y_pred)
    noise = y_pred == -1
    scores = evaluate(y_true, noise_as_singletons(y_pred) if noise.any() else y_pred)
    if noise.any():
        scores["n_clusters"] = int(np.unique(y_pred[~noise]).size)
        scores["noise_fraction"] = float(noise.mean())
    if extra:
        scores.update(extra)
    run.summary.update(scores)
    return scores


def log_paper_comparison(run, ours: dict[str, float], paper: dict[str, float], source: str) -> dict:
    """Ghi số liệu bài báo và độ lệch so với kết quả nhóm.

    Args:
        run: Run W&B đang mở.
        ours: Kết quả nhóm, ví dụ ``{"ARI": 0.88}``.
        paper: Số liệu bài báo cùng khóa, ví dụ ``{"ARI": 0.9202}``.
        source: Nguồn số liệu, ví dụ ``"Bài, văn bản mục ORL (giá trị tốt nhất)"`` hoặc
            ``"Hình 5d, đọc xấp xỉ ±0.02"``.

    Returns:
        Dict đã ghi, gồm ``paper/<khóa>``, ``deviation/<khóa>`` và ``deviation_kind/<khóa>``.
    """
    logged = {"paper_source": source}
    for key, value in paper.items():
        if key not in ours:
            continue
        dev, kind = relative_deviation(ours[key], value)
        logged[f"paper/{key}"] = value
        logged[f"deviation/{key}"] = dev
        logged[f"deviation_kind/{key}"] = kind
    run.summary.update(logged)
    return logged


def log_table(run, name: str, rows: list[dict]) -> None:
    """Ghi một bảng, ví dụ kết quả dò lưới DBSCAN, thành ``wandb.Table``.

    Args:
        run: Run W&B đang mở.
        name: Tên bảng.
        rows: Danh sách dict có cùng khóa.
    """
    import wandb

    if not rows:
        return
    columns = list(rows[0])
    data = [[_to_builtin(row[c]) for c in columns] for row in rows]
    run.log({name: wandb.Table(columns=columns, data=data)})


def log_figure(run, name: str, fig) -> None:
    """Ghi hình matplotlib thành ảnh.

    Args:
        run: Run W&B đang mở.
        name: Tên ảnh.
        fig: Đối tượng ``matplotlib.figure.Figure``.
    """
    import wandb

    run.log({name: wandb.Image(fig)})


def _to_builtin(value):
    """Đổi số NumPy sang kiểu Python để ``wandb.Table`` nhận được."""
    return value.item() if isinstance(value, np.generic) else value
