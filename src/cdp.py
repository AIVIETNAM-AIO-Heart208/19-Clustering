"""Triển khai thuật toán CDP (Clustering by Fast Search and Find of Density Peaks).

Căn cứ khoa học: Rodriguez & Laio (2014), *Clustering by fast search and find of density peaks*,
*Science* 344(6191), 1492–1496 (DOI: ``10.1126/science.1242072``).

Quy ước tái hiện cho Hình 1 (DS1–DS3):
- Khoảng cách cắt ``d_c`` đặt tại phân vị ``percent`` của các khoảng cách cặp điểm dương
  (mặc định ``percent=2.0`` theo khuyến nghị 1%–2% của bài gốc).
- Mật độ cục bộ ``rho_i`` dùng nhân Gauss ``sum_{j != i} exp(-(d_ij / d_c)^2)`` (hoặc nhân bậc
  thang ``cutoff`` nếu chỉ định), tránh nhiều giá trị mật độ đồng hạng trên dữ liệu cỡ vừa.
- Khoảng cách tới điểm mật độ cao hơn ``delta_i = min_{j: rank(j) < rank(i)} d_ij`` theo thứ tự
  ``rho`` giảm dần (phá hòa xác định theo thứ tự từ điển tọa độ); điểm đứng đầu nhận
  ``delta = max_j d_ij``.
- Chọn tâm: lấy ``n_clusters`` điểm có điểm quyết định ``gamma_i = rho_i * delta_i`` lớn nhất
  (công khai việc dùng số lớp thật làm số tâm, tương tự K-means trong Hình 1).
- Gán nhãn một lượt theo thứ tự ``rho`` giảm dần: mỗi điểm không phải tâm nhận nhãn của láng
  giềng gần nhất có mật độ cao hơn.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = ["cdp"]

_DEFAULT_CHUNK_SIZE = 512


def _validate_points(X: Any) -> np.ndarray:
    """Kiểm tra ma trận tọa độ hữu hạn 2 chiều."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(f"X phải là mảng 2 chiều có ít nhất 2 điểm, nhận được shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("X chứa giá trị NaN hoặc vô hạn.")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _estimate_dc(X: np.ndarray, percent: float, chunk_size: int) -> float:
    """Tính khoảng cách cắt ``d_c`` tại phân vị ``percent`` của các khoảng cách cặp ``i < j``."""
    if not (0.0 < percent < 100.0):
        raise ValueError(f"percent phải nằm trong (0, 100), nhận được {percent!r}.")
    n = X.shape[0]
    sq_norms = np.einsum("ij,ij->i", X, X)
    # Với n <= 8000, thu thập khoảng cách cặp bằng float32 để tiết kiệm bộ nhớ (~100 MB trên DS3).
    total_pairs = n * (n - 1) // 2
    dists = np.empty(total_pairs, dtype=np.float32)
    pos = 0
    for a0 in range(0, n, chunk_size):
        a1 = min(a0 + chunk_size, n)
        for b0 in range(a0, n, chunk_size):
            b1 = min(b0 + chunk_size, n)
            sq = sq_norms[a0:a1, None] + sq_norms[None, b0:b1] - 2.0 * (X[a0:a1] @ X[b0:b1].T)
            np.maximum(sq, 0.0, out=sq)
            block = np.sqrt(sq)
            if a0 == b0:
                iu = np.triu_indices(a1 - a0, k=1)
                vals = block[iu]
            else:
                vals = block.ravel()
            m = vals.size
            dists[pos : pos + m] = vals.astype(np.float32, copy=False)
            pos += m

    kth = max(0, min(total_pairs - 1, int(round(total_pairs * (percent / 100.0))) - 1))
    dc = float(np.partition(dists, kth)[kth])
    if dc <= 0.0:
        positive = dists[dists > 0.0]
        if positive.size == 0:
            raise ValueError("Mọi cặp điểm đều có khoảng cách bằng 0, không xác định được d_c.")
        dc = float(np.min(positive))
    return dc


def cdp(
    X: Any,
    *,
    n_clusters: int,
    percent: float = 2.0,
    kernel: str = "gaussian",
    dc: float | None = None,
    return_details: bool = False,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Phân cụm bằng Clustering by Fast Search and Find of Density Peaks (Rodriguez & Laio, 2014).

    Args:
        X: Ma trận tọa độ đầu vào shape ``(n, d)``.
        n_clusters: Số tâm cụm cần chọn theo giá trị ``gamma_i = rho_i * delta_i`` lớn nhất.
        percent: Phân vị khoảng cách cặp dùng để ước lượng ``d_c`` khi ``dc=None`` (mặc định 2.0%).
        kernel: Nhân tính mật độ cục bộ, ``"gaussian"`` hoặc ``"cutoff"``.
        dc: Khoảng cách cắt chỉ định trực tiếp (dương); nếu ``None`` sẽ ước lượng từ ``percent``.
        return_details: Nếu ``True``, trả ``(labels, details)`` kèm ``dc``, ``rho``, ``delta``,
            ``gamma``, ``centers`` và ``nearest_higher``.
        chunk_size: Kích thước lô dòng để tính khoảng cách theo khối, tránh cấp phát ma trận ``n x n``.

    Returns:
        Mảng nhãn cụm nguyên shape ``(n,)`` đánh số từ 1 đến ``n_clusters`` (hoặc kèm ``details``).

    Raises:
        ValueError: Nếu ``X``, ``n_clusters``, ``percent``, ``dc`` hoặc ``kernel`` không hợp lệ.
    """
    pts = _validate_points(X)
    n = pts.shape[0]
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, (int, np.integer)):
        raise ValueError(f"n_clusters phải là số nguyên, nhận được {n_clusters!r}.")
    n_clusters = int(n_clusters)
    if not (1 <= n_clusters <= n):
        raise ValueError(f"n_clusters={n_clusters} phải nằm trong [1, {n}].")
    if kernel not in ("gaussian", "cutoff"):
        raise ValueError(f"kernel phải là 'gaussian' hoặc 'cutoff', nhận được {kernel!r}.")

    if dc is None:
        dc_val = _estimate_dc(pts, percent=percent, chunk_size=chunk_size)
    else:
        dc_val = float(dc)
        if not math.isfinite(dc_val) or dc_val <= 0.0:
            raise ValueError(f"dc phải dương và hữu hạn, nhận được {dc!r}.")

    sq_norms = np.einsum("ij,ij->i", pts, pts)

    # Bước 1: Tính mật độ cục bộ rho_i theo khối.
    rho = np.zeros(n, dtype=np.float64)
    inv_dc2 = 1.0 / (dc_val * dc_val)
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        sq = sq_norms[start:stop, None] + sq_norms[None, :] - 2.0 * (pts[start:stop] @ pts.T)
        np.maximum(sq, 0.0, out=sq)
        if kernel == "gaussian":
            w = np.exp(-sq * inv_dc2)
            # Bỏ phần tử đường chéo (j == i)
            w[np.arange(stop - start), np.arange(start, stop)] = 0.0
            rho[start:stop] = w.sum(axis=1)
        else:
            mask = sq < (dc_val * dc_val)
            mask[np.arange(stop - start), np.arange(start, stop)] = False
            rho[start:stop] = mask.sum(axis=1, dtype=np.float64)

    # Sắp giảm dần theo rho, phá hòa xác định theo thứ tự từ điển tọa độ rồi chỉ số hàng.
    keys = [np.arange(n)] + [pts[:, col] for col in range(pts.shape[1] - 1, -1, -1)] + [-rho]
    order = np.lexsort(tuple(keys))
    pts_ord = pts[order]
    sq_ord = sq_norms[order]

    # Bước 2: Với mỗi điểm ở thứ hạng r > 0, tìm điểm gần nhất có thứ hạng < r (mật độ cao hơn).
    delta_ord = np.empty(n, dtype=np.float64)
    nh_ord = np.full(n, -1, dtype=np.int64)

    # Điểm mật độ cao nhất (r = 0): delta = max khoảng cách tới mọi điểm khác.
    sq0 = sq_ord[0] + sq_ord - 2.0 * (pts_ord @ pts_ord[0])
    np.maximum(sq0, 0.0, out=sq0)
    delta_ord[0] = float(np.sqrt(sq0.max()))

    for start in range(1, n, chunk_size):
        stop = min(start + chunk_size, n)
        # Chỉ cần so với các điểm đứng trước (chỉ số 0 .. stop - 1).
        sq = sq_ord[start:stop, None] + sq_ord[None, :stop] - 2.0 * (pts_ord[start:stop] @ pts_ord[:stop].T)
        np.maximum(sq, 0.0, out=sq)
        # Cột j >= hàng r (tức j >= start + local_r) đặt +inf để chỉ xét điểm có hạng nhỏ hơn.
        local_rows = np.arange(stop - start)[:, None]
        cols = np.arange(stop)[None, :]
        sq[cols >= (start + local_rows)] = np.inf
        best_j = np.argmin(sq, axis=1)
        best_sq = sq[np.arange(stop - start), best_j]
        delta_ord[start:stop] = np.sqrt(best_sq)
        nh_ord[start:stop] = best_j

    # Ánh xạ lại về chỉ số hàng gốc.
    delta = np.empty(n, dtype=np.float64)
    delta[order] = delta_ord
    nearest_higher = np.full(n, -1, dtype=np.int64)
    nearest_higher[order[1:]] = order[nh_ord[1:]]

    # Bước 3: Chọn n_clusters tâm có gamma = rho * delta lớn nhất.
    gamma = rho * delta
    center_order = np.argsort(-gamma, kind="mergesort")
    centers = center_order[:n_clusters]

    # Đánh số tâm từ 1..n_clusters theo thứ tự từ điển tọa độ của tâm cho dễ đối chiếu.
    center_lex = np.lexsort(tuple(pts[centers, col] for col in range(pts.shape[1] - 1, -1, -1)))
    centers = centers[center_lex]

    labels = np.zeros(n, dtype=np.int64)
    for cid, c_idx in enumerate(centers, start=1):
        labels[c_idx] = cid

    # Bước 4: Gán nhãn một lượt theo thứ tự mật độ giảm dần.
    for idx in order:
        if labels[idx] == 0:
            labels[idx] = labels[nearest_higher[idx]]

    if not return_details:
        return labels

    details: dict[str, Any] = {
        "dc": dc_val,
        "percent": percent,
        "kernel": kernel,
        "rho": rho,
        "delta": delta,
        "gamma": gamma,
        "centers": centers,
        "nearest_higher": nearest_higher,
        "n_clusters": n_clusters,
    }
    return labels, details
