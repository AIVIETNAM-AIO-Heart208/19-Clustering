"""Triển khai thuật toán CDC 2D từ mô tả khoa học trong bài báo (Peng và cộng sự, 2022).

Thuật toán tuân thủ đặc tả trong ``docs/implementation_spec.md`` và ``docs/methodology.md``:
1. Gộp các hàng đồng vị trí theo tọa độ float64 hữu hạn, sắp theo thứ tự từ điển ``(x, y)``.
2. Tìm ``k`` láng giềng gần nhất (loại tâm) bằng chuẩn Euclid ổn định số (``np.hypot``),
   phá hòa theo thứ tự từ điển của tọa độ.
3. Tính độ đo trung tâm hướng (Direction Centrality Metric, DCM) trong 2D từ khoảng góc tuần
   hoàn với tổng có bù sai số (``math.fsum``).
4. Chia điểm nội bộ và điểm biên theo tỷ lệ ``ratio`` (đúng ``floor(n * ratio)`` theo giá trị
   thập phân) hoặc theo ngưỡng ``threshold`` (``D_i <= threshold``).
5. Tính bán kính với tới (khoảng cách đến điểm biên gần nhất) cho từng vị trí nội bộ.
6. Dựng đồ thị nội bộ trên mọi cặp thỏa ``d(x_i, x_j) <= r_i + r_j`` và tìm thành phần liên
   thông bằng Union-Find, đánh số từ 1 theo tọa độ nhỏ nhất của mỗi thành phần.
7. Gán mỗi vị trí biên theo nhãn của vị trí nội bộ gần nhất (phá hòa theo tọa độ), rồi ánh
   xạ nhãn và chi tiết trở lại ``N`` hàng đầu vào gốc.
"""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_FLOOR
from typing import Any

import numpy as np

__all__ = [
    "assign_boundary_points",
    "cdc",
    "compute_dcm_2d",
    "compute_reachable_radii",
    "connect_internal_points",
    "deduplicate_points",
    "find_knn_2d",
    "split_internal_boundary",
]

_EPS64 = float(np.finfo(np.float64).eps)
_DEFAULT_CHUNK_SIZE = 512


def _validate_coordinates_2d(X: Any) -> np.ndarray:
    """Chuyển đầu vào sang mảng float64 hai cột và kiểm tra tính hữu hạn.

    Args:
        X: Dữ liệu tọa độ đầu vào dạng mảng hai chiều ``(N, 2)``.

    Returns:
        Mảng ``np.ndarray`` kiểu ``float64`` shape ``(N, 2)``, đã chuẩn hóa ``-0.0`` về ``0.0``.

    Raises:
        ValueError: Nếu ``X`` không có shape ``(N, 2)``, rỗng, hoặc chứa giá trị không hữu hạn.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"X phải là mảng 2 chiều có đúng 2 cột, nhận được shape {arr.shape}.")
    if arr.shape[0] == 0:
        raise ValueError("X không được rỗng.")
    if not np.isfinite(arr).all():
        raise ValueError("X chứa giá trị NaN hoặc vô hạn.")
    # Chuẩn hóa -0.0 thành +0.0 để so sánh và sắp từ điển nhất quán.
    return np.where(arr == 0.0, 0.0, arr)


def _pairwise_hypot_block(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính khối khoảng cách Euclid giữa hai tập điểm 2D bằng ``np.hypot`` và kiểm tra hữu hạn.

    Args:
        A: Tọa độ tập thứ nhất shape ``(m, 2)``.
        B: Tọa độ tập thứ hai shape ``(p, 2)``.

    Returns:
        Ma trận khoảng cách shape ``(m, p)`` kiểu ``float64``.

    Raises:
        ValueError: Nếu hiệu tọa độ hoặc khoảng cách xuất hiện giá trị không hữu hạn.
    """
    dx = B[None, :, 0] - A[:, None, 0]
    dy = B[None, :, 1] - A[:, None, 1]
    if not (np.isfinite(dx).all() and np.isfinite(dy).all()):
        raise ValueError("Hiệu tọa độ bị tràn số (không hữu hạn) khi tính khoảng cách.")
    dist = np.hypot(dx, dy)
    if not np.isfinite(dist).all():
        raise ValueError("Khoảng cách Euclid bị tràn số (không hữu hạn).")
    return dist


def deduplicate_points(X: Any) -> tuple[np.ndarray, np.ndarray]:
    """Gộp các hàng đồng vị trí thành tập vị trí phân biệt đã sắp theo thứ tự từ điển ``(x, y)``.

    Args:
        X: Ma trận tọa độ gốc shape ``(N, 2)``.

    Returns:
        Cặp ``(unique_coords, inverse_indices)`` trong đó:
        - ``unique_coords`` có shape ``(n, 2)``, sắp tăng dần theo ``(x, y)``;
        - ``inverse_indices`` có shape ``(N,)``, ánh xạ mỗi hàng gốc sang chỉ số trong
          ``unique_coords``.
    """
    coords = _validate_coordinates_2d(X)
    # np.unique(..., axis=0) sắp các hàng tăng dần theo thứ tự từ điển của từng cột.
    unique_coords, inverse_indices = np.unique(coords, axis=0, return_inverse=True)
    return np.ascontiguousarray(unique_coords, dtype=np.float64), inverse_indices.astype(np.int64, copy=False)


def find_knn_2d(
    unique_coords: np.ndarray,
    k: int,
    *,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
) -> np.ndarray:
    """Tìm ``k`` láng giềng gần nhất (loại chính tâm) cho từng vị trí phân biệt 2D.

    Khi hòa khoảng cách, phá hòa xác định theo thứ tự từ điển ``(x, y)`` của tọa độ láng giềng.

    Args:
        unique_coords: Mảng tọa độ phân biệt shape ``(n, 2)`` kiểu ``float64`` (nên đã sắp từ điển).
        k: Số láng giềng nguyên thỏa ``2 <= k < n``.
        chunk_size: Kích thước lô dòng khi quét khoảng cách để giới hạn bộ nhớ phụ.

    Returns:
        Mảng chỉ số nguyên shape ``(n, k)`` trỏ vào các hàng của ``unique_coords``.

    Raises:
        ValueError: Nếu ``k`` không hợp lệ hoặc khoảng cách giữa hai vị trí phân biệt suy biến về 0.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k phải là số nguyên, nhận được {k!r}.")
    k = int(k)
    n = unique_coords.shape[0]
    if k < 2 or k >= n:
        raise ValueError(
            f"Tham số k={k} ngoài miền hợp lệ [2, {n - 1}] trên {n} vị trí phân biệt."
        )

    # Sắp chỉ số theo thứ tự từ điển nếu đầu vào chưa được sắp sẵn.
    lex_order = np.lexsort((unique_coords[:, 1], unique_coords[:, 0]))
    is_sorted = bool(np.array_equal(lex_order, np.arange(n)))
    ordered_coords = unique_coords if is_sorted else unique_coords[lex_order]

    knn_ordered = np.empty((n, k), dtype=np.int64)
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        block = _pairwise_hypot_block(ordered_coords[start:stop], ordered_coords)
        rows = np.arange(stop - start)
        cols = np.arange(start, stop)
        # Đặt đường chéo là +inf để loại chính tâm, sau đó kiểm tra mọi khoảng cách ngoài đường chéo > 0.
        block[rows, cols] = np.inf
        if np.any(block == 0.0):
            raise ValueError(
                "Khoảng cách giữa hai vị trí phân biệt bị làm tròn về 0.0 trong float64."
            )
        # Sắp ổn định (mergesort) bảo toàn thứ tự chỉ số tăng dần = thứ tự từ điển (x, y) khi hòa.
        order = np.argsort(block, axis=1, kind="mergesort")
        knn_ordered[start:stop] = order[:, :k]

    if is_sorted:
        return knn_ordered
    # Ánh xạ ngược về thứ tự hàng ban đầu của unique_coords.
    knn_orig = np.empty((n, k), dtype=np.int64)
    knn_orig[lex_order] = lex_order[knn_ordered]
    return knn_orig


def compute_dcm_2d(unique_coords: np.ndarray, knn_indices: np.ndarray) -> np.ndarray:
    """Tính độ đo trung tâm hướng (DCM) chuẩn hóa trong ``[0, 1]`` cho dữ liệu 2D.

    Sử dụng khoảng góc tuần hoàn trên ``[0, 2*pi)``, cộng bình phương độ lệch bằng ``math.fsum``
    để hạn chế sai số tích lũy, và kẹp sai số làm tròn tối đa ``8 * eps_64`` quanh ``[0, 1]``.

    Args:
        unique_coords: Tọa độ phân biệt shape ``(n, 2)``.
        knn_indices: Chỉ số ``k`` láng giềng của từng điểm shape ``(n, k)``.

    Returns:
        Mảng ``float64`` shape ``(n,)`` chứa giá trị DCM chuẩn hóa.

    Raises:
        ValueError: Nếu xuất hiện vectơ hướng bằng 0 hoặc DCM vượt ngoài biên dung sai số học.
    """
    n, k = knn_indices.shape
    if k < 2:
        raise ValueError(f"DCM 2D yêu cầu k >= 2, nhận được k={k}.")

    two_pi = 2.0 * math.pi
    mean_gap = two_pi / k
    denom = 4.0 * (k - 1) * (math.pi ** 2)
    tol = 8.0 * _EPS64

    neighbors = unique_coords[knn_indices]
    dx = neighbors[:, :, 0] - unique_coords[:, None, 0]
    dy = neighbors[:, :, 1] - unique_coords[:, None, 1]
    if not (np.isfinite(dx).all() and np.isfinite(dy).all()):
        raise ValueError("Hiệu tọa độ không hữu hạn khi tính hướng DCM.")
    if np.any((dx == 0.0) & (dy == 0.0)):
        raise ValueError("Tồn tại vectơ hướng bằng 0 khi tính DCM 2D.")

    angles = np.mod(np.arctan2(dy, dx), two_pi)
    angles = np.where((angles == two_pi) | (angles == 0.0), 0.0, angles)
    angles.sort(axis=1)

    dcm = np.empty(n, dtype=np.float64)
    for i in range(n):
        row = angles[i]
        gaps = [float(row[t + 1] - row[t]) for t in range(k - 1)]
        gaps.append((two_pi - float(row[k - 1])) + float(row[0]))
        sq_sum = math.fsum((gap - mean_gap) ** 2 for gap in gaps)
        val = (k * sq_sum) / denom
        if not math.isfinite(val) or val < -tol or val > 1.0 + tol:
            raise ValueError(
                f"Giá trị DCM không hợp lệ tại vị trí {i}: {val!r} (ngoài [-{tol}, 1+{tol}])."
            )
        if val < 0.0:
            val = 0.0
        elif val > 1.0:
            val = 1.0
        dcm[i] = val
    return dcm


def split_internal_boundary(
    dcm_u: np.ndarray,
    *,
    ratio: float | None = None,
    threshold: float | None = None,
    unique_coords: np.ndarray | None = None,
) -> np.ndarray:
    """Phân chia tập vị trí thành điểm nội bộ (``True``) và điểm biên (``False``).

    - Chế độ ``ratio``: chọn đúng ``m = floor(n * ratio)`` (tính theo giá trị thập phân chính xác
      của ``ratio``) vị trí có DCM nhỏ nhất; phá hòa theo thứ tự từ điển tọa độ.
    - Chế độ ``threshold``: chọn nội bộ khi ``D_i <= threshold`` theo Note 2 của bài báo.

    Args:
        dcm_u: Vector DCM shape ``(n,)``.
        ratio: Tỷ lệ nội bộ mục tiêu trong ``(0, 1)``.
        threshold: Ngưỡng DCM hữu hạn.
        unique_coords: Tọa độ shape ``(n, 2)`` dùng làm khóa phá hòa nếu ``dcm_u`` chưa theo thứ
            tự từ điển; mặc định giả định chỉ số ``0..n-1`` đã theo thứ tự từ điển.

    Returns:
        Mặt nạ boolean shape ``(n,)`` với ``True`` là vị trí nội bộ và ``False`` là vị trí biên.

    Raises:
        ValueError: Nếu cung cấp cả hai hoặc không cung cấp chế độ nào, tham số ngoài miền, hoặc
            một trong hai tập nội bộ/biên bị rỗng.
    """
    if (ratio is None) == (threshold is None):
        raise ValueError("Phải cung cấp đúng một trong hai tham số: ratio hoặc threshold.")

    dcm_u = np.asarray(dcm_u, dtype=np.float64)
    n = dcm_u.shape[0]
    if n == 0 or not np.isfinite(dcm_u).all():
        raise ValueError("Vector DCM phải khác rỗng và hữu hạn.")

    if ratio is not None:
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float, np.number)):
            raise ValueError(f"ratio phải là số thực trong (0, 1), nhận được {ratio!r}.")
        ratio_f = float(ratio)
        if not math.isfinite(ratio_f) or not (0.0 < ratio_f < 1.0):
            raise ValueError(f"ratio={ratio!r} phải hữu hạn và nằm trong khoảng mở (0, 1).")
        m = int((Decimal(n) * Decimal(str(ratio_f))).to_integral_value(rounding=ROUND_FLOOR))
        if m <= 0 or m >= n:
            raise ValueError(
                f"ratio={ratio_f} trên n={n} vị trí cho m={m} điểm nội bộ, làm rỗng tập nội bộ hoặc biên."
            )
        if unique_coords is None:
            order = np.argsort(dcm_u, kind="mergesort")
        else:
            order = np.lexsort((unique_coords[:, 1], unique_coords[:, 0], dcm_u))
        mask = np.zeros(n, dtype=bool)
        mask[order[:m]] = True
        return mask

    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.number)):
        raise ValueError(f"threshold phải là số thực hữu hạn, nhận được {threshold!r}.")
    tau = float(threshold)
    if not math.isfinite(tau):
        raise ValueError(f"threshold={threshold!r} phải hữu hạn.")
    mask = dcm_u <= tau
    n_internal = int(mask.sum())
    if n_internal == 0 or n_internal == n:
        raise ValueError(
            f"threshold={tau} trên n={n} vị trí cho {n_internal} điểm nội bộ và {n - n_internal} điểm biên "
            "(cần cả hai tập khác rỗng)."
        )
    return mask


def compute_reachable_radii(
    internal_coords: np.ndarray,
    boundary_coords: np.ndarray,
    *,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
) -> np.ndarray:
    """Tính bán kính với tới ``r_i = min_{q in B} d(x_i, x_q)`` cho từng vị trí nội bộ.

    Args:
        internal_coords: Tọa độ các vị trí nội bộ shape ``(m, 2)``.
        boundary_coords: Tọa độ các vị trí biên shape ``(b, 2)``.
        chunk_size: Kích thước lô dòng khi quét khoảng cách.

    Returns:
        Vector bán kính ``float64`` shape ``(m,)``.

    Raises:
        ValueError: Nếu tập nội bộ hoặc tập biên rỗng, hoặc khoảng cách không hữu hạn.
    """
    if internal_coords.shape[0] == 0 or boundary_coords.shape[0] == 0:
        raise ValueError("Cả tập nội bộ và tập biên phải khác rỗng để tính bán kính.")

    m = internal_coords.shape[0]
    radii = np.empty(m, dtype=np.float64)
    for start in range(0, m, chunk_size):
        stop = min(start + chunk_size, m)
        block = _pairwise_hypot_block(internal_coords[start:stop], boundary_coords)
        radii[start:stop] = block.min(axis=1)
    return radii


class _UnionFind:
    """Cấu trúc tập rời (Disjoint Set Union) tối ưu bằng nén đường đi và hợp nhất theo kích thước."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        parent = self.parent
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def connect_internal_points(
    internal_coords: np.ndarray,
    radii: np.ndarray,
    *,
    return_edges: bool = False,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
) -> tuple[np.ndarray, int] | tuple[np.ndarray, int, list[tuple[int, int]]]:
    """Dựng đồ thị nội bộ trên mọi cặp thỏa ``d(x_i, x_j) <= r_i + r_j`` và tìm thành phần liên thông.

    Hàm nhận vector ``radii`` tường minh để notebook ablation (``03_radius_ablation.py``) có thể
    thay thế bán kính mà vẫn dùng chung hoàn toàn quy tắc nối, Union-Find và đánh số thành phần.

    Args:
        internal_coords: Tọa độ các vị trí nội bộ shape ``(m, 2)``.
        radii: Vector bán kính không âm hữu hạn shape ``(m,)``.
        return_edges: Nếu ``True``, trả thêm danh sách các cạnh vô hướng ``(a, b)`` với ``a < b``.
        chunk_size: Kích thước khối ``chunk_size x chunk_size`` khi duyệt cặp nội bộ.

    Returns:
        Nếu ``return_edges=False``: cặp ``(internal_labels, n_edges)`` trong đó ``internal_labels``
        có shape ``(m,)`` đánh số thành phần từ 1 theo tọa độ nội bộ nhỏ nhất của mỗi thành phần.
        Nếu ``return_edges=True``: bộ ba ``(internal_labels, n_edges, edges)``.

    Raises:
        ValueError: Nếu ``internal_coords`` rỗng, ``radii`` sai kích thước/âm/không hữu hạn, hoặc
            tổng hai bán kính bị tràn số.
    """
    coords = _validate_coordinates_2d(internal_coords)
    r = np.asarray(radii, dtype=np.float64)
    m = coords.shape[0]
    if r.ndim != 1 or r.shape[0] != m:
        raise ValueError(f"radii phải là mảng 1 chiều dài {m}, nhận được shape {r.shape}.")
    if not np.isfinite(r).all() or np.any(r < 0.0):
        raise ValueError("Mọi bán kính phải hữu hạn và không âm.")

    uf = _UnionFind(m)
    n_edges = 0
    edges: list[tuple[int, int]] = []

    for a0 in range(0, m, chunk_size):
        a1 = min(a0 + chunk_size, m)
        coords_a = coords[a0:a1]
        r_a = r[a0:a1]
        for b0 in range(a0, m, chunk_size):
            b1 = min(b0 + chunk_size, m)
            coords_b = coords[b0:b1]
            r_b = r[b0:b1]
            dist = _pairwise_hypot_block(coords_a, coords_b)
            r_sum = r_a[:, None] + r_b[None, :]
            if not np.isfinite(r_sum).all():
                raise ValueError("Tổng hai bán kính bị tràn số (không hữu hạn).")
            adj = dist <= r_sum
            if a0 == b0:
                adj = np.triu(adj, k=1)
            ia, ib = np.nonzero(adj)
            count = int(ia.size)
            if count == 0:
                continue
            n_edges += count
            for da, db in zip(ia.tolist(), ib.tolist()):
                u = a0 + da
                v = b0 + db
                uf.union(u, v)
                if return_edges:
                    edges.append((u, v))

    # Nhóm thành phần liên thông và đánh số từ 1 theo tọa độ nhỏ nhất (x, y) của từng thành phần.
    components: dict[int, list[int]] = {}
    for idx in range(m):
        root = uf.find(idx)
        components.setdefault(root, []).append(idx)

    ordered_components = sorted(
        components.values(),
        key=lambda members: min((float(coords[i, 0]), float(coords[i, 1])) for i in members),
    )
    internal_labels = np.empty(m, dtype=np.int64)
    for label, members in enumerate(ordered_components, start=1):
        internal_labels[members] = label

    if return_edges:
        return internal_labels, n_edges, edges
    return internal_labels, n_edges


def assign_boundary_points(
    boundary_coords: np.ndarray,
    internal_coords: np.ndarray,
    internal_labels: np.ndarray,
    *,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
) -> np.ndarray:
    """Gán mỗi vị trí biên theo nhãn của vị trí nội bộ gần nhất (phá hòa theo thứ tự từ điển tọa độ).

    Args:
        boundary_coords: Tọa độ các vị trí biên shape ``(b, 2)``.
        internal_coords: Tọa độ các vị trí nội bộ shape ``(m, 2)``.
        internal_labels: Nhãn cụm của từng vị trí nội bộ shape ``(m,)``.
        chunk_size: Kích thước lô dòng khi quét khoảng cách.

    Returns:
        Mảng nhãn nguyên shape ``(b,)`` cho các vị trí biên.

    Raises:
        ValueError: Nếu tập nội bộ rỗng hoặc kích thước nhãn không khớp.
    """
    b_coords = _validate_coordinates_2d(boundary_coords)
    i_coords = _validate_coordinates_2d(internal_coords)
    i_labels = np.asarray(internal_labels, dtype=np.int64)
    m = i_coords.shape[0]
    if i_labels.ndim != 1 or i_labels.shape[0] != m:
        raise ValueError(f"internal_labels phải dài {m}, nhận được shape {i_labels.shape}.")

    # Đảm bảo i_coords theo thứ tự từ điển để np.argmin luôn phá hòa theo tọa độ nhỏ nhất.
    lex_order = np.lexsort((i_coords[:, 1], i_coords[:, 0]))
    if not np.array_equal(lex_order, np.arange(m)):
        i_coords = i_coords[lex_order]
        i_labels = i_labels[lex_order]

    b = b_coords.shape[0]
    boundary_labels = np.empty(b, dtype=np.int64)
    for start in range(0, b, chunk_size):
        stop = min(start + chunk_size, b)
        block = _pairwise_hypot_block(b_coords[start:stop], i_coords)
        nearest = np.argmin(block, axis=1)
        boundary_labels[start:stop] = i_labels[nearest]
    return boundary_labels


def cdc(
    X: Any,
    *,
    k: int,
    ratio: float | None = None,
    threshold: float | None = None,
    return_details: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Phân cụm 2D bằng thuật toán Clustering by measuring local Direction Centrality (CDC).

    Args:
        X: Ma trận tọa độ 2D hữu hạn shape ``(N, 2)``. Các hàng đồng vị trí được gộp thành ``n``
            vị trí phân biệt khi chạy lõi, sau đó ánh xạ nhãn trở lại đủ ``N`` hàng gốc.
        k: Số láng giềng gần nhất (loại chính tâm), số nguyên thỏa ``2 <= k < n``.
        ratio: Tỷ lệ vị trí nội bộ mục tiêu trong ``(0, 1)``. Chọn đúng ``floor(n * ratio)`` vị
            trí theo giá trị thập phân, phá hòa theo tọa độ từ điển. Loại trừ nhau với ``threshold``.
        threshold: Ngưỡng DCM hữu hạn; chọn nội bộ khi ``D_i <= threshold``. Loại trừ nhau với
            ``ratio``.
        return_details: Nếu ``True``, trả cặp ``(labels, details)`` kèm các đại lượng trung gian.

    Returns:
        Mảng nhãn cụm nguyên 1 chiều ``labels`` shape ``(N,)`` (đánh số từ 1) theo thứ tự hàng gốc.
        Khi ``return_details=True``, trả ``(labels, details)`` với các khóa chính:
        - ``dcm``: mảng ``float64`` shape ``(N,)`` theo thứ tự hàng gốc;
        - ``is_internal`` / ``is_boundary``: mặt nạ boolean shape ``(N,)`` theo thứ tự hàng gốc;
        - ``radii``: bán kính theo thứ tự các hàng nội bộ gốc (kể cả hàng trùng vị trí);
        - ``radii_all``: bán kính shape ``(N,)`` (``np.nan`` cho hàng biên);
        - ``unique_coords``: mảng ``(n, 2)`` vị trí phân biệt đã sắp từ điển;
        - ``inverse_indices``: ánh xạ ``(N,)`` từ hàng gốc sang vị trí phân biệt;
        - ``unique_dcm``, ``unique_is_internal``, ``unique_internal_indices``,
          ``unique_boundary_indices``, ``unique_radii``, ``unique_labels``;
        - ``n_unique``, ``n_internal_unique``, ``n_boundary_unique``, ``n_edges``, ``n_clusters``.
    """
    unique_coords, inverse_idx = deduplicate_points(X)
    knn_idx = find_knn_2d(unique_coords, k)
    unique_dcm = compute_dcm_2d(unique_coords, knn_idx)
    unique_is_internal = split_internal_boundary(
        unique_dcm, ratio=ratio, threshold=threshold, unique_coords=unique_coords
    )

    internal_u_idx = np.flatnonzero(unique_is_internal)
    boundary_u_idx = np.flatnonzero(~unique_is_internal)
    internal_coords = unique_coords[internal_u_idx]
    boundary_coords = unique_coords[boundary_u_idx]

    unique_radii = compute_reachable_radii(internal_coords, boundary_coords)
    internal_labels, n_edges = connect_internal_points(internal_coords, unique_radii)
    boundary_labels = assign_boundary_points(boundary_coords, internal_coords, internal_labels)

    unique_labels = np.empty(unique_coords.shape[0], dtype=np.int64)
    unique_labels[internal_u_idx] = internal_labels
    unique_labels[boundary_u_idx] = boundary_labels

    labels = unique_labels[inverse_idx]
    if not return_details:
        return labels

    unique_radii_all = np.full(unique_coords.shape[0], np.nan, dtype=np.float64)
    unique_radii_all[internal_u_idx] = unique_radii

    dcm_rows = unique_dcm[inverse_idx]
    is_internal_rows = unique_is_internal[inverse_idx]
    radii_all_rows = unique_radii_all[inverse_idx]
    radii_internal_rows = radii_all_rows[is_internal_rows]

    details: dict[str, Any] = {
        "dcm": dcm_rows,
        "is_internal": is_internal_rows,
        "is_boundary": ~is_internal_rows,
        "radii": radii_internal_rows,
        "radii_all": radii_all_rows,
        "unique_coords": unique_coords,
        "inverse_indices": inverse_idx,
        "knn_indices": knn_idx,
        "unique_dcm": unique_dcm,
        "unique_is_internal": unique_is_internal,
        "unique_internal_indices": internal_u_idx,
        "unique_boundary_indices": boundary_u_idx,
        "unique_radii": unique_radii,
        "unique_labels": unique_labels,
        "n_unique": int(unique_coords.shape[0]),
        "n_internal_unique": int(internal_u_idx.size),
        "n_boundary_unique": int(boundary_u_idx.size),
        "n_edges": int(n_edges),
        "n_clusters": int(internal_labels.max()),
    }
    return labels, details
