"""Phương pháp đối sánh: K-means và DBSCAN (scikit-learn).

Bài báo không công bố tham số của K-means và DBSCAN cho Hình 1. Notebook dùng quy ước:

- K-means: số cụm bằng số lớp thật, ``n_init=10``, ``random_state`` cố định.
- DBSCAN: dò lưới ``(eps, min_samples)`` và giữ bộ tham số cho ARI cao nhất so với nhãn
  thật. Bài báo không ghi cách chọn tham số baseline cho Hình 1, nhưng ở các thực nghiệm
  khác tác giả cũng chọn theo kết quả tốt nhất: tham số CDC trên UCI được chọn để đạt ARI
  cao nhất (Supp Table 7), còn trên scRNA-seq tác giả duyệt lưới tham số rồi giữ kết quả
  tốt nhất (Supp Note 4). Cách này cho DBSCAN cơ hội tốt nhất. Báo cáo phải ghi rõ đây là
  chọn tham số có dùng nhãn (oracle), không phải thiết lập không giám sát.

Nhãn ``-1`` của DBSCAN là điểm nhiễu. Khi chấm điểm, mỗi điểm nhiễu được tính là một
cụm riêng (xem :func:`noise_as_singletons`). Nếu gộp mọi điểm nhiễu thành một cụm, DBSCAN
được điểm tuyệt đối khi nó gắn nhiễu cho trọn một cụm thưa (cụm thưa của DS2, vòng tròn
của DS3), trong khi thực tế nó không tìm ra cụm đó.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors

from .metrics import evaluate

__all__ = [
    "DBSCANSearch",
    "default_eps_grid",
    "grid_search_dbscan",
    "noise_as_singletons",
    "run_dbscan",
    "run_kmeans",
]

# Lưới min_samples theo lưới minPts tác giả dùng cho DBSCAN trên scRNA-seq (Supp Note 4).
DEFAULT_MIN_SAMPLES = (3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30)


def run_kmeans(X: np.ndarray, n_clusters: int, random_state: int = 0, n_init: int = 10) -> np.ndarray:
    """Phân cụm K-means.

    Args:
        X: Ma trận dữ liệu shape ``(n, d)``.
        n_clusters: Số cụm; trong thực nghiệm đặt bằng số lớp thật.
        random_state: Seed khởi tạo tâm cụm, để tái lập kết quả.
        n_init: Số lần khởi tạo lại; giữ lần có tổng bình phương trong cụm nhỏ nhất.

    Returns:
        Nhãn cụm shape ``(n,)``, giá trị 0..n_clusters-1.
    """
    model = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state)
    return model.fit_predict(X)


def run_dbscan(X: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """Phân cụm DBSCAN với khoảng cách Euclid.

    Args:
        X: Ma trận dữ liệu shape ``(n, d)``.
        eps: Bán kính lân cận.
        min_samples: Số điểm tối thiểu trong lân cận ``eps`` (tính cả chính điểm đó)
            để một điểm là điểm lõi.

    Returns:
        Nhãn cụm shape ``(n,)``; ``-1`` là điểm nhiễu.
    """
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)


def noise_as_singletons(labels: np.ndarray) -> np.ndarray:
    """Đổi mỗi điểm nhiễu ``-1`` thành một cụm riêng chỉ có chính nó, dùng khi chấm điểm.

    Args:
        labels: Nhãn DBSCAN shape ``(n,)``, ``-1`` là nhiễu.

    Returns:
        Bản sao nhãn, trong đó các điểm nhiễu nhận nhãn mới ``max + 1, max + 2, ...``.
    """
    labels = np.asarray(labels).copy()
    noise = labels == -1
    start = labels.max() + 1 if (~noise).any() else 0
    labels[noise] = start + np.arange(noise.sum())
    return labels


def default_eps_grid(X: np.ndarray, n_values: int = 40, max_k: int = 30) -> np.ndarray:
    """Lưới ``eps`` tự co giãn theo thang đo dữ liệu.

    Các bộ dữ liệu có thang đo rất khác nhau (DS1 trong khoảng 0–5, DS3 tới gần 1000), nên
    không dùng một lưới cố định. Lưới trải đều theo log từ phân vị 5% khoảng cách đến
    láng giềng gần nhất đến phân vị 99% khoảng cách đến láng giềng thứ ``max_k``.

    Args:
        X: Ma trận dữ liệu shape ``(n, d)``.
        n_values: Số giá trị ``eps``.
        max_k: Láng giềng xa nhất dùng để đặt cận trên.

    Returns:
        Mảng ``eps`` tăng dần shape ``(n_values,)``.
    """
    k = min(max_k, X.shape[0] - 1)
    dist, _ = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    lo = np.quantile(dist[:, 1], 0.05)
    hi = np.quantile(dist[:, k], 0.99)
    lo = max(lo, hi * 1e-3)
    return np.geomspace(lo, hi, n_values)


@dataclass
class DBSCANSearch:
    """Kết quả dò lưới DBSCAN.

    Attributes:
        eps: ``eps`` tốt nhất.
        min_samples: ``min_samples`` tốt nhất.
        labels: Nhãn DBSCAN gốc của cấu hình tốt nhất, giữ ``-1`` cho nhiễu để vẽ hình.
        scores: Các độ đo của cấu hình tốt nhất, chấm với nhiễu là singleton. Có thêm
            ``n_clusters`` (số cụm thật, không tính nhiễu) và ``noise_fraction``.
        table: Mọi cấu hình đã thử, mỗi phần tử là dict tham số và độ đo; tiện ghi lên W&B.
    """

    eps: float
    min_samples: int
    labels: np.ndarray
    scores: dict[str, float]
    table: list[dict] = field(repr=False)


def grid_search_dbscan(
    X: np.ndarray,
    y_true: np.ndarray,
    eps_grid=None,
    min_samples_grid=DEFAULT_MIN_SAMPLES,
    metric: str = "ARI",
) -> DBSCANSearch:
    """Dò lưới tham số DBSCAN và chọn cấu hình có ``metric`` cao nhất so với nhãn thật.

    Khi hai cấu hình bằng điểm, giữ cấu hình gặp trước (``min_samples`` nhỏ hơn, rồi
    ``eps`` nhỏ hơn).

    Args:
        X: Ma trận dữ liệu shape ``(n, d)``.
        y_true: Nhãn thật shape ``(n,)``.
        eps_grid: Danh sách ``eps``; mặc định dùng :func:`default_eps_grid`.
        min_samples_grid: Danh sách ``min_samples``.
        metric: Độ đo dùng để chọn, ``"ARI"``, ``"NMI"`` hoặc ``"ACC"``.

    Returns:
        :class:`DBSCANSearch` với cấu hình tốt nhất và bảng mọi cấu hình đã thử.
    """
    if eps_grid is None:
        eps_grid = default_eps_grid(X)
    best = None
    table = []
    for min_samples in min_samples_grid:
        for eps in eps_grid:
            labels = run_dbscan(X, float(eps), int(min_samples))
            scores = evaluate(y_true, noise_as_singletons(labels))
            scores["n_clusters"] = int(np.unique(labels[labels != -1]).size)
            scores["noise_fraction"] = float(np.mean(labels == -1))
            table.append({"eps": float(eps), "min_samples": int(min_samples), **scores})
            if best is None or scores[metric] > best[3][metric]:
                best = (float(eps), int(min_samples), labels, scores)
    return DBSCANSearch(eps=best[0], min_samples=best[1], labels=best[2], scores=best[3], table=table)
