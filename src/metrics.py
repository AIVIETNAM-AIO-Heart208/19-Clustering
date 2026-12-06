"""Độ đo đánh giá phân cụm có nhãn thật: ACC (Hungarian matching), NMI và ARI.

Định nghĩa theo Supplementary Note 3 của bài CDC (Peng và cộng sự, 2022):

- ACC: tỉ lệ điểm đúng sau khi ánh xạ mỗi nhãn dự đoán sang một nhãn thật bằng thuật
  toán Hungarian (Kuhn-Munkres), sao cho tổng số điểm khớp lớn nhất.
- NMI: thông tin tương hỗ chia cho căn bậc hai tích hai entropy, tức chuẩn hóa kiểu
  ``geometric``. Mặc định của scikit-learn là ``arithmetic`` nên phải truyền rõ.
- ARI: chỉ số Rand đã hiệu chỉnh theo kỳ vọng ngẫu nhiên.

Các hàm ở đây coi mọi nhãn như nhau, kể cả ``-1``. Với DBSCAN, đổi nhiễu thành singleton
bằng ``src.baselines.noise_as_singletons`` trước khi chấm.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix

__all__ = [
    "accuracy",
    "adjusted_rand_index",
    "evaluate",
    "matched_labels",
    "nmi",
    "relative_deviation",
]


def _check_labels(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    """Chuyển nhãn về mảng 1 chiều và kiểm tra cùng độ dài.

    Args:
        y_true: Nhãn thật, dạng mảng hoặc list.
        y_pred: Nhãn dự đoán, dạng mảng hoặc list.

    Returns:
        Cặp mảng NumPy 1 chiều ``(y_true, y_pred)``.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Hai mảng nhãn khác độ dài: {y_true.size} và {y_pred.size}")
    if y_true.size == 0:
        raise ValueError("Mảng nhãn rỗng")
    return y_true, y_pred


def accuracy(y_true, y_pred) -> float:
    """ACC với ánh xạ nhãn tối ưu bằng thuật toán Hungarian.

    Dựng bảng tiếp liên ``C[i, j]`` = số điểm có nhãn thật ``i`` và nhãn dự đoán ``j``,
    rồi tìm ánh xạ một-một giữa nhãn dự đoán và nhãn thật làm tổng ``C`` lớn nhất. Khi số
    cụm dự đoán khác số lớp thật (ví dụ CDC ra 47 cụm cho 40 người của ORL), các cụm
    thừa không được ghép với lớp nào và toàn bộ điểm của chúng tính là sai.

    Args:
        y_true: Nhãn thật shape ``(n,)``.
        y_pred: Nhãn dự đoán shape ``(n,)``.

    Returns:
        ACC trong [0, 1].
    """
    y_true, y_pred = _check_labels(y_true, y_pred)
    cont = contingency_matrix(y_true, y_pred)
    rows, cols = linear_sum_assignment(cont, maximize=True)
    return float(cont[rows, cols].sum() / y_true.size)


def matched_labels(y_true, y_pred) -> np.ndarray:
    """Đổi nhãn dự đoán sang nhãn thật theo đúng ánh xạ Hungarian mà ACC dùng.

    Dùng để biết từng điểm đúng hay sai, ví dụ khi phân tích vùng chồng lấn giữa các lớp.
    Điểm thuộc cụm thừa (không ghép được với lớp nào) nhận giá trị ``None``; khi đó
    ``matched_labels(y, p) == y`` là ``False`` tại các điểm đó và trung bình của mặt nạ này
    bằng :func:`accuracy`.

    Args:
        y_true: Nhãn thật shape ``(n,)``.
        y_pred: Nhãn dự đoán shape ``(n,)``.

    Returns:
        Mảng kiểu object shape ``(n,)`` chứa nhãn thật được ghép cho từng điểm.
    """
    y_true, y_pred = _check_labels(y_true, y_pred)
    classes, clusters = np.unique(y_true), np.unique(y_pred)
    cont = contingency_matrix(y_true, y_pred)
    rows, cols = linear_sum_assignment(cont, maximize=True)
    mapping = {clusters[c]: classes[r] for r, c in zip(rows, cols)}
    return np.array([mapping.get(p) for p in y_pred], dtype=object)


def nmi(y_true, y_pred) -> float:
    """NMI chuẩn hóa theo trung bình nhân của hai entropy (Supp Note 3).

    Args:
        y_true: Nhãn thật shape ``(n,)``.
        y_pred: Nhãn dự đoán shape ``(n,)``.

    Returns:
        NMI trong [0, 1].
    """
    y_true, y_pred = _check_labels(y_true, y_pred)
    return float(normalized_mutual_info_score(y_true, y_pred, average_method="geometric"))


def adjusted_rand_index(y_true, y_pred) -> float:
    """ARI giữa nhãn thật và nhãn dự đoán.

    Args:
        y_true: Nhãn thật shape ``(n,)``.
        y_pred: Nhãn dự đoán shape ``(n,)``.

    Returns:
        ARI trong [-0.5, 1]; bằng 1 khi hai phân hoạch trùng nhau, gần 0 khi ngẫu nhiên.
    """
    y_true, y_pred = _check_labels(y_true, y_pred)
    return float(adjusted_rand_score(y_true, y_pred))


def evaluate(y_true, y_pred) -> dict[str, float]:
    """Tính cả ba độ đo và số cụm dự đoán, tiện ghi lên W&B.

    Args:
        y_true: Nhãn thật shape ``(n,)``.
        y_pred: Nhãn dự đoán shape ``(n,)``.

    Returns:
        Dict với các khóa ``"ACC"``, ``"NMI"``, ``"ARI"``, ``"n_clusters"``.
    """
    y_true, y_pred = _check_labels(y_true, y_pred)
    return {
        "ACC": accuracy(y_true, y_pred),
        "NMI": nmi(y_true, y_pred),
        "ARI": adjusted_rand_index(y_true, y_pred),
        "n_clusters": int(np.unique(y_pred).size),
    }


def relative_deviation(ours: float, paper: float) -> tuple[float, str]:
    """Độ lệch so với số liệu bài báo, theo quy ước trong checklist.

    Với số gốc khác 0: ``100 * |ours - paper| / |paper|`` (phần trăm). Với số gốc bằng 0:
    độ lệch tuyệt đối ``|ours - paper|``.

    Args:
        ours: Kết quả nhóm tự chạy.
        paper: Số liệu bài báo báo cáo.

    Returns:
        Cặp ``(giá trị, loại)``, trong đó loại là ``"relative_%"`` hoặc ``"absolute"``.
    """
    if paper == 0:
        return abs(ours - paper), "absolute"
    return 100 * abs(ours - paper) / abs(paper), "relative_%"
