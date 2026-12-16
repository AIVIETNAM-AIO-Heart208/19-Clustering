"""Bộ kiểm thử tự động gọi trực tiếp mã sản phẩm trong ``src/cdc.py`` và ``src/metrics.py``.

Bao phủ toàn bộ các ca kiểm thử 2D trong ``docs/implementation_spec.md`` và các kiểm tra độ đo
ACC (Hungarian), NMI (geometric), ARI.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.baselines import noise_as_singletons
from src.cdc import (
    assign_boundary_points,
    cdc,
    compute_dcm_2d,
    compute_reachable_radii,
    connect_internal_points,
    deduplicate_points,
    find_knn_2d,
    split_internal_boundary,
)
from src.metrics import accuracy, adjusted_rand_index, evaluate, matched_labels, nmi, relative_deviation


def _two_plus_with_duplicate() -> np.ndarray:
    """Ca kiểm thử đồng vị trí trong docs/implementation_spec.md (11 hàng, 10 vị trí)."""
    return np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [0.0, -1.0],
            [10.0, 0.0],
            [11.0, 0.0],
            [10.0, 1.0],
            [9.0, 0.0],
            [10.0, -1.0],
            [0.0, 0.0],  # Bản sao của tâm (0, 0) ở hàng 11
        ],
        dtype=np.float64,
    )


class TestDCM2D:
    """Kiểm tra trực tiếp công thức DCM 2D qua ``compute_dcm_2d``."""

    def test_regular_directions_zero(self) -> None:
        pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [-3.0, 0.0], [0.0, -4.0]])
        knn = np.array([[1, 2, 3, 4], [0, 2, 3, 4], [0, 1, 3, 4], [0, 1, 2, 4], [0, 1, 2, 3]])
        dcm = compute_dcm_2d(pts, knn)
        assert math.isclose(dcm[0], 0.0, abs_tol=1e-14)

    def test_concentrated_45_deg_25_over_36(self) -> None:
        angles = np.deg2rad([0.0, 15.0, 30.0, 45.0])
        neighbors = np.column_stack([np.cos(angles), np.sin(angles)])
        pts = np.vstack([[[0.0, 0.0]], neighbors])
        knn = np.array([[1, 2, 3, 4], [0, 2, 3, 4], [0, 1, 3, 4], [0, 1, 2, 4], [0, 1, 2, 3]])
        dcm = compute_dcm_2d(pts, knn)
        assert math.isclose(dcm[0], 25.0 / 36.0, rel_tol=1e-13, abs_tol=1e-13)

    def test_collinear_same_ray_dcm_one(self) -> None:
        pts = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
        knn = np.array([[1, 2, 3, 4], [0, 2, 3, 4], [0, 1, 3, 4], [0, 1, 2, 4], [0, 1, 2, 3]])
        dcm = compute_dcm_2d(pts, knn)
        assert math.isclose(dcm[0], 1.0, abs_tol=1e-14)

    def test_circular_wrap_rotation_350_deg(self) -> None:
        angles = np.deg2rad([350.0, 80.0, 170.0, 260.0])
        neighbors = np.column_stack([np.cos(angles), np.sin(angles)])
        pts = np.vstack([[[0.0, 0.0]], neighbors])
        knn = np.array([[1, 2, 3, 4], [0, 2, 3, 4], [0, 1, 3, 4], [0, 1, 2, 4], [0, 1, 2, 3]])
        dcm = compute_dcm_2d(pts, knn)
        assert math.isclose(dcm[0], 0.0, abs_tol=1e-14)


class TestKNNAndSplit:
    """Kiểm tra phá hòa KNN, chế độ ratio chính xác thập phân và chế độ threshold."""

    def test_knn_lexicographic_tie_break(self) -> None:
        # Tâm (0, 0) có bốn điểm cách đều 1 đơn vị. Với k=2, hai vị trí nhỏ nhất theo (x, y)
        # phải là (-1, 0) và (0, -1).
        X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
        unique_coords, inv = deduplicate_points(X)
        knn = find_knn_2d(unique_coords, k=2)
        center_idx = int(inv[0])
        chosen = [tuple(unique_coords[j]) for j in knn[center_idx]]
        assert chosen == [(-1.0, 0.0), (0.0, -1.0)]

    def test_ratio_exact_decimal_90_times_070_and_tie_break(self) -> None:
        # 90 điểm có DCM bằng nhau hoàn toàn, tỷ lệ 0.70 phải chọn đúng 63 điểm đầu theo tọa độ.
        coords = np.column_stack([np.arange(90, dtype=np.float64), np.zeros(90, dtype=np.float64)])
        dcm = np.full(90, 0.25, dtype=np.float64)
        mask = split_internal_boundary(dcm, ratio=0.70, unique_coords=coords)
        assert int(mask.sum()) == 63
        assert np.array_equal(np.flatnonzero(mask), np.arange(63))

    def test_ratio_decimal_edge_100_times_029(self) -> None:
        # Trong float64, 100 * 0.29 == 28.999999999999996; theo giá trị thập phân phải là 29.
        dcm = np.linspace(0.0, 1.0, 100)
        mask = split_internal_boundary(dcm, ratio=0.29)
        assert int(mask.sum()) == 29

    def test_threshold_equality_and_empty_side_errors(self) -> None:
        dcm = np.array([0.0, 0.2, 0.2, 0.8])
        mask = split_internal_boundary(dcm, threshold=0.2)
        assert np.array_equal(mask, np.array([True, True, True, False]))

        zeros = np.zeros(5, dtype=np.float64)
        with pytest.raises(ValueError, match="rỗng|nội bộ"):
            split_internal_boundary(zeros, threshold=-0.1)
        with pytest.raises(ValueError, match="rỗng|biên"):
            split_internal_boundary(zeros, threshold=0.0)


class TestRadiiEdgesAndAssignment:
    """Kiểm tra bán kính, cạnh sát ngưỡng bằng nextafter, bắc cầu và gán biên."""

    def test_reachable_radius(self) -> None:
        internal = np.array([[0.0, 0.0]])
        boundary = np.array([[0.0, 2.0], [3.0, 0.0]])
        radii = compute_reachable_radii(internal, boundary)
        assert math.isclose(radii[0], 2.0, abs_tol=1e-14)

    def test_edge_threshold_with_nextafter(self) -> None:
        radii = np.array([1.0, 2.0])
        for x2, expected_clusters, expected_edges in [
            (math.nextafter(3.0, 0.0), 1, 1),
            (3.0, 1, 1),
            (math.nextafter(3.0, 4.0), 2, 0),
            (3.01, 2, 0),
        ]:
            coords = np.array([[0.0, 0.0], [x2, 0.0]])
            labels, n_edges = connect_internal_points(coords, radii)
            assert int(labels.max()) == expected_clusters
            assert n_edges == expected_edges

    def test_transitive_bridging(self) -> None:
        coords = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [10.0, 0.0]])
        radii = np.ones(4, dtype=np.float64)
        labels, n_edges = connect_internal_points(coords, radii)
        assert n_edges == 2
        assert np.array_equal(labels, np.array([1, 1, 1, 2]))

    def test_bridge_between_two_labeled_groups_differs_from_matlab_loop(self) -> None:
        coords = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [6.0, 0.0]])
        radii = np.array([1.3, 1.1, 1.0, 1.2])
        labels, n_edges, edges = connect_internal_points(coords, radii, return_edges=True)
        assert n_edges == 3
        assert set(edges) == {(0, 1), (1, 2), (2, 3)}
        assert np.array_equal(labels, np.array([1, 1, 1, 1]))

    def test_boundary_assignment_and_lexicographic_tie_break(self) -> None:
        internal = np.array([[0.0, 0.0], [4.0, 0.0]])
        internal_labels = np.array([1, 2])
        boundary = np.array([[1.0, 0.0], [2.0, 0.0]])
        assigned = assign_boundary_points(boundary, internal, internal_labels)
        assert np.array_equal(assigned, np.array([1, 1]))

    def test_chunked_connect_matches_exhaustive_double_loop(self) -> None:
        rng = np.random.default_rng(42)
        coords = rng.uniform(-5.0, 5.0, size=(65, 2))
        radii = rng.uniform(0.3, 1.4, size=65)

        labels_chunked, n_edges_chunked, edges_chunked = connect_internal_points(
            coords, radii, return_edges=True, chunk_size=16
        )
        # Duyệt vét cạn từng cặp để đối chiếu trực tiếp.
        brute_edges = []
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                if math.hypot(coords[i, 0] - coords[j, 0], coords[i, 1] - coords[j, 1]) <= radii[i] + radii[j]:
                    brute_edges.append((i, j))
        assert n_edges_chunked == len(brute_edges)
        assert set(edges_chunked) == set(brute_edges)
        labels_single, n_edges_single = connect_internal_points(coords, radii, chunk_size=1024)
        assert n_edges_single == n_edges_chunked
        assert np.array_equal(labels_chunked, labels_single)


class TestCDCEndToEnd:
    """Kiểm thử toàn pipeline ``cdc`` với trùng hàng, hoán vị và dữ liệu lỗi."""

    def test_duplicate_rows_case_from_spec(self) -> None:
        X = _two_plus_with_duplicate()
        labels, details = cdc(X, k=4, ratio=0.20, return_details=True)
        assert details["n_unique"] == 10
        assert details["n_internal_unique"] == 2
        assert details["n_boundary_unique"] == 8
        assert details["n_clusters"] == 2
        assert details["n_edges"] == 0
        assert np.array_equal(labels, np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 1]))
        # Hai hàng trùng tại (0, 0) (chỉ số 0 và 10) cùng là điểm nội bộ và có cùng bán kính 1.0.
        assert details["dcm"].shape == (11,)
        assert details["is_internal"].shape == (11,)
        assert int(details["is_internal"].sum()) == 3
        assert details["radii"].shape == (3,)
        assert np.allclose(details["radii"], [1.0, 1.0, 1.0])

    def test_permutation_invariance_with_duplicates(self) -> None:
        X = _two_plus_with_duplicate()
        labels_orig, det_orig = cdc(X, k=4, ratio=0.20, return_details=True)

        rng = np.random.default_rng(123)
        perm = rng.permutation(len(X))
        inv_perm = np.argsort(perm)

        labels_perm, det_perm = cdc(X[perm], k=4, ratio=0.20, return_details=True)
        assert np.array_equal(labels_perm[inv_perm], labels_orig)
        assert np.array_equal(det_perm["is_internal"][inv_perm], det_orig["is_internal"])
        assert np.allclose(det_perm["dcm"][inv_perm], det_orig["dcm"])
        assert np.allclose(det_perm["radii_all"][inv_perm], det_orig["radii_all"], equal_nan=True)

    def test_invalid_k_and_bad_inputs(self) -> None:
        X = _two_plus_with_duplicate()  # 11 hàng nhưng chỉ có 10 vị trí phân biệt
        with pytest.raises(ValueError):
            cdc(X, k=1, ratio=0.20)
        with pytest.raises(ValueError):
            cdc(X, k=10, ratio=0.20)  # mỗi tâm chỉ có 9 vị trí khác
        with pytest.raises(ValueError):
            cdc(X, k=True, ratio=0.20)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            cdc(X, k=4)  # thiếu cả ratio và threshold
        with pytest.raises(ValueError):
            cdc(X, k=4, ratio=0.20, threshold=0.2)  # truyền cả hai
        with pytest.raises(ValueError):
            cdc(X, k=4, ratio=0.0)
        with pytest.raises(ValueError):
            cdc(X, k=4, ratio=1.0)
        with pytest.raises(ValueError):
            cdc(np.array([[0.0, np.nan], [1.0, 0.0], [2.0, 0.0]]), k=2, ratio=0.5)
        with pytest.raises(ValueError):
            cdc(np.zeros((5, 3)), k=2, ratio=0.5)
        with pytest.raises(ValueError):
            cdc(np.empty((0, 2)), k=2, ratio=0.5)

    def test_ds1_contract_when_local_file_exists(self) -> None:
        from src.data import DATA_DIR, load_synthetic

        ds1_path = DATA_DIR / "synthetic" / "DS1.txt"
        if not ds1_path.exists():
            pytest.skip("Chưa tải data/synthetic/DS1.txt")
        X, y = load_synthetic("DS1", download=False)
        labels, det = cdc(X, k=30, ratio=0.70, return_details=True)
        assert X.shape == (999, 2)
        assert labels.shape == (999,)
        assert det["n_unique"] == 974
        assert det["n_internal_unique"] == 681
        assert det["n_boundary_unique"] == 293
        assert det["n_clusters"] == 10
        assert evaluate(y, labels)["ARI"] == pytest.approx(1.0)


class TestMetrics:
    """Kiểm thử ACC Hungarian, NMI hình học và ARI khi hoán vị hoặc số cụm khác số lớp."""

    def test_perfect_partition_under_permutation(self) -> None:
        y_true = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3])
        y_pred = np.array([99, 99, 99, 10, 10, 10, 5, 5, 5])
        scores = evaluate(y_true, y_pred)
        assert math.isclose(scores["ACC"], 1.0)
        assert math.isclose(scores["NMI"], 1.0)
        assert math.isclose(scores["ARI"], 1.0)
        assert scores["n_clusters"] == 3
        assert np.array_equal(matched_labels(y_true, y_pred), y_true)

    def test_different_number_of_clusters_than_classes(self) -> None:
        # 2 lớp (mỗi lớp 4 điểm), nhưng dự đoán tách lớp 1 thành 2 cụm (3 cụm tổng cộng)
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_pred = np.array([10, 10, 10, 20, 30, 30, 30, 30])
        # Ghép tối ưu Hungarian: 10->0 (3 điểm), 30->1 (4 điểm), cụm 20 không ghép được -> ACC = 7/8
        assert math.isclose(accuracy(y_true, y_pred), 7.0 / 8.0)
        mapped = matched_labels(y_true, y_pred)
        assert math.isclose(float(np.mean(mapped == y_true)), accuracy(y_true, y_pred))
        assert mapped[3] is None
        # NMI hình học kiểm chứng tay: H(Y)=log(2), H(C)=-(3/8 log 3/8 + 1/8 log 1/8 + 1/2 log 1/2), MI=H(Y)
        h_y = math.log(2.0)
        h_c = -(3 / 8 * math.log(3 / 8) + 1 / 8 * math.log(1 / 8) + 0.5 * math.log(0.5))
        expected_nmi = h_y / math.sqrt(h_y * h_c)
        assert math.isclose(nmi(y_true, y_pred), expected_nmi, rel_tol=1e-12)
        assert 0.0 < adjusted_rand_index(y_true, y_pred) < 1.0

        # Số cụm ít hơn số lớp: 3 lớp nhưng dự đoán gộp lớp 1 và 2
        y_true_3 = np.array([0, 0, 1, 1, 2, 2])
        y_pred_2 = np.array([5, 5, 6, 6, 6, 6])
        assert math.isclose(accuracy(y_true_3, y_pred_2), 4.0 / 6.0)

    def test_noise_as_singletons_and_relative_deviation(self) -> None:
        labels = np.array([0, 0, -1, -1, 1])
        sing = noise_as_singletons(labels)
        assert np.unique(sing).size == 4
        assert sing[2] != sing[3]
        assert relative_deviation(0.81, 0.90) == (pytest.approx(10.0), "relative_%")
        assert relative_deviation(0.05, 0.0) == (pytest.approx(0.05), "absolute")
