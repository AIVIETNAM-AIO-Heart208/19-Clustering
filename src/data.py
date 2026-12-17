"""Đọc và chuẩn bị dữ liệu cho các notebook."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

__all__ = [
    "DATA_DIR",
    "embed_umap",
    "gabor_features",
    "gabor_filter_bank",
    "load_orl",
    "load_penguins",
    "load_synthetic",
    "orl_gabor_pca",
]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Dữ liệu tổng hợp do tác giả CDC công bố (mục Data availability của bài báo), ghim cùng
# commit với ORL; SHA-256 của từng file ghi trong data/SHA256SUMS.
_SYNTHETIC_URL = (
    "https://raw.githubusercontent.com/ZPGuiGroupWhu/ClusteringDirectionCentrality/"
    "8569c6ad6b60a74bc471701030301e3619c1a3b3/Toolkit/Synthetic%20Data%20Analysis/SyntheticDatasets/{name}.txt"
)


def load_synthetic(name: str, download: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Đọc một bộ dữ liệu tổng hợp 2D của tác giả, ví dụ ``"DS1"``.

    File là văn bản, mỗi dòng gồm ``x y nhãn``. Nếu file chưa có trong
    ``data/synthetic/`` và ``download=True``, hàm tải về từ repo của tác giả.

    Args:
        name: Tên bộ dữ liệu, từ ``"DS1"`` đến ``"DS17"``.
        download: Cho phép tải file khi chưa có.

    Returns:
        Cặp ``(X, y)``: tọa độ shape ``(n, 2)`` kiểu float và nhãn thật shape ``(n,)``
        kiểu int, giữ nguyên mã nhãn của tác giả (bắt đầu từ 1).
    """
    path = DATA_DIR / "synthetic" / f"{name}.txt"
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(_SYNTHETIC_URL.format(name=name), path)
    arr = np.loadtxt(path)
    return arr[:, :2].astype(float), arr[:, 2].astype(int)


# --------------------------------------------------------------------------------------
# ORL: 40 người x 10 ảnh xám 92 x 112. Thiết lập Gabor -> PCA -> UMAP theo
# data/README.md và docs/implementation_spec.md (đối chiếu từ Toolkit/Face Recognition).
# --------------------------------------------------------------------------------------

# Bản ORL dạng PGM trong repo tác giả, thư mục <người 1..40>/<ảnh 1..10>.pgm.
_ORL_URL = (
    "https://raw.githubusercontent.com/ZPGuiGroupWhu/ClusteringDirectionCentrality/"
    "8569c6ad6b60a74bc471701030301e3619c1a3b3/Toolkit/Face%20Recognition/ORL%20Face/{person}/{image}.pgm"
)


def load_orl(download: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Đọc 400 ảnh ORL theo thứ tự người 1..40, mỗi người ảnh 1..10.

    Ảnh lưu ở ``data/orl/<người>/<ảnh>.pgm``. Nếu thiếu file và ``download=True``, hàm tải
    về từ repo của tác giả (khoảng 5 MB).

    Args:
        download: Cho phép tải các file còn thiếu.

    Returns:
        Cặp ``(images, y)``: ``images`` shape ``(400, 112, 92)`` kiểu float64 với giá trị
        0–255, ``y`` shape ``(400,)`` là chỉ số người 1..40.
    """
    from PIL import Image

    images, labels = [], []
    for person in range(1, 41):
        for image in range(1, 11):
            path = DATA_DIR / "orl" / str(person) / f"{image}.pgm"
            if not path.exists():
                if not download:
                    raise FileNotFoundError(path)
                path.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(_ORL_URL.format(person=person, image=image), path)
            with Image.open(path) as img:
                images.append(np.asarray(img, dtype=float))
            labels.append(person)
    return np.stack(images), np.asarray(labels)


def gabor_filter_bank(
    n_scales: int = 5, n_orientations: int = 8, size: int = 39, f_max: float = 0.25
) -> np.ndarray:
    """Dựng bộ lọc Gabor phức (Haghighat và cộng sự, CloudID, 2015).

    ``g(x, y) = f² / (π γ η) · exp(−(f/γ)² x'² − (f/η)² y'²) · exp(i 2π f x')`` với
    ``γ = η = √2``, ``f_u = f_max / (√2)^u`` cho tỉ lệ ``u = 0..n_scales-1`` và góc
    ``θ_v = v π / n_orientations``; ``x' = x cos θ + y sin θ``, ``y' = −x sin θ + y cos θ``,
    trong đó ``x`` là chỉ số hàng và ``y`` là chỉ số cột tính từ tâm bộ lọc.

    Args:
        n_scales: Số tỉ lệ.
        n_orientations: Số hướng.
        size: Cạnh bộ lọc vuông, số lẻ.
        f_max: Tần số lớn nhất.

    Returns:
        Mảng phức shape ``(n_scales, n_orientations, size, size)``.
    """
    gamma = eta = np.sqrt(2)
    half = (size - 1) / 2
    x, y = np.meshgrid(np.arange(size) - half, np.arange(size) - half, indexing="ij")
    bank = np.empty((n_scales, n_orientations, size, size), dtype=complex)
    for u in range(n_scales):
        f = f_max / np.sqrt(2) ** u
        for v in range(n_orientations):
            theta = v * np.pi / n_orientations
            xp = x * np.cos(theta) + y * np.sin(theta)
            yp = -x * np.sin(theta) + y * np.cos(theta)
            envelope = np.exp(-((f / gamma) ** 2) * xp**2 - (f / eta) ** 2 * yp**2)
            bank[u, v] = f**2 / (np.pi * gamma * eta) * envelope * np.exp(2j * np.pi * f * xp)
    return bank


def gabor_features(images: np.ndarray, bank: np.ndarray | None = None, step: int = 15) -> np.ndarray:
    """Đặc trưng Gabor của một lô ảnh.

    Với mỗi bộ lọc: lọc ảnh bằng phép tương quan (không liên hợp nhân, đệm 0, đầu ra cùng
    kích thước ảnh, như ``imfilter`` mặc định của MATLAB), lấy độ lớn, lấy mẫu mỗi
    ``step`` hàng và cột bắt đầu từ phần tử đầu, rồi chuẩn hóa z-score (độ lệch chuẩn
    ``ddof=0``). Nối kết quả của các bộ lọc theo thứ tự tỉ lệ rồi hướng. Với ảnh ORL
    112 x 92 và ``step=15`` mỗi bộ lọc cho 8 x 7 = 56 giá trị, tổng 40 x 56 = 2240.

    Args:
        images: Lô ảnh xám shape ``(n, h, w)``.
        bank: Bộ lọc từ :func:`gabor_filter_bank`; mặc định dùng tham số mặc định.
        step: Bước lấy mẫu.

    Returns:
        Ma trận đặc trưng shape ``(n, n_filters * ceil(h/step) * ceil(w/step))``.
    """
    from scipy.signal import fftconvolve

    if bank is None:
        bank = gabor_filter_bank()
    filters = bank.reshape(-1, *bank.shape[-2:])
    feats = []
    for kernel in filters:
        # Tương quan = tích chập với nhân lật hai trục (không lấy liên hợp).
        response = fftconvolve(images, kernel[None, ::-1, ::-1], mode="same", axes=(1, 2))
        mag = np.abs(response)[:, ::step, ::step].reshape(images.shape[0], -1)
        mag = (mag - mag.mean(axis=1, keepdims=True)) / mag.std(axis=1, keepdims=True)
        feats.append(mag)
    return np.concatenate(feats, axis=1)


def orl_gabor_pca(n_components: int = 80, download: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pipeline đặc trưng ORL đến trước bước UMAP.

    Đọc ảnh, trích 2240 đặc trưng Gabor, chuẩn hóa min-max từng cột trên toàn bộ 400 ảnh
    (cột hằng giữ nguyên), rồi PCA xuống ``n_components`` chiều.

    Args:
        n_components: Số chiều PCA; thiết lập gốc là 80.
        download: Cho phép tải ảnh còn thiếu.

    Returns:
        Bộ ``(X_pca, X_gabor, y)``: đặc trưng sau PCA shape ``(400, n_components)``, đặc
        trưng Gabor đã chuẩn hóa min-max shape ``(400, 2240)`` và nhãn người 1..40.
    """
    from sklearn.decomposition import PCA

    images, y = load_orl(download=download)
    gabor = gabor_features(images)
    lo, hi = gabor.min(axis=0), gabor.max(axis=0)
    span = hi - lo
    varying = span > 0
    gabor[:, varying] = (gabor[:, varying] - lo[varying]) / span[varying]
    X_pca = PCA(n_components=n_components, svd_solver="full").fit_transform(gabor)
    return X_pca, gabor, y


def embed_umap(
    X: np.ndarray,
    n_components: int = 2,
    n_neighbors: int = 8,
    min_dist: float = 0.1,
    random_state: int | None = 0,
) -> np.ndarray:
    """Nhúng UMAP; mặc định là thiết lập ORL của tác giả (2 chiều, 8 láng giềng, 0.1).

    Chỗ duy nhất trong repo dùng ``umap-learn``, thư viện ngoài danh sách của đề (giảng viên
    chấp thuận ngày 17/12/2026), chỉ cho bước giảm chiều trước CDC trên ORL.

    Args:
        X: Ma trận dữ liệu shape ``(n, d)``.
        n_components: Số chiều nhúng; bài báo dùng 2–5.
        n_neighbors: Số láng giềng của đồ thị UMAP.
        min_dist: Khoảng cách tối thiểu giữa các điểm trong không gian nhúng.
        random_state: Seed. Khác ``None`` thì kết quả tái lập được nhưng UMAP chạy một
            luồng; ``None`` chạy song song nhưng mỗi lần một khác.

    Returns:
        Tọa độ nhúng shape ``(n, n_components)``.
    """
    import umap

    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
    )
    return reducer.fit_transform(X)


# --------------------------------------------------------------------------------------
# Palmer Penguins (Horst, Hill và Gorman, 2020; giấy phép CC0), dữ liệu mới của nhóm.
# --------------------------------------------------------------------------------------

# Bản CSV chính thức trong gói R palmerpenguins, ghim theo tag v0.1.0.
_PENGUINS_URL = (
    "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/"
    "v0.1.0/inst/extdata/penguins.csv"
)


def load_penguins(
    features: tuple[str, ...] = ("bill_length_mm", "bill_depth_mm"), download: bool = True
) -> dict:
    """Đọc Palmer Penguins và bỏ các mẫu thiếu giá trị ở các cột đặc trưng đã chọn.

    File lưu ở ``data/penguins/penguins.csv``; nếu thiếu và ``download=True`` thì tải bản
    v0.1.0 từ repo chính thức. Giá trị thiếu trong file được ghi là ``NA``.

    Args:
        features: Tên các cột số dùng làm đặc trưng.
        download: Cho phép tải file khi chưa có.

    Returns:
        Dict gồm:
        ``X`` đặc trưng chưa chuẩn hóa shape ``(n, len(features))``;
        ``species`` tên loài shape ``(n,)``;
        ``y`` mã loài 0..2 theo thứ tự chữ cái của tên loài;
        ``species_names`` danh sách tên loài theo mã;
        ``island`` tên đảo shape ``(n,)``;
        ``row_id`` số dòng dữ liệu trong file CSV gốc (đếm từ 0, không tính dòng tiêu đề);
        ``n_raw`` số mẫu trước khi bỏ giá trị thiếu và ``n_dropped`` số mẫu bị bỏ.
    """
    import csv

    path = DATA_DIR / "penguins" / "penguins.csv"
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(_PENGUINS_URL, path)
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    kept_idx = [i for i, r in enumerate(rows) if all(r[f] not in ("", "NA") for f in features)]
    kept = [rows[i] for i in kept_idx]
    species = np.array([r["species"] for r in kept])
    names = sorted(set(species.tolist()))
    return {
        "X": np.array([[float(r[f]) for f in features] for r in kept]),
        "species": species,
        "y": np.array([names.index(s) for s in species]),
        "species_names": names,
        "island": np.array([r["island"] for r in kept]),
        "row_id": np.array(kept_idx),
        "features": list(features),
        "n_raw": len(rows),
        "n_dropped": len(rows) - len(kept),
    }
