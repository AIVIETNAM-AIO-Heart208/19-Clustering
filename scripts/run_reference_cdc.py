"""Chạy mã CDC gốc của tác giả để lấy cột "số từ mã gốc" cho bảng sai lệch (ORL, Penguins).

**Nguồn mã ngoài.** Hàm ``cdc_cluster`` trong ``Toolkit/Python/cdc.py`` của repo
https://github.com/ZPGuiGroupWhu/ClusteringDirectionCentrality, commit ``8569c6a``
(Peng và cộng sự, 2022). Repo không kèm giấy phép, nên nhóm **không chép** mã đó vào repo
này. Script tải file về ``data/reference/`` (thư mục không được commit), kiểm SHA-256 để
chắc đúng bản đã đọc, rồi gọi nguyên trạng, không sửa. Theo quy định của đề bài, mã gốc chỉ dùng để
chạy đối chiếu; bản CDC của nhóm là ``src/cdc.py`` do TV1 tự cài.

**Đầu vào giống hệt notebook.**

- ORL: embedding UMAP 2D của notebook 02 (``orl_gabor_pca`` rồi ``embed_umap`` với seed
  ``0..19``), ``k_num = 5``, ``ratio = 0.7`` như ``main.m`` của tác giả. Bước Gabor, PCA, UMAP là
  bản của nhóm; tác giả chạy UMAP bằng MATLAB nên embedding không trùng với embedding gốc.
- Penguins: hai số đo mỏ chuẩn hóa z-score như notebook 04, lưới ``k = 7..18`` ×
  ``ratio ∈ {0.70, 0.75, ..., 0.99}``; cấu hình mặc định ``k = 13``, ``ratio = 0.9``.

Đầu ra: ``results/tables/orl_reference_cdc.csv`` (từng seed),
``results/tables/penguins_reference_cdc_grid.csv`` (từng cấu hình),
``results/tables/penguins_reference_cdc_grid_merged.csv`` (cùng lưới, chạy trên 338 vị trí
phân biệt sau khi gộp 4 cặp trùng tọa độ theo thứ tự của ``np.unique``, rồi ánh xạ nhãn về 342
hàng; cột ``same_as_team_cdc`` so với ``src/cdc.py``),
``results/tables/penguins_reference_cdc_order.csv`` (20 hoán vị thứ tự hàng của 338 vị trí ở
``k = 9``, ``ratio = 0.7``, seed 0, đo mức phụ thuộc thứ tự của mã gốc) và
``results/configs/reference_cdc.json`` (nguồn, mã băm, tham số, thời gian chạy).

Chạy từ gốc repo::

    .venv/Scripts/python scripts/run_reference_cdc.py              # ORL và Penguins
    .venv/Scripts/python scripts/run_reference_cdc.py --synthetic  # DS1–DS3

Tùy chọn ``--synthetic`` chạy DS1–DS3 với tham số Supplementary Table 7, ghi
``results/tables/synthetic_reference_cdc.csv``, nhãn ``results/labels/<DS>_reference_cdc.csv``
và phép thử 20 hoán vị thứ tự hàng trên DS2 (seed 0) tại ``results/tables/ds2_reference_cdc_order.csv``.
Tùy chọn ``--ds2-order`` chỉ chạy riêng phép thử 20 hoán vị trên DS2.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import embed_umap, load_penguins, orl_gabor_pca  # noqa: E402
from src.metrics import evaluate  # noqa: E402

COMMIT = "8569c6ad6b60a74bc471701030301e3619c1a3b3"
URL = f"https://raw.githubusercontent.com/ZPGuiGroupWhu/ClusteringDirectionCentrality/{COMMIT}/Toolkit/Python/cdc.py"
SHA256 = "2175b0b46d39d96ca5dfd7067fdded5473234b9495f9f7218a5966c6e1363f65"
LOCAL = ROOT / "data" / "reference" / "cdc_author.py"

ORL_SEEDS = list(range(20))
ORL_PARAMS = {"k_num": 5, "ratio": 0.7}
UMAP_PARAMS = {"n_components": 2, "n_neighbors": 8, "min_dist": 0.1}
RATIO_GRID = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99]
PENGUINS_DEFAULT = {"k_num": 13, "ratio": 0.9}
PENGUINS_ORDER_TEST = {"k_num": 9, "ratio": 0.7}  # cấu hình tốt nhất của mã gốc trên 342 hàng
N_PERMUTATIONS = 20
PERMUTATION_SEED = 0


def load_author_cdc():
    """Tải (nếu chưa có), kiểm mã băm và nạp hàm ``cdc_cluster`` của tác giả."""
    if not LOCAL.exists():
        LOCAL.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, LOCAL)
    digest = hashlib.sha256(LOCAL.read_bytes()).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"{LOCAL} có SHA-256 {digest}, khác bản đã đọc ({SHA256}). Xóa file rồi chạy lại.")
    spec = importlib.util.spec_from_file_location("cdc_author", LOCAL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.cdc_cluster


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


SYNTHETIC_PARAMS = {"DS1": (30, 0.70), "DS2": (8, 0.67), "DS3": (11, 0.92)}  # Supplementary Table 7


def run_ds2_order(cdc_cluster, tables: Path) -> None:
    """Chạy 20 hoán vị thứ tự hàng của DS2 (seed cố định) để đo phụ thuộc thứ tự của mã gốc."""
    from src.data import load_synthetic

    X, y = load_synthetic("DS2")
    k, r = SYNTHETIC_PARAMS["DS2"]
    rng = np.random.default_rng(PERMUTATION_SEED)
    perm_rows = []
    for t in range(N_PERMUTATIONS):
        perm = rng.permutation(X.shape[0])
        back = np.argsort(perm)
        labels = cdc_cluster(X[perm], k_num=k, ratio=r)[back]
        perm_rows.append({"permutation": t, "k_num": k, "ratio": r, **evaluate(y, labels)})
    write_csv(tables / "ds2_reference_cdc_order.csv", perm_rows)
    aris = np.array([row["ARI"] for row in perm_rows])
    print("DS2 order test (seed", PERMUTATION_SEED, ") ARI min/median/max:",
          round(float(aris.min()), 4), round(float(np.median(aris)), 4), round(float(aris.max()), 4))


def run_synthetic(cdc_cluster, tables: Path) -> None:
    """DS1–DS3 với tham số Supplementary Table 7, lấy số đối chứng từ mã gốc cho notebook 01.

    Mã gốc lặp Python trên mọi cặp điểm, nên DS3 (7247 điểm) mất vài phút.
    """
    from src.data import load_synthetic

    rows = []
    labels_dir = ROOT / "results" / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    for name, (k, r) in SYNTHETIC_PARAMS.items():
        X, y = load_synthetic(name)
        t0 = time.perf_counter()
        labels = cdc_cluster(X, k_num=k, ratio=r)
        rows.append({"dataset": name, "k": k, "ratio": r, **evaluate(y, labels),
                     "runtime_s": round(time.perf_counter() - t0, 3)})
        np.savetxt(labels_dir / f"{name}_reference_cdc.csv", labels.astype(int), fmt="%d")
        print(rows[-1])
    write_csv(tables / "synthetic_reference_cdc.csv", rows)
    run_ds2_order(cdc_cluster, tables)


def main() -> None:
    cdc_cluster = load_author_cdc()
    tables = ROOT / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    if "--ds2-order" in sys.argv:
        run_ds2_order(cdc_cluster, tables)
        return
    if "--synthetic" in sys.argv:
        run_synthetic(cdc_cluster, tables)
        return

    # ORL: cùng embedding với notebook 02.
    X_pca, _, y_orl = orl_gabor_pca()
    orl_rows = []
    for seed in ORL_SEEDS:
        emb = embed_umap(X_pca, random_state=seed, **UMAP_PARAMS)
        t0 = time.perf_counter()
        labels = cdc_cluster(emb, **ORL_PARAMS)
        orl_rows.append({"seed": seed, **evaluate(y_orl, labels), "runtime_s": round(time.perf_counter() - t0, 3)})
        print("ORL seed", seed, {k: round(v, 4) for k, v in orl_rows[-1].items() if k in ("ACC", "NMI", "ARI")},
              "clusters", orl_rows[-1]["n_clusters"])
    write_csv(tables / "orl_reference_cdc.csv", orl_rows)

    # Penguins: cùng đầu vào với notebook 04.
    peng = load_penguins()
    X = StandardScaler().fit_transform(peng["X"])
    n = X.shape[0]
    k_grid = list(range(math.ceil(n / 50), math.ceil(n / 20) + 1))
    grid_rows = []
    for k in k_grid:
        for r in RATIO_GRID:
            t0 = time.perf_counter()
            labels = cdc_cluster(X, k_num=k, ratio=r)
            grid_rows.append({"k": k, "ratio": r, **evaluate(peng["y"], labels),
                              "runtime_s": round(time.perf_counter() - t0, 3)})
    write_csv(tables / "penguins_reference_cdc_grid.csv", grid_rows)

    # Cùng lưới, trên 338 vị trí phân biệt (gộp 4 cặp trùng như bản CDC của nhóm), xếp theo thứ tự
    # của np.unique (tăng dần theo tọa độ), rồi ánh xạ nhãn về 342 hàng.
    from src.cdc import cdc as team_cdc

    X_unique, inverse = np.unique(X, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    merged_rows = []
    for k in k_grid:
        for r in RATIO_GRID:
            t0 = time.perf_counter()
            labels = cdc_cluster(X_unique, k_num=k, ratio=r)[inverse]
            scores = evaluate(peng["y"], labels)
            team = evaluate(peng["y"], team_cdc(X, k=k, ratio=r))  # "trùng" = cùng ARI và cùng số cụm
            merged_rows.append({"k": k, "ratio": r, "n_positions": int(X_unique.shape[0]), **scores,
                                "same_as_team_cdc": bool(abs(scores["ARI"] - team["ARI"]) < 1e-12
                                                         and scores["n_clusters"] == team["n_clusters"]),
                                "runtime_s": round(time.perf_counter() - t0, 3)})
    write_csv(tables / "penguins_reference_cdc_grid_merged.csv", merged_rows)
    print("Penguins merged best ARI", max(merged_rows, key=lambda row: row["ARI"]),
          "same as team:", sum(row["same_as_team_cdc"] for row in merged_rows), "/", len(merged_rows))

    # Mã gốc nối điểm theo thứ tự hàng: hoán vị ngẫu nhiên thứ tự 338 vị trí (seed cố định) ở
    # cấu hình tốt nhất của mã gốc để đo mức phụ thuộc thứ tự.
    rng = np.random.default_rng(PERMUTATION_SEED)
    perm_rows = []
    for t in range(N_PERMUTATIONS):
        perm = rng.permutation(X_unique.shape[0])
        back = np.argsort(perm)
        labels = cdc_cluster(X_unique[perm], **PENGUINS_ORDER_TEST)[back][inverse]
        perm_rows.append({"permutation": t, **PENGUINS_ORDER_TEST, **evaluate(peng["y"], labels)})
    write_csv(tables / "penguins_reference_cdc_order.csv", perm_rows)
    aris = np.array([row["ARI"] for row in perm_rows])
    print("Penguins order test ARI min/median/max", aris.min(), np.median(aris), aris.max())
    best = max(grid_rows, key=lambda row: row["ARI"])
    default = next(row for row in grid_rows if row["k"] == PENGUINS_DEFAULT["k_num"] and row["ratio"] == PENGUINS_DEFAULT["ratio"])
    print("Penguins default", default)
    print("Penguins best ARI", best)

    summary = {
        "source": URL,
        "sha256": SHA256,
        "note": "Mã của tác giả, tải lúc chạy, không sửa; chỉ dùng để đối chiếu.",
        "orl": {"params": ORL_PARAMS, "umap": UMAP_PARAMS, "seeds": ORL_SEEDS,
                **{f"{m}_{s}": float(f(np.array([r[m] for r in orl_rows])))
                   for m in ("ACC", "NMI", "ARI")
                   for s, f in (("mean", np.mean), ("std", lambda v: np.std(v, ddof=1)), ("max", np.max))},
                "n_clusters_mean": float(np.mean([r["n_clusters"] for r in orl_rows]))},
        "penguins": {"k_grid": k_grid, "ratio_grid": RATIO_GRID, "default": default, "best_ari": best},
    }
    configs = ROOT / "results" / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    (configs / "reference_cdc.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary["orl"], indent=2))


if __name__ == "__main__":
    main()
