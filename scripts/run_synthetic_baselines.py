"""Chạy K-means và DBSCAN trên DS1–DS3 (Hình 1) và xuất kết quả để bàn giao cho TV1.

Thiết lập (xem docstring của ``src/baselines.py``):

- K-means: số cụm = số lớp thật, ``n_init=10``, ``random_state=SEED``.
- DBSCAN: dò lưới ``(eps, min_samples)``, giữ cấu hình ARI cao nhất (chọn tham số có dùng
  nhãn; tác giả cũng giữ kết quả tốt nhất ở Supp Table 7 và Supp Note 4). Điểm nhiễu
  tính là cụm riêng khi chấm.

Đầu ra (đường dẫn tương đối từ gốc repo):

- ``results/labels/<DS>_baselines.csv``: ``x, y, label_true, kmeans, dbscan`` (``-1`` = nhiễu).
- ``results/tables/baselines_synthetic.csv``: độ đo của từng phương pháp trên từng bộ.
- ``results/tables/dbscan_grid_<DS>.csv``: mọi cấu hình DBSCAN đã thử.
- ``results/configs/baselines_synthetic.json``: tham số tốt nhất, seed, môi trường.
- ``results/figures/baselines_synthetic.png``: lưới 3 bộ × (nhãn thật, K-means, DBSCAN).

Chạy từ gốc repo::

    .venv/Scripts/python scripts/run_synthetic_baselines.py            # W&B offline
    .venv/Scripts/python scripts/run_synthetic_baselines.py --wandb online
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.baselines import DEFAULT_MIN_SAMPLES, grid_search_dbscan, run_kmeans  # noqa: E402
from src.data import load_synthetic  # noqa: E402
from src.tracking import environment_info, log_figure, log_result, log_table, tracked_run  # noqa: E402

DATASETS = ("DS1", "DS2", "DS3")
SEED = 0
NOTEBOOK = "01_synthetic"
RESULTS = ROOT / "results"


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot(ax, X, labels, title):
    labels = np.asarray(labels)
    noise = labels == -1
    ax.scatter(X[~noise, 0], X[~noise, 1], c=labels[~noise], cmap="tab20", s=4, linewidths=0)
    if noise.any():
        ax.scatter(X[noise, 0], X[noise, 1], c="lightgrey", s=4, marker="x", linewidths=0.5)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wandb", default="offline", choices=["online", "offline", "disabled"],
                        help="Chế độ W&B (mặc định offline, đồng bộ sau bằng `wandb sync`).")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary_rows, config = [], {"seed": SEED, "datasets": {}, "env": environment_info()}
    fig, axes = plt.subplots(len(DATASETS), 3, figsize=(10, 3.3 * len(DATASETS)))

    for i, name in enumerate(DATASETS):
        X, y = load_synthetic(name)
        n_classes = int(np.unique(y).size)
        print(f"{name}: n={len(X)}, classes={n_classes}")

        # K-means
        t0 = time.perf_counter()
        km = run_kmeans(X, n_clusters=n_classes, random_state=SEED)
        km_time = time.perf_counter() - t0
        km_params = {"n_clusters": n_classes, "n_init": 10, "random_state": SEED}
        with tracked_run(NOTEBOOK, name, "K-means", km_params, seed=SEED, mode=args.wandb) as run:
            km_scores = log_result(run, y, km, {"runtime_s": km_time})
        km_scores.setdefault("n_clusters", int(np.unique(km).size))

        # DBSCAN
        t0 = time.perf_counter()
        search = grid_search_dbscan(X, y)
        db_time = time.perf_counter() - t0
        db_params = {"eps": search.eps, "min_samples": search.min_samples,
                     "selection": "grid search, max ARI vs ground truth (oracle)",
                     "min_samples_grid": list(DEFAULT_MIN_SAMPLES), "eps_grid_size": 40}
        with tracked_run(NOTEBOOK, name, "DBSCAN", db_params, mode=args.wandb) as run:
            log_result(run, y, search.labels, {"grid_runtime_s": db_time})
            log_table(run, "dbscan_grid", search.table)

        for method, scores, params in (("K-means", km_scores, km_params),
                                       ("DBSCAN", search.scores, db_params)):
            summary_rows.append({
                "dataset": name, "method": method,
                "params": json.dumps({k: v for k, v in params.items()
                                      if k in ("n_clusters", "eps", "min_samples", "random_state")}),
                "ACC": round(scores["ACC"], 4), "NMI": round(scores["NMI"], 4),
                "ARI": round(scores["ARI"], 4), "n_clusters": scores["n_clusters"],
                "n_classes": n_classes,
                "noise_fraction": round(scores.get("noise_fraction", 0.0), 4),
            })
            print(f"  {method:8s} ACC={scores['ACC']:.4f} NMI={scores['NMI']:.4f} "
                  f"ARI={scores['ARI']:.4f} clusters={scores['n_clusters']}")

        config["datasets"][name] = {"n": int(len(X)), "n_classes": n_classes,
                                    "K-means": km_params, "DBSCAN": db_params}
        _write_csv(RESULTS / "labels" / f"{name}_baselines.csv", [
            {"x": float(a), "y": float(b), "label_true": int(t), "kmeans": int(k), "dbscan": int(d)}
            for (a, b), t, k, d in zip(X, y, km, search.labels)
        ])
        _write_csv(RESULTS / "tables" / f"dbscan_grid_{name}.csv", search.table)

        _plot(axes[i, 0], X, y, f"{name} - ground truth")
        _plot(axes[i, 1], X, km, f"K-means (ARI {km_scores['ARI']:.3f})")
        _plot(axes[i, 2], X, search.labels,
              f"DBSCAN eps={search.eps:.3g}, minPts={search.min_samples} (ARI {search.scores['ARI']:.3f})")

    _write_csv(RESULTS / "tables" / "baselines_synthetic.csv", summary_rows)
    (RESULTS / "configs").mkdir(parents=True, exist_ok=True)
    (RESULTS / "configs" / "baselines_synthetic.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    fig.tight_layout()
    fig_path = RESULTS / "figures" / "baselines_synthetic.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    with tracked_run(NOTEBOOK, "DS1-DS3", "baselines-summary", mode=args.wandb) as run:
        log_table(run, "baselines_synthetic", summary_rows)
        log_figure(run, "baselines_synthetic", fig)
    print(f"Saved results to {RESULTS}")


if __name__ == "__main__":
    main()
