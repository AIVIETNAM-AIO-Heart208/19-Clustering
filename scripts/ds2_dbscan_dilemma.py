"""Hình 1.1 cho chương Bối cảnh: thế khó của DBSCAN trên DS2.

DBSCAN phải chọn một eps chung cho cả bộ dữ liệu. Script dò lưới (eps, min_samples) và
kiểm tra hai việc: tách được cặp cụm nối yếu (nhãn 5, 6) và giữ trọn cụm thưa (nhãn 4,
ít nhất 80% điểm trong cùng một cụm mà nó chiếm đa số).

Chạy từ gốc repo:
    .venv/Scripts/python.exe scripts/ds2_dbscan_dilemma.py
Kết quả: in tóm tắt lưới, lưu results/figures/ds2_dbscan_dilemma.png và bản vector
report/figures/ds2_dbscan_dilemma.pdf cho báo cáo.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "figures" / "ds2_dbscan_dilemma.png"
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.baselines import run_dbscan
from src.data import load_synthetic

X, y = load_synthetic("DS2")
PAIR, SPARSE = (5, 6), 4


def dominant(labels, mask):
    vals = labels[mask & (labels != -1)]
    return np.bincount(vals).argmax() if vals.size else None


def pair_separated(labels):
    a, b = dominant(labels, y == PAIR[0]), dominant(labels, y == PAIR[1])
    return a is not None and b is not None and a != b


def sparse_kept(labels):
    """Largest share of the sparse cluster held by ONE DBSCAN cluster that it dominates."""
    m = y == SPARSE
    best = 0
    for c in np.unique(labels[m]):
        if c == -1:
            continue
        in_c = labels == c
        if np.mean(y[in_c] == SPARSE) >= 0.5:
            best = max(best, np.sum(in_c & m))
    return best / m.sum()


eps_grid = np.round(np.arange(0.3, 4.01, 0.05), 2)
ms_grid = [2, 3, 4, 5, 6, 8, 10]
sep = np.zeros((len(ms_grid), len(eps_grid)), bool)
kept = np.zeros((len(ms_grid), len(eps_grid)))
for i, ms in enumerate(ms_grid):
    for j, eps in enumerate(eps_grid):
        lab = run_dbscan(X, eps, ms)
        sep[i, j] = pair_separated(lab)
        kept[i, j] = sparse_kept(lab)
both = sep & (kept >= 0.8)
print("configs:", sep.size, "| pair separated:", sep.sum(), "| sparse kept>=80%:", (kept >= 0.8).sum(), "| both:", both.sum())
for i, ms in enumerate(ms_grid):
    e_sep = eps_grid[sep[i]]
    e_kept = eps_grid[kept[i] >= 0.8]
    print(f"min_samples={ms:2d}: separates pair for eps in [{e_sep.min() if e_sep.size else '-'}, {e_sep.max() if e_sep.size else '-'}]"
          f" | keeps sparse for eps >= {e_kept.min() if e_kept.size else '-'}")

# Figure: two DBSCAN settings (min_samples=3) + phase map.
ms = 3
i3 = ms_grid.index(ms)
e_small = float(eps_grid[sep[i3]].max())
e_large = float(eps_grid[kept[i3] >= 0.8].min())
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
for ax, eps, title in [(axes[0], e_small, "tách được cặp nối yếu, mất cụm thưa"),
                       (axes[1], e_large, "giữ được cụm thưa, gộp cặp nối yếu")]:
    lab = run_dbscan(X, eps, ms)
    noise = lab == -1
    ax.scatter(X[~noise, 0], X[~noise, 1], c=lab[~noise], cmap="tab10", s=12)
    ax.scatter(X[noise, 0], X[noise, 1], marker="x", c="black", s=25, label=f"nhiễu ({noise.sum()})")
    ax.set_title(f"DBSCAN eps={eps:.2f}, min_samples={ms}:\n{title}", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
ax = axes[2]
code = sep.astype(int) + 2 * (kept >= 0.8).astype(int)
cmap = matplotlib.colors.ListedColormap(["#dddddd", "#4c9be8", "#f2a541", "#2ca02c"])
ax.imshow(code, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=3,
          extent=[eps_grid[0] - 0.025, eps_grid[-1] + 0.025, -0.5, len(ms_grid) - 0.5])
ax.set_yticks(range(len(ms_grid)), ms_grid)
ax.set_xlabel("eps")
ax.set_ylabel("min_samples")
handles = [matplotlib.patches.Patch(color=c, label=l) for c, l in zip(
    cmap.colors, ["không đạt việc nào", "chỉ tách cặp nối yếu", "chỉ giữ cụm thưa", "đạt cả hai"])]
ax.legend(handles=handles, fontsize=8, loc="upper right")
ax.set_title(f"Lưới {sep.size} cấu hình DBSCAN: {both.sum()} cấu hình đạt cả hai", fontsize=10)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
fig.savefig(ROOT / "report" / "figures" / "ds2_dbscan_dilemma.pdf")
print("saved", OUT, "| small eps", e_small, "| large eps", e_large)

# Số liệu hình học của DS2 dùng ở Chương 1: khoảng cách ngắn nhất giữa hai cụm nối yếu và
# trung vị khoảng cách tới láng giềng gần nhất trong từng cụm.
from scipy.spatial.distance import cdist

def median_nn(points):
    d = cdist(points, points)
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))

geometry = {
    "gap_between_pair_clusters": float(cdist(X[y == PAIR[0]], X[y == PAIR[1]]).min()),
    "median_nn_pair_clusters": median_nn(X[y == PAIR[0]]) / 2 + median_nn(X[y == PAIR[1]]) / 2,
    "median_nn_sparse_cluster": median_nn(X[y == SPARSE]),
    "n_sparse_cluster": int((y == SPARSE).sum()),
}
for c in np.unique(y):
    geometry[f"median_nn_cluster_{c}"] = median_nn(X[y == c])
GEOM = ROOT / "results" / "tables" / "ds2_geometry.csv"
with open(GEOM, "w", encoding="utf-8") as fh:
    fh.write("statistic,value\n")
    fh.writelines(f"{k},{v:.4f}\n" for k, v in geometry.items())
print("saved", GEOM, geometry)
