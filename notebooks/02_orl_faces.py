import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md(
        r"""
        # 02 — So sánh hiệu năng trên ORL (Hình 5d)

        Tái hiện phần so sánh CDC với K-means trên bộ ảnh khuôn mặt ORL bằng ACC, NMI và ARI,
        theo Hình 5d của bài báo. Đây là thực nghiệm so sánh hiệu năng chính trong phạm vi cốt
        lõi mà nhóm chọn.

        **Pipeline** (chi tiết và nguồn từng tham số ở `data/README.md` và `docs/implementation_spec.md`):

        400 ảnh → đặc trưng Gabor 2240 chiều → chuẩn hóa min–max → PCA 80 chiều → UMAP 2 chiều → CDC

        **Thư viện ngoài danh sách của đề.** Notebook dùng `umap-learn==0.6.0` (UMAP, McInnes
        và cộng sự, 2018). Giảng viên đã chấp thuận ngày 17/12/2026. Thư viện này chỉ dùng ở
        **bước 5** (nhúng PCA 80 chiều xuống 2 chiều), qua hàm `embed_umap` trong `src/data.py`;
        đây là chỗ duy nhất trong repo gọi `import umap`. Bài báo cũng dùng UMAP ở đúng bước này.
        Các bước còn lại chỉ dùng `numpy`, `scipy` và `scikit-learn` (Pillow chỉ để đọc ảnh,
        matplotlib để vẽ hình). Thuật toán CDC do nhóm tự cài trong `src/cdc.py`, không dùng
        thư viện ngoài.

        **Các phương pháp chạy trong notebook**

        | Phương pháp | Đầu vào | Ghi chú |
        |---|---|---|
        | K-means (Gabor) | 2240 đặc trưng Gabor | Đối ứng với cột K-means trong Hình 5d |
        | K-means (UMAP 2D) | Cùng embedding mà CDC dùng | Nhóm thêm vào để so sánh công bằng |
        | CDC (UMAP 2D) | Embedding UMAP | Dùng hàm CDC của TV1 |

        Co-Reg, PMLRSSC và CMLRSSC là các phương pháp phân cụm đa góc nhìn (multi-view). Nhóm
        không chạy lại ba phương pháp này mà chỉ đặt số liệu tác giả báo cáo bên cạnh để tham
        chiếu.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    import csv
    import sys
    import time

    import matplotlib.pyplot as plt
    import numpy as np

    _root = str(mo.notebook_dir().parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)

    from src.baselines import run_kmeans
    from src.data import embed_umap, load_orl, orl_gabor_pca
    from src.display import md_table
    from src.metrics import accuracy, adjusted_rand_index, evaluate, nmi, relative_deviation
    from src.tracking import log_figure, log_paper_comparison, log_table, tracked_run

    return (
        csv,
        accuracy,
        adjusted_rand_index,
        embed_umap,
        evaluate,
        load_orl,
        md_table,
        log_figure,
        log_paper_comparison,
        log_table,
        nmi,
        np,
        orl_gabor_pca,
        plt,
        relative_deviation,
        run_kmeans,
        time,
        tracked_run,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Cấu hình

    - **Seed**: chạy 20 seed. Mỗi seed quyết định khởi tạo của UMAP và K-means. Bài báo
      không ghi số lần chạy; Hình 5d là biểu đồ violin, tức là phân phối của nhiều lần chạy.
    - **K-means**: `n_clusters = 40` (số người), `n_init = 1` cho mỗi seed. Phân phối giữa
      các seed vì vậy phản ánh độ nhạy với khởi tạo, giống phân phối rộng của K-means trong
      Hình 5d.
    - **UMAP**: `n_neighbors = 8`, `min_dist = 0.1`, 2 chiều; **CDC**: `k = 5`,
      `ratio = 0.7`. Cả hai bộ tham số lấy từ `main.m` của tác giả, vì bài báo và
      Supplementary không ghi.
    - **Số liệu bài báo**: tâm các violin trong Hình 5d, đọc xấp xỉ (sai số khoảng ±0.02).
      Số chính xác duy nhất là ARI tốt nhất của CDC, 0.9202, ghi trong văn bản.
    """)


@app.cell
def _():
    SEEDS = list(range(20))
    N_PEOPLE = 40
    PCA_DIM = 80
    UMAP_PARAMS = {"n_components": 2, "n_neighbors": 8, "min_dist": 0.1}
    CDC_PARAMS = {"k": 5, "ratio": 0.7}
    KMEANS_N_INIT = 1
    LOG_TO_WANDB = True

    # Tâm violin Hình 5d, đọc xấp xỉ ±0.02 (xem data/README.md và docs/implementation_spec.md).
    PAPER_FIG5D = {
        "K-means": {"ACC": 0.65, "NMI": 0.89, "ARI": 0.62},
        "Co-Reg": {"ACC": 0.72, "NMI": 0.875, "ARI": 0.65},
        "PMLRSSC": {"ACC": 0.83, "NMI": 0.93, "ARI": 0.79},
        "CMLRSSC": {"ACC": 0.83, "NMI": 0.93, "ARI": 0.79},
        "CDC": {"ACC": 0.89, "NMI": 0.97, "ARI": 0.89},
    }
    PAPER_CDC_BEST_ARI = 0.9202
    return (
        CDC_PARAMS,
        KMEANS_N_INIT,
        LOG_TO_WANDB,
        N_PEOPLE,
        PAPER_CDC_BEST_ARI,
        PAPER_FIG5D,
        PCA_DIM,
        SEEDS,
        UMAP_PARAMS,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Kiểm tra độ đo

    Hoán vị mã nhãn của một phân hoạch hoàn hảo thì cả ba độ đo phải bằng
    1. ACC dùng ghép nhãn Hungarian. NMI chuẩn hóa theo trung bình nhân của hai entropy,
    đúng định nghĩa ở Supplementary Note 3.
    """)


@app.cell
def _(accuracy, adjusted_rand_index, mo, nmi, np):
    _rng = np.random.default_rng(0)
    _y = np.repeat(np.arange(40), 10)
    _y_perm = _rng.permutation(40)[_y] + 100
    _checks = {
        "ACC": accuracy(_y, _y_perm),
        "NMI": nmi(_y, _y_perm),
        "ARI": adjusted_rand_index(_y, _y_perm),
    }
    assert all(np.isclose(v, 1.0) for v in _checks.values()), _checks
    mo.md("Hoán vị nhãn của phân hoạch hoàn hảo: " + ", ".join(f"{k} = {v:.4f}" for k, v in _checks.items()))


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Dữ liệu

    400 ảnh xám 92 × 112 của 40 người, mỗi người 10 ảnh với ánh sáng, phụ kiện và biểu cảm
    khác nhau. Lần chạy đầu, `load_orl` tự tải ảnh về `data/orl/` từ repo tác giả.
    Nhãn thật là chỉ số người.
    """)


@app.cell
def _(load_orl, np, plt):
    images, y_true = load_orl()
    assert images.shape == (400, 112, 92) and np.bincount(y_true)[1:].tolist() == [10] * 40

    _fig, _axes = plt.subplots(4, 10, figsize=(10, 5.2))
    for _i, _ax in enumerate(_axes.flat):
        _person, _shot = _i // 10 + 1, _i % 10
        _ax.imshow(images[(_person - 1) * 10 + _shot], cmap="gray")
        _ax.set_axis_off()
        if _shot == 0:
            _ax.set_title(f"người {_person}", fontsize=8, loc="left")
    _fig.suptitle("Bốn người đầu tiên của ORL, mỗi hàng là 10 ảnh của một người")
    _fig.tight_layout()
    _fig
    return (y_true,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Đặc trưng Gabor và PCA

    - Dùng 40 bộ lọc Gabor phức (5 tỉ lệ × 8 hướng, kích thước 39 × 39), áp lên ảnh bằng
      phép tương quan.
    - Với mỗi bộ lọc: lấy độ lớn đáp ứng, lấy mẫu mỗi 15 pixel (còn 8 × 7 = 56 giá trị),
      rồi chuẩn hóa z-score.
    - Nối 40 bộ lọc được 2240 đặc trưng, khớp với Supplementary Table 3.
    - Chuẩn hóa min–max từng cột trên toàn bộ 400 ảnh, rồi PCA xuống 80 chiều.
    """)


@app.cell
def _(PCA_DIM, mo, orl_gabor_pca, time, y_true):
    _t0 = time.perf_counter()
    X_pca, X_gabor, _y = orl_gabor_pca(n_components=PCA_DIM)
    assert X_gabor.shape == (400, 2240) and X_pca.shape == (400, PCA_DIM)
    assert (_y == y_true).all()
    mo.md(
        f"Đặc trưng Gabor: `{X_gabor.shape}`; sau PCA: `{X_pca.shape}`; "
        f"mất {time.perf_counter() - _t0:.1f} giây."
    )
    return X_gabor, X_pca


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Nhúng UMAP

    Bước duy nhất dùng thư viện ngoài danh sách của đề (`umap-learn`, giảng viên chấp thuận
    ngày 17/12/2026): `embed_umap` nhận ma trận PCA 80 chiều và trả về tọa độ 2 chiều, với
    `n_neighbors = 8`, `min_dist = 0.1` và seed của từng lần chạy.

    Mỗi seed cho một embedding 2 chiều khác nhau. Supplementary Table 7 cũng ghi rằng UMAP
    cho kết quả khác nhau giữa Windows và macOS dù cùng tham số. Vì vậy UMAP là nguồn biến
    động chính của CDC giữa các lần chạy. Lần nhúng đầu tiên chậm hơn vì numba phải biên
    dịch.
    """)


@app.cell
def _(SEEDS, UMAP_PARAMS, X_pca, embed_umap, mo, time):
    _t0 = time.perf_counter()
    embeddings = {_s: embed_umap(X_pca, random_state=_s, **UMAP_PARAMS) for _s in SEEDS}
    mo.md(f"{len(embeddings)} embedding UMAP, tổng thời gian {time.perf_counter() - _t0:.1f} giây.")
    return (embeddings,)


@app.cell
def _(SEEDS, embeddings, plt, y_true):
    _E = embeddings[SEEDS[0]]
    _fig, _ax = plt.subplots(figsize=(6.5, 5.5))
    _sc = _ax.scatter(_E[:, 0], _E[:, 1], c=y_true, cmap="nipy_spectral", s=14)
    _fig.colorbar(_sc, ax=_ax, label="người")
    _ax.set_title(f"Embedding UMAP 2D của 400 ảnh (seed {SEEDS[0]}), tô màu theo người")
    _ax.set_xlabel("UMAP-1")
    _ax.set_ylabel("UMAP-2")
    _fig.tight_layout()
    _fig


@app.cell
def _(mo):
    mo.md(r"""
    ### Tiền xử lý thay đổi láng giềng thế nào

    CDC chỉ nhìn `k` láng giềng gần nhất của mỗi điểm. Ô dưới đo **độ thuần láng giềng**: tỉ lệ
    trong 5 láng giềng gần nhất (đúng `k = 5` của CDC) là ảnh của cùng người. Đo trên ba
    không gian: Gabor 2240 chiều, PCA 80 chiều và UMAP 2D (từng seed). Đo thêm độ trùng tập
    5 láng giềng giữa embedding của seed 0 và các seed còn lại (chỉ số Jaccard trung bình).
    Hai số này cho biết đầu vào của CDC tốt lên hay xấu đi qua từng bước, và thay đổi bao
    nhiêu giữa các seed, trước khi chạy CDC.
    """)


@app.cell
def _(SEEDS, X_gabor, X_pca, embeddings, mo, np, y_true):
    from sklearn.neighbors import NearestNeighbors as _NN

    def _knn(Z, k=5):
        return _NN(n_neighbors=k + 1).fit(Z).kneighbors(Z)[1][:, 1:]

    def _purity(Z):
        return float((y_true[_knn(Z)] == y_true[:, None]).mean())

    _umap_purity = np.array([_purity(embeddings[_s]) for _s in SEEDS])
    _ref = _knn(embeddings[SEEDS[0]])
    _jac = []
    _changed = []
    for _s in SEEDS[1:]:
        _other = _knn(embeddings[_s])
        _jac.append(np.mean([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(_ref, _other)]))
        # Tỉ lệ láng giềng bị thay: 1 − |chung| / k (khác 1 − Jaccard, vì Jaccard chia cho phần hợp).
        _changed.append(np.mean([1 - len(set(a) & set(b)) / len(a) for a, b in zip(_ref, _other)]))
    knn_stats = {
        "purity_gabor": _purity(X_gabor),
        "purity_pca": _purity(X_pca),
        "purity_umap_mean": float(_umap_purity.mean()),
        "purity_umap_min": float(_umap_purity.min()),
        "purity_umap_max": float(_umap_purity.max()),
        "jaccard_umap_vs_seed0_mean": float(np.mean(_jac)),
        "changed_fraction_umap_vs_seed0_mean": float(np.mean(_changed)),
    }
    mo.md(
        f"Độ thuần 5 láng giềng: Gabor **{knn_stats['purity_gabor']:.3f}**, PCA 80 chiều "
        f"**{knn_stats['purity_pca']:.3f}**, UMAP 2D **{knn_stats['purity_umap_mean']:.3f}** trung bình "
        f"({knn_stats['purity_umap_min']:.3f}–{knn_stats['purity_umap_max']:.3f} qua {len(SEEDS)} seed). "
        f"Jaccard trung bình của tập 5 láng giềng giữa seed 0 và các seed khác: "
        f"**{knn_stats['jaccard_umap_vs_seed0_mean']:.3f}**, tức trung bình "
        f"**{knn_stats['changed_fraction_umap_vs_seed0_mean']:.1%}** láng giềng bị thay khi đổi seed."
    )
    return (knn_stats,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. K-means

    Chạy K-means trên hai loại đầu vào:
    - **Đặc trưng Gabor**: tương ứng cột K-means trong Hình 5d.
    - **Cùng embedding UMAP mà CDC dùng**: nếu chỉ so CDC trên UMAP với K-means trên
      Gabor, ta không tách được phần cải thiện do UMAP với phần do CDC.
    """)


@app.cell
def _(
    KMEANS_N_INIT,
    N_PEOPLE,
    SEEDS,
    X_gabor,
    embeddings,
    evaluate,
    run_kmeans,
    time,
    y_true,
):
    def _run_kmeans_rows(method, inputs):
        _rows = []
        for _s in SEEDS:
            _t0 = time.perf_counter()
            _labels = run_kmeans(inputs(_s), N_PEOPLE, random_state=_s, n_init=KMEANS_N_INIT)
            _rows.append({"method": method, "seed": _s, **evaluate(y_true, _labels),
                          "runtime_s": time.perf_counter() - _t0})
        return _rows

    kmeans_rows = _run_kmeans_rows("K-means (Gabor)", lambda _s: X_gabor) + _run_kmeans_rows(
        "K-means (UMAP 2D)", lambda _s: embeddings[_s]
    )
    return (kmeans_rows,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. CDC

    Notebook gọi bắt buộc `cdc(X, k=..., ratio=...)` trong `src/cdc.py` do TV1 cài. Hàm trả về
    mảng nhãn cụm nguyên một chiều theo đúng thứ tự hàng gốc. CDC tự quyết định số cụm.
    """)


@app.cell
def _(CDC_PARAMS, SEEDS, embeddings, evaluate, mo, np, time, y_true):
    from src.cdc import cdc as _cdc

    cdc_rows = []
    cdc_labels = {}
    for _s in SEEDS:
        _t0 = time.perf_counter()
        _out = _cdc(embeddings[_s], **CDC_PARAMS)
        _labels = np.asarray(getattr(_out, "labels", _out))
        assert _labels.shape == y_true.shape and np.isfinite(_labels).all(), f"Nhãn CDC không hợp lệ ở seed {_s}"
        cdc_labels[_s] = _labels
        cdc_rows.append({"method": "CDC (UMAP 2D)", "seed": _s, **evaluate(y_true, _labels),
                         "runtime_s": time.perf_counter() - _t0})
    assert len(cdc_rows) == len(SEEDS)
    mo.md(f"Đã chạy CDC (`src/cdc.py`) với đủ {len(SEEDS)} seed.")
    return (cdc_rows,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 8. Kết quả và so sánh với bài báo

    Mỗi phương pháp có ba giá trị: trung bình ± độ lệch chuẩn qua 20 seed, và giá trị tốt
    nhất. Độ lệch so với bài báo tính bằng `100 × |nhóm − bài báo| / |bài báo|`, so giá trị
    trung bình của nhóm với tâm violin trong Hình 5d. Riêng ARI tốt nhất của CDC được so
    với số 0.9202 ghi trong văn bản.
    """)


@app.cell
def _(
    PAPER_CDC_BEST_ARI,
    PAPER_FIG5D,
    cdc_rows,
    kmeans_rows,
    md_table,
    mo,
    np,
    relative_deviation,
):
    all_rows = kmeans_rows + cdc_rows
    _paper_key = {"K-means (Gabor)": "K-means", "CDC (UMAP 2D)": "CDC"}
    summary = {}
    _table = []
    for _method in dict.fromkeys(r["method"] for r in all_rows):
        _rs = [r for r in all_rows if r["method"] == _method]
        _stats = {}
        for _m in ("ACC", "NMI", "ARI"):
            _v = np.array([r[_m] for r in _rs])
            _stats[_m] = {"mean": _v.mean(), "std": _v.std(ddof=1), "max": _v.max()}
        summary[_method] = _stats
        _row = {"Phương pháp": _method, "Số lần chạy": len(_rs)}
        for _m in ("ACC", "NMI", "ARI"):
            _row[_m] = f"{_stats[_m]['mean']:.3f} ± {_stats[_m]['std']:.3f} (max {_stats[_m]['max']:.3f})"
        _row["Số cụm (TB)"] = f"{np.mean([r['n_clusters'] for r in _rs]):.1f}"
        _table.append(_row)
    for _name in ("Co-Reg", "PMLRSSC", "CMLRSSC"):
        _table.append({"Phương pháp": f"{_name} (bài báo, ~)", "Số lần chạy": "—",
                       **{m: f"~{PAPER_FIG5D[_name][m]:g}" for m in ("ACC", "NMI", "ARI")},
                       "Số cụm (TB)": "—"})

    _dev = []
    for _method, _key in _paper_key.items():
        if _method not in summary:
            continue
        for _m in ("ACC", "NMI", "ARI"):
            _ours, _paper = summary[_method][_m]["mean"], PAPER_FIG5D[_key][_m]
            _d, _kind = relative_deviation(_ours, _paper)
            _dev.append({"Phương pháp": _method, "Độ đo": _m, "Nhóm (TB)": round(_ours, 4),
                         "Bài báo (~)": _paper, "Độ lệch": f"{_d:.1f}%" if _kind == "relative_%" else f"{_d:.4f}"})
    if "CDC (UMAP 2D)" in summary:
        _best = summary["CDC (UMAP 2D)"]["ARI"]["max"]
        _d, _ = relative_deviation(_best, PAPER_CDC_BEST_ARI)
        _dev.append({"Phương pháp": "CDC (UMAP 2D)", "Độ đo": "ARI tốt nhất", "Nhóm (TB)": round(_best, 4),
                     "Bài báo (~)": PAPER_CDC_BEST_ARI, "Độ lệch": f"{_d:.1f}%"})

    mo.md(
        "**Bảng 1.** Kết quả trên ORL qua các seed, kèm số liệu tác giả báo cáo cho ba phương pháp đa góc nhìn.\n\n"
        + md_table(_table)
        + "\n\n**Bảng 2.** Độ lệch so với số liệu bài báo.\n\n"
        + md_table(_dev)
    )
    return all_rows, summary


@app.cell
def _(PAPER_FIG5D, all_rows, mo, np, plt):
    _methods = list(dict.fromkeys(r["method"] for r in all_rows))
    _paper_key = {"K-means (Gabor)": "K-means", "CDC (UMAP 2D)": "CDC"}
    _fig, _axes = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
    for _ax, _m in zip(_axes, ("ACC", "NMI", "ARI")):
        _data = [np.array([r[_m] for r in all_rows if r["method"] == _meth]) for _meth in _methods]
        _parts = _ax.violinplot(_data, showmedians=True)
        for _body in _parts["bodies"]:
            _body.set_alpha(0.6)
        for _i, _meth in enumerate(_methods, start=1):
            if _meth in _paper_key:
                _ax.scatter(_i, PAPER_FIG5D[_paper_key[_meth]][_m], marker="D", color="black", zorder=3,
                            label="Bài báo (tâm violin, ~)" if _i == 1 else None)
        _ax.set_ylabel(_m)
        _ax.grid(axis="y", alpha=0.3)
    _axes[0].legend(loc="lower right", fontsize=8)
    _axes[-1].set_xticks(range(1, len(_methods) + 1), _methods)
    _fig.suptitle("Phân phối ACC, NMI, ARI trên ORL qua 20 seed (nhóm tự chạy)")
    _fig.tight_layout()
    _root_dir = mo.notebook_dir().parent
    (_root_dir / "results" / "figures").mkdir(parents=True, exist_ok=True)
    (_root_dir / "report" / "figures").mkdir(parents=True, exist_ok=True)
    _fig.savefig(_root_dir / "results" / "figures" / "orl_violin.png", dpi=220)
    _fig.savefig(_root_dir / "report" / "figures" / "orl_violin.pdf")
    violin_fig = _fig
    violin_fig
    return (violin_fig,)


@app.cell
def _(all_rows, csv, knn_stats, mo, summary):
    assert "CDC (UMAP 2D)" in summary, "Thiếu kết quả CDC trước khi ghi bảng ORL."
    _out = mo.notebook_dir().parent / "results" / "tables"
    _out.mkdir(parents=True, exist_ok=True)
    _cols = ["method", "seed", "ACC", "NMI", "ARI", "n_clusters", "runtime_s"]
    with open(_out / "orl_runs.csv", "w", newline="", encoding="utf-8") as _f:
        _w = csv.DictWriter(_f, fieldnames=_cols, extrasaction="ignore")
        _w.writeheader()
        _w.writerows(all_rows)
    with open(_out / "orl_summary.csv", "w", newline="", encoding="utf-8") as _f:
        _w = csv.writer(_f)
        _w.writerow(["method", "metric", "mean", "std", "max"])
        for _method, _stats in summary.items():
            for _m, _v in _stats.items():
                _w.writerow([_method, _m, f"{_v['mean']:.4f}", f"{_v['std']:.4f}", f"{_v['max']:.4f}"])
    with open(_out / "orl_knn_purity.csv", "w", newline="", encoding="utf-8") as _f:
        _w = csv.writer(_f)
        _w.writerow(["statistic", "value"])
        _w.writerows([[_k, f"{_v:.4f}"] for _k, _v in knn_stats.items()])
    mo.md("Đã lưu `results/tables/orl_runs.csv`, `orl_summary.csv` và `orl_knn_purity.csv`.")


@app.cell
def _(mo):
    mo.md(r"""
    ### Đối chiếu với mã gốc của tác giả

    Theo yêu cầu phân tích sai lệch của đề bài, bảng sai lệch có cột "số từ mã gốc". Script
    `scripts/run_reference_cdc.py` tải hàm `cdc_cluster` trong `Toolkit/Python/cdc.py` của tác giả
    (commit `8569c6a`, kiểm SHA-256), gọi nguyên trạng trên **đúng 20 embedding của notebook này**
    (`k = 5`, `ratio = 0.7`) và lưu `results/tables/orl_reference_cdc.csv`. Notebook chỉ đọc file
    kết quả đó; mã của tác giả không nằm trong repo. Embedding là bản UMAP Python của nhóm, còn tác
    giả chạy UMAP bằng MATLAB, nên đây là CDC gốc trên đầu vào của nhóm.
    """)


@app.cell
def _(PAPER_CDC_BEST_ARI, PAPER_FIG5D, csv, md_table, mo, np, relative_deviation):
    _path = mo.notebook_dir().parent / "results" / "tables" / "orl_reference_cdc.csv"
    reference_rows = []
    if _path.exists():
        with open(_path, encoding="utf-8") as _f:
            reference_rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(_f)]
    if not reference_rows:
        _out = mo.md("> Chưa có `results/tables/orl_reference_cdc.csv`; chạy `scripts/run_reference_cdc.py`.")
    else:
        _rows = []
        for _m in ("ACC", "NMI", "ARI"):
            _v = np.array([r[_m] for r in reference_rows])
            _d, _ = relative_deviation(_v.mean(), PAPER_FIG5D["CDC"][_m])
            _rows.append({"Độ đo": _m, "Bài báo (~, tâm violin)": PAPER_FIG5D["CDC"][_m],
                          "Mã gốc trên embedding của nhóm (TB ± ĐLC)": f"{_v.mean():.3f} ± {_v.std(ddof=1):.3f}",
                          "Tốt nhất": round(_v.max(), 4), "Độ lệch TB": f"{_d:.1f}%"})
        _best = max(r["ARI"] for r in reference_rows)
        _d, _ = relative_deviation(_best, PAPER_CDC_BEST_ARI)
        _out = mo.md(
            "**Bảng 3.** CDC của tác giả trên 20 embedding của nhóm, so với Hình 5d.\n\n" + md_table(_rows)
            + f"\n\nARI tốt nhất {_best:.4f} so với 0.9202 của bài: lệch {_d:.1f}%. Số cụm trung bình "
            f"{np.mean([r['n_clusters'] for r in reference_rows]):.1f} (40 người)."
        )
    _out
    return (reference_rows,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 9. Ghi lên W&B

    Mỗi phương pháp là một run, gom cả 20 seed:
    - `summary` giữ ACC, NMI, ARI trung bình, kèm độ lệch chuẩn, giá trị tốt nhất và độ
      lệch so với bài báo;
    - bảng `per_seed` giữ kết quả từng seed.

    Khi máy chưa đăng nhập W&B, run được lưu offline trong `wandb/`.
    """)


@app.cell
def _(
    CDC_PARAMS,
    KMEANS_N_INIT,
    LOG_TO_WANDB,
    PAPER_FIG5D,
    PCA_DIM,
    SEEDS,
    UMAP_PARAMS,
    all_rows,
    log_figure,
    log_paper_comparison,
    log_table,
    mo,
    summary,
    tracked_run,
    violin_fig,
):
    _paper_key = {"K-means (Gabor)": "K-means", "CDC (UMAP 2D)": "CDC"}
    _params = {
        "K-means (Gabor)": {"input": "gabor_2240", "n_clusters": 40, "n_init": KMEANS_N_INIT},
        "K-means (UMAP 2D)": {"input": "umap", "n_clusters": 40, "n_init": KMEANS_N_INIT, "umap": UMAP_PARAMS, "pca_dim": PCA_DIM},
        "CDC (UMAP 2D)": {"input": "umap", **CDC_PARAMS, "umap": UMAP_PARAMS, "pca_dim": PCA_DIM},
    }
    _logged = []
    if LOG_TO_WANDB:
        for _method, _stats in summary.items():
            with tracked_run("02_orl_faces", "ORL", _method, {**_params[_method], "seeds": SEEDS},
                             tags=["multi-seed"]) as _run:
                _means = {m: s["mean"] for m, s in _stats.items()}
                _run.summary.update(_means)
                _run.summary.update({f"{m}_std": s["std"] for m, s in _stats.items()})
                _run.summary.update({f"{m}_max": s["max"] for m, s in _stats.items()})
                if _method in _paper_key:
                    log_paper_comparison(_run, _means, PAPER_FIG5D[_paper_key[_method]],
                                         source="Hình 5d, tâm violin đọc xấp xỉ ±0.02")
                log_table(_run, "per_seed", [r for r in all_rows if r["method"] == _method])
                log_figure(_run, "violin_all_methods", violin_fig)
                _logged.append(_method)
    mo.md(f"Đã ghi {len(_logged)} run: {', '.join(_logged)}." if _logged else "Không ghi W&B (`LOG_TO_WANDB = False`).")


@app.cell
def _(mo):
    mo.md(r"""
    ## 10. Nhận xét

    - **K-means trên Gabor** cùng mức với Hình 5d (ACC `0.720 ± 0.033`, NMI `0.859 ± 0.018`,
      ARI `0.607 ± 0.045`; lệch tương đối `10.8%`, `3.5%`, `2.1%` so với tâm violin của bài).
      Phân phối rộng tương tự violin của tác giả, xác nhận pipeline Gabor tái tạo đúng đầu vào.
    - **K-means trên UMAP 2D** tăng mạnh so với K-means trên Gabor (ACC `0.858 ± 0.011`, NMI
      `0.944 ± 0.005`, ARI `0.812 ± 0.014`). Phần lớn khoảng cách giữa CDC và K-means trong
      Hình 5d nhiều khả năng đến từ bước UMAP chứ không chỉ từ CDC.
    - **CDC của nhóm (`src/cdc.py`) trên cùng 20 embedding UMAP 2D** đạt ACC `0.767 ± 0.029`
      (max `0.820`), NMI `0.934 ± 0.009` (max `0.949`), ARI `0.730 ± 0.059` (max `0.824`), với
      số cụm trung bình `49.2` (từ `43` đến `53` cụm cho 40 người).
      - **Đối chiếu mã gốc của tác giả trên cùng 20 embedding:** rất sát nhau (`0.768`, `0.934`,
        `0.742`; max ARI `0.821`; trung bình `51.2` cụm). Trên mọi seed, số cụm của nhóm nhỏ hơn
        hoặc bằng mã Python tác giả (khớp tuyệt đối ở seed 11 và 15), do bản nhóm lấy đầy đủ thành
        phần liên thông theo phương trình (4) còn vòng lặp mã Python tác giả bỏ qua cạnh xuất phát
        từ đỉnh đã gán nhãn nên tách thêm trung bình ~2 cụm mỗi seed.
      - **Đối chiếu K-means trên cùng embedding:** K-means (được cấp trước đúng 40 cụm) vượt cả
        CDC nhóm lẫn CDC gốc về ARI trung bình (`0.812` so với `0.730` và `0.742`) và ổn định hơn
        rõ rệt (độ lệch chuẩn ARI `0.014` so với `0.059`), do CDC tách thừa cụm nên bị trừ điểm ACC
        và ARI.
      - **Đối chiếu Hình 5d của bài báo:** lệch tương đối của CDC nhóm là `13.9%` (ACC), `3.7%`
        (NMI), `18.0%` (ARI trung bình) và `10.4%` (ARI tốt nhất `0.8243` so với `0.9202`). Vì
        CDC nhóm và mã Python tác giả khớp sát nhau trên cùng embedding, phần chênh lệch lớn so
        với bài báo nằm ở bước UMAP (tác giả dùng UMAP trên MATLAB, phụ lục ghi rõ UMAP đổi theo
        hệ điều hành) và cấu hình/số lần chạy tạo Hình 5d không được công bố đầy đủ.
    - **Biến động giữa các seed UMAP:** độ thuần 5 láng giềng tăng từ `0.886` (Gabor) lên `0.897`
      (PCA) và `0.931` (UMAP), nhưng Jaccard tập 5 láng giềng giữa seed 0 và các seed khác chỉ đạt
      `0.662`, tức trung bình khoảng `23%` láng giềng bị thay khi đổi seed (`orl_knn_purity.csv`). Việc tập láng giềng thay đổi theo seed giải thích độ rộng lớn của
      phân phối ARI của CDC (`0.588`–`0.824`), khớp với dự đoán trước khi chạy CDC.
    """)


if __name__ == "__main__":
    app.run()
