import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md(r"""
    # 04 — Dữ liệu mới: Palmer Penguins

    Áp dụng CDC lên một bộ dữ liệu không có trong bài báo gốc rồi đối chiếu với nhãn loài.

    **Vì sao chọn Palmer Penguins.**
    - Đây là số đo thật, 2 chiều, nên CDC dùng được trực tiếp công thức DCM 2D mà không
      cần UMAP. Kết quả vì vậy phản ánh riêng thuật toán CDC, khác với ORL.
    - Ba loài chạm nhau theo từng cặp. Chinstrap có mỏ dài như Gentoo nhưng sâu như Adelie,
      nên nằm sát cả hai loài còn lại. Đây đúng là tình huống "cụm nối yếu" mà bài báo nói
      CDC xử lý tốt, nhưng với dữ liệu tự nhiên chứ không phải dữ liệu tổng hợp.

    **Thiết lập.**
    - Đặc trưng: chiều dài và độ sâu mỏ, chuẩn hóa z-score.
    - Nhãn loài chỉ dùng để đánh giá (ACC, NMI, ARI), không đưa vào thuật toán.
    - So sánh CDC với K-means trên cùng đầu vào.

    **Nguồn dữ liệu.** Horst, Hill và Gorman (2020), gói `palmerpenguins` v0.1.0, giấy phép
    CC0.
    """)
    return (mo,)


@app.cell
def _(mo):
    import math
    import csv
    import sys
    import time

    import matplotlib.pyplot as plt
    import numpy as np

    _root = str(mo.notebook_dir().parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)

    from sklearn.metrics.cluster import contingency_matrix
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    from src.baselines import run_kmeans
    from src.data import load_penguins
    from src.display import md_table
    from src.metrics import evaluate, matched_labels
    from src.tracking import log_figure, log_result, log_table, tracked_run

    return (
        csv,
        NearestNeighbors,
        StandardScaler,
        contingency_matrix,
        evaluate,
        load_penguins,
        log_figure,
        log_result,
        log_table,
        matched_labels,
        math,
        md_table,
        np,
        plt,
        run_kmeans,
        time,
        tracked_run,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Cấu hình

    - **K-means**: `n_clusters = 3` (số loài), `n_init = 10`. Chạy 20 seed để xem kết quả có
      ổn định không.
    - **CDC**: bài báo không có tham số cho dữ liệu này, nên notebook dò lưới `k × ratio`.
      - Lưới `k` lấy theo khoảng gợi ý ở phương trình 9 của bài: với `100 ≤ n ≤ 1000` thì
        `k ∈ [⌈n/50⌉, ⌈n/20⌉]`, tức `[7, 18]` khi `n = 342`.
      - Lưới `ratio` phủ khoảng 0.70–0.99 tác giả khuyên dùng.
      - Báo cáo hai cấu hình:
        - **mặc định**: `k` ở giữa khoảng gợi ý, `ratio = 0.9`; đây là cấu hình người dùng
          chọn được khi không có nhãn;
        - **tốt nhất theo ARI**: chọn có dùng nhãn (oracle), là mức trần của CDC trên dữ liệu
          này.
    - **Vùng chồng lấn**: một điểm thuộc vùng chồng lấn nếu trong 10 láng giềng gần nhất (trên
      dữ liệu đã chuẩn hóa) có ít nhất một con khác loài.
    """)
    return


@app.cell
def _():
    FEATURES = ("bill_length_mm", "bill_depth_mm")
    SEEDS = list(range(20))
    KMEANS_N_INIT = 10
    RATIO_GRID = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99]
    CDC_DEFAULT_RATIO = 0.9
    OVERLAP_K = 10
    LOG_TO_WANDB = True
    return (
        CDC_DEFAULT_RATIO,
        FEATURES,
        KMEANS_N_INIT,
        LOG_TO_WANDB,
        OVERLAP_K,
        RATIO_GRID,
        SEEDS,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Dữ liệu và xử lý giá trị thiếu
    """)
    return


@app.cell
def _(FEATURES, load_penguins, mo, np):
    penguins = load_penguins(features=FEATURES)
    X_raw, y_true = penguins["X"], penguins["y"]
    species_names = penguins["species_names"]
    _counts = np.bincount(y_true)
    mo.md(
        f"File gốc có **{penguins['n_raw']}** con. Bỏ **{penguins['n_dropped']}** con thiếu số đo "
        f"mỏ, còn **{X_raw.shape[0]}** mẫu: "
        + ", ".join(f"{n} {c}" for n, c in zip(species_names, _counts))
        + ". Số mẫu giữa các loài lệch nhau: Chinstrap chỉ bằng khoảng một nửa Adelie."
    )
    return X_raw, species_names, y_true


@app.cell
def _(StandardScaler, X_raw, md_table, mo, species_names, y_true):
    X = StandardScaler().fit_transform(X_raw)
    _rows = []
    for _i, _name in enumerate(species_names):
        _m, _s = X_raw[y_true == _i].mean(0), X_raw[y_true == _i].std(0, ddof=1)
        _rows.append({"Loài": _name, "Số mẫu": int((y_true == _i).sum()),
                      "Dài mỏ (mm)": f"{_m[0]:.1f} ± {_s[0]:.1f}", "Sâu mỏ (mm)": f"{_m[1]:.1f} ± {_s[1]:.1f}"})
    mo.md(
        "**Bảng 1.** Số đo mỏ theo loài (trung bình ± độ lệch chuẩn), trước chuẩn hóa. "
        "Chinstrap gần Gentoo về chiều dài và gần Adelie về độ sâu.\n\n"
        + md_table(_rows)
        + "\n\nHai đặc trưng có thang đo khác nhau (khoảng 32–60 mm và 13–22 mm), nên chuẩn hóa "
        "z-score để khoảng cách Euclid không nghiêng về chiều dài mỏ."
    )
    return (X,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Vùng chồng lấn giữa các loài

    Vùng chồng lấn được xác định chỉ từ dữ liệu và nhãn, chưa dùng thuật toán nào. Sau đó
    notebook so độ chính xác của từng phương pháp bên trong và bên ngoài vùng này.
    """)
    return


@app.cell
def _(NearestNeighbors, OVERLAP_K, X, plt, species_names, y_true):
    _, _idx = NearestNeighbors(n_neighbors=OVERLAP_K + 1).fit(X).kneighbors(X)
    in_overlap = (y_true[_idx[:, 1:]] != y_true[:, None]).any(axis=1)

    _fig, _ax = plt.subplots(figsize=(6.5, 5))
    for _i, _name in enumerate(species_names):
        _m = y_true == _i
        _ax.scatter(X[_m, 0], X[_m, 1], s=18, label=_name, alpha=0.8)
    _ax.scatter(X[in_overlap, 0], X[in_overlap, 1], s=70, facecolors="none", edgecolors="black",
                linewidths=0.8, label=f"vùng chồng lấn ({OVERLAP_K}-NN)")
    _ax.set_xlabel("dài mỏ (chuẩn hóa)")
    _ax.set_ylabel("sâu mỏ (chuẩn hóa)")
    _ax.legend(fontsize=8)
    _ax.set_title("Ba loài theo số đo mỏ; điểm khoanh đen nằm ở vùng chồng lấn")
    _fig.tight_layout()
    _fig
    return (in_overlap,)


@app.cell
def _(in_overlap, mo, species_names, y_true):
    _by_species = ", ".join(
        f"{_n} {in_overlap[y_true == _i].sum()}/{(y_true == _i).sum()}" for _i, _n in enumerate(species_names)
    )
    mo.md(f"**{in_overlap.sum()}** mẫu ({in_overlap.mean():.0%}) nằm trong vùng chồng lấn; theo loài: {_by_species}.")


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. K-means
    """)
    return


@app.cell
def _(KMEANS_N_INIT, SEEDS, X, evaluate, mo, np, run_kmeans, y_true):
    _runs = [run_kmeans(X, 3, random_state=_s, n_init=KMEANS_N_INIT) for _s in SEEDS]
    kmeans_seed_rows = [{"seed": _s, **evaluate(y_true, _l)} for _s, _l in zip(SEEDS, _runs)]
    kmeans_labels = _runs[0]
    _ari = np.array([r["ARI"] for r in kmeans_seed_rows])
    mo.md(
        f"Qua {len(SEEDS)} seed, ARI của K-means nằm trong khoảng {_ari.min():.4f}–{_ari.max():.4f} "
        f"(độ lệch chuẩn {_ari.std(ddof=1):.4f}). Phần so sánh bên dưới dùng nhãn của seed {SEEDS[0]}."
    )
    return kmeans_labels, kmeans_seed_rows


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. CDC

    Notebook gọi `cdc(X, k, ratio)` trong `src/cdc.py` do TV1 cài. Hàm trả về mảng nhãn,
    hoặc một đối tượng có thuộc tính `labels`. Khi `src/cdc.py` chưa có hàm này, ô dưới bỏ qua
    CDC để notebook vẫn chạy trọn với Run All.
    """)
    return


@app.cell
def _(CDC_DEFAULT_RATIO, RATIO_GRID, X, evaluate, math, mo, np, plt, time, y_true):
    try:
        from src.cdc import cdc as _cdc
    except ImportError:
        _cdc = None

    _n = X.shape[0]
    K_GRID = list(range(math.ceil(_n / 50), math.ceil(_n / 20) + 1))
    CDC_DEFAULT = {"k": K_GRID[len(K_GRID) // 2], "ratio": CDC_DEFAULT_RATIO}

    cdc_grid = []
    cdc_default_labels = None
    cdc_best = None
    cdc_fig = None
    if _cdc is None:
        cdc_status = mo.md("> **Chưa có hàm `cdc` trong `src/cdc.py`** (phần của TV1). Bỏ qua CDC trong lần chạy này.")
    else:
        _labels_by_cfg = {}
        for _k in K_GRID:
            for _r in RATIO_GRID:
                _t0 = time.perf_counter()
                _res = _cdc(X, k=_k, ratio=_r)
                _l = np.asarray(getattr(_res, "labels", _res))
                _labels_by_cfg[(_k, _r)] = _l
                cdc_grid.append({"k": _k, "ratio": _r, **evaluate(y_true, _l),
                                 "runtime_s": time.perf_counter() - _t0})
        cdc_default_labels = _labels_by_cfg[(CDC_DEFAULT["k"], CDC_DEFAULT["ratio"])]
        _b = max(cdc_grid, key=lambda r: r["ARI"])
        cdc_best = {"k": _b["k"], "ratio": _b["ratio"], "labels": _labels_by_cfg[(_b["k"], _b["ratio"])]}

        _ari = np.array([[next(r["ARI"] for r in cdc_grid if r["k"] == _k and r["ratio"] == _r)
                          for _r in RATIO_GRID] for _k in K_GRID])
        _fig, _ax = plt.subplots(figsize=(6.5, 5))
        _im = _ax.imshow(_ari, aspect="auto", origin="lower", cmap="viridis", vmin=min(0, _ari.min()), vmax=1)
        _ax.set_xticks(range(len(RATIO_GRID)), [f"{r:.2f}" for r in RATIO_GRID])
        _ax.set_yticks(range(len(K_GRID)), K_GRID)
        _ax.set_xlabel("ratio")
        _ax.set_ylabel("k")
        _fig.colorbar(_im, ax=_ax, label="ARI")
        _ax.set_title("ARI của CDC trên lưới k × ratio")
        _fig.tight_layout()
        cdc_fig = _fig
        cdc_status = mo.md(f"Mặc định `k={CDC_DEFAULT['k']}, ratio={CDC_DEFAULT['ratio']}`; tốt nhất theo ARI "
                           f"`k={cdc_best['k']}, ratio={cdc_best['ratio']}` (ARI {_b['ARI']:.4f}).")
    cdc_status
    return CDC_DEFAULT, K_GRID, cdc_best, cdc_default_labels, cdc_fig, cdc_grid


@app.cell
def _(cdc_fig):
    cdc_fig


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. So sánh kết quả

    Độ chính xác trong và ngoài vùng chồng lấn được tính sau khi ghép cụm với loài bằng
    Hungarian, như ACC. Cụm thừa không ghép được với loài nào thì tính là sai.
    """)
    return


@app.cell
def _(
    CDC_DEFAULT,
    cdc_best,
    cdc_default_labels,
    contingency_matrix,
    evaluate,
    in_overlap,
    kmeans_labels,
    matched_labels,
    md_table,
    mo,
    species_names,
    y_true,
):
    methods = {"K-means": kmeans_labels}
    if cdc_default_labels is not None:
        methods[f"CDC mặc định (k={CDC_DEFAULT['k']}, ratio={CDC_DEFAULT['ratio']})"] = cdc_default_labels
        methods[f"CDC tốt nhất theo ARI (k={cdc_best['k']}, ratio={cdc_best['ratio']})"] = cdc_best["labels"]

    results = {}
    _table = []
    _confusions = []
    for _name, _labels in methods.items():
        _correct = matched_labels(y_true, _labels) == y_true
        _scores = evaluate(y_true, _labels)
        _scores["acc_overlap"] = float(_correct[in_overlap].mean())
        _scores["acc_outside"] = float(_correct[~in_overlap].mean())
        results[_name] = _scores
        _table.append({"Phương pháp": _name, "ACC": round(_scores["ACC"], 4), "NMI": round(_scores["NMI"], 4),
                       "ARI": round(_scores["ARI"], 4), "Số cụm": _scores["n_clusters"],
                       "ACC trong vùng chồng lấn": round(_scores["acc_overlap"], 4),
                       "ACC ngoài vùng chồng lấn": round(_scores["acc_outside"], 4)})
        _cm = contingency_matrix(y_true, _labels)
        for _i, _sp in enumerate(species_names):
            _confusions.append({"Phương pháp": _name, "Loài": _sp,
                                **{f"cụm {_j}": int(_cm[_i, _j]) for _j in range(_cm.shape[1])}})

    mo.md(
        "**Bảng 2.** ACC, NMI, ARI và độ chính xác trong/ngoài vùng chồng lấn.\n\n"
        + md_table(_table)
        + "\n\n**Bảng 3.** Ma trận tiếp liên giữa loài và cụm: số con của mỗi loài rơi vào từng cụm.\n\n"
        + md_table(_confusions)
    )
    return methods, results


@app.cell
def _(X, matched_labels, methods, np, plt, species_names, y_true):
    _panels = [("Nhãn thật (loài)", y_true, None)] + [
        (_n, _l, matched_labels(y_true, _l) == y_true) for _n, _l in methods.items()
    ]
    _fig, _axes = plt.subplots(1, len(_panels), figsize=(5 * len(_panels), 4.6), squeeze=False)
    for _ax, (_title, _labels, _correct) in zip(_axes[0], _panels):
        for _c in np.unique(_labels):
            _m = _labels == _c
            _lab = species_names[_c] if _correct is None else f"cụm {_c}"
            _ax.scatter(X[_m, 0], X[_m, 1], s=14, alpha=0.8, label=_lab)
        if _correct is not None:
            _ax.scatter(X[~_correct, 0], X[~_correct, 1], marker="x", c="black", s=30,
                        label=f"gán sai ({(~_correct).sum()})")
        _ax.set_title(_title, fontsize=10)
        _ax.set_xlabel("dài mỏ (chuẩn hóa)")
        _ax.legend(fontsize=7)
    _axes[0][0].set_ylabel("sâu mỏ (chuẩn hóa)")
    _fig.suptitle("Kết quả phân cụm trên Palmer Penguins; dấu x là điểm bị gán khác loài sau khi ghép Hungarian")
    _fig.tight_layout()
    cluster_fig = _fig
    cluster_fig
    return (cluster_fig,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Ảnh hưởng của chuẩn hóa

    Chuẩn hóa z-score co giãn hai trục với hai hệ số khác nhau. DCM không đổi khi co giãn
    đều mọi trục, nhưng co giãn lệch trục làm đổi cả góc giữa các láng giềng lẫn chính tập
    láng giềng. Ô dưới so dữ liệu gốc (mm) với dữ liệu đã chuẩn hóa: K-means trên mỗi đầu
    vào, và độ trùng tập `k` láng giềng (Jaccard trung bình, `k` bằng `k` mặc định của CDC).
    """)


@app.cell
def _(CDC_DEFAULT, KMEANS_N_INIT, SEEDS, X, X_raw, evaluate, mo, np, run_kmeans, y_true):
    from sklearn.neighbors import NearestNeighbors as _NN

    _k = CDC_DEFAULT["k"]

    def _knn(Z):
        return _NN(n_neighbors=_k + 1).fit(Z).kneighbors(Z)[1][:, 1:]

    _a, _b = _knn(X_raw), _knn(X)
    _jac = float(np.mean([len(set(u) & set(v)) / len(set(u) | set(v)) for u, v in zip(_a, _b)]))
    _purity = {_n: float((y_true[_i] == y_true[:, None]).mean()) for _n, _i in (("raw", _a), ("zscore", _b))}
    _km_raw = evaluate(y_true, run_kmeans(X_raw, 3, random_state=SEEDS[0], n_init=KMEANS_N_INIT))
    _km_z = evaluate(y_true, run_kmeans(X, 3, random_state=SEEDS[0], n_init=KMEANS_N_INIT))
    scaling_stats = {
        "k": _k,
        "knn_jaccard_raw_vs_zscore": _jac,
        "knn_purity_raw": _purity["raw"],
        "knn_purity_zscore": _purity["zscore"],
        "kmeans_ARI_raw": _km_raw["ARI"],
        "kmeans_ARI_zscore": _km_z["ARI"],
        "kmeans_ACC_raw": _km_raw["ACC"],
        "kmeans_ACC_zscore": _km_z["ACC"],
    }
    mo.md(
        f"Với `k = {_k}`, tập láng giềng trên dữ liệu gốc và dữ liệu chuẩn hóa trùng nhau trung bình "
        f"**{_jac:.3f}** (Jaccard). Độ thuần láng giềng (tỉ lệ láng giềng cùng loài): gốc "
        f"**{_purity['raw']:.3f}**, chuẩn hóa **{_purity['zscore']:.3f}**. K-means (seed {SEEDS[0]}): "
        f"ARI gốc **{_km_raw['ARI']:.4f}**, chuẩn hóa **{_km_z['ARI']:.4f}**."
    )
    return (scaling_stats,)


@app.cell
def _(cdc_grid, csv, kmeans_seed_rows, mo, results, scaling_stats):
    _out = mo.notebook_dir().parent / "results" / "tables"
    _out.mkdir(parents=True, exist_ok=True)

    def _write(name, rows):
        if not rows:
            return None
        with open(_out / name, "w", newline="", encoding="utf-8") as _f:
            _w = csv.DictWriter(_f, fieldnames=list(rows[0].keys()))
            _w.writeheader()
            _w.writerows(rows)
        return name

    _saved = [
        _write("penguins_kmeans_seeds.csv", kmeans_seed_rows),
        _write("penguins_results.csv", [{"method": _n, **_v} for _n, _v in results.items()]),
        _write("penguins_cdc_grid.csv", cdc_grid),
        _write("penguins_scaling.csv", [{"statistic": _k, "value": _v} for _k, _v in scaling_stats.items()]),
    ]
    mo.md("Đã lưu " + ", ".join(f"`results/tables/{_n}`" for _n in _saved if _n) + ".")


@app.cell
def _(mo):
    mo.md(r"""
    ### Đối chiếu với mã gốc của tác giả

    `scripts/run_reference_cdc.py` gọi nguyên trạng hàm `cdc_cluster` của tác giả
    (`Toolkit/Python/cdc.py`, commit `8569c6a`) trên đúng đầu vào chuẩn hóa của notebook này, với
    cùng lưới `k × ratio`, rồi lưu `results/tables/penguins_reference_cdc_grid.csv`. Notebook chỉ
    đọc file kết quả; mã của tác giả không nằm trong repo. Để kiểm mã chạy đúng, script cũng chạy
    DS2 với tham số của Supplementary Table 7 (xem `results/tables/synthetic_reference_cdc.csv`).
    """)


@app.cell
def _(CDC_DEFAULT, csv, md_table, mo):
    _path = mo.notebook_dir().parent / "results" / "tables" / "penguins_reference_cdc_grid.csv"
    reference_grid = []
    if _path.exists():
        with open(_path, encoding="utf-8") as _f:
            reference_grid = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(_f)]
    if not reference_grid:
        _out = mo.md("> Chưa có `results/tables/penguins_reference_cdc_grid.csv`; chạy `scripts/run_reference_cdc.py`.")
    else:
        _default = next(r for r in reference_grid if r["k"] == CDC_DEFAULT["k"] and r["ratio"] == CDC_DEFAULT["ratio"])
        _best = max(reference_grid, key=lambda r: r["ARI"])
        _rows = [
            {"Cấu hình": f"mặc định (k={int(_default['k'])}, ratio={_default['ratio']})", **{m: _default[m] for m in ("ACC", "NMI", "ARI")}, "Số cụm": int(_default["n_clusters"])},
            {"Cấu hình": f"tốt nhất theo ARI (k={int(_best['k'])}, ratio={_best['ratio']})", **{m: _best[m] for m in ("ACC", "NMI", "ARI")}, "Số cụm": int(_best["n_clusters"])},
        ]
        _ari = sorted(r["ARI"] for r in reference_grid)
        _out = mo.md(
            "**Bảng 4.** CDC của tác giả trên Penguins.\n\n" + md_table(_rows)
            + f"\n\nTrên cả lưới {len(reference_grid)} cấu hình, ARI cao nhất chỉ {_ari[-1]:.4f}, trung vị "
            f"{_ari[len(_ari) // 2]:.4f}; số cụm từ {int(min(r['n_clusters'] for r in reference_grid))} đến "
            f"{int(max(r['n_clusters'] for r in reference_grid))}."
        )
    _out
    return (reference_grid,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. Ghi lên W&B

    Ghi một run cho K-means và, khi có CDC, một run cho mỗi cấu hình CDC báo cáo. Bảng dò lưới
    CDC được ghi kèm run cấu hình tốt nhất.
    """)
    return


@app.cell
def _(
    CDC_DEFAULT,
    FEATURES,
    KMEANS_N_INIT,
    LOG_TO_WANDB,
    SEEDS,
    cdc_best,
    cdc_grid,
    cluster_fig,
    kmeans_seed_rows,
    log_figure,
    log_result,
    log_table,
    methods,
    mo,
    results,
    tracked_run,
    y_true,
):
    _logged = []
    if LOG_TO_WANDB:
        _common = {"features": list(FEATURES), "scaling": "z-score"}
        for _name, _labels in methods.items():
            if _name == "K-means":
                _method, _params, _seed = "K-means", {**_common, "n_clusters": 3, "n_init": KMEANS_N_INIT}, SEEDS[0]
            elif _name.startswith("CDC mặc định"):
                _method, _params, _seed = "CDC-default", {**_common, **CDC_DEFAULT}, None
            else:
                _method, _params, _seed = "CDC-best-ARI", {**_common, "k": cdc_best["k"], "ratio": cdc_best["ratio"],
                                                            "selection": "oracle ARI"}, None
            with tracked_run("04_new_dataset", "PalmerPenguins", _method, _params, seed=_seed) as _run:
                log_result(_run, y_true, _labels, extra={k: results[_name][k] for k in ("acc_overlap", "acc_outside")})
                if _method == "K-means":
                    log_table(_run, "per_seed", kmeans_seed_rows)
                if _method == "CDC-best-ARI":
                    log_table(_run, "cdc_grid", cdc_grid)
                log_figure(_run, "clusters", cluster_fig)
            _logged.append(_method)
    mo.md(f"Đã ghi {len(_logged)} run: {', '.join(_logged)}." if _logged else "Không ghi W&B (`LOG_TO_WANDB = False`).")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 8. Nhận xét

    *Phần CDC cập nhật sau khi có hàm của TV1.*

    - **K-means** cho cùng một kết quả ở cả 20 seed (ARI 0.8259). Mọi lỗi nằm trong vùng
      chồng lấn: độ chính xác ngoài vùng là 1.0, trong vùng là 0.5. Lỗi tập trung ở
      Chinstrap, loài ít mẫu nhất và nằm giữa hai loài kia. Xem Bảng 2 và Bảng 3.
    - **Chuẩn hóa thay đổi đầu vào của CDC.** Với `k = 13`, tập láng giềng trên dữ liệu gốc
      và dữ liệu chuẩn hóa chỉ trùng trung bình 0.525 (Jaccard). K-means trên dữ liệu gốc có
      ARI 0.572, sau chuẩn hóa 0.826 (`results/tables/penguins_scaling.csv`). Vì vậy kết quả
      CDC trên dữ liệu này phải đi kèm phép chuẩn hóa đã dùng.
    - **Câu hỏi cho CDC**: các con Chinstrap ở rìa chạm sát Adelie hoặc Gentoo. Ở đó điểm
      biên của hai cụm xen vào nhau, nên luật nối `d ≤ r_i + r_j` có thể không còn chặn được
      kết nối xuyên cụm.
      - Cần xem CDC gộp Chinstrap vào loài nào, hay tách thêm cụm nhỏ (so số cụm với 3).
      - Cần xem độ chính xác trong vùng chồng lấn của CDC khác K-means thế nào.
      - Cần xem kết quả nhạy với `k` và `ratio` đến đâu (bản đồ ARI).
    - **Kết luận dự kiến**: CDC có hoạt động tốt ngoài phạm vi tác giả thử nghiệm không, khi
      các cụm là phân bố tự nhiên chồng lấn nhau chứ không có biên rõ như DS1–DS3.
    """)
    return


if __name__ == "__main__":
    app.run()
