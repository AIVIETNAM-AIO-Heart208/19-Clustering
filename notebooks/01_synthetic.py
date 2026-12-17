import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md(
        r"""
        # 01 — Tái hiện Hình 1 trên ba bộ dữ liệu tổng hợp DS1–DS3

        Notebook này tái hiện thực nghiệm so sánh trực quan trên ba bộ dữ liệu tổng hợp
        **DS1, DS2, DS3** (Hình 1, Peng và cộng sự, *Nature Communications*, 2022) với năm cột
        phương pháp: **K-means**, **CDP**, **DBSCAN**, **LGC** và **CDC**.

        **Phân công và quy ước:**
        - **CDC** (`src/cdc.py`) và **CDP** (`src/cdp.py`) do TV1 tự cài đặt từ mô tả khoa học
          trong bài báo gốc, không sao chép mã nguồn công khai của tác giả.
        - **K-means** và **DBSCAN** dùng lại đúng cấu hình và hàm trong `src/baselines.py` do
          TV2 bàn giao (`results/configs/baselines_synthetic.json`), đồng thời đối chiếu khớp
          tuyệt đối với `results/labels/DS*_baselines.csv`.
        - **LGC** (Wang và cộng sự, *IEEE Trans. Cybernetics*, 2018; DOI `10.1109/TCYB.2017.2695218`):
          nhóm không truy cập được toàn văn IEEE và mã đủ chi tiết để xác minh công thức chuẩn hóa
          lực tổng hợp cục bộ (LRF), biểu thức chính xác của `CE`/`CO`, ngưỡng chia điểm và quy tắc
          nối có suy giảm (*damping*). Do đó nhóm **để trống** cột LGC thay vì gắn tên LGC cho một
          thuật toán phỏng đoán; giảng viên đã xác nhận ngày 17/12/2026 nhóm không cần chạy lại
          phương pháp đối chứng này.
        - **Đối chiếu mã tác giả:** cột "số từ mã gốc" đọc từ `results/tables/synthetic_reference_cdc.csv`
          và `results/labels/DS*_reference_cdc.csv` (sinh bởi `scripts/run_reference_cdc.py` gọi nguyên
          trạng `Toolkit/Python/cdc.py` ở commit `8569c6a`), tách biệt hoàn toàn khỏi đường chạy của nhóm.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    import csv
    import json
    import sys
    import time
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics.cluster import contingency_matrix

    _root = Path(mo.notebook_dir()).parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    from src.baselines import noise_as_singletons, run_dbscan, run_kmeans
    from src.cdc import cdc
    from src.cdp import cdp
    from src.data import load_synthetic
    from src.display import md_table
    from src.metrics import evaluate
    from src.tracking import environment_info, log_figure, log_result, log_table, tracked_run

    return (
        Path,
        cdc,
        cdp,
        contingency_matrix,
        csv,
        environment_info,
        evaluate,
        json,
        load_synthetic,
        log_figure,
        log_result,
        log_table,
        md_table,
        noise_as_singletons,
        np,
        plt,
        run_dbscan,
        run_kmeans,
        time,
        tracked_run,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Cấu hình thực nghiệm và nguồn tham số

    - **CDC (Bảng S7 — Supplementary Table 7 của bài báo):**
      DS1: `k = 30, ratio = 0.70`; DS2: `k = 8, ratio = 0.67`; DS3: `k = 11, ratio = 0.92`.
      Chạy trên tọa độ gốc, không dùng nhãn thật ở bất kỳ bước nào.
    - **K-means (bàn giao từ TV2):** `n_clusters` đặt bằng số lớp thật (DS1: 10, DS2: 6, DS3: 7;
      công khai việc dùng số lớp thật), `n_init = 10`, `random_state = 0`.
    - **DBSCAN (bàn giao từ TV2):** chọn `(eps, min_samples)` đạt ARI cao nhất trên lưới 480 cấu
      hình (công khai đây là cấu hình *oracle* có dùng nhãn). Khi vẽ giữ nhãn `-1` (dấu `×`);
      khi tính ACC, NMI, ARI tách mỗi điểm nhiễu thành một cụm đơn lẻ (`noise_as_singletons`) và
      báo riêng `n_clusters` (không tính nhiễu) cùng tỷ lệ nhiễu `noise_fraction`.
    - **CDP (Rodriguez & Laio, *Science*, 2014):** dùng nhân Gauss với `d_c` tại phân vị `2.0%`
      khoảng cách cặp (trong khoảng 1%–2% khuyến nghị của bài gốc) và chọn `n_clusters` tâm theo
      giá trị $\gamma_i = \rho_i \delta_i$ lớn nhất (công khai việc dùng số lớp thật tương tự K-means).
    """)


@app.cell
def _(Path, json, mo):
    ROOT = Path(mo.notebook_dir()).parent
    DATASETS = ("DS1", "DS2", "DS3")
    CDC_CONFIG = {
        "DS1": {"k": 30, "ratio": 0.70},
        "DS2": {"k": 8, "ratio": 0.67},
        "DS3": {"k": 11, "ratio": 0.92},
    }
    CDP_CONFIG = {"percent": 2.0, "kernel": "gaussian"}
    LOG_TO_WANDB = True

    _baseline_cfg_path = ROOT / "results" / "configs" / "baselines_synthetic.json"
    BASELINE_CONFIG = json.loads(_baseline_cfg_path.read_text(encoding="utf-8"))
    return (
        BASELINE_CONFIG,
        CDC_CONFIG,
        CDP_CONFIG,
        DATASETS,
        LOG_TO_WANDB,
        ROOT,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Tải dữ liệu DS1–DS3 và kiểm tra điểm trùng tọa độ

    Mỗi file `DSx.txt` lấy nguyên từ repo dữ liệu công khai của tác giả qua `src/data.py`.
    Theo đặc tả của nhóm (`docs/implementation_spec.md`), DS1 có 999 hàng gồm 974 vị trí
    phân biệt và 25 cặp trùng tọa độ; DS2 (459 hàng) và DS3 (7247 hàng) không có điểm trùng.
    """)


@app.cell
def _(DATASETS, load_synthetic, md_table, mo, np):
    datasets = {}
    _info_rows = []
    for _name in DATASETS:
        _X, _y = load_synthetic(_name)
        _u = np.unique(_X, axis=0)
        datasets[_name] = {"X": _X, "y": _y, "n_classes": int(np.unique(_y).size)}
        _info_rows.append(
            {
                "Bộ dữ liệu": _name,
                "Số hàng (N)": int(_X.shape[0]),
                "Vị trí phân biệt (n)": int(_u.shape[0]),
                "Hàng trùng": int(_X.shape[0] - _u.shape[0]),
                "Số lớp thật": int(np.unique(_y).size),
                "Phạm vi x": f"[{_X[:, 0].min():.2f}, {_X[:, 0].max():.2f}]",
                "Phạm vi y": f"[{_X[:, 1].min():.2f}, {_X[:, 1].max():.2f}]",
            }
        )
    mo.md("**Bảng 1.** Thống kê ba bộ dữ liệu tổng hợp DS1–DS3.\n\n" + md_table(_info_rows))
    return (datasets,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Chạy các phương pháp từ dữ liệu đầu vào

    Chạy đầy đủ **K-means**, **CDP**, **DBSCAN** và **CDC** từ tọa độ gốc `X`, kiểm tra khớp
    nhãn của K-means và DBSCAN với tệp bàn giao của TV2 (`results/labels/DS*_baselines.csv`).
    """)


@app.cell
def _(
    BASELINE_CONFIG,
    CDC_CONFIG,
    CDP_CONFIG,
    DATASETS,
    ROOT,
    cdc,
    cdp,
    csv,
    datasets,
    evaluate,
    md_table,
    mo,
    noise_as_singletons,
    np,
    run_dbscan,
    run_kmeans,
    time,
):
    method_labels = {}
    cdc_details = {}
    cdp_details = {}
    summary_rows = []
    tv2_checks = []

    for _name in DATASETS:
        _X = datasets[_name]["X"]
        _y = datasets[_name]["y"]
        _n_classes = datasets[_name]["n_classes"]
        _bcfg = BASELINE_CONFIG["datasets"][_name]

        # 1. K-means (đúng cấu hình TV2)
        _t0 = time.perf_counter()
        _km = run_kmeans(
            _X,
            n_clusters=_bcfg["K-means"]["n_clusters"],
            random_state=_bcfg["K-means"]["random_state"],
            n_init=_bcfg["K-means"]["n_init"],
        )
        _t_km = time.perf_counter() - _t0

        # 2. CDP (Rodriguez & Laio, 2014)
        _t0 = time.perf_counter()
        _cdp_l, _cdp_det = cdp(
            _X,
            n_clusters=_n_classes,
            percent=CDP_CONFIG["percent"],
            kernel=CDP_CONFIG["kernel"],
            return_details=True,
        )
        _t_cdp = time.perf_counter() - _t0

        # 3. DBSCAN (đúng cấu hình TV2)
        _t0 = time.perf_counter()
        _db = run_dbscan(_X, eps=_bcfg["DBSCAN"]["eps"], min_samples=_bcfg["DBSCAN"]["min_samples"])
        _t_db = time.perf_counter() - _t0

        # 4. CDC (tự cài trong src/cdc.py, tham số Bảng S7)
        _t0 = time.perf_counter()
        _cdc_l, _cdc_det = cdc(_X, **CDC_CONFIG[_name], return_details=True)
        _t_cdc = time.perf_counter() - _t0

        method_labels[_name] = {
            "K-means": _km,
            "CDP": _cdp_l,
            "DBSCAN": _db,
            "CDC": _cdc_l,
        }
        cdc_details[_name] = _cdc_det
        cdp_details[_name] = _cdp_det

        # Đối chiếu khớp với nhãn K-means và DBSCAN TV2 đã bàn giao.
        _tv2_path = ROOT / "results" / "labels" / f"{_name}_baselines.csv"
        with open(_tv2_path, encoding="utf-8") as _fh:
            _tv2_rows = list(csv.DictReader(_fh))
        _km_tv2 = np.array([int(r["kmeans"]) for r in _tv2_rows])
        _db_tv2 = np.array([int(r["dbscan"]) for r in _tv2_rows])
        _km_ari = evaluate(_km_tv2, _km)["ARI"]
        _db_match = bool(np.array_equal(_db_tv2, _db))
        tv2_checks.append(
            {
                "Bộ": _name,
                "K-means khớp TV2 (ARI)": round(_km_ari, 6),
                "DBSCAN khớp tuyệt đối TV2": _db_match,
            }
        )

        # Tổng hợp độ đo
        for _mname, _lbl, _rt, _pstr in [
            (
                "K-means",
                _km,
                _t_km,
                f"K={_n_classes}, n_init={_bcfg['K-means']['n_init']}, seed={_bcfg['K-means']['random_state']}",
            ),
            (
                "CDP",
                _cdp_l,
                _t_cdp,
                f"K={_n_classes}, pct={CDP_CONFIG['percent']}%, dc={_cdp_det['dc']:.4f}, gaussian",
            ),
            (
                "DBSCAN",
                _db,
                _t_db,
                f"eps={_bcfg['DBSCAN']['eps']:.4f}, min_samples={_bcfg['DBSCAN']['min_samples']} (oracle)",
            ),
            (
                "CDC",
                _cdc_l,
                _t_cdc,
                f"k={CDC_CONFIG[_name]['k']}, ratio={CDC_CONFIG[_name]['ratio']:.2f}",
            ),
        ]:
            if _mname == "DBSCAN":
                _sc = evaluate(_y, noise_as_singletons(_lbl))
                _n_clust = int(np.unique(_lbl[_lbl != -1]).size)
                _noise = float(np.mean(_lbl == -1))
            else:
                _sc = evaluate(_y, _lbl)
                _n_clust = int(_sc["n_clusters"])
                _noise = 0.0
            summary_rows.append(
                {
                    "dataset": _name,
                    "method": _mname,
                    "params": _pstr,
                    "ACC": _sc["ACC"],
                    "NMI": _sc["NMI"],
                    "ARI": _sc["ARI"],
                    "n_clusters": _n_clust,
                    "n_classes": _n_classes,
                    "noise_fraction": _noise,
                    "runtime_s": round(_rt, 4),
                }
            )
        summary_rows.append(
            {
                "dataset": _name,
                "method": "LGC",
                "params": "Chưa chạy (thiếu toàn văn IEEE để xác minh LRF/CE/CO và quy tắc nối)",
                "ACC": None,
                "NMI": None,
                "ARI": None,
                "n_clusters": None,
                "n_classes": _n_classes,
                "noise_fraction": None,
                "runtime_s": None,
            }
        )

    _disp = [
        {
            "Bộ": r["dataset"],
            "Phương pháp": r["method"],
            "ACC": "--" if r["ACC"] is None else f"{r['ACC']:.4f}",
            "NMI": "--" if r["NMI"] is None else f"{r['NMI']:.4f}",
            "ARI": "--" if r["ARI"] is None else f"{r['ARI']:.4f}",
            "Số cụm": "--" if r["n_clusters"] is None else f"{r['n_clusters']}/{r['n_classes']}",
            "Nhiễu": "--" if r["noise_fraction"] is None else f"{100 * r['noise_fraction']:.2f}%",
            "Thời gian (s)": "--" if r["runtime_s"] is None else f"{r['runtime_s']:.3f}",
        }
        for r in summary_rows
    ]
    mo.md(
        "**Bảng 2.** Độ đo đánh giá trên DS1–DS3 (nhiễu DBSCAN tách thành singleton khi chấm; "
        "`Số cụm` không tính nhiễu).\n\n"
        + md_table(_disp)
        + "\n\n**Kiểm tra khớp với tệp bàn giao của TV2:**\n\n"
        + md_table(tv2_checks)
    )
    return cdc_details, cdp_details, method_labels, summary_rows


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Tái tạo lưới trực quan theo bố cục Hình 1 (DS1–DS3 × 5 phương pháp)

    Mỗi hàng là một bộ dữ liệu (DS1, DS2, DS3) giữ cùng giới hạn trục và tỷ lệ hình học
    `equal` giữa các cột. Cột LGC giữ đúng vị trí của Hình 1 và ghi rõ lý do chưa tái chạy.
    """)


@app.cell
def _(DATASETS, ROOT, datasets, method_labels, np, plt):
    _cols = ["K-means", "CDP", "DBSCAN", "LGC", "CDC"]
    _palette = list(plt.cm.tab10.colors) + list(plt.cm.Set2.colors)

    fig_grid, _axes = plt.subplots(len(DATASETS), len(_cols), figsize=(15.5, 9.2))
    for _r, _ds in enumerate(DATASETS):
        _X = datasets[_ds]["X"]
        _xpad = 0.06 * (_X[:, 0].max() - _X[:, 0].min())
        _ypad = 0.06 * (_X[:, 1].max() - _X[:, 1].min())
        _xlim = (_X[:, 0].min() - _xpad, _X[:, 0].max() + _xpad)
        _ylim = (_X[:, 1].min() - _ypad, _X[:, 1].max() + _ypad)
        _pt_size = 5.5 if _ds != "DS3" else 1.8

        for _c, _m in enumerate(_cols):
            _ax = _axes[_r, _c]
            if _r == 0:
                _ax.set_title(_m, fontsize=11, fontweight="bold", pad=6)
            if _c == 0:
                _ax.set_ylabel(f"{_ds}\n(N={len(_X)})", fontsize=10, fontweight="bold")

            if _m == "LGC":
                _ax.text(
                    0.5,
                    0.5,
                    "Chưa tái chạy\n(thiếu toàn văn IEEE\ncho LRF/CE/CO & quy tắc nối)",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="#444444",
                    transform=_ax.transAxes,
                )
                _ax.set_xticks([])
                _ax.set_yticks([])
                for _sp in _ax.spines.values():
                    _sp.set_linestyle("--")
                    _sp.set_color("#999999")
                continue

            _lbl = method_labels[_ds][_m]
            _uniq = sorted(u for u in np.unique(_lbl) if u != -1)
            for _idx, _u in enumerate(_uniq):
                _mask = _lbl == _u
                _ax.scatter(
                    _X[_mask, 0],
                    _X[_mask, 1],
                    s=_pt_size,
                    color=_palette[_idx % len(_palette)],
                    alpha=0.88,
                    linewidths=0,
                )
            _noise = _lbl == -1
            if _noise.any():
                _ax.scatter(
                    _X[_noise, 0],
                    _X[_noise, 1],
                    s=max(_pt_size * 2.4, 10.0),
                    marker="x",
                    color="#111111",
                    linewidths=0.8,
                    label="nhiễu",
                )
            _ax.set_xlim(*_xlim)
            _ax.set_ylim(*_ylim)
            _ax.set_aspect("equal", adjustable="box")
            _ax.set_xticks([])
            _ax.set_yticks([])
            _n_cl = len(_uniq)
            _tag = f"{_n_cl} cụm" + (f", {int(_noise.sum())} nhiễu" if _noise.any() else "")
            _ax.text(
                0.03,
                0.04,
                _tag,
                transform=_ax.transAxes,
                fontsize=7.8,
                bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.5},
            )

    fig_grid.suptitle(
        "Tái hiện Hình 1 trên DS1–DS3 (nhóm tự chạy từ dữ liệu đầu vào)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig_grid.tight_layout(rect=[0, 0, 1, 0.965])
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    (ROOT / "report" / "figures").mkdir(parents=True, exist_ok=True)
    fig_grid.savefig(ROOT / "results" / "figures" / "fig1_synthetic_grid.png", dpi=220)
    fig_grid.savefig(ROOT / "report" / "figures" / "fig1_synthetic_grid.pdf")
    fig_grid
    return (fig_grid,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Phân tích theo từng cụm trên DS2 (cụm thưa 20 điểm và cặp cụm nối yếu)

    Trên DS2 (459 điểm, 6 lớp thật), độ đo tổng hợp có thể che lấp lỗi trên cụm nhỏ (ví dụ
    DBSCAN đạt ARI `0.9949` dù đánh nhiễu toàn bộ 20 điểm của cụm thưa). Bảng dưới đây kiểm
    tra trực tiếp từng lớp thật của DS2 bằng bảng tiếp liên (*contingency matrix*): số điểm
    rơi vào cụm chính của lớp, số cụm mà lớp bị tách ra, có bị gộp với lớp khác hay bị đánh
    nhiễu không.
    """)


@app.cell
def _(contingency_matrix, datasets, md_table, method_labels, mo, np):
    _y2 = datasets["DS2"]["y"]
    _class_desc = {
        1: "Lớp 1 — cụm dày phi cầu (92 điểm)",
        2: "Lớp 2 — cụm vòng ngoài (158 điểm)",
        3: "Lớp 3 — cụm đảo trong vòng (16 điểm)",
        4: "Lớp 4 — cụm thưa góc phải dưới (20 điểm)",
        5: "Lớp 5 — cụm tròn nối yếu trái (86 điểm)",
        6: "Lớp 6 — cụm tròn nối yếu phải (87 điểm)",
    }
    ds2_breakdown = []
    for _m in ("K-means", "CDP", "DBSCAN", "CDC"):
        _lbl = method_labels["DS2"][_m]
        _cm = contingency_matrix(_y2, _lbl)
        _pred_ids = np.unique(_lbl)
        _classes = np.unique(_y2)
        for _i, _c in enumerate(_classes):
            _row = _cm[_i]
            _noise_cnt = int(_row[_pred_ids == -1].sum()) if (-1 in _pred_ids) else 0
            _non_noise_mask = _pred_ids != -1
            _nn_counts = _row[_non_noise_mask]
            _nn_ids = _pred_ids[_non_noise_mask]
            _nonzero = np.flatnonzero(_nn_counts > 0)
            _n_pieces = int(_nonzero.size)
            _merged_with = []
            for _j in _nonzero:
                _col = _cm[:, np.flatnonzero(_pred_ids == _nn_ids[_j])[0]]
                _others = [int(_classes[k]) for k in np.flatnonzero(_col > 0) if int(_classes[k]) != int(_c)]
                _merged_with.extend(_others)
            _merged_with = sorted(set(_merged_with))
            if _noise_cnt == int(_row.sum()):
                _status = f"Mất trọn cụm ({_noise_cnt} điểm nhiễu)"
            elif _n_pieces > 1 and _merged_with:
                _status = f"Bị tách thành {_n_pieces} mảnh & gộp với lớp {_merged_with}"
            elif _n_pieces > 1:
                _status = f"Bị tách thành {_n_pieces} mảnh"
            elif _merged_with:
                _status = f"Giữ liền mạch nhưng gộp với lớp {_merged_with}"
            else:
                _status = "Nhận diện chính xác (1 cụm riêng)"
            ds2_breakdown.append(
                {
                    "Phương pháp": _m,
                    "Lớp thật": _class_desc[int(_c)],
                    "Số điểm": int(_row.sum()),
                    "Số mảnh cụm": _n_pieces,
                    "Số điểm nhiễu": _noise_cnt,
                    "Gộp với lớp": "--" if not _merged_with else ", ".join(map(str, _merged_with)),
                    "Trạng thái": _status,
                }
            )
    mo.md("**Bảng 3.** Kiểm chứng từng cụm trên DS2 cho bốn phương pháp đã chạy.\n\n" + md_table(ds2_breakdown))
    return (ds2_breakdown,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Đối chiếu CDC của nhóm với mã Python công khai của tác giả và phân tích sai lệch

    Hình 1 trong bài báo chỉ công bố đồ họa, không in bảng ACC/NMI/ARI. Nhóm đối chiếu
    trực tiếp cài đặt độc lập (`src/cdc.py`) với kết quả chạy nguyên trạng `Toolkit/Python/cdc.py`
    của tác giả (`results/tables/synthetic_reference_cdc.csv`, `results/labels/DS*_reference_cdc.csv`)
    và cô lập chính xác nguyên nhân mọi sai lệch.
    """)


@app.cell
def _(
    CDC_CONFIG,
    DATASETS,
    ROOT,
    cdc_details,
    csv,
    datasets,
    evaluate,
    md_table,
    method_labels,
    mo,
    np,
):
    from src.cdc import assign_boundary_points, compute_reachable_radii, connect_internal_points
    import math as _math

    _ref_path = ROOT / "results" / "tables" / "synthetic_reference_cdc.csv"
    with open(_ref_path, encoding="utf-8") as _fh:
        _ref_rows = {r["dataset"]: r for r in csv.DictReader(_fh)}

    cdc_vs_ref_rows = []
    for _name in DATASETS:
        _y = datasets[_name]["y"]
        _ours = evaluate(_y, method_labels[_name]["CDC"])
        _ref = _ref_rows[_name]
        for _m in ("ACC", "NMI", "ARI"):
            _rval = float(_ref[_m])
            _oval = float(_ours[_m])
            _diff = _oval - _rval
            _rel_pct = 100.0 * abs(_diff) / abs(_rval) if _rval != 0 else abs(_diff)
            cdc_vs_ref_rows.append(
                {
                    "dataset": _name,
                    "metric": _m,
                    "paper_fig1": "Chỉ công bố hình",
                    "author_python": round(_rval, 4),
                    "ours_cdc": round(_oval, 4),
                    "diff_vs_author": round(_diff, 4),
                    "rel_dev_pct": f"{_rel_pct:.2f}%",
                    "clusters_author": int(_ref["n_clusters"]),
                    "clusters_ours": int(_ours["n_clusters"]),
                }
            )

    # Kiểm chứng định lượng nguyên nhân sai lệch trên DS2:
    # (a) Số cạnh xuyên lớp chính xác theo Eq. (4) trong src/cdc.py
    _X2, _y2 = datasets["DS2"]["X"], datasets["DS2"]["y"]
    _d2 = cdc_details["DS2"]
    _u2 = _d2["unique_coords"]
    _y2_u = np.empty(len(_u2), dtype=int)
    _y2_u[_d2["inverse_indices"]] = _y2
    _i_idx = _d2["unique_internal_indices"]
    _b_idx = _d2["unique_boundary_indices"]
    _, _, _edges2 = connect_internal_points(_u2[_i_idx], _d2["unique_radii"], return_edges=True)
    _cross2 = [
        (u, v, int(_y2_u[_i_idx[u]]), int(_y2_u[_i_idx[v]]),
         float(np.hypot(*(_u2[_i_idx[u]] - _u2[_i_idx[v]]))),
         float(_d2["unique_radii"][u]), float(_d2["unique_radii"][v]))
        for u, v in _edges2
        if _y2_u[_i_idx[u]] != _y2_u[_i_idx[v]]
    ]

    # (b) Cô lập 2 nhân tố: (i) cắt ratio kiểu Python tác giả (308 vs 307 điểm nội bộ) với CC đúng;
    #     (ii) giữ đúng 307 điểm nội bộ & bán kính nhưng dùng vòng lặp theo thứ tự hàng chỉ mở rộng nút chưa có nhãn.
    _s_dcm = np.sort(_d2["unique_dcm"])
    _mask308 = _d2["unique_dcm"] < _s_dcm[_math.ceil(len(_u2) * CDC_CONFIG["DS2"]["ratio"])]
    _i308, _b308 = np.flatnonzero(_mask308), np.flatnonzero(~_mask308)
    _r308 = compute_reachable_radii(_u2[_i308], _u2[_b308])
    _il308, _ = connect_internal_points(_u2[_i308], _r308)
    _ul308 = np.empty(len(_u2), dtype=int)
    _ul308[_i308] = _il308
    _ul308[_b308] = assign_boundary_points(_u2[_b308], _u2[_i308], _il308)
    _sc_factor_a = evaluate(_y2, _ul308[_d2["inverse_indices"]])

    _is_int_row = _d2["is_internal"]
    _r_row = _d2["radii_all"]
    _cl_loop = np.zeros(len(_X2), dtype=int)
    _mark = 1
    for _i in range(len(_X2)):
        if _is_int_row[_i] and _cl_loop[_i] == 0:
            _cl_loop[_i] = _mark
            for _j in range(len(_X2)):
                if _is_int_row[_j] and _math.hypot(_X2[_i, 0] - _X2[_j, 0], _X2[_i, 1] - _X2[_j, 1]) <= _r_row[_i] + _r_row[_j]:
                    if _cl_loop[_j] == 0:
                        _cl_loop[_j] = _cl_loop[_i]
                    else:
                        _cl_loop[_cl_loop == _cl_loop[_j]] = _cl_loop[_i]
            _mark += 1
    _ir = np.flatnonzero(_is_int_row)
    _br = np.flatnonzero(~_is_int_row)
    _cl_loop[_br] = assign_boundary_points(_X2[_br], _X2[_ir], _cl_loop[_ir])
    _sc_factor_b = evaluate(_y2, _cl_loop)

    _order_path = ROOT / "results" / "tables" / "ds2_reference_cdc_order.csv"
    _order_txt = ""
    if _order_path.exists():
        with open(_order_path, encoding="utf-8") as _fh:
            _orows = list(csv.DictReader(_fh))
        _o_aris = np.array([float(r["ARI"]) for r in _orows])
        _n_perf = int(np.sum(np.isclose(_o_aris, 1.0, atol=1e-9)))
        _n_five = int(np.sum(np.isclose(_o_aris, 0.9520189706579069, atol=1e-4)))
        _n_other = len(_orows) - _n_perf - _n_five
        _order_txt = (
            f" Hơn nữa, thử nghiệm 20 hoán vị thứ tự hàng DS2 (`seed = 0`, lưu tại "
            f"`results/tables/ds2_reference_cdc_order.csv` qua `scripts/run_reference_cdc.py --ds2-order`) "
            f"cho thấy mã Python tác giả chỉ đạt `ARI = 1.0000` ở **{_n_perf}/20** hoán vị, rơi về "
            f"5 cụm (`ARI = 0.9520`) ở **{_n_five}/20** hoán vị và tách lệch 6–8 cụm ở **{_n_other}/20** "
            f"hoán vị (ARI dao động `{_o_aris.min():.4f}`–`{_o_aris.max():.4f}`, trung vị `{np.median(_o_aris):.4f}`)."
        )

    _edge_text = "\n".join(
        f"- Cạnh nội bộ `({u}, {v})` nối lớp {cu}–{cv}: `d = {d:.4f} ≤ r_u + r_v = {ru:.4f} + {rv:.4f} = {ru + rv:.4f}`"
        for u, v, cu, cv, d, ru, rv in _cross2
    )
    mo.md(
        "**Bảng 4.** Đối chiếu CDC của nhóm (`src/cdc.py`) với bản Python công khai của tác giả "
        "(`Toolkit/Python/cdc.py`, chạy qua `scripts/run_reference_cdc.py`).\n\n"
        + md_table(cdc_vs_ref_rows)
        + "\n\n**Nguyên nhân đã kiểm chứng:**\n"
        + "1. **DS1 (`ACC = NMI = ARI = 1.0000`, 10 cụm vs mã Python tác giả `0.9930 / 0.9945 / 0.9926`, 11 cụm):** "
        + "DS1 có 25 cặp hàng trùng tọa độ. Bản cài nhóm gộp còn 974 vị trí phân biệt (681 nội bộ, 293 biên) theo đặc tả nên phân tách hoàn hảo cả 10 cụm. "
        + "Mã Python của tác giả không gộp điểm trùng nên vectơ 0 bị gán góc `0`, làm tách lớp 8 thành hai mảnh `94 + 7`.\n"
        + "2. **DS2 (`ACC = 0.9564, NMI = 0.9629, ARI = 0.9520`, 5 cụm vs mã Python tác giả `1.0000`, 6 cụm):** "
        + f"Dưới đúng điều kiện phương trình (4) ($d \\le r_i + r_j$, thành phần liên thông bất biến hoán vị), có đúng **{len(_cross2)} cạnh xuyên cụm** giữa cụm thưa (Lớp 4, bán kính tới 4.32) và cụm dày kế cận (Lớp 1):\n{_edge_text}\n"
        + f"Cô lập nhân tố kiểm chứng được: (i) đổi ngưỡng cắt sang 308 điểm nội bộ như Python tác giả nhưng giữ thành phần liên thông đúng vẫn cho **{_sc_factor_a['n_clusters']} cụm, ARI = {_sc_factor_a['ARI']:.4f}**; "
        + f"(ii) giữ nguyên 307 điểm nội bộ và bán kính của nhóm nhưng thay bước nối bằng vòng lặp theo thứ tự hàng chỉ mở rộng đỉnh chưa có nhãn (`if cluster[i] == 0`) cho đúng **{_sc_factor_b['n_clusters']} cụm, ARI = {_sc_factor_b['ARI']:.4f}**.{_order_txt} "
        + "Như vậy, bản Python tác giả tách được Lớp 4 khỏi Lớp 1 trên thứ tự gốc của `DS2.txt` là do vòng lặp bỏ sót cạnh giữa hai đỉnh đã được gán nhãn từ trước (phụ thuộc thứ tự hàng), không phải vì phương trình (4) không có cạnh.\n"
        + "3. **DS3 (`ACC = NMI = ARI = 1.0000`, 7 cụm):** Khớp tuyệt đối giữa bản nhóm và mã gốc."
    )
    return (cdc_vs_ref_rows,)


@app.cell
def _(
    BASELINE_CONFIG,
    CDC_CONFIG,
    CDP_CONFIG,
    DATASETS,
    ROOT,
    cdc_details,
    cdc_vs_ref_rows,
    cdp_details,
    csv,
    datasets,
    ds2_breakdown,
    environment_info,
    json,
    method_labels,
    mo,
    summary_rows,
):
    _tables = ROOT / "results" / "tables"
    _labels = ROOT / "results" / "labels"
    _configs = ROOT / "results" / "configs"
    for _d in (_tables, _labels, _configs):
        _d.mkdir(parents=True, exist_ok=True)

    def _write_csv(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as _fh:
            _w = csv.DictWriter(_fh, fieldnames=list(rows[0].keys()))
            _w.writeheader()
            _w.writerows(rows)

    _write_csv(_tables / "synthetic_summary.csv", summary_rows)
    _write_csv(_tables / "synthetic_cdc_vs_reference.csv", cdc_vs_ref_rows)
    _write_csv(_tables / "ds2_cluster_breakdown.csv", ds2_breakdown)

    for _name in DATASETS:
        _X = datasets[_name]["X"]
        _y = datasets[_name]["y"]
        _ml = method_labels[_name]
        with open(_labels / f"{_name}_tv1_methods.csv", "w", newline="", encoding="utf-8") as _fh:
            _w = csv.writer(_fh)
            _w.writerow(["row_id", "x", "y", "label_true", "cdc", "cdp", "kmeans", "dbscan"])
            for _i in range(len(_X)):
                _w.writerow(
                    [
                        _i,
                        f"{_X[_i, 0]:.10g}",
                        f"{_X[_i, 1]:.10g}",
                        int(_y[_i]),
                        int(_ml["CDC"][_i]),
                        int(_ml["CDP"][_i]),
                        int(_ml["K-means"][_i]),
                        int(_ml["DBSCAN"][_i]),
                    ]
                )

    _cfg_out = {
        "datasets": {
            _name: {
                "n_rows": int(datasets[_name]["X"].shape[0]),
                "n_unique": int(cdc_details[_name]["n_unique"]),
                "n_internal_unique": int(cdc_details[_name]["n_internal_unique"]),
                "n_boundary_unique": int(cdc_details[_name]["n_boundary_unique"]),
                "n_edges": int(cdc_details[_name]["n_edges"]),
                "cdc_params": CDC_CONFIG[_name],
                "cdp_params": {
                    **CDP_CONFIG,
                    "n_clusters": int(datasets[_name]["n_classes"]),
                    "dc": float(cdp_details[_name]["dc"]),
                    "note": "n_clusters đặt bằng số lớp thật (tương tự K-means)",
                },
                "kmeans_params": BASELINE_CONFIG["datasets"][_name]["K-means"],
                "dbscan_params": BASELINE_CONFIG["datasets"][_name]["DBSCAN"],
                "lgc_status": "skipped_missing_verified_fulltext_ieee_10.1109/TCYB.2017.2695218",
            }
            for _name in DATASETS
        },
        "env": environment_info(),
    }
    (_configs / "synthetic_experiments.json").write_text(
        json.dumps(_cfg_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    mo.md(
        "Đã lưu kết quả vào `results/tables/synthetic_summary.csv`, "
        "`synthetic_cdc_vs_reference.csv`, `ds2_cluster_breakdown.csv`, "
        "`results/labels/DS*_tv1_methods.csv` và `results/configs/synthetic_experiments.json`."
    )


@app.cell
def _(
    BASELINE_CONFIG,
    CDC_CONFIG,
    CDP_CONFIG,
    DATASETS,
    LOG_TO_WANDB,
    cdp_details,
    datasets,
    fig_grid,
    log_figure,
    log_result,
    log_table,
    method_labels,
    mo,
    summary_rows,
    tracked_run,
):
    _logged = []
    if LOG_TO_WANDB:
        for _name in DATASETS:
            _y = datasets[_name]["y"]
            _bcfg = BASELINE_CONFIG["datasets"][_name]
            _run_specs = [
                ("CDC", CDC_CONFIG[_name], None),
                (
                    "CDP",
                    {**CDP_CONFIG, "n_clusters": datasets[_name]["n_classes"], "dc": float(cdp_details[_name]["dc"])},
                    None,
                ),
                ("K-means", _bcfg["K-means"], _bcfg["K-means"]["random_state"]),
                ("DBSCAN", _bcfg["DBSCAN"], None),
            ]
            for _mname, _params, _seed in _run_specs:
                with tracked_run("01_synthetic", _name, _mname, _params, seed=_seed) as _run:
                    _rt = next(
                        r["runtime_s"]
                        for r in summary_rows
                        if r["dataset"] == _name and r["method"] == _mname
                    )
                    log_result(_run, _y, method_labels[_name][_mname], extra={"runtime_s": _rt})
                    if _name == "DS3" and _mname == "CDC":
                        log_figure(_run, "fig1_synthetic_grid", fig_grid)
                        log_table(
                            _run,
                            "synthetic_summary",
                            [r for r in summary_rows if r["ACC"] is not None],
                        )
                _logged.append(f"{_name}/{_mname}")
    mo.md(
        f"Đã ghi {len(_logged)} run lên W&B (offline nếu chưa đăng nhập)."
        if _logged
        else "Không ghi W&B (`LOG_TO_WANDB = False`)."
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. Kết luận từ thực nghiệm DS1–DS3

    - **DS1 (10 cụm cầu, 999 điểm, 25 cặp trùng):** CDC của nhóm đạt **ACC = NMI = ARI = 1.0000**
      (10 cụm), CDP đạt **0.9990 / 0.9976 / 0.9978**, K-means đạt **0.9940 / 0.9874 / 0.9867**,
      DBSCAN (oracle) đạt **0.9429 / 0.9366 / 0.9372** với 5.61% điểm nhiễu.
    - **DS2 (6 cụm — cặp nối yếu, vòng + đảo, cụm thưa 20 điểm):**
      - K-means cắt đôi cụm vòng và gộp nửa vòng với đảo (ARI 0.7826).
      - CDP tách được cặp nối yếu nhưng không nhận diện được cụm thưa 20 điểm và làm vỡ cụm
        vòng/đảo (ARI 0.6696).
      - DBSCAN (oracle) đánh nhiễu toàn bộ 20 điểm cụm thưa (chỉ tìm 5/6 cụm, ACC 0.9586 dù
        ARI 0.9949).
      - CDC của nhóm (`k = 8, ratio = 0.67`) tách hoàn hảo cặp nối yếu và giữ nguyên vòng + đảo,
        nhưng theo đúng đồ thị thành phần liên thông của phương trình (4) có 3 cạnh nối giữa cụm
        thưa (Lớp 4) và cụm dày kế cận (Lớp 1), tạo 5 cụm (ACC 0.9564, NMI 0.9629, ARI 0.9520).
        Sai khác với mã Python của tác giả (6 cụm, ARI 1.0000) đã được cô lập và kiểm chứng là
        do vòng lặp kết nối theo thứ tự hàng trong mã tác giả bỏ sót cạnh giữa hai đỉnh đã gán nhãn.
    - **DS3 (6 chữ cái mật độ cao + 1 vòng bao mật độ thấp, 7247 điểm):** CDC của nhóm đạt
      **ACC = NMI = ARI = 1.0000** (7 cụm), vượt K-means (ARI 0.9364) và CDP (ARI 0.8730 —
      tách cụm vòng thành nhiều mảnh). DBSCAN (oracle) đạt ARI 0.9916 nhưng tách cụm thành 11 mảnh.
    """)


if __name__ == "__main__":
    app.run()
