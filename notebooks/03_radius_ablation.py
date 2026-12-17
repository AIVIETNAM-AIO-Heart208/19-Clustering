import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md(
        r"""
        # 03 — Ablation tự thiết kế: Vai trò của bán kính với tới địa phương $r_i$ trên DS2

        **Kiểm tra tính mới đối với bài báo gốc và phụ lục.** Trong *Peng và cộng sự (2022)* và
        *Supplementary Information*, các thí nghiệm phụ khảo sát tiền lọc nhiễu (IDM/RKNN/LOF),
        độ nhạy tham số ($k$, $T_{\mathrm{DCM}}$, `ratio`), mở rộng nhiều chiều (UMAP/hull) và ước
        lượng ngưỡng thích nghi bằng TIN. Bài báo **chưa thực hiện ablation cô lập bước bán kính
        với tới địa phương** $r_i = \min_{q \in B} \delta(x_i, x_q)$.

        **Thiết kế thí nghiệm.** Chạy CDC chuẩn một lần trên **DS2** (`k = 8, ratio = 0.67` theo
        Bảng S7), giữ nguyên tuyệt đối tọa độ, tập láng giềng KNN, vector DCM, và mặt nạ điểm
        nội bộ/biên $(I, B)$. Ở nhánh ablation, chỉ thay vector bán kính riêng $r_i$ bằng một bán
        kính hằng toàn cục bằng **trung vị** $r_{\mathrm{med}} = \mathrm{median}_{i \in I}(r_i)$
        khi tạo cạnh đồ thị nội bộ ($\delta(x_i, x_j) \le 2 r_{\mathrm{med}}$), giữ nguyên quy tắc
        Union-Find và quy tắc gán biên.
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

    from src.cdc import assign_boundary_points, cdc, connect_internal_points
    from src.data import load_synthetic
    from src.display import md_table
    from src.metrics import evaluate
    from src.tracking import environment_info, log_figure, log_result, log_table, tracked_run

    return (
        Path,
        assign_boundary_points,
        cdc,
        connect_internal_points,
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
        np,
        plt,
        time,
        tracked_run,
    )


@app.cell
def _(Path, mo):
    ROOT = Path(mo.notebook_dir()).parent
    DATASET = "DS2"
    CDC_PARAMS = {"k": 8, "ratio": 0.67}  # Supplementary Table 7
    LOG_TO_WANDB = True
    CLASS_NAMES = {
        1: "Lớp 1 — dày phi cầu (92)",
        2: "Lớp 2 — vòng ngoài (158)",
        3: "Lớp 3 — đảo trong vòng (16)",
        4: "Lớp 4 — cụm thưa (20)",
        5: "Lớp 5 — nối yếu trái (86)",
        6: "Lớp 6 — nối yếu phải (87)",
    }
    return CDC_PARAMS, CLASS_NAMES, DATASET, LOG_TO_WANDB, ROOT


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Chạy CDC chuẩn và biến thể bán kính trung vị trên cùng mặt nạ nội bộ/biên

    Nhánh chuẩn chạy `src.cdc.cdc` một lần và xác nhận khớp tuyệt đối với kết quả DS2 của
    `01_synthetic.py`. Sau đó giữ nguyên `unique_coords`, `unique_internal_indices`,
    `unique_boundary_indices` và chỉ đổi vector `radii` truyền vào `connect_internal_points`.
    """)


@app.cell
def _(
    CDC_PARAMS,
    DATASET,
    ROOT,
    assign_boundary_points,
    cdc,
    connect_internal_points,
    csv,
    evaluate,
    load_synthetic,
    md_table,
    mo,
    np,
    time,
):
    X, y_true = load_synthetic(DATASET)

    _t0 = time.perf_counter()
    labels_std, det = cdc(X, **CDC_PARAMS, return_details=True)
    t_std = time.perf_counter() - _t0

    u_coords = det["unique_coords"]
    inv_idx = det["inverse_indices"]
    y_u = np.empty(len(u_coords), dtype=int)
    y_u[inv_idx] = y_true

    i_idx = det["unique_internal_indices"]
    b_idx = det["unique_boundary_indices"]
    i_coords = u_coords[i_idx]
    b_coords = u_coords[b_idx]
    r_orig = det["unique_radii"]
    r_med = float(np.median(r_orig))

    # Gọi connect_internal_points với return_edges=True để thu danh sách cạnh chính xác.
    il_std, n_edges_std, edges_std = connect_internal_points(i_coords, r_orig, return_edges=True)

    _t0 = time.perf_counter()
    r_const = np.full_like(r_orig, r_med)
    il_abl, n_edges_abl, edges_abl = connect_internal_points(i_coords, r_const, return_edges=True)
    bl_abl = assign_boundary_points(b_coords, i_coords, il_abl)
    ul_abl = np.empty(len(u_coords), dtype=int)
    ul_abl[i_idx] = il_abl
    ul_abl[b_idx] = bl_abl
    labels_abl = ul_abl[inv_idx]
    t_abl = time.perf_counter() - _t0

    # Kiểm tra nhánh chuẩn khớp tuyệt đối với notebook 01 (nếu đã lưu DS2_tv1_methods.csv).
    _nb01_path = ROOT / "results" / "labels" / "DS2_tv1_methods.csv"
    nb01_exact_match = None
    if _nb01_path.exists():
        with open(_nb01_path, encoding="utf-8") as _fh:
            _nb01_cdc = np.array([int(r["cdc"]) for r in csv.DictReader(_fh)])
        nb01_exact_match = bool(np.array_equal(_nb01_cdc, labels_std))
        assert nb01_exact_match, "Nhánh chuẩn của notebook 03 phải khớp tuyệt đối notebook 01!"

    scores_std = evaluate(y_true, labels_std)
    scores_abl = evaluate(y_true, labels_abl)

    set_std = set(edges_std)
    set_abl = set(edges_abl)
    edges_kept = set_std & set_abl
    edges_added = set_abl - set_std
    edges_removed = set_std - set_abl

    def _classify_edges(edge_set):
        intra, cross = 0, 0
        pairs = {}
        for u, v in edge_set:
            cu, cv = int(y_u[i_idx[u]]), int(y_u[i_idx[v]])
            if cu == cv:
                intra += 1
            else:
                cross += 1
                key = f"{min(cu, cv)}-{max(cu, cv)}"
                pairs[key] = pairs.get(key, 0) + 1
        return intra, cross, pairs

    std_intra, std_cross, std_pairs = _classify_edges(set_std)
    abl_intra, abl_cross, abl_pairs = _classify_edges(set_abl)
    add_intra, add_cross, add_pairs = _classify_edges(edges_added)
    rem_intra, rem_cross, rem_pairs = _classify_edges(edges_removed)

    ablation_table = [
        {
            "Biến thể": "CDC chuẩn (bán kính địa phương r_i)",
            "Bán kính nối": f"min={r_orig.min():.4f}, med={r_med:.4f}, max={r_orig.max():.4f}",
            "Số cạnh nội bộ": n_edges_std,
            "Cạnh xuyên lớp": std_cross,
            "Số cụm": scores_std["n_clusters"],
            "ACC": round(scores_std["ACC"], 4),
            "NMI": round(scores_std["NMI"], 4),
            "ARI": round(scores_std["ARI"], 4),
        },
        {
            "Biến thể": "Ablation (bán kính hằng = trung vị r_med)",
            "Bán kính nối": f"hằng số r_med={r_med:.4f} (2*r_med={2 * r_med:.4f})",
            "Số cạnh nội bộ": n_edges_abl,
            "Cạnh xuyên lớp": abl_cross,
            "Số cụm": scores_abl["n_clusters"],
            "ACC": round(scores_abl["ACC"], 4),
            "NMI": round(scores_abl["NMI"], 4),
            "ARI": round(scores_abl["ARI"], 4),
        },
        {
            "Biến thể": "Chênh lệch (Ablation − Chuẩn)",
            "Bán kính nối": f"giữ {len(edges_kept)}, thêm +{len(edges_added)}, mất -{len(edges_removed)}",
            "Số cạnh nội bộ": n_edges_abl - n_edges_std,
            "Cạnh xuyên lớp": abl_cross - std_cross,
            "Số cụm": scores_abl["n_clusters"] - scores_std["n_clusters"],
            "ACC": round(scores_abl["ACC"] - scores_std["ACC"], 4),
            "NMI": round(scores_abl["NMI"] - scores_std["NMI"], 4),
            "ARI": round(scores_abl["ARI"] - scores_std["ARI"], 4),
        },
    ]

    _edge_summary = [
        {"Nhóm cạnh": "Cạnh gốc (CDC chuẩn)", "Tổng": len(set_std), "Nội cụm": std_intra, "Xuyên lớp": std_cross, "Cặp xuyên lớp": str(std_pairs or "{}")},
        {"Nhóm cạnh": "Cạnh giữ nguyên", "Tổng": len(edges_kept), "Nội cụm": _classify_edges(edges_kept)[0], "Xuyên lớp": _classify_edges(edges_kept)[1], "Cặp xuyên lớp": str(_classify_edges(edges_kept)[2] or "{}")},
        {"Nhóm cạnh": "Cạnh được thêm (+)", "Tổng": len(edges_added), "Nội cụm": add_intra, "Xuyên lớp": add_cross, "Cặp xuyên lớp": str(add_pairs or "{}")},
        {"Nhóm cạnh": "Cạnh bị mất (−)", "Tổng": len(edges_removed), "Nội cụm": rem_intra, "Xuyên lớp": rem_cross, "Cặp xuyên lớp": str(rem_pairs or "{}")},
        {"Nhóm cạnh": "Cạnh sau ablation", "Tổng": len(set_abl), "Nội cụm": abl_intra, "Xuyên lớp": abl_cross, "Cặp xuyên lớp": str(abl_pairs or "{}")},
    ]

    mo.md(
        f"**Xác nhận khớp với Notebook 01:** `nb01_exact_match = {nb01_exact_match}`. "
        f"DS2 có **{len(X)}** điểm, **{det['n_internal_unique']}** vị trí nội bộ và **{det['n_boundary_unique']}** vị trí biên. "
        f"Trung vị bán kính gốc: **`r_med = {r_med:.4f}`** (khoảng tứ phân vị `[{np.quantile(r_orig, 0.25):.4f}, {np.quantile(r_orig, 0.75):.4f}]`, "
        f"phạm vi `[{r_orig.min():.4f}, {r_orig.max():.4f}]`).\n\n"
        "**Bảng 1.** So sánh CDC chuẩn và biến thể thay bán kính bằng trung vị trên DS2.\n\n"
        + md_table(ablation_table)
        + "\n\n**Bảng 2.** Phân rã cạnh nội cụm và cạnh xuyên lớp khi đổi bán kính.\n\n"
        + md_table(_edge_summary)
    )
    return (
        X,
        ablation_table,
        b_coords,
        b_idx,
        det,
        edges_added,
        edges_kept,
        edges_removed,
        i_coords,
        i_idx,
        il_abl,
        il_std,
        labels_abl,
        labels_std,
        n_edges_abl,
        n_edges_std,
        r_med,
        r_orig,
        scores_abl,
        scores_std,
        t_abl,
        t_std,
        u_coords,
        y_true,
        y_u,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Phân bố bán kính $r_i$ và số mảnh cụm theo từng lớp thật của DS2

    Xem xét riêng từng lớp thật giúp làm rõ vì sao thay $r_i$ bằng trung vị toàn cục lại
    vừa phá vỡ cụm thưa, vừa làm tăng ARI tổng hợp.
    """)


@app.cell
def _(
    CLASS_NAMES,
    contingency_matrix,
    i_idx,
    il_abl,
    il_std,
    labels_abl,
    labels_std,
    md_table,
    mo,
    np,
    r_med,
    r_orig,
    y_true,
    y_u,
):
    radius_by_class = []
    _y_int = y_u[i_idx]
    for _c in range(1, 7):
        _m_all = y_true == _c
        _m_int = _y_int == _c
        _rc = r_orig[_m_int]
        _n_comp_std = int(np.unique(il_std[_m_int]).size)
        _n_comp_abl = int(np.unique(il_abl[_m_int]).size)
        _n_lbl_std = int(np.unique(labels_std[_m_all]).size)
        _n_lbl_abl = int(np.unique(labels_abl[_m_all]).size)
        radius_by_class.append(
            {
                "class_id": _c,
                "class_name": CLASS_NAMES[_c],
                "n_internal": int(_m_int.sum()),
                "r_min": round(float(_rc.min()), 4),
                "r_median": round(float(np.median(_rc)), 4),
                "r_max": round(float(_rc.max()), 4),
                "ratio_med_to_global": round(float(np.median(_rc) / r_med), 2),
                "components_std": _n_comp_std,
                "components_abl": _n_comp_abl,
                "pred_clusters_std": _n_lbl_std,
                "pred_clusters_abl": _n_lbl_abl,
            }
        )

    _cm_abl = contingency_matrix(y_true, labels_abl)
    _sparse_pieces = sorted([int(x) for x in _cm_abl[3] if x > 0], reverse=True)
    mo.md(
        "**Bảng 3.** Thống kê bán kính địa phương $r_i$ và số thành phần liên thông theo từng lớp thật.\n\n"
        + md_table(radius_by_class)
        + f"\n\n**Quan sát nổi bật trên Lớp 4 (cụm thưa 20 điểm, 12 điểm nội bộ):** "
        f"Mọi điểm nội bộ của Lớp 4 đều có $r_i \\in [1.980, 4.320]$, trung vị bằng **3.47 lần** "
        f"trung vị toàn cục ($r_{{\\mathrm{{med}}}} = {r_med:.4f}$). Khi thay bằng $r_{{\\mathrm{{med}}}}$, "
        f"ngưỡng nối tối đa $2 r_{{\\mathrm{{med}}}} = {2 * r_med:.4f}$ nhỏ hơn khoảng cách láng giềng "
        f"trong cụm thưa (trung vị 2.06), nên cả 12 điểm nội bộ bị đứt toàn bộ cạnh nội cụm và vỡ "
        f"thành **12 mảnh rời** (kích thước các mảnh sau khi gán biên: `{_sparse_pieces}`)."
    )
    return (radius_by_class,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Hình trực quan: phân hoạch và bản đồ các cạnh thay đổi ở vùng nối yếu & cụm thưa

    Hình gồm ba bảng cùng hệ trục:
    - **(a) CDC chuẩn ($r_i$ địa phương):** giữ trọn cụm thưa thành 1 khối, nhưng có 3 cạnh dài
      từ cụm thưa chạm sang Lớp 1 dày kế cận (tổng 5 cụm).
    - **(b) Ablation ($r_{\mathrm{med}} = 0.8322$):** tách Lớp 1 khỏi Lớp 4 nhưng làm cụm thưa
      vỡ thành 12 mảnh rời (tổng 17 cụm).
    - **(c) Bản đồ cạnh thay đổi:** cạnh bị mất (màu đỏ cam) tập trung ở cụm thưa và các lõi rộng
      (cùng 3 cạnh xuyên cụm Lớp 1–4); cạnh được thêm (màu xanh lam) chỉ nằm bên trong các cụm
      dày sát biên, **không tạo thêm bất kỳ cạnh xuyên cụm nào** qua vùng cầu nối yếu (Lớp 5–6)
      hay giữa vòng và đảo (Lớp 2–3).
    """)


@app.cell
def _(
    ROOT,
    X,
    b_coords,
    edges_added,
    edges_removed,
    i_coords,
    i_idx,
    labels_abl,
    labels_std,
    np,
    plt,
    r_med,
    scores_abl,
    scores_std,
    y_u,
):
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle

    _palette = list(plt.cm.tab20.colors)
    _xpad = 0.06 * (X[:, 0].max() - X[:, 0].min())
    _ypad = 0.06 * (X[:, 1].max() - X[:, 1].min())
    _xlim = (X[:, 0].min() - _xpad, X[:, 0].max() + _xpad)
    _ylim = (X[:, 1].min() - _ypad, X[:, 1].max() + _ypad)

    fig_ablation, _axes = plt.subplots(1, 3, figsize=(15.2, 4.9))

    # Panel (a): CDC chuẩn
    _ax = _axes[0]
    for _idx, _u in enumerate(np.unique(labels_std)):
        _m = labels_std == _u
        _ax.scatter(X[_m, 0], X[_m, 1], s=14, color=_palette[_idx % len(_palette)], alpha=0.9, linewidths=0)
    _ax.set_title(
        f"(a) CDC chuẩn ($r_i$ địa phương)\n{scores_std['n_clusters']} cụm | ACC={scores_std['ACC']:.4f}, ARI={scores_std['ARI']:.4f}",
        fontsize=9.5,
    )

    # Panel (b): Ablation bán kính trung vị
    _ax = _axes[1]
    for _idx, _u in enumerate(np.unique(labels_abl)):
        _m = labels_abl == _u
        _ax.scatter(X[_m, 0], X[_m, 1], s=14, color=_palette[_idx % len(_palette)], alpha=0.9, linewidths=0)
    _ax.set_title(
        f"(b) Ablation ($r_{{\\mathrm{{med}}}} = {r_med:.4f}$)\n{scores_abl['n_clusters']} cụm | ACC={scores_abl['ACC']:.4f}, ARI={scores_abl['ARI']:.4f}",
        fontsize=9.5,
    )

    # Panel (c): Bản đồ cạnh thay đổi
    _ax = _axes[2]
    _rem_intra_segs = []
    _rem_cross_segs = []
    for _u, _v in edges_removed:
        _seg = [i_coords[_u], i_coords[_v]]
        if y_u[i_idx[_u]] != y_u[i_idx[_v]]:
            _rem_cross_segs.append(_seg)
        else:
            _rem_intra_segs.append(_seg)
    _add_segs = [[i_coords[_u], i_coords[_v]] for _u, _v in edges_added]

    if _rem_intra_segs:
        _ax.add_collection(LineCollection(_rem_intra_segs, colors="#d95f02", linewidths=0.45, alpha=0.35, zorder=1))
    if _add_segs:
        _ax.add_collection(LineCollection(_add_segs, colors="#1f78b4", linewidths=0.7, alpha=0.65, zorder=2))
    if _rem_cross_segs:
        _ax.add_collection(LineCollection(_rem_cross_segs, colors="#e31a1c", linewidths=1.8, linestyles="--", alpha=0.95, zorder=4))

    _ax.scatter(b_coords[:, 0], b_coords[:, 1], s=10, color="#777777", alpha=0.65, label="Biên (cố định)", zorder=3)
    _ax.scatter(i_coords[:, 0], i_coords[:, 1], s=10, color="#111111", alpha=0.75, label="Nội bộ (cố định)", zorder=3)
    # Proxy legend handles cho ba nhóm cạnh
    _ax.plot([], [], color="#d95f02", lw=1.2, label=f"Cạnh mất nội cụm ({len(_rem_intra_segs)})")
    _ax.plot([], [], color="#e31a1c", lw=1.8, ls="--", label=f"Cạnh mất xuyên lớp ({len(_rem_cross_segs)})")
    _ax.plot([], [], color="#1f78b4", lw=1.2, label=f"Cạnh thêm nội cụm ({len(_add_segs)})")

    # Đánh dấu vùng cầu nối yếu (Lớp 5-6) và vùng cụm thưa (Lớp 4)
    _ax.add_patch(Rectangle((15.0, 17.2), 4.0, 2.8, fill=False, ec="#2ca02c", lw=1.3, ls=":", zorder=5))
    _ax.text(17.0, 20.5, "Cầu nối yếu\n(0 cạnh xuyên)", color="#2ca02c", fontsize=7.5, ha="center", va="bottom")
    _ax.add_patch(Rectangle((25.5, 5.2), 12.8, 7.6, fill=False, ec="#6a3d9a", lw=1.3, ls=":", zorder=5))
    _ax.text(31.9, 13.2, "Cụm thưa: vỡ 12 mảnh", color="#6a3d9a", fontsize=7.5, ha="center", va="bottom")
    _ax.legend(fontsize=6.8, loc="lower left", framealpha=0.92)
    _ax.set_title("(c) Cạnh thay đổi (giữ cố định mặt nạ I/B)", fontsize=9.5)

    for _a in _axes:
        _a.set_xlim(*_xlim)
        _a.set_ylim(_ylim[0], _ylim[1] + 1.2)
        _a.set_aspect("equal", adjustable="box")
        _a.set_xlabel("x")
    _axes[0].set_ylabel("y")

    fig_ablation.suptitle("Ablation bán kính trên DS2 (k = 8, ratio = 0.67)", fontsize=12, fontweight="bold")
    fig_ablation.tight_layout()
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    (ROOT / "report" / "figures").mkdir(parents=True, exist_ok=True)
    fig_ablation.savefig(ROOT / "results" / "figures" / "ds2_radius_ablation.png", dpi=220)
    fig_ablation.savefig(ROOT / "report" / "figures" / "ds2_radius_ablation.pdf")
    fig_ablation
    return (fig_ablation,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Khảo sát thêm các mốc bán kính hằng ($Q_{25}$, $Q_{50}$, trung bình, $Q_{75}$, $Q_{90}$)

    Để kiểm tra xem có tồn tại *bất kỳ* bán kính hằng toàn cục nào vừa giữ trọn cụm thưa Lớp 4
    vừa tránh gộp nhầm các cụm dày hay không, ta lặp lại đúng quy tắc nối trên cùng mặt nạ
    $(307\text{ nội bộ},\,152\text{ biên})$ tại năm mốc phân vị của $r_i$.
    """)


@app.cell
def _(
    assign_boundary_points,
    b_coords,
    b_idx,
    connect_internal_points,
    det,
    evaluate,
    i_coords,
    i_idx,
    md_table,
    mo,
    np,
    r_orig,
    u_coords,
    y_true,
    y_u,
):
    quantile_rows = []
    _y_int = y_u[i_idx]
    for _label, _r_val in [
        ("Q25", float(np.quantile(r_orig, 0.25))),
        ("Q50 (trung vị)", float(np.median(r_orig))),
        ("Trung bình", float(np.mean(r_orig))),
        ("Q75", float(np.quantile(r_orig, 0.75))),
        ("Q90", float(np.quantile(r_orig, 0.90))),
    ]:
        _il, _ne, _edges = connect_internal_points(i_coords, np.full_like(r_orig, _r_val), return_edges=True)
        _bl = assign_boundary_points(b_coords, i_coords, _il)
        _ul = np.empty(len(u_coords), dtype=int)
        _ul[i_idx] = _il
        _ul[b_idx] = _bl
        _lbl = _ul[det["inverse_indices"]]
        _sc = evaluate(y_true, _lbl)
        _cross = [
            f"{min(int(_y_int[u]), int(_y_int[v]))}-{max(int(_y_int[u]), int(_y_int[v]))}"
            for u, v in _edges
            if _y_int[u] != _y_int[v]
        ]
        _pairs = ", ".join(sorted(set(_cross))) if _cross else "--"
        _sparse_pcs = int(np.unique(_il[_y_int == 4]).size)
        quantile_rows.append(
            {
                "Mốc": _label,
                "r_const": round(_r_val, 4),
                "2*r_const": round(2.0 * _r_val, 4),
                "Số cạnh": int(_ne),
                "Cạnh xuyên lớp": len(_cross),
                "Cặp xuyên": _pairs,
                "Số cụm": int(_sc["n_clusters"]),
                "Mảnh cụm thưa": _sparse_pcs,
                "ACC": round(_sc["ACC"], 4),
                "NMI": round(_sc["NMI"], 4),
                "ARI": round(_sc["ARI"], 4),
            }
        )
    mo.md(
        "**Bảng 4.** Quét các mốc bán kính hằng trên cùng mặt nạ nội bộ/biên của DS2.\n\n"
        + md_table(quantile_rows)
        + "\n\n**Nhận xét:** Không tồn tại bán kính hằng nào thỏa đồng thời hai mục tiêu: ở $Q_{25}$ và "
        "$Q_{50}$ cụm thưa vỡ thành 12 mảnh; tăng tới `mean` ($1.018$) đã phát sinh 5 cạnh nối nhầm "
        "vòng–đảo (Lớp 2–3) trong khi cụm thưa vẫn vỡ thành 8 mảnh; chỉ tới $Q_{90}$ ($1.927$) cụm thưa "
        "mới liền 1 khối thì 461 cạnh xuyên lớp đã gộp cả vòng–đảo lẫn cặp nối yếu Lớp 5–6 (ARI tụt còn `0.7658`)."
    )
    return (quantile_rows,)


@app.cell
def _(
    CDC_PARAMS,
    DATASET,
    ROOT,
    X,
    ablation_table,
    csv,
    det,
    edges_added,
    edges_kept,
    edges_removed,
    environment_info,
    json,
    labels_abl,
    labels_std,
    mo,
    n_edges_abl,
    n_edges_std,
    quantile_rows,
    r_med,
    r_orig,
    radius_by_class,
    scores_abl,
    scores_std,
    y_true,
):
    _tables = ROOT / "results" / "tables"
    _labels = ROOT / "results" / "labels"
    _configs = ROOT / "results" / "configs"
    for _d in (_tables, _labels, _configs):
        _d.mkdir(parents=True, exist_ok=True)

    with open(_tables / "ds2_radius_ablation.csv", "w", newline="", encoding="utf-8") as _fh:
        _w = csv.DictWriter(_fh, fieldnames=list(ablation_table[0].keys()))
        _w.writeheader()
        _w.writerows(ablation_table)

    with open(_tables / "ds2_radius_by_class.csv", "w", newline="", encoding="utf-8") as _fh:
        _w = csv.DictWriter(_fh, fieldnames=list(radius_by_class[0].keys()))
        _w.writeheader()
        _w.writerows(radius_by_class)

    with open(_tables / "ds2_radius_quantiles.csv", "w", newline="", encoding="utf-8") as _fh:
        _w = csv.DictWriter(_fh, fieldnames=list(quantile_rows[0].keys()))
        _w.writeheader()
        _w.writerows(quantile_rows)

    with open(_labels / "DS2_radius_ablation.csv", "w", newline="", encoding="utf-8") as _fh:
        _w = csv.writer(_fh)
        _w.writerow(["row_id", "x", "y", "label_true", "is_internal", "radius_orig", "cdc_standard", "cdc_median_radius"])
        for _i in range(len(X)):
            _r_val = det["radii_all"][_i]
            _w.writerow(
                [
                    _i,
                    f"{X[_i, 0]:.10g}",
                    f"{X[_i, 1]:.10g}",
                    int(y_true[_i]),
                    int(det["is_internal"][_i]),
                    "" if _r_val != _r_val else f"{_r_val:.6f}",
                    int(labels_std[_i]),
                    int(labels_abl[_i]),
                ]
            )

    _cfg = {
        "dataset": DATASET,
        "cdc_params": CDC_PARAMS,
        "r_median": r_med,
        "r_min": float(r_orig.min()),
        "r_max": float(r_orig.max()),
        "edges_std": n_edges_std,
        "edges_abl": n_edges_abl,
        "edges_kept": len(edges_kept),
        "edges_added": len(edges_added),
        "edges_removed": len(edges_removed),
        "scores_std": scores_std,
        "scores_abl": scores_abl,
        "env": environment_info(),
    }
    (_configs / "radius_ablation.json").write_text(
        json.dumps(_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    mo.md(
        "Đã lưu `results/tables/ds2_radius_ablation.csv`, `ds2_radius_by_class.csv`, "
        "`ds2_radius_quantiles.csv`, `results/labels/DS2_radius_ablation.csv` và "
        "`results/configs/radius_ablation.json`."
    )


@app.cell
def _(
    CDC_PARAMS,
    DATASET,
    LOG_TO_WANDB,
    ablation_table,
    edges_added,
    edges_kept,
    edges_removed,
    fig_ablation,
    labels_abl,
    labels_std,
    log_figure,
    log_result,
    log_table,
    mo,
    n_edges_abl,
    n_edges_std,
    r_med,
    t_abl,
    t_std,
    tracked_run,
    y_true,
):
    _logged = []
    if LOG_TO_WANDB:
        with tracked_run(
            "03_radius_ablation",
            DATASET,
            "CDC-standard",
            {**CDC_PARAMS, "radius_mode": "local_reachable"},
        ) as _run:
            log_result(_run, y_true, labels_std, extra={"n_edges": n_edges_std, "runtime_s": round(t_std, 4)})
            _logged.append("CDC-standard")

        with tracked_run(
            "03_radius_ablation",
            DATASET,
            "CDC-median-radius",
            {**CDC_PARAMS, "radius_mode": "constant_median", "r_median": r_med},
        ) as _run:
            log_result(
                _run,
                y_true,
                labels_abl,
                extra={
                    "n_edges": n_edges_abl,
                    "edges_kept": len(edges_kept),
                    "edges_added": len(edges_added),
                    "edges_removed": len(edges_removed),
                    "runtime_s": round(t_abl, 4),
                },
            )
            log_table(_run, "ablation_comparison", ablation_table)
            log_figure(_run, "ds2_radius_ablation", fig_ablation)
            _logged.append("CDC-median-radius")

    mo.md(
        f"Đã ghi {len(_logged)} run lên W&B: {', '.join(_logged)}."
        if _logged
        else "Không ghi W&B (`LOG_TO_WANDB = False`)."
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Phân tích cơ chế và kết luận từ ablation

    1. **Vì sao đổi cạnh trong cụm dày không làm vỡ phân hoạch nhưng ở cụm thưa lại vỡ hoàn toàn?**
       Các cụm dày (Lớp 1, 2, 3, 5, 6) có độ dư thừa cạnh nội cụm lớn: dù mất hơn 1.000 cạnh
       dài giữa các lõi sâu và thêm 254 cạnh ngắn gần biên, mỗi cụm dày vẫn giữ đủ đường đi
       liên thông nội bộ (1 thành phần mỗi cụm). Đồng thời, vì mặt nạ biên đã loại các điểm
       trên cầu nối giữa Lớp 5 và Lớp 6, khoảng trống giữa các điểm nội bộ hai bên vẫn lớn hơn
       $2 r_{\mathrm{med}} = 1.6644$, nên không phát sinh cạnh xuyên cầu nào. Ngược lại, ở Lớp 4
       (cụm thưa), khoảng cách giữa các điểm nội bộ đều vượt $2 r_{\mathrm{med}}$, nên việc thay
       bán kính địa phương bằng hằng số trung vị **xóa sạch mọi cạnh bên trong cụm thưa**, làm
       12 điểm nội bộ vỡ thành 12 thành phần cô lập (tổng số cụm nhảy từ 5 lên 17).
    2. **Nghịch lý độ đo (ARI tăng +0.0432 dù cụm thưa bị phá nát):**
       Thay $r_i$ bằng $r_{\mathrm{med}}$ đồng thời cắt đứt 3 cạnh xuyên cụm Lớp 1–Lớp 4 (gỡ lỗi
       gộp $92 \times 20 = 1.840$ cặp điểm khác lớp) nhưng phá vỡ cụm thưa 20 điểm (chỉ làm mất
       $\le 190$ cặp điểm cùng lớp). Vì ARI tính trọng số theo số cặp điểm, việc gỡ lỗi gộp một
       cụm lớn che lấp hoàn toàn việc làm nát cụm nhỏ 20 điểm — cùng cơ chế với DBSCAN đạt ARI
       `0.9949` dù đánh nhiễu trọn cụm thưa.
    3. **Kết luận cốt lõi:**
       Bán kính với tới địa phương $r_i$ là thành phần **không thể thay bằng một bán kính hằng**
       nếu muốn bảo toàn tính liên thông của cụm thưa khi mật độ biến thiên mạnh. Tuy nhiên,
       chính cơ chế nới $r_i$ lớn ở cụm thưa (tới `4.32`) cũng tạo ra mặt trái đã quan sát ở
       DS2: nếu lớp biên ngăn giữa cụm thưa và một cụm dày kế cận không đủ khít, tổng $r_i + r_j$
       có thể vượt khe tách và tạo cạnh xuyên cụm.
    """)


if __name__ == "__main__":
    app.run()
