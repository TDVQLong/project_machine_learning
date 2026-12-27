# -*- coding: utf-8 -*-
"""
DDI Predictor — Hệ thống dự đoán tương tác thuốc–thuốc (Case 2: Strict Cold-start)
Báo cáo Học phần Học máy — Nhóm 01 — KHMT K22A — ICTU
"""

import os
import io
import base64
import random
import hashlib
import numpy as np
import pandas as pd
import streamlit as st

from ddi_engine import (
    BASE_DIR,
    SAMPLE_CSV_PATH,
    MODEL_ORDER,
    THRESHOLD,
    FEATURE_DESCRIPTIONS,
    canonical_pair,
    extract_features,
    load_or_train_pipeline,
    predict_drug_pair,
    validate_batch_csv,
    predict_batch_pairs,
)

# -----------------------------------------------------------------------------
# 1. CẤU HÌNH TRANG & CSS TỐI GIẢN (MINIMALIST ACADEMIC DASHBOARD)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="DDI Predictor — Nhóm 01",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
    :root {
        --bg-page: #F8FAFC;
        --bg-card: #FFFFFF;
        --text-main: #0F172A;
        --text-sub: #475569;
        --text-muted: #64748B;
        --accent: #2563EB;
        --accent-hover: #1D4ED8;
        --border: #E2E8F0;
        --ok-bg: #F0FDF4;
        --ok-border: #86EFAC;
        --ok-text: #166534;
        --err-bg: #FEF2F2;
        --err-border: #FCA5A5;
        --err-text: #991B1B;
    }

    html, body, .stApp {
        background-color: var(--bg-page) !important;
        color: var(--text-main) !important;
        font-family: "Inter", "Be Vietnam Pro", "Segoe UI", Arial, sans-serif !important;
        font-size: 16px !important;
        overflow-x: hidden !important;
    }

    /* Ẩn hoàn toàn Sidebar và thanh điều khiển mặc định thừa */
    [data-testid="stSidebar"],
    [data-testid="collapsedControl"],
    [data-testid="stAppDeployButton"],
    [data-testid="stToolbar"],
    #MainMenu,
    footer {
        display: none !important;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 0.5rem !important;
    }

    /* Khung nội dung trung tâm max-width 1150px */
    .block-container {
        max-width: 1150px !important;
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        margin: 0 auto !important;
    }

    /* Header tối giản */
    .app-header {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 18px 24px;
        margin-bottom: 20px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05), 0 4px 12px rgba(15, 23, 42, 0.02);
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 16px;
        flex-wrap: wrap;
    }
    .header-left {
        display: flex;
        align-items: center;
        gap: 16px;
    }
    .header-logo {
        width: 52px;
        height: 52px;
        object-fit: contain;
        border-radius: 50%;
    }
    .header-title {
        font-size: 32px;
        font-weight: 700;
        color: var(--text-main);
        line-height: 1.15;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .header-meta {
        font-size: 14px;
        color: var(--text-sub);
        margin-top: 4px;
    }
    .header-pill {
        background: #EFF6FF;
        color: var(--accent);
        border: 1px solid #BFDBFE;
        border-radius: 999px;
        padding: 6px 14px;
        font-size: 13px;
        font-weight: 600;
        white-space: nowrap;
    }

    /* Tabs hiện đại */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid var(--border);
        margin-bottom: 20px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        color: var(--text-sub) !important;
        font-size: 16px !important;
        font-weight: 600 !important;
        padding: 10px 20px !important;
        height: auto !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: var(--text-main) !important;
    }
    .stTabs [aria-selected="true"] {
        color: var(--accent) !important;
        border-bottom: 2px solid var(--accent) !important;
        background: transparent !important;
    }

    /* Card nội dung chính */
    .ml-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 22px 24px;
        margin-bottom: 18px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05), 0 4px 12px rgba(15, 23, 42, 0.02);
    }
    .section-heading {
        font-size: 17px;
        font-weight: 600;
        color: var(--text-main);
        margin-bottom: 12px;
    }
    .muted-note {
        font-size: 14px;
        color: var(--text-muted);
        line-height: 1.5;
    }

    /* Hộp kết quả dự đoán chính */
    .pred-summary-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 18px;
        align-items: stretch;
    }
    @media (max-width: 820px) {
        .pred-summary-grid {
            grid-template-columns: 1fr;
        }
    }
    .pred-score-panel {
        background: #F8FAFC;
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 20px 22px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .pred-eyebrow {
        font-size: 13px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--text-muted);
        margin-bottom: 6px;
    }
    .pred-score-value {
        font-size: 40px;
        font-weight: 700;
        color: var(--accent);
        line-height: 1.1;
        margin-bottom: 10px;
    }
    .pred-label-badge {
        display: inline-block;
        padding: 5px 12px;
        border-radius: 8px;
        font-size: 14px;
        font-weight: 600;
        width: fit-content;
        margin-bottom: 8px;
    }
    .badge-pos {
        background: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
    }
    .badge-neg {
        background: #F1F5F9;
        color: #334155;
        border: 1px solid #CBD5E1;
    }

    /* Bốn thanh ngang mô hình cơ sở */
    .models-panel {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 18px 20px;
    }
    .bar-row {
        margin-bottom: 12px;
    }
    .bar-row:last-child {
        margin-bottom: 0;
    }
    .bar-meta {
        display: flex;
        justify-content: space-between;
        font-size: 14px;
        color: var(--text-main);
        margin-bottom: 5px;
    }
    .bar-meta strong {
        font-weight: 600;
    }
    .bar-track {
        position: relative;
        width: 100%;
        height: 10px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
    }
    .bar-fill {
        height: 100%;
        border-radius: 999px;
        background: var(--accent);
    }
    .bar-midline {
        position: absolute;
        left: 50%;
        top: 0;
        bottom: 0;
        width: 1.5px;
        background: #64748B;
        opacity: 0.7;
    }

    /* Hộp đối chiếu nhãn thực tế */
    .verify-box {
        border-radius: 12px;
        padding: 16px 20px;
        margin-top: 14px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
    }
    .verify-correct {
        background: var(--ok-bg);
        border: 1px solid var(--ok-border);
        color: var(--ok-text);
    }
    .verify-wrong {
        background: var(--err-bg);
        border: 1px solid var(--err-border);
        color: var(--err-text);
    }
    .verify-status {
        font-size: 16px;
        font-weight: 700;
    }
    .verify-details {
        font-size: 14px;
        line-height: 1.5;
    }

    /* Metric cards hàng loạt */
    .kpi-grid-4 {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 14px;
        margin: 16px 0 20px 0;
    }
    @media (max-width: 820px) {
        .kpi-grid-4 {
            grid-template-columns: repeat(2, 1fr);
        }
    }
    .kpi-tile {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-tile-label {
        font-size: 13px;
        font-weight: 600;
        color: var(--text-muted);
        margin-bottom: 6px;
    }
    .kpi-tile-value {
        font-size: 28px;
        font-weight: 700;
        color: var(--text-main);
        line-height: 1.15;
    }

    /* Thông tin hai thuốc trong expander */
    .drug-info-card {
        background: #F8FAFC;
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 16px 18px;
        height: 100%;
    }
    .drug-info-title {
        font-size: 16px;
        font-weight: 700;
        color: var(--text-main);
        margin-bottom: 8px;
    }
    .drug-info-row {
        font-size: 14px;
        color: var(--text-sub);
        margin-bottom: 6px;
        line-height: 1.45;
    }
    .smiles-code {
        font-family: Consolas, "Courier New", monospace;
        font-size: 12.5px;
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 8px 10px;
        color: #1E293B;
        word-break: break-all;
        margin-top: 8px;
    }

    /* Hộp lỗi kiểm định CSV */
    .csv-error-card {
        background: var(--err-bg);
        border: 1px solid var(--err-border);
        border-radius: 12px;
        padding: 16px 20px;
        color: var(--err-text);
        margin-top: 12px;
    }
    .csv-error-card ul {
        margin: 8px 0 0 18px;
        padding: 0;
        font-size: 14px;
        line-height: 1.55;
        max-height: 260px;
        overflow-y: auto;
    }
    .csv-valid-card {
        background: var(--ok-bg);
        border: 1px solid var(--ok-border);
        border-radius: 12px;
        padding: 12px 16px;
        color: var(--ok-text);
        font-size: 14px;
        font-weight: 500;
        margin: 12px 0;
    }

    /* Nút bấm sạch gọn */
    .stButton > button,
    .stDownloadButton > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 15px !important;
        padding: 0.5rem 1.1rem !important;
        border: 1px solid var(--border) !important;
        transition: all 0.15s ease !important;
    }
    .stButton > button[kind="primary"] {
        background-color: var(--accent) !important;
        border-color: var(--accent) !important;
        color: #FFFFFF !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: var(--accent-hover) !important;
        border-color: var(--accent-hover) !important;
    }

    [data-testid="stExpander"] {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 12px !important;
        margin-top: 10px !important;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
    }
    .footer-note {
        font-size: 13px;
        color: var(--text-muted);
        margin-top: 14px;
        line-height: 1.5;
    }
</style>
""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 2. HÀM TIỆN ÍCH & CACHE TÀI NGUYÊN
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Đang nạp mô hình Case 2 (Strict Cold-start)...")
def get_bundle():
    return load_or_train_pipeline(force_retrain=False)


@st.cache_data
def get_logo_base64() -> str:
    for rel in [os.path.join("results", "figures", "anh_logo_ictu.jpg"), "anh_logo_ictu.jpg", os.path.join("images", "anh_logo_ictu.jpg")]:
        path = os.path.join(BASE_DIR, rel)
        if os.path.exists(path):
            with open(path, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
    return ""


@st.cache_data
def get_sample_csv_bytes() -> bytes:
    if os.path.exists(SAMPLE_CSV_PATH):
        with open(SAMPLE_CSV_PATH, "rb") as f:
            return f.read()
    return b"drug_a,drug_b,true_label\n"


def format_label_text(lbl: int) -> str:
    return "1 — Có tương tác" if int(lbl) == 1 else "0 — Chưa ghi nhận tương tác"


def format_metric_cell(val) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A (1 lớp)"
    return f"{val:.4f}"


def format_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"]:
        if col in out.columns:
            out[col] = out[col].apply(format_metric_cell)
    return out


# -----------------------------------------------------------------------------
# 3. KHỞI TẠO DỮ LIỆU & HEADER TỐI GIẢN
# -----------------------------------------------------------------------------
bundle = get_bundle()
logo_b64 = get_logo_base64()
logo_html = (
    f'<img src="data:image/jpeg;base64,{logo_b64}" class="header-logo" alt="Logo ICTU"/>'
    if logo_b64
    else ""
)

st.markdown(
    f"""
    <div class="app-header">
        <div class="header-left">
            {logo_html}
            <div>
                <h1 class="header-title">DDI Predictor</h1>
                <div class="header-meta">Nhóm 01 • Học phần Học máy • KHMT K22A — Trường ĐH CNTT&amp;TT Thái Nguyên (ICTU)</div>
            </div>
        </div>
        <div class="header-pill">Case 2: Strict Cold-start • Seed 42 • Ngưỡng 0.5</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 4. HAI TAB CHÍNH
# -----------------------------------------------------------------------------
tab_single, tab_batch = st.tabs(["Dự đoán tương tác", "Kiểm thử hàng loạt"])

# =============================================================================
# TAB 1: DỰ ĐOÁN TƯƠNG TÁC (CASE 2 – STRICT COLD-START)
# =============================================================================
with tab_single:
    selectable_drugs = bundle["selectable_test_drugs"]
    valid_partners = bundle["valid_partners"]
    catalog = bundle["catalog"]

    # Khởi tạo trạng thái mặc định hợp lệ (từ cặp đầu tiên trong pairs_test)
    if "sel_drug_a" not in st.session_state or st.session_state["sel_drug_a"] not in valid_partners:
        first_u, first_v = int(bundle["pairs_test"][0, 0]), int(bundle["pairs_test"][0, 1])
        st.session_state["sel_drug_a"] = first_u
        st.session_state["sel_drug_b"] = first_v
        st.session_state["active_pair"] = (first_u, first_v)
        st.session_state["single_pred"] = None
        st.session_state["reveal_truth"] = False

    # Đảm bảo Drug B luôn hợp lệ với Drug A hiện tại
    cur_a = st.session_state["sel_drug_a"]
    partners_for_a = valid_partners[cur_a]
    if "sel_drug_b" not in st.session_state or st.session_state["sel_drug_b"] not in partners_for_a:
        st.session_state["sel_drug_b"] = partners_for_a[0]

    def _on_random_pair():
        idx = random.randrange(len(bundle["pairs_test"]))
        u_r, v_r = int(bundle["pairs_test"][idx, 0]), int(bundle["pairs_test"][idx, 1])
        st.session_state["sel_drug_a"] = u_r
        st.session_state["sel_drug_b"] = v_r
        st.session_state["active_pair"] = (u_r, v_r)
        st.session_state["single_pred"] = None
        st.session_state["reveal_truth"] = False

    def _on_drug_a_change():
        new_a = st.session_state["sel_drug_a"]
        new_partners = valid_partners[new_a]
        if st.session_state.get("sel_drug_b") not in new_partners:
            st.session_state["sel_drug_b"] = new_partners[0]
        st.session_state["single_pred"] = None
        st.session_state["reveal_truth"] = False

    def _on_drug_b_change():
        st.session_state["single_pred"] = None
        st.session_state["reveal_truth"] = False

    st.markdown(
        '<div class="ml-card"><div class="section-heading">Chọn cặp thuốc kiểm thử (Case 2 — Strict Cold-start)</div>'
        '<div class="muted-note">Danh sách chỉ bao gồm các thuốc thuộc tập kiểm thử D_test và tự động lọc các cặp hợp lệ thuộc pairs_test.</div></div>',
        unsafe_allow_html=True,
    )

    c_sel_a, c_sel_b = st.columns(2, gap="medium")
    with c_sel_a:
        drug_a = st.selectbox(
            "Thuốc A",
            options=selectable_drugs,
            key="sel_drug_a",
            format_func=lambda i: catalog[i]["display_label"],
            on_change=_on_drug_a_change,
        )

    valid_b_options = valid_partners[drug_a]
    if st.session_state.get("sel_drug_b") not in valid_b_options:
        st.session_state["sel_drug_b"] = valid_b_options[0]

    with c_sel_b:
        drug_b = st.selectbox(
            "Thuốc B",
            options=valid_b_options,
            key="sel_drug_b",
            format_func=lambda i: catalog[i]["display_label"],
            on_change=_on_drug_b_change,
        )

    # Bảo vệ bổ sung: reset kết quả nếu cặp thuốc thay đổi
    current_pair = (int(drug_a), int(drug_b))
    if st.session_state.get("active_pair") != current_pair:
        st.session_state["active_pair"] = current_pair
        st.session_state["single_pred"] = None
        st.session_state["reveal_truth"] = False

    c_btn1, c_btn2, c_spacer = st.columns([1.2, 1.2, 2.6], gap="small")
    with c_btn1:
        st.button("Chọn cặp ngẫu nhiên", on_click=_on_random_pair, use_container_width=True)
    with c_btn2:
        predict_clicked = st.button("Dự đoán tương tác", type="primary", use_container_width=True)

    if predict_clicked:
        st.session_state["single_pred"] = predict_drug_pair(bundle, drug_a, drug_b)
        st.session_state["reveal_truth"] = False

    pred_res = st.session_state.get("single_pred")
    if pred_res is None:
        st.markdown(
            '<div class="ml-card"><div class="muted-note">Chưa có kết quả dự đoán cho cặp thuốc đang chọn. '
            'Nhấn <strong>Dự đoán tương tác</strong> để chạy mô hình Soft Voting Ensemble.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        ens_pct = pred_res["ensemble_prob"] * 100.0
        pred_lbl = pred_res["pred_label"]
        badge_cls = "badge-pos" if pred_lbl == 1 else "badge-neg"
        short_interp = (
            "Mô hình dự đoán cặp thuốc có khả năng phát sinh tương tác (điểm ≥ 50%)."
            if pred_lbl == 1
            else "Chưa ghi nhận tương tác theo mô hình dự đoán (điểm < 50%)."
        )

        bars_html = []
        for mname in MODEL_ORDER:
            p_val = pred_res["probs"][mname]
            p_pct = p_val * 100.0
            w_pct = min(max(p_pct, 0.0), 100.0)
            bars_html.append(
                f'<div class="bar-row">'
                f'<div class="bar-meta"><span>{mname}</span><strong>{p_pct:.2f}%</strong></div>'
                f'<div class="bar-track">'
                f'<div class="bar-fill" style="width: {w_pct:.2f}%;"></div>'
                f'<div class="bar-midline"></div>'
                f'</div>'
                f'</div>'
            )

        pred_card_html = (
            '<div class="ml-card">'
            '<div class="pred-summary-grid">'
            '<div class="pred-score-panel">'
            f'<div class="pred-eyebrow">Soft Voting Ensemble (ngưỡng {THRESHOLD:.1f})</div>'
            f'<div class="pred-score-value">{ens_pct:.2f}%</div>'
            f'<div class="pred-label-badge {badge_cls}">Nhãn dự đoán: {format_label_text(pred_lbl)}</div>'
            f'<div class="muted-note">{short_interp}</div>'
            '</div>'
            '<div class="models-panel">'
            '<div class="pred-eyebrow" style="margin-bottom:12px;">Điểm dự đoán của 4 mô hình thành phần</div>'
            f'{"".join(bars_html)}'
            '</div>'
            '</div>'
            '</div>'
        )
        st.markdown(pred_card_html, unsafe_allow_html=True)

        # Nút đối chiếu nhãn thực tế (ẩn nhãn thật cho đến khi người dùng bấm)
        c_rev, _ = st.columns([1.4, 3.6])
        with c_rev:
            if not st.session_state.get("reveal_truth", False):
                if st.button("Đối chiếu nhãn thực tế", use_container_width=True):
                    st.session_state["reveal_truth"] = True
                    st.rerun()

        if st.session_state.get("reveal_truth", False):
            true_lbl = pred_res["true_label"]
            is_ok = pred_lbl == true_lbl
            box_cls = "verify-correct" if is_ok else "verify-wrong"
            verdict_txt = "Dự đoán đúng" if is_ok else "Dự đoán sai"
            st.markdown(
                f"""
                <div class="verify-box {box_cls}">
                    <div class="verify-details">
                        <div><strong>Nhãn thực tế (DrugBank):</strong> {format_label_text(true_lbl)}</div>
                        <div><strong>Nhãn dự đoán (Ensemble):</strong> {format_label_text(pred_lbl)}</div>
                    </div>
                    <div class="verify-status">{verdict_txt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Hai expander mặc định đóng: đặc trưng đầu vào & thông tin hai thuốc
    with st.expander("Xem đặc trưng đầu vào", expanded=False):
        if pred_res is not None:
            feat_df = pred_res["feature_df"].copy()
        else:
            key = canonical_pair(drug_a, drug_b)
            X_cur = extract_features(np.array([[key[0], key[1]]], dtype=int), bundle["P_fused"], bundle["filtered_matrices"])
            feat_df = pd.DataFrame(
                [
                    {
                        "Đặc trưng": fname,
                        "Giá trị": float(fval),
                        "Mô tả": FEATURE_DESCRIPTIONS.get(fname, fname),
                    }
                    for fname, fval in zip(bundle["feature_names"], X_cur[0])
                ]
            )
        feat_df["Giá trị"] = feat_df["Giá trị"].map(lambda x: f"{x:.6f}")
        st.caption("Vector 12 đặc trưng trích xuất trực tiếp từ hàm extract_features() dùng làm đầu vào cho cả 4 mô hình.")
        st.dataframe(feat_df, use_container_width=True, hide_index=True)

    with st.expander("Xem thông tin hai thuốc", expanded=False):
        info_a = catalog[drug_a]
        info_b = catalog[drug_b]
        col_ia, col_ib = st.columns(2, gap="medium")
        for col_obj, tag_name, info in [(col_ia, "Thuốc A", info_a), (col_ib, "Thuốc B", info_b)]:
            verified_str = info["verified_name"] if info["verified_name"] else "Chưa có tên xác minh (hiển thị theo DrugBank ID)"
            smiles_str = info["smiles"] if info["smiles"] else "Không có dữ liệu SMILES"
            with col_obj:
                st.markdown(
                    f"""
                    <div class="drug-info-card">
                        <div class="pred-eyebrow">{tag_name}</div>
                        <div class="drug-info-title">{info['db_id']}</div>
                        <div class="drug-info-row"><strong>Tên thuốc:</strong> {verified_str}</div>
                        <div class="drug-info-row">
                            <strong>Thuộc tính sinh học:</strong>
                            Enzyme ({len(info['enzymes'])}) · Target ({len(info['targets'])}) · Pathway ({len(info['pathways'])}) · Transporter ({len(info['transporters'])})
                        </div>
                        <div class="drug-info-row"><strong>Chỉ định:</strong> {info['indication']}</div>
                        <div class="smiles-code"><strong>SMILES:</strong> {smiles_str}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown(
        '<div class="footer-note">Lưu ý phương pháp: Các ma trận tương đồng SNF và TF-IDF được xây dựng theo thiết lập transductive trên thuộc tính không nhãn của 548 thuốc; nhãn tương tác của tập kiểm thử không được sử dụng trong quá trình trích xuất đặc trưng hoặc huấn luyện.</div>',
        unsafe_allow_html=True,
    )

# =============================================================================
# TAB 2: KIỂM THỬ HÀNG LOẠT (UPLOAD CSV)
# =============================================================================
with tab_batch:
    st.markdown(
        '<div class="ml-card"><div class="section-heading">Kiểm thử hàng loạt bằng tệp CSV</div>'
        '<div class="muted-note">Tải lên tệp CSV gồm đúng 3 cột <code>drug_a,drug_b,true_label</code>. '
        'Hệ thống chỉ chấp nhận các cặp thuộc tập kiểm thử Case 2 (Strict Cold-start) và tự động từ chối mọi dòng chứa thuốc tập train, trùng cặp hoặc sai nhãn gốc.</div></div>',
        unsafe_allow_html=True,
    )

    col_up, col_dl = st.columns([2.6, 1.2], gap="medium")
    with col_up:
        uploaded_file = st.file_uploader(
            "Chọn tệp CSV kiểm thử",
            type=["csv"],
            key="batch_csv_uploader",
        )
    with col_dl:
        st.markdown('<div style="height:28px;"></div>', unsafe_allow_html=True)
        st.download_button(
            label="Tải file CSV mẫu (50 cặp)",
            data=get_sample_csv_bytes(),
            file_name="ddi_test_50_case2_seed42.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if uploaded_file is None:
        st.session_state["batch_file_sig"] = None
        st.session_state["batch_output"] = None
        st.markdown(
            '<div class="ml-card"><div class="muted-note">Chưa có tệp nào được tải lên. Bạn có thể tải tệp mẫu 50 cặp ở nút bên phải rồi tải lên để kiểm thử.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        raw_bytes = uploaded_file.getvalue()
        file_sig = (uploaded_file.name, len(raw_bytes), hashlib.md5(raw_bytes).hexdigest())
        if st.session_state.get("batch_file_sig") != file_sig:
            st.session_state["batch_file_sig"] = file_sig
            st.session_state["batch_output"] = None

        parse_error = None
        df_uploaded = None
        try:
            df_uploaded = pd.read_csv(io.BytesIO(raw_bytes), dtype=str, keep_default_na=False)
        except Exception as exc:
            parse_error = f"Không thể đọc tệp CSV: {exc}"

        if parse_error:
            st.markdown(
                f'<div class="csv-error-card"><strong>Lỗi đọc tệp:</strong> {parse_error}</div>',
                unsafe_allow_html=True,
            )
        else:
            validation = validate_batch_csv(bundle, df_uploaded)
            if not validation["is_valid"]:
                err_items = "".join(f"<li>{e}</li>" for e in validation["errors"])
                st.markdown(
                    f"""
                    <div class="csv-error-card">
                        <strong>Tệp CSV không hợp lệ ({len(validation['errors'])} lỗi) — Đã từ chối chạy kiểm thử:</strong>
                        <ul>{err_items}</ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                n_valid = len(validation["validated_rows"])
                st.markdown(
                    f'<div class="csv-valid-card">Kiểm định hợp lệ: {n_valid} cặp thuốc thuộc tập kiểm thử Case 2 (không chứa thuốc tập train, không trùng lặp, khớp nhãn ma trận DDI).</div>',
                    unsafe_allow_html=True,
                )

                c_run, _ = st.columns([1.2, 3.8])
                with c_run:
                    if st.button("Chạy kiểm thử", type="primary", use_container_width=True):
                        st.session_state["batch_output"] = predict_batch_pairs(bundle, validation["validated_rows"])

                batch_out = st.session_state.get("batch_output")
                if batch_out is not None:
                    ev = batch_out["eval_summary"]
                    res_df = batch_out["results_df"]

                    # Bốn chỉ số tổng quan trên tệp tải lên
                    st.markdown(
                        f"""
                        <div class="kpi-grid-4">
                            <div class="kpi-tile">
                                <div class="kpi-tile-label">Tổng số mẫu (file upload)</div>
                                <div class="kpi-tile-value">{ev['n_total']}</div>
                            </div>
                            <div class="kpi-tile">
                                <div class="kpi-tile-label">Số dự đoán đúng</div>
                                <div class="kpi-tile-value" style="color:#166534;">{ev['n_correct']}</div>
                            </div>
                            <div class="kpi-tile">
                                <div class="kpi-tile-label">Số dự đoán sai</div>
                                <div class="kpi-tile-value" style="color:#991B1B;">{ev['n_wrong']}</div>
                            </div>
                            <div class="kpi-tile">
                                <div class="kpi-tile-label">Accuracy</div>
                                <div class="kpi-tile-value" style="color:#2563EB;">{ev['accuracy'] * 100:.2f}%</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # Bộ lọc kết quả và nút xuất CSV
                    c_flt, c_exp = st.columns([2.6, 1.2], gap="medium")
                    with c_flt:
                        filter_choice = st.radio(
                            "Lọc kết quả:",
                            options=["Tất cả", "Dự đoán đúng", "Dự đoán sai"],
                            horizontal=True,
                            key="batch_filter_radio",
                        )
                    with c_exp:
                        export_df = res_df[
                            ["STT", "Drug A ID", "Drug B ID", "True Label", "Predicted Label", "Ensemble Score", "Kết quả"]
                        ].rename(columns={"Drug A ID": "Drug A", "Drug B ID": "Drug B"})
                        csv_out_bytes = export_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
                        st.markdown('<div style="height:18px;"></div>', unsafe_allow_html=True)
                        st.download_button(
                            label="Xuất kết quả CSV",
                            data=csv_out_bytes,
                            file_name="ket_qua_kiem_thu_case2.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

                    if filter_choice == "Dự đoán đúng":
                        view_df = res_df[res_df["is_correct"]].copy()
                    elif filter_choice == "Dự đoán sai":
                        view_df = res_df[~res_df["is_correct"]].copy()
                    else:
                        view_df = res_df.copy()

                    display_cols = ["STT", "Drug A", "Drug B", "True Label", "Predicted Label", "Ensemble Score", "Kết quả"]
                    table_df = view_df[display_cols].copy()
                    table_df["Ensemble Score"] = table_df["Ensemble Score"].map(lambda x: f"{x * 100:.2f}%")

                    st.dataframe(
                        table_df,
                        use_container_width=True,
                        hide_index=True,
                        height=380,
                        column_config={
                            "STT": st.column_config.NumberColumn("STT", width="small"),
                            "Drug A": st.column_config.TextColumn("Drug A", width="medium"),
                            "Drug B": st.column_config.TextColumn("Drug B", width="medium"),
                            "True Label": st.column_config.NumberColumn("True Label", width="small"),
                            "Predicted Label": st.column_config.NumberColumn("Predicted Label", width="small"),
                            "Ensemble Score": st.column_config.TextColumn("Ensemble Score", width="small"),
                            "Kết quả": st.column_config.TextColumn("Kết quả", width="small"),
                        },
                    )

                    # Expander đánh giá chi tiết (mặc định đóng)
                    with st.expander("Đánh giá chi tiết", expanded=False):
                        st.markdown(f"**1. Đánh giá trên tệp vừa tải lên ({ev['n_total']} mẫu — ngưỡng {THRESHOLD:.1f})**")

                        if ev["is_single_class"]:
                            only_cls = ev["present_classes"][0] if ev["present_classes"] else "N/A"
                            st.info(
                                f"Tệp tải lên chỉ chứa duy nhất 1 lớp nhãn thực tế (nhãn {only_cls}). "
                                "Các chỉ số ROC-AUC và PR-AUC không được tính để tránh diễn giải sai lệch."
                            )

                        cm = ev["confusion_matrix"]
                        cm_df = pd.DataFrame(
                            [
                                ["Thực tế: 0 (Chưa ghi nhận)", cm["tn"], cm["fp"]],
                                ["Thực tế: 1 (Có tương tác)", cm["fn"], cm["tp"]],
                            ],
                            columns=["", "Dự đoán: 0", "Dự đoán: 1"],
                        )

                        col_cm, col_sc = st.columns([1.15, 1.35], gap="medium")
                        with col_cm:
                            st.caption("Confusion Matrix (Soft Voting Ensemble)")
                            st.dataframe(cm_df, use_container_width=True, hide_index=True)
                        with col_sc:
                            st.caption("Chỉ số Soft Voting Ensemble trên tệp tải lên")
                            metrics_upload_df = pd.DataFrame(
                                [
                                    ["Precision", format_metric_cell(ev["precision"])],
                                    ["Recall", format_metric_cell(ev["recall"])],
                                    ["F1-score", format_metric_cell(ev["f1"])],
                                    ["ROC-AUC", format_metric_cell(ev["roc_auc"])],
                                    ["PR-AUC", format_metric_cell(ev["pr_auc"])],
                                ],
                                columns=["Chỉ số", "Giá trị"],
                            )
                            st.dataframe(metrics_upload_df, use_container_width=True, hide_index=True)

                        st.caption(f"So sánh 5 mô hình trên tệp tải lên ({ev['n_total']} mẫu)")
                        st.dataframe(format_comparison_table(ev["comparison_df"]), use_container_width=True, hide_index=True)

                        st.markdown("---")
                        full_ev = bundle["full_test_eval"]
                        st.markdown(
                            f"**2. Tham chiếu trên toàn bộ tập kiểm thử Case 2 ({full_ev['n_total']:,} cặp — Seed 42)**"
                        )
                        st.caption(
                            "Số liệu dưới đây được tính trên toàn bộ pairs_test của Case 2 (tách biệt với kết quả trên tệp upload ở mục 1)."
                        )
                        st.dataframe(format_comparison_table(full_ev["comparison_df"]), use_container_width=True, hide_index=True)

    st.markdown(
        '<div class="footer-note">Lưu ý phương pháp: Nhãn true_label trong tệp CSV chỉ dùng để kiểm định tính hợp lệ và đối chiếu sau khi mô hình dự đoán; mô hình không sử dụng true_label làm đầu vào.</div>',
        unsafe_allow_html=True,
    )
