# -*- coding: utf-8 -*-
"""
Core Machine Learning Engine for Drug-Drug Interaction (DDI) Prediction
Strict Cold-Start Evaluation (Case 2, Seed = 42, Threshold = 0.5)
Group 01 - KHMT K22A - ICTU
"""

import os
import re
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve,
    auc,
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    HAS_XGB = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_path(*candidates: str) -> str:
    for rel in candidates:
        full = os.path.join(BASE_DIR, rel)
        if os.path.exists(full):
            return full
    return os.path.join(BASE_DIR, candidates[0])


DATA_RAW_DIR = _resolve_path(
    os.path.join("data", "processed", "output_matrices"),
    os.path.join("Nhom 01", "data_raw"),
)
DDI_MATRIX_PATH = _resolve_path(
    os.path.join("data", "raw", "drug_drug_matrix.csv"),
    os.path.join("Nhom 01", "data_label", "drug_drug_matrix..csv"),
)
DRUG_META_PATH = _resolve_path(
    os.path.join("data", "raw", "drug_10_raw_features.csv"),
    os.path.join("Nhom_01", "drug_10_raw_features.csv"),
)
SAMPLE_CSV_PATH = _resolve_path(
    "ddi_test_50_case2_seed42.csv",
    os.path.join("data", "ddi_test_50_case2_seed42.csv"),
)

CACHE_DIR = os.path.join(BASE_DIR, ".ddi_cache")
LEGACY_CACHE_FILE = os.path.join(CACHE_DIR, "ddi_pipeline_seed42.pkl")
CASE2_CACHE_FILE = os.path.join(CACHE_DIR, "ddi_case2_seed42_v2.pkl")

SEED = 42
TEST_SIZE = 0.2
GAMMA_THRESHOLD = 0.85
THRESHOLD = 0.5
CASE_ID = 2
CACHE_VERSION = "case2_v2.0"

MODEL_ORDER = [
    "Logistic Regression",
    "KNN",
    "Random Forest",
    "XGBoost",
]

MATRIX_FILES = {
    "ATC": "atc_code_jaccard_sim.csv",
    "Chem": "chem_tanimoto_sim.csv",
    "Enzyme": "enzyme_jaccard_sim.csv",
    "Indication": "indication_sim.csv",
    "MeSH": "mesh_code_jaccard_sim.csv",
    "Offside": "offside_effect_jaccard_sim.csv",
    "Pathway": "pathway_jaccard_sim.csv",
    "Side_Effect": "side_effect_jaccard_sim.csv",
    "Target": "target_jaccard_sim.csv",
    "Transporter": "transporter_jaccard_sim.csv",
}

# Chỉ lưu tên thuốc đã được xác minh trực tiếp với DrugBank_ID trong tập dữ liệu gốc.
# Các mã DrugBank chưa có tên xác minh sẽ hiển thị trực tiếp bằng DrugBank_ID.
VERIFIED_DRUG_NAMES = {
    "DB00945": "Aspirin (Acetylsalicylic acid)",
    "DB00526": "Oxaliplatin",
    "DB00458": "Imipramine",
    "DB00996": "Gabapentin",
    "DB00454": "Pethidine (Meperidine)",
    "DB00952": "Naratriptan",
    "DB00213": "Pantoprazole",
    "DB00492": "Fosinopril",
    "DB01212": "Ceftriaxone",
    "DB00398": "Sorafenib",
    "DB00316": "Acetaminophen (Paracetamol)",
    "DB01050": "Ibuprofen",
    "DB00331": "Metformin",
    "DB00758": "Clopidogrel",
    "DB01076": "Atorvastatin",
    "DB00338": "Omeprazole",
    "DB00641": "Simvastatin",
    "DB00381": "Amlodipine",
    "DB00203": "Sildenafil",
    "DB00563": "Methotrexate",
    "DB00472": "Fluoxetine",
    "DB01104": "Sertraline",
    "DB00829": "Diazepam",
    "DB00252": "Phenytoin",
    "DB00564": "Carbamazepine",
    "DB00199": "Erythromycin",
    "DB00537": "Ciprofloxacin",
    "DB00390": "Digoxin",
    "DB00695": "Furosemide",
}

FEATURE_DESCRIPTIONS = {
    "SNF_Direct": "Độ tương đồng hợp nhất trực tiếp P(c)[u, v] từ SNF",
    "Sim_Chem": "Tương đồng cấu trúc hóa học 2D (Morgan 1024-bit, Tanimoto)",
    "Sim_Enzyme": "Tương đồng enzyme chuyển hóa (Jaccard)",
    "Sim_Indication": "Tương đồng chỉ định lâm sàng (TF-IDF, Cosine)",
    "Sim_Offside": "Tương đồng biến cố ngoài nhãn OFFSIDES (Jaccard)",
    "Sim_Pathway": "Tương đồng con đường chuyển hóa (Jaccard)",
    "Sim_Side_Effect": "Tương đồng tác dụng phụ SIDER (Jaccard)",
    "Sim_Transporter": "Tương đồng protein vận chuyển (Jaccard)",
    "SNF_Cosine": "Độ tương đồng Cosine giữa hai vector hàng SNF của thuốc A và B",
    "SNF_Hadamard_Mean": "Trung bình tích Hadamard giữa hai hàng SNF",
    "SNF_Hadamard_Std": "Độ lệch chuẩn tích Hadamard giữa hai hàng SNF",
    "SNF_Hadamard_Max": "Giá trị cực đại tích Hadamard giữa hai hàng SNF",
}


def canonical_pair(u: int, v: int) -> tuple:
    u_i, v_i = int(u), int(v)
    return (u_i, v_i) if u_i < v_i else (v_i, u_i)


def _split_pipe(val) -> set:
    if not isinstance(val, str) or not val.strip() or val.strip().lower() == "nan":
        return set()
    return {x.strip() for x in val.split("|") if x.strip()}


def compute_entropy_ratio(matrix: np.ndarray, eps: float = 1e-12) -> float:
    n = matrix.shape[0]
    triu_vals = matrix[np.triu_indices(n, k=1)]
    total_val = float(np.sum(triu_vals))
    if total_val <= eps:
        return 0.0
    p = triu_vals / total_val
    p = p[p > eps]
    entropy = float(-np.sum(p * np.log2(p)))
    max_entropy = float(np.log2(len(triu_vals)))
    return entropy / max_entropy if max_entropy > 0 else 0.0


def _compute_local_affinity(W: np.ndarray, K: int = 20) -> np.ndarray:
    n = W.shape[0]
    S = np.zeros_like(W)
    for i in range(n):
        row = W[i].copy()
        row[i] = -1.0
        top_k = np.argsort(row)[::-1][:K]
        s = float(np.sum(W[i, top_k]))
        if s > 0:
            S[i, top_k] = W[i, top_k] / s
    return S


def _compute_global_transition(W: np.ndarray) -> np.ndarray:
    n = W.shape[0]
    P = np.zeros_like(W)
    for i in range(n):
        row_sum = float(np.sum(W[i]) - W[i, i])
        if row_sum > 0:
            P[i, :] = W[i, :] / (2.0 * row_sum)
            P[i, i] = 0.5
        else:
            P[i, i] = 1.0
    return P


def run_snf(sim_dict: dict, K: int = 20, t_iter: int = 20) -> np.ndarray:
    """Similarity Network Fusion (transductive trên 548 thuốc, K=20, t=20)."""
    names = list(sim_dict.keys())
    m = len(names)
    mats = [sim_dict[k].copy() for k in names]
    P_list = [_compute_global_transition(W) for W in mats]
    S_list = [_compute_local_affinity(W, K=K) for W in mats]

    for _ in range(t_iter):
        P_next = []
        for v in range(m):
            other_sum = np.sum([P_list[j] for j in range(m) if j != v], axis=0)
            P_other_avg = other_sum / (m - 1)
            P_v_next = S_list[v] @ P_other_avg @ (S_list[v].T)
            P_v_next = (P_v_next + P_v_next.T) / 2.0
            np.fill_diagonal(P_v_next, 0.5)
            P_next.append(P_v_next)
        P_list = P_next

    P_fused = np.mean(P_list, axis=0)
    P_fused = (P_fused - P_fused.min()) / (P_fused.max() - P_fused.min() + 1e-12)
    np.fill_diagonal(P_fused, 1.0)
    return (P_fused + P_fused.T) / 2.0


def get_feature_names(kept_channels: list) -> list:
    """Trả về đúng thứ tự tên cột mà extract_features() sinh ra."""
    names = ["SNF_Direct"]
    for ch in kept_channels:
        names.append(f"Sim_{ch}")
    names.extend(["SNF_Cosine", "SNF_Hadamard_Mean", "SNF_Hadamard_Std", "SNF_Hadamard_Max"])
    return names


def extract_features(pairs: np.ndarray, fused_mat: np.ndarray, sim_dict: dict) -> np.ndarray:
    """Trích xuất vector đặc trưng cặp thuốc (không sử dụng nhãn tương tác)."""
    pairs_arr = np.asarray(pairs, dtype=int).reshape(-1, 2)
    u, v = pairs_arr[:, 0], pairs_arr[:, 1]
    feats = [fused_mat[u, v].reshape(-1, 1)]
    for _, mat in sim_dict.items():
        feats.append(mat[u, v].reshape(-1, 1))

    u_vecs, v_vecs = fused_mat[u, :], fused_mat[v, :]
    cos_sim = np.sum(u_vecs * v_vecs, axis=1) / (
        (np.linalg.norm(u_vecs, axis=1) + 1e-12) * (np.linalg.norm(v_vecs, axis=1) + 1e-12)
    )
    feats.append(cos_sim.reshape(-1, 1))

    had = u_vecs * v_vecs
    feats.extend(
        [
            np.mean(had, axis=1, keepdims=True),
            np.std(had, axis=1, keepdims=True),
            np.max(had, axis=1, keepdims=True),
        ]
    )
    return np.hstack(feats)


class DataSplitter:
    """Giữ nguyên logic chia dữ liệu chuẩn của pipeline nghiên cứu (seed=42, test_size=0.2)."""

    def __init__(self, interaction_matrix: np.ndarray, n_drugs: int, test_size: float = 0.2, seed: int = 42):
        self.inter = interaction_matrix
        self.n_drugs = n_drugs
        self.test_size = test_size
        self.seed = seed

    def split(self, case_id: int):
        np.random.seed(self.seed)
        if case_id == 1:
            idx1, idx2 = np.triu_indices(self.n_drugs, k=1)
            y_all = self.inter[idx1, idx2]
            pos = np.where(y_all == 1)[0]
            neg = np.where(y_all == 0)[0]
            neg_s = np.random.choice(neg, size=len(pos), replace=False)
            all_idx = np.concatenate([pos, neg_s])
            np.random.shuffle(all_idx)
            pairs = np.column_stack([idx1[all_idx], idx2[all_idx]])
            y = y_all[all_idx]
            n_te = int(len(y) * self.test_size)
            perm = np.random.permutation(len(y))
            return (
                pairs[perm[n_te:]],
                pairs[perm[:n_te]],
                y[perm[n_te:]],
                y[perm[:n_te]],
                np.arange(self.n_drugs),
                np.array([], dtype=int),
            )

        drugs = np.arange(self.n_drugs)
        np.random.shuffle(drugs)
        n_te = int(self.n_drugs * self.test_size)
        te_drugs, tr_drugs = drugs[:n_te], drugs[n_te:]

        t1, t2 = np.triu_indices(len(tr_drugs), k=1)
        p_tr1, p_tr2 = tr_drugs[t1], tr_drugs[t2]
        y_tr = self.inter[p_tr1, p_tr2]
        pos_tr = np.where(y_tr == 1)[0]
        neg_tr = np.where(y_tr == 0)[0]
        neg_tr_s = np.random.choice(neg_tr, size=len(pos_tr), replace=False)
        b_tr = np.concatenate([pos_tr, neg_tr_s])
        np.random.shuffle(b_tr)
        pairs_train = np.column_stack([p_tr1[b_tr], p_tr2[b_tr]])
        y_train = y_tr[b_tr]

        if case_id == 2:
            e1, e2 = np.triu_indices(len(te_drugs), k=1)
            p_te1, p_te2 = te_drugs[e1], te_drugs[e2]
            y_te = self.inter[p_te1, p_te2]
            pos_te = np.where(y_te == 1)[0]
            neg_te = np.where(y_te == 0)[0]
            neg_te_s = np.random.choice(neg_te, size=len(pos_te), replace=False)
            b_te = np.concatenate([pos_te, neg_te_s])
            pairs_test = np.column_stack([p_te1[b_te], p_te2[b_te]])
            y_test = y_te[b_te]
        elif case_id == 3:
            m_s, m_u = np.meshgrid(tr_drugs, te_drugs, indexing="ij")
            s_f, u_f = m_s.flatten(), m_u.flatten()
            y_c = self.inter[s_f, u_f]
            pos_c = np.where(y_c == 1)[0]
            neg_c = np.where(y_c == 0)[0]
            sz = min(len(pos_c), len(neg_c))
            b_c = np.concatenate([np.random.choice(pos_c, sz, False), np.random.choice(neg_c, sz, False)])
            pairs_test = np.column_stack([s_f[b_c], u_f[b_c]])
            y_test = y_c[b_c]
        else:
            e1, e2 = np.triu_indices(len(te_drugs), k=1)
            y_te = self.inter[te_drugs[e1], te_drugs[e2]]
            pos_te, neg_te = np.where(y_te == 1)[0], np.where(y_te == 0)[0]
            b_te = np.concatenate([pos_te, np.random.choice(neg_te, len(pos_te), False)])
            p2 = np.column_stack([te_drugs[e1][b_te], te_drugs[e2][b_te]])
            y2 = y_te[b_te]

            m_s, m_u = np.meshgrid(tr_drugs, te_drugs, indexing="ij")
            s_f, u_f = m_s.flatten(), m_u.flatten()
            y_c = self.inter[s_f, u_f]
            pos_c, neg_c = np.where(y_c == 1)[0], np.where(y_c == 0)[0]
            sz = min(len(pos_c), len(neg_c))
            b_c = np.concatenate([np.random.choice(pos_c, sz, False), np.random.choice(neg_c, sz, False)])
            p3 = np.column_stack([s_f[b_c], u_f[b_c]])
            y3 = y_c[b_c]

            pairs_test = np.concatenate([p2, p3])
            y_test = np.concatenate([y2, y3])
            perm = np.random.permutation(len(y_test))
            pairs_test, y_test = pairs_test[perm], y_test[perm]

        return pairs_train, pairs_test, y_train, y_test, tr_drugs, te_drugs


def _build_verified_drug_catalog(n_drugs: int) -> list:
    """Xây dựng danh mục 548 thuốc. Chỉ dùng tên đã xác minh; ngược lại dùng DrugBank ID."""
    catalog = []
    if os.path.exists(DRUG_META_PATH):
        df = pd.read_csv(DRUG_META_PATH)
        for idx, row in df.iterrows():
            db_id = str(row.get("DrugBank_ID", f"DRUG_{idx:03d}")).strip()
            verified_name = VERIFIED_DRUG_NAMES.get(db_id)
            display_label = f"{db_id} — {verified_name}" if verified_name else db_id

            smiles = str(row.get("Chem", "")).strip()
            if smiles.lower() == "nan":
                smiles = ""

            ind = str(row.get("Indication", "")).strip()
            if ind.lower() == "nan":
                ind = ""
            ind_clean = re.sub(r"\s+", " ", re.sub(r"[*_`]+", "", ind)).strip()
            if len(ind_clean) > 280:
                ind_clean = ind_clean[:277] + "..."

            catalog.append(
                {
                    "idx": int(idx),
                    "db_id": db_id,
                    "verified_name": verified_name,
                    "display_label": display_label,
                    "smiles": smiles,
                    "indication": ind_clean if ind_clean else "Chưa có mô tả chỉ định.",
                    "enzymes": _split_pipe(row.get("Enzyme", "")),
                    "targets": _split_pipe(row.get("Target", "")),
                    "pathways": _split_pipe(row.get("Pathway", "")),
                    "transporters": _split_pipe(row.get("Transporter", "")),
                    "side_effects": _split_pipe(row.get("Side_effect", "")),
                    "offside_effects": _split_pipe(row.get("Offside_effect", "")),
                }
            )
    else:
        for idx in range(n_drugs):
            db_id = f"DRUG_{idx:03d}"
            catalog.append(
                {
                    "idx": int(idx),
                    "db_id": db_id,
                    "verified_name": None,
                    "display_label": db_id,
                    "smiles": "",
                    "indication": "Không có dữ liệu mô tả.",
                    "enzymes": set(),
                    "targets": set(),
                    "pathways": set(),
                    "transporters": set(),
                    "side_effects": set(),
                    "offside_effects": set(),
                }
            )
    return catalog


def _build_case2_test_structures(ddi_matrix: np.ndarray, n_drugs: int):
    """Lấy chính xác tập kiểm thử Case 2 từ DataSplitter.split(2) và kiểm định tính toàn vẹn."""
    splitter = DataSplitter(ddi_matrix, n_drugs, test_size=TEST_SIZE, seed=SEED)
    pairs_train, pairs_test_raw, y_train, y_test_raw, tr_drugs_arr, te_drugs_arr = splitter.split(CASE_ID)

    tr_drugs_set = set(int(x) for x in tr_drugs_arr)
    te_drugs_set = set(int(x) for x in te_drugs_arr)

    # Kiểm tra rò rỉ thực thể thuốc: D_train ∩ D_test = ∅
    if tr_drugs_set & te_drugs_set:
        raise ValueError("Phát hiện chồng lấn giữa tập thuốc train và tập thuốc test!")

    # Chuẩn hóa mọi cặp kiểm thử về dạng canonical (min(u, v), max(u, v)) không trùng lặp
    canonical_pairs = []
    canonical_labels = []
    test_pair_map = {}
    valid_partners = {}

    for (u_raw, v_raw), y_raw in zip(pairs_test_raw, y_test_raw):
        u_i, v_i = canonical_pair(u_raw, v_raw)
        if u_i == v_i:
            raise ValueError(f"Cặp kiểm thử không hợp lệ: hai thuốc trùng nhau ({u_i}).")
        if u_i not in te_drugs_set or v_i not in te_drugs_set:
            raise ValueError(f"Cặp kiểm thử ({u_i}, {v_i}) chứa thuốc không thuộc tập test.")
        if u_i in tr_drugs_set or v_i in tr_drugs_set:
            raise ValueError(f"Cặp kiểm thử ({u_i}, {v_i}) chứa thuốc thuộc tập train.")

        true_y = int(ddi_matrix[u_i, v_i])
        if true_y != int(y_raw):
            raise ValueError(f"Nhãn kiểm thử không khớp ma trận tương tác gốc tại ({u_i}, {v_i}).")

        key = (u_i, v_i)
        if key in test_pair_map:
            continue
        test_pair_map[key] = true_y
        canonical_pairs.append(key)
        canonical_labels.append(true_y)
        valid_partners.setdefault(u_i, set()).add(v_i)
        valid_partners.setdefault(v_i, set()).add(u_i)

    valid_partners_sorted = {u: sorted(vs) for u, vs in valid_partners.items()}
    pairs_test = np.array(canonical_pairs, dtype=int)
    y_test = np.array(canonical_labels, dtype=int)
    selectable_test_drugs = sorted(valid_partners_sorted.keys())

    return {
        "pairs_train": pairs_train,
        "y_train": y_train,
        "pairs_test": pairs_test,
        "y_test": y_test,
        "tr_drugs_cold": tr_drugs_set,
        "te_drugs_cold": te_drugs_set,
        "test_pair_map": test_pair_map,
        "valid_partners": valid_partners_sorted,
        "selectable_test_drugs": selectable_test_drugs,
    }


def evaluate_predictions_dict(y_true: np.ndarray, probs_by_model: dict, ens_probs: np.ndarray, threshold: float = THRESHOLD) -> dict:
    """Tính toán đầy đủ các chỉ số đánh giá; xử lý an toàn trường hợp chỉ có 1 lớp."""
    y_true = np.asarray(y_true, dtype=int)
    ens_probs = np.asarray(ens_probs, dtype=float)
    ens_preds = (ens_probs >= threshold).astype(int)

    n_total = int(len(y_true))
    n_correct = int(np.sum(ens_preds == y_true))
    n_wrong = int(n_total - n_correct)
    acc = float(accuracy_score(y_true, ens_preds)) if n_total > 0 else 0.0

    unique_classes = np.unique(y_true)
    is_single_class = len(unique_classes) < 2

    cm = confusion_matrix(y_true, ens_preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    def _model_metrics(name: str, probs: np.ndarray) -> dict:
        probs = np.asarray(probs, dtype=float)
        preds = (probs >= threshold).astype(int)
        row = {
            "Mô hình": name,
            "Accuracy": float(accuracy_score(y_true, preds)) if n_total > 0 else 0.0,
            "Precision": float(precision_score(y_true, preds, zero_division=0)),
            "Recall": float(recall_score(y_true, preds, zero_division=0)),
            "F1-score": float(f1_score(y_true, preds, zero_division=0)),
            "ROC-AUC": None,
            "PR-AUC": None,
        }
        if not is_single_class:
            row["ROC-AUC"] = float(roc_auc_score(y_true, probs))
            pr_p, pr_r, _ = precision_recall_curve(y_true, probs)
            row["PR-AUC"] = float(auc(pr_r, pr_p))
        return row

    comparison_rows = []
    for mname in MODEL_ORDER:
        comparison_rows.append(_model_metrics(mname, probs_by_model[mname]))
    ens_row = _model_metrics("Soft Voting Ensemble", ens_probs)
    comparison_rows.append(ens_row)

    return {
        "n_total": n_total,
        "n_correct": n_correct,
        "n_wrong": n_wrong,
        "accuracy": acc,
        "is_single_class": is_single_class,
        "present_classes": [int(c) for c in unique_classes],
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "precision": ens_row["Precision"],
        "recall": ens_row["Recall"],
        "f1": ens_row["F1-score"],
        "roc_auc": ens_row["ROC-AUC"],
        "pr_auc": ens_row["PR-AUC"],
        "comparison_df": pd.DataFrame(comparison_rows),
    }


def _train_case2_models(X_tr: np.ndarray, y_tr: np.ndarray) -> dict:
    """Huấn luyện đúng 4 mô hình gốc của Case 2 với hyperparameter không đổi."""
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "XGBoost": (
            XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                random_state=SEED,
                eval_metric="logloss",
                n_jobs=-1,
            )
            if HAS_XGB
            else GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=SEED)
        ),
    }
    for model in models.values():
        model.fit(X_tr, y_tr)
    return models


def _assemble_case2_bundle(ddi_matrix, raw_matrices, filtered_matrices, P_fused, case2_models, has_xgb):
    n_drugs = int(ddi_matrix.shape[0])
    kept_channels = list(filtered_matrices.keys())
    feature_names = get_feature_names(kept_channels)

    split_info = _build_case2_test_structures(ddi_matrix, n_drugs)
    catalog = _build_verified_drug_catalog(n_drugs)
    db_to_idx = {d["db_id"]: d["idx"] for d in catalog}

    # Đánh giá chuẩn trên toàn bộ tập kiểm thử Case 2 (không sử dụng nhãn làm đầu vào)
    X_te = extract_features(split_info["pairs_test"], P_fused, filtered_matrices)
    probs_by_model = {mname: case2_models[mname].predict_proba(X_te)[:, 1] for mname in MODEL_ORDER}
    ens_probs = np.mean([probs_by_model[m] for m in MODEL_ORDER], axis=0)
    full_test_eval = evaluate_predictions_dict(split_info["y_test"], probs_by_model, ens_probs, threshold=THRESHOLD)

    return {
        "version": CACHE_VERSION,
        "case_id": CASE_ID,
        "seed": SEED,
        "threshold": THRESHOLD,
        "n_drugs": n_drugs,
        "ddi_matrix": ddi_matrix,
        "raw_matrices": raw_matrices,
        "filtered_matrices": filtered_matrices,
        "kept_channels": kept_channels,
        "feature_names": feature_names,
        "P_fused": P_fused,
        "models": case2_models,
        "tr_drugs_cold": split_info["tr_drugs_cold"],
        "te_drugs_cold": split_info["te_drugs_cold"],
        "pairs_test": split_info["pairs_test"],
        "y_test": split_info["y_test"],
        "test_pair_map": split_info["test_pair_map"],
        "valid_partners": split_info["valid_partners"],
        "selectable_test_drugs": split_info["selectable_test_drugs"],
        "catalog": catalog,
        "db_to_idx": db_to_idx,
        "full_test_eval": full_test_eval,
        "has_xgb": has_xgb,
    }


def _is_valid_case2_bundle(data: dict) -> bool:
    required_keys = {
        "version",
        "ddi_matrix",
        "filtered_matrices",
        "kept_channels",
        "feature_names",
        "P_fused",
        "models",
        "tr_drugs_cold",
        "te_drugs_cold",
        "pairs_test",
        "y_test",
        "test_pair_map",
        "valid_partners",
        "selectable_test_drugs",
        "catalog",
        "db_to_idx",
        "full_test_eval",
    }
    if not isinstance(data, dict) or data.get("version") != CACHE_VERSION:
        return False
    if not required_keys.issubset(set(data.keys())):
        return False
    if set(data["tr_drugs_cold"]) & set(data["te_drugs_cold"]):
        return False
    if not all(m in data["models"] for m in MODEL_ORDER):
        return False
    return True


def load_or_train_pipeline(force_retrain: bool = False) -> dict:
    """
    Nạp pipeline Case 2 (Strict Cold-start, seed=42).
    1. Ưu tiên nạp cache Case 2 v2 (nhẹ, đầy đủ pairs_test & y_test).
    2. Tương thích ngược với cache cũ v1.0 (tái sử dụng đúng mô hình Case 2 đã huấn luyện,
       bổ sung pairs_test/y_test từ DataSplitter.split(2) và lưu cache v2).
    3. Nếu chưa có cache, chạy đầy đủ pipeline Entropy + SNF + huấn luyện Case 2.
    """
    if not force_retrain and os.path.exists(CASE2_CACHE_FILE):
        try:
            with open(CASE2_CACHE_FILE, "rb") as f:
                cached = pickle.load(f)
            if _is_valid_case2_bundle(cached):
                return cached
        except Exception:
            pass

    if not force_retrain and os.path.exists(LEGACY_CACHE_FILE):
        try:
            with open(LEGACY_CACHE_FILE, "rb") as f:
                legacy = pickle.load(f)
            if (
                isinstance(legacy, dict)
                and "models_by_case" in legacy
                and CASE_ID in legacy["models_by_case"]
                and all(m in legacy["models_by_case"][CASE_ID] for m in MODEL_ORDER)
            ):
                bundle = _assemble_case2_bundle(
                    ddi_matrix=legacy["ddi_matrix"],
                    raw_matrices=legacy["raw_matrices"],
                    filtered_matrices=legacy["filtered_matrices"],
                    P_fused=legacy["P_fused"],
                    case2_models=legacy["models_by_case"][CASE_ID],
                    has_xgb=legacy.get("has_xgb", HAS_XGB),
                )
                os.makedirs(CACHE_DIR, exist_ok=True)
                try:
                    with open(CASE2_CACHE_FILE, "wb") as f:
                        pickle.dump(bundle, f)
                except Exception:
                    pass
                return bundle
        except Exception:
            pass

    # Huấn luyện mới từ dữ liệu gốc nếu chưa có cache hợp lệ
    ddi_matrix = pd.read_csv(DDI_MATRIX_PATH, header=None).values.astype(int)
    n_drugs = int(ddi_matrix.shape[0])

    raw_matrices = {}
    for name, fname in MATRIX_FILES.items():
        fpath = os.path.join(DATA_RAW_DIR, fname)
        mat = pd.read_csv(fpath, header=None).values.astype(np.float64)
        np.fill_diagonal(mat, 1.0)
        mat = np.clip(mat, 0.0, 1.0)
        mat = (mat + mat.T) / 2.0
        raw_matrices[name] = mat

    filtered_matrices = {}
    for name, mat in raw_matrices.items():
        if compute_entropy_ratio(mat) >= GAMMA_THRESHOLD:
            filtered_matrices[name] = mat

    P_fused = run_snf(filtered_matrices, K=20, t_iter=20)
    split_info = _build_case2_test_structures(ddi_matrix, n_drugs)
    X_tr = extract_features(split_info["pairs_train"], P_fused, filtered_matrices)
    case2_models = _train_case2_models(X_tr, split_info["y_train"])

    bundle = _assemble_case2_bundle(
        ddi_matrix=ddi_matrix,
        raw_matrices=raw_matrices,
        filtered_matrices=filtered_matrices,
        P_fused=P_fused,
        case2_models=case2_models,
        has_xgb=HAS_XGB,
    )

    os.makedirs(CACHE_DIR, exist_ok=True)
    try:
        with open(CASE2_CACHE_FILE, "wb") as f:
            pickle.dump(bundle, f)
    except Exception:
        pass

    return bundle


def validate_case2_pair(bundle: dict, u: int, v: int) -> tuple:
    """
    Kiểm tra nghiêm ngặt điều kiện hợp lệ của cặp thuốc trong Case 2 – Strict Cold-start.
    Trả về (is_valid: bool, error_message: str | None, canonical_key: tuple | None).
    """
    if u is None or v is None:
        return False, "Thiếu thông tin thuốc A hoặc thuốc B.", None
    u_i, v_i = int(u), int(v)
    if u_i == v_i:
        return False, "Hai thuốc được chọn phải khác nhau.", None
    if u_i in bundle["tr_drugs_cold"] or v_i in bundle["tr_drugs_cold"]:
        return False, "Không được phép dự đoán cặp chứa thuốc thuộc tập huấn luyện (D_train).", None
    if u_i not in bundle["te_drugs_cold"] or v_i not in bundle["te_drugs_cold"]:
        return False, "Cả hai thuốc phải thuộc tập kiểm thử (D_test) của Case 2.", None
    key = canonical_pair(u_i, v_i)
    if key not in bundle["test_pair_map"]:
        return False, "Cặp thuốc này không nằm trong tập cặp kiểm thử chính thức (pairs_test) của Case 2.", None
    return True, None, key


def predict_drug_pair(bundle: dict, u: int, v: int) -> dict:
    """
    Dự đoán tương tác cho một cặp thuốc hợp lệ trong Case 2 (ngưỡng cố định 0.5).
    Không sử dụng nhãn thực tế làm đầu vào mô hình.
    """
    ok, err, key = validate_case2_pair(bundle, u, v)
    if not ok:
        raise ValueError(err)

    u_i, v_i = int(u), int(v)
    pair_arr = np.array([[key[0], key[1]]], dtype=int)
    X_pair = extract_features(pair_arr, bundle["P_fused"], bundle["filtered_matrices"])

    probs = {}
    for mname in MODEL_ORDER:
        probs[mname] = float(bundle["models"][mname].predict_proba(X_pair)[0, 1])

    ens_prob = float(np.mean([probs[m] for m in MODEL_ORDER]))
    pred_label = 1 if ens_prob >= THRESHOLD else 0
    true_label = int(bundle["ddi_matrix"][key[0], key[1]])

    feature_rows = []
    for fname, fval in zip(bundle["feature_names"], X_pair[0]):
        feature_rows.append(
            {
                "Đặc trưng": fname,
                "Giá trị": float(fval),
                "Mô tả": FEATURE_DESCRIPTIONS.get(fname, fname),
            }
        )

    return {
        "u": u_i,
        "v": v_i,
        "canonical_pair": key,
        "drug_u": bundle["catalog"][u_i],
        "drug_v": bundle["catalog"][v_i],
        "probs": probs,
        "ensemble_prob": ens_prob,
        "pred_label": pred_label,
        "true_label": true_label,
        "threshold": THRESHOLD,
        "feature_vector": X_pair[0].copy(),
        "feature_df": pd.DataFrame(feature_rows),
    }


def validate_batch_csv(bundle: dict, df: pd.DataFrame) -> dict:
    """
    Kiểm tra nghiêm ngặt file CSV kiểm thử hàng loạt:
    - Đúng 3 cột: drug_a, drug_b, true_label
    - Không thiếu dữ liệu
    - DrugBank ID tồn tại
    - Nhãn chỉ nhận 0 hoặc 1
    - Không trùng cặp kể cả đảo thứ tự
    - Không có thuốc thuộc tập train
    - Cặp nằm trong pairs_test Case 2
    - Nhãn CSV khớp nhãn gốc trong ma trận DDI
    """
    required_cols = ["drug_a", "drug_b", "true_label"]
    errors = []

    if df is None or len(df.columns) == 0:
        return {"is_valid": False, "errors": ["Tệp CSV rỗng hoặc không đọc được cấu trúc cột."], "validated_rows": []}

    actual_cols = [str(c).strip() for c in df.columns]
    if actual_cols != required_cols:
        missing = [c for c in required_cols if c not in actual_cols]
        extra = [c for c in actual_cols if c not in required_cols]
        msg_parts = []
        if missing:
            msg_parts.append(f"thiếu cột: {', '.join(missing)}")
        if extra:
            msg_parts.append(f"thừa/sai tên cột: {', '.join(extra)}")
        if not msg_parts:
            msg_parts.append(f"thứ tự cột phải là {', '.join(required_cols)}")
        return {
            "is_valid": False,
            "errors": [f"Cấu trúc cột không hợp lệ ({'; '.join(msg_parts)}). Yêu cầu đúng 3 cột: drug_a, drug_b, true_label."],
            "validated_rows": [],
        }

    if len(df) == 0:
        return {"is_valid": False, "errors": ["Tệp CSV không có dòng dữ liệu nào."], "validated_rows": []}

    db_to_idx = bundle["db_to_idx"]
    tr_set = bundle["tr_drugs_cold"]
    te_set = bundle["te_drugs_cold"]
    test_pair_map = bundle["test_pair_map"]
    ddi_matrix = bundle["ddi_matrix"]

    seen_pairs = {}
    validated_rows = []

    for row_idx, row in df.iterrows():
        line_no = int(row_idx) + 2  # Dòng 1 là header
        raw_a = row["drug_a"]
        raw_b = row["drug_b"]
        raw_y = row["true_label"]

        row_errors = []
        if pd.isna(raw_a) or str(raw_a).strip() == "":
            row_errors.append("thiếu drug_a")
        if pd.isna(raw_b) or str(raw_b).strip() == "":
            row_errors.append("thiếu drug_b")
        if pd.isna(raw_y) or str(raw_y).strip() == "":
            row_errors.append("thiếu true_label")

        if row_errors:
            errors.append(f"Dòng {line_no}: Dữ liệu bị thiếu ({', '.join(row_errors)}).")
            continue

        id_a = str(raw_a).strip()
        id_b = str(raw_b).strip()

        # Kiểm tra nhãn chỉ nhận 0 hoặc 1
        y_str = str(raw_y).strip()
        if y_str in ("0", "0.0"):
            y_val = 0
        elif y_str in ("1", "1.0"):
            y_val = 1
        else:
            errors.append(f"Dòng {line_no} ({id_a}, {id_b}): Giá trị true_label='{y_str}' không hợp lệ (chỉ nhận 0 hoặc 1).")
            continue

        if id_a not in db_to_idx:
            row_errors.append(f"drug_a '{id_a}' không tồn tại trong bộ 548 thuốc")
        if id_b not in db_to_idx:
            row_errors.append(f"drug_b '{id_b}' không tồn tại trong bộ 548 thuốc")
        if row_errors:
            errors.append(f"Dòng {line_no}: {'; '.join(row_errors)}.")
            continue

        u = db_to_idx[id_a]
        v = db_to_idx[id_b]

        if u == v:
            errors.append(f"Dòng {line_no}: Hai thuốc trùng nhau ({id_a}).")
            continue

        train_drugs_found = []
        if u in tr_set:
            train_drugs_found.append(id_a)
        if v in tr_set:
            train_drugs_found.append(id_b)
        if train_drugs_found:
            errors.append(
                f"Dòng {line_no} ({id_a}, {id_b}): Chứa thuốc thuộc tập huấn luyện (D_train): {', '.join(train_drugs_found)}."
            )
            continue

        if u not in te_set or v not in te_set:
            errors.append(f"Dòng {line_no} ({id_a}, {id_b}): Chứa thuốc không thuộc tập kiểm thử Case 2.")
            continue

        key = canonical_pair(u, v)
        if key in seen_pairs:
            errors.append(
                f"Dòng {line_no} ({id_a}, {id_b}): Trùng cặp thuốc (kể cả đảo thứ tự) với dòng {seen_pairs[key]}."
            )
            continue
        seen_pairs[key] = line_no

        if key not in test_pair_map:
            errors.append(
                f"Dòng {line_no} ({id_a}, {id_b}): Cặp thuốc không nằm trong danh sách pairs_test chính thức của Case 2."
            )
            continue

        ground_truth = int(ddi_matrix[key[0], key[1]])
        if y_val != ground_truth:
            errors.append(
                f"Dòng {line_no} ({id_a}, {id_b}): Nhãn CSV ({y_val}) không khớp nhãn gốc trong ma trận DDI ({ground_truth})."
            )
            continue

        validated_rows.append(
            {
                "line_no": line_no,
                "u": u,
                "v": v,
                "canonical_pair": key,
                "drug_a": id_a,
                "drug_b": id_b,
                "true_label": ground_truth,
            }
        )

    return {
        "is_valid": len(errors) == 0 and len(validated_rows) > 0,
        "errors": errors,
        "validated_rows": validated_rows if len(errors) == 0 else [],
    }


def predict_batch_pairs(bundle: dict, validated_rows: list) -> dict:
    """
    Dự đoán hàng loạt theo batch bằng predict_proba trên vector từ extract_features.
    Nhất quán tuyệt đối với predict_drug_pair (dùng đúng canonical pair và ngưỡng 0.5).
    Không sử dụng true_label trong quá trình suy luận.
    """
    if not validated_rows:
        raise ValueError("Danh sách cặp thuốc hợp lệ đang trống.")

    pairs_arr = np.array([r["canonical_pair"] for r in validated_rows], dtype=int)
    X_batch = extract_features(pairs_arr, bundle["P_fused"], bundle["filtered_matrices"])

    probs_by_model = {
        mname: bundle["models"][mname].predict_proba(X_batch)[:, 1]
        for mname in MODEL_ORDER
    }
    ens_probs = np.mean([probs_by_model[m] for m in MODEL_ORDER], axis=0)
    ens_preds = (ens_probs >= THRESHOLD).astype(int)

    # Đối chiếu nhãn thực tế SAU KHI mô hình đã hoàn tất dự đoán
    y_true = np.array([int(r["true_label"]) for r in validated_rows], dtype=int)
    eval_summary = evaluate_predictions_dict(y_true, probs_by_model, ens_probs, threshold=THRESHOLD)

    result_rows = []
    for i, r in enumerate(validated_rows):
        pred_lbl = int(ens_preds[i])
        true_lbl = int(y_true[i])
        is_correct = pred_lbl == true_lbl
        result_rows.append(
            {
                "STT": i + 1,
                "Drug A": bundle["catalog"][r["u"]]["display_label"],
                "Drug B": bundle["catalog"][r["v"]]["display_label"],
                "Drug A ID": r["drug_a"],
                "Drug B ID": r["drug_b"],
                "True Label": true_lbl,
                "Predicted Label": pred_lbl,
                "Ensemble Score": float(ens_probs[i]),
                "Kết quả": "Đúng" if is_correct else "Sai",
                "is_correct": is_correct,
            }
        )

    return {
        "results_df": pd.DataFrame(result_rows),
        "eval_summary": eval_summary,
        "probs_by_model": probs_by_model,
        "ens_probs": ens_probs,
    }
