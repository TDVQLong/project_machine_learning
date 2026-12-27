# Khắc Phục Hiện Tượng Rò Rỉ Dữ Liệu Trong Bài Toán Tương Tác Thuốc Qua Khung Đánh Giá Đa Kịch Bản

> **Học phần:** Học máy (Machine Learning) — Học kỳ 1, Năm học 2026–2027  
> **Đơn vị:** Khoa Công nghệ Thông tin — Trường Đại học Công nghệ Thông tin và Truyền thông – Đại học Thái Nguyên (ICTU)  
> **Giảng viên hướng dẫn:** **TS. Nguyễn Tuấn Anh**  
> **Nhóm thực hiện (Nhóm 01 — Lớp KHMT K22A):**  
> 1. **Trần Đặng Vương Quốc Long** — MSV: `DTC235200472` *(Trưởng nhóm)*  
> 2. **Bùi Minh Ảnh** — MSV: `DTC235160004`

---

## 1. Giới thiệu bài toán
Dự đoán tương tác thuốc–thuốc (Drug–Drug Interaction — DDI) đóng vai trò quan trọng trong dược lâm sàng nhằm cảnh báo sớm các phản ứng bất lợi khi phối hợp nhiều thuốc. Đề tài tập trung giải quyết hai thách thức cốt lõi:
1. **Rò rỉ dữ liệu cấu trúc (Topological Data Leakage):** Thay thế cách chia ngẫu nhiên theo cạnh (*Warm-start*) bằng khung đánh giá 4 kịch bản phân tách tập thuốc rời rạc (*Drug-disjoint*, $D_{\text{train}} \cap D_{\text{test}} = \emptyset$).
2. **Bài toán khởi động lạnh (Cold-Start):** Xây dựng mô hình **Soft Voting Ensemble** kết hợp 4 bộ phân loại truyền thống trên đặc trưng sinh y tế đa nguồn hợp nhất SNF nhằm giữ vững độ ổn định khi gặp thuốc mới.

*Bộ dữ liệu nền gồm 548 thuốc và 48.584 cặp tương tác DDI được kế thừa, tái lập từ công trình công khai của Rohani và Eslahchi (2019), đồng thời cập nhật 10 kênh đặc trưng sinh học từ DrugBank 5.1.13, SIDER và OFFSIDES.*

---

## 2. Quy trình kỹ thuật (Pipeline)
1. **Khảo sát & Tiền xử lý (EDA):** 548 thuốc ($149.878$ cặp khả dĩ, $48.584$ cặp tương tác chiếm $32{,}42\%$), áp dụng *Balanced Negative Sampling 1:1*.
2. **Trích xuất 10 kênh tương đồng sinh học:** Cấu trúc 2D SMILES (Morgan Fingerprint 1.024-bit + Tanimoto), Chỉ định lâm sàng (TF-IDF + Cosine) và 8 kênh thực thể sinh học (Jaccard).
3. **Lọc nhiễu bằng Shannon Entropy ($\gamma \ge 0{,}85$):** Loại 3 kênh thưa (`Target = 0,7038`, `MeSH = 0,2377`, `ATC = 0,2272`), giữ lại **7 kênh giàu thông tin**.
4. **Hợp nhất mạng tương đồng (SNF — $K=20, t=20$):** Tạo ma trận hợp nhất $P^{(c)} \in \mathbb{R}^{548 \times 548}$ và trích xuất **vector 12 đặc trưng** cho mỗi cặp thuốc *(1 SNF trực tiếp + 7 kênh sau lọc + 1 Cosine mạng SNF + 3 thống kê Hadamard)*. Lưu ý: SNF và TF-IDF được xây dựng theo thiết lập *transductive* trên thuộc tính không nhãn của 548 thuốc; nhãn kiểm thử không được sử dụng trong trích xuất đặc trưng hay huấn luyện.
5. **Khung đánh giá 4 kịch bản chống rò rỉ:**
   - **Case 1 (Warm-start):** Chia ngẫu nhiên 80/20 theo cặp liên kết.
   - **Case 2 (Strict Cold-start — New × New):** Cả hai thuốc đều nằm trong $D_{\text{test}}$ ($D_{\text{train}} \cap D_{\text{test}} = \emptyset$).
   - **Case 3 (Semi Cold-start — Old × New):** Một thuốc đã biết ($D_{\text{train}}$) kết hợp một thuốc mới ($D_{\text{test}}$).
   - **Case 4 (Mixed Scenario):** Hợp nhất Case 2 và Case 3.
6. **Mô hình Soft Voting Ensemble:** Trung bình cộng xác suất dự đoán của 4 mô hình cơ sở (**Logistic Regression**, **KNN**, **Random Forest**, **XGBoost**) với trọng số đều $0{,}25$ và ngưỡng phân loại $0{,}5$.

---

## 3. Kết quả thực nghiệm chính

### 3.1. Đối sánh các mô hình trên 4 kịch bản (Seed 42)
| Kịch bản đánh giá | Mô hình dẫn đầu AUPR | Soft Voting Ensemble (ROC-AUC / AUPR / F1) |
|---|---|:---:|
| **Case 1: Warm-start** | Logistic Regression (`0.9441`) | `0.9334` / `0.9373` / `0.8519` |
| **Case 2: Strict Cold-start** (New × New) | XGBoost (`0.6884`) | `0.6828` / `0.6791` / `0.6064` |
| **Case 3: Semi Cold-start** (Old × New) | **Soft Voting Ensemble (`0.8313`)** | **`0.8428` / `0.8313` / `0.7521`** |
| **Case 4: Mixed Scenario** | **Soft Voting Ensemble (`0.8202`)** | **`0.8302` / `0.8202` / `0.7375`** |

*(Bảng số liệu đầy đủ của cả 5 mô hình nằm tại [`results/model_evaluation_results.csv`](results/model_evaluation_results.csv).)*

### 3.2. Kiểm định độ bền vững qua 10 Random Seeds: Soft Voting vs. GCN Baseline (AUPR)
| Mô hình | Case 1 (Warm) | Case 2 (Strict Cold) | Case 3 (Semi Cold) | Case 4 (Mixed) |
|---|:---:|:---:|:---:|:---:|
| **GCN Baseline** | `0.9356 ± 0.0018` | `0.4695 ± 0.0341` | `0.7733 ± 0.0136` | `0.7560 ± 0.0199` |
| **Soft Voting Ensemble (Đề xuất)** | **`0.9363 ± 0.0018`** | **`0.6720 ± 0.0247`** | **`0.8195 ± 0.0116`** | **`0.8079 ± 0.0118`** |

---

## 4. Cấu trúc kho mã nguồn
```text
project_machine_learning/
├── .streamlit/config.toml            # Cấu hình giao diện Streamlit tối giản
├── data/
│   ├── raw/                          # drug_10_raw_features.csv & drug_drug_matrix.csv
│   └── processed/output_matrices/    # 10 ma trận tương đồng 548x548
├── notebooks/
│   ├── 01_EDA_va_Tien_xu_ly.ipynb    # Notebook khám phá dữ liệu (EDA)
│   └── 02_Pipeline_End_to_End.ipynb  # Notebook quy trình End-to-End
├── src/
│   ├── 01_eda_and_figures.py         # Script thống kê EDA & xuất biểu đồ
│   └── 02_pipeline_end_to_end.py     # Script chạy đầy đủ pipeline 4 kịch bản
├── results/
│   ├── figures/                      # Biểu đồ EDA, đối sánh 4 kịch bản & 10 seeds GCN
│   ├── eda_statistics_report.json    # Thống kê EDA chuẩn hóa
│   └── model_evaluation_results.csv  # Bảng kết quả 5 mô hình × 4 kịch bản
├── app.py                            # Web Demo Streamlit (DDI Predictor - Case 2)
├── ddi_engine.py                     # Core ML engine & kiểm định tập test Case 2
├── ddi_test_50_case2_seed42.csv      # File CSV mẫu 50 cặp kiểm thử Case 2 hợp lệ
├── run_app.bat                       # Khởi động nhanh Web Demo trên Windows
├── requirements.txt                  # Danh sách thư viện Python
└── README.md                         # Tài liệu hướng dẫn dự án
```

---

## 5. Hướng dẫn cài đặt và chạy thực nghiệm

### 5.1. Cài đặt môi trường
```bash
git clone https://github.com/TDVQLong/project_machine_learning.git
cd project_machine_learning
pip install -r requirements.txt
```

### 5.2. Chạy pipeline thực nghiệm (4 kịch bản)
```bash
python src/02_pipeline_end_to_end.py
```

### 5.3. Khởi chạy Web Demo (DDI Predictor — Case 2 Strict Cold-start)
* **Cách 1 (Windows 1-click):** Nhấp đúp vào file `run_app.bat`.
* **Cách 2 (Terminal):**
```bash
streamlit run app.py
```
Ứng dụng mở tại `http://localhost:8501`, gồm 2 tab chính:
1. **Dự đoán tương tác:** Chọn cặp thuốc hợp lệ thuộc tập kiểm thử `pairs_test` của Case 2 (Strict Cold-start, `seed=42`, ngưỡng `0.5`), xem điểm Soft Voting Ensemble, 4 mô hình thành phần và đối chiếu nhãn thực tế.
2. **Kiểm thử hàng loạt:** Tải lên tệp CSV theo định dạng `drug_a,drug_b,true_label` (có sẵn tệp mẫu `ddi_test_50_case2_seed42.csv`), tự động kiểm định tính hợp lệ, chấm điểm, lọc kết quả và xuất CSV.
