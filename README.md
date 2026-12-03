# 🚦 Vietnamese Traffic Sign Detection & Classification (Low-Light & Backlight)

> **Đồ án cuối kỳ môn Xử lý ảnh số** — Trường Đại học Công nghệ Kỹ thuật TP. Hồ Chí Minh (HCM-UTE), Khoa Công nghệ Thông tin.  
> **Đề tài:** *Xây dựng hệ thống phát hiện và phân loại biển báo giao thông Việt Nam trong điều kiện thiếu sáng và ngược sáng.*

---

## 👥 Thông tin nhóm thực hiện

- **Giảng viên hướng dẫn:** PGS.TS. Hoàng Văn Dũng
- **Sinh viên thực hiện:**

| STT | MSSV | Họ và tên |
| :---: | :---: | :--- |
| 1 | 24110379 | Nguyễn Thanh Vân |
| 2 | 24110378 | Trần Thu Uyên |
| 3 | 24110367 | Nguyễn Quang Trường |

---

## 📌 1. Giới thiệu đề tài

Trong điều kiện giao thông thực tế tại Việt Nam, việc nhận diện biển báo theo quy chuẩn **QCVN 41:2019/BGTVT** gặp nhiều khó khăn khi ảnh thu nhận vào lúc chạng vạng, ban đêm thiếu sáng, dưới bóng râm hoặc khi xe chạy ngược nắng gắt. Mặt biển báo thường bị tối sầm, giảm tương phản, mất sắc độ màu và lẫn nhiều nhiễu hạt.

Đề tài xây dựng hệ thống phát hiện và phân loại biển báo giao thông Việt Nam theo hướng **xử lý ảnh cổ điển kết hợp học máy truyền thống** (chạy gọn nhẹ trên CPU), đồng thời thực hiện đánh giá đối chứng định lượng giữa giải pháp chính (**CLAHE + HOG + SVM**) với các phương pháp tiền xử lý ánh sáng khác trên cùng tập dữ liệu.

### 🎯 Phạm vi & Đối tượng nghiên cứu
- **Số lượng biển báo:** 12–15 loại biển báo giao thông Việt Nam phổ biến thuộc 3 nhóm quy chuẩn:
  - **Biển báo cấm:** Hình tròn / bát giác màu đỏ.
  - **Biển hiệu lệnh:** Hình tròn nền xanh dương.
  - **Biển cảnh báo nguy hiểm:** Hình tam giác nền vàng viền đỏ.
  - **Lớp phụ `Non-sign`:** Loại bỏ báo nhầm (đèn xe, đèn tín hiệu, bảng hiệu quảng cáo...).
- **Dữ liệu thử nghiệm:** Ảnh tĩnh và các đoạn video hành trình ngắn trong 3 điều kiện ánh sáng (*Đủ sáng*, *Thiếu sáng*, *Ngược sáng*).
- **Điều kiện giới hạn:** Kích thước biển tối thiểu `30×30` pixel, góc nghiêng không quá `30°`, mức độ che khuất không quá `40%` diện tích.

---

## ⚙️ 2. Kiến trúc & Quy trình xử lý

```text
Ảnh đầu vào (Ảnh tĩnh / Video)
   │
   ▼
[1] Tiền xử lý ánh sáng: Lọc nhiễu Median 3×3 + CLAHE trên kênh L* (CIE Lab)
   │   (Đối chứng: Ảnh gốc / Hiệu chỉnh Gamma / Lọc đồng hình Homomorphic FFT)
   ▼
[2] Phân đoạn màu sắc: Tách 3 mặt nạ màu Đỏ, Xanh dương, Vàng trong không gian HSV
   │
   ▼
[3] Hình thái học: Opening → Closing → Region Filling → Connected Components
   │
   ▼
[4] Lọc hình học & Cắt ROI: Diện tích, tỉ lệ khung bao, độ tròn / số đỉnh → Resize 64×64
   │
   ▼
[5] Trích đặc trưng & Phân loại: Trích đặc trưng HOG → Phân loại bằng SVM (kèm lớp Non-sign)
   │
   ▼
[6] Lọc hậu kỳ & Hiển thị: Ngưỡng tin cậy + NMS → Vẽ khung bao & Tên biển theo QCVN 41:2019
```

---

## 🛠️ 3. Công nghệ & Thư viện sử dụng

- **Ngôn ngữ & IDE:** Python 3, Visual Studio Code
- **Xử lý ảnh & Thị giác máy tính:** `OpenCV`, `NumPy`, `Scikit-image`
- **Học máy:** `Scikit-learn` (HOG + SVM), `Joblib`
- **Giao diện & Trực quan hóa:** `Tkinter`, `Matplotlib`, `Pillow`
- **Môi trường thực thi:** CPU

---

## 📂 4. Cấu trúc thư mục dự án

```text
vietnamese-traffic-sign-detection/
├── data/
│   ├── raw_images/          # Ảnh toàn cảnh (đủ sáng / thiếu sáng / ngược sáng) & ground truth
│   ├── raw_videos/          # Đoạn video hành trình ngắn kiểm thử
│   └── cls_dataset/         # Tập ảnh crop 64x64 theo từng lớp biển báo + Non-sign
├── models/                  # Lưu mô hình SVM, StandardScaler và danh sách nhãn (.joblib)
├── outputs/                 # Ảnh kết quả, biểu đồ trực quan và bảng số liệu đối chứng
├── src/
│   ├── preprocess.py        # Median, CLAHE (kênh L*), Gamma Correction, Homomorphic FFT
│   ├── detector.py          # Phân đoạn màu HSV, hình thái học, lọc hình dạng, cắt ROI 64x64
│   ├── features.py          # Trích xuất đặc trưng HOG
│   ├── train_svm.py         # Huấn luyện, tinh chỉnh và đánh giá mô hình SVM
│   ├── pipeline.py          # Luồng xử lý end-to-end, lọc Non-sign và NMS
│   ├── evaluate.py          # Đánh giá định lượng & so sánh đối chứng các phương pháp
│   └── gui_app.py           # Giao diện phần mềm Tkinter
├── requirements.txt
└── README.md
```

---

## 🚀 5. Cài đặt và Chạy chương trình

### 5.1. Clone repository & Tạo môi trường ảo

```bash
git clone https://github.com/<your-username>/vietnamese-traffic-sign-detection.git
cd vietnamese-traffic-sign-detection

# Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Hoặc trên Linux/macOS:
# python3 -m venv .venv && source .venv/bin/activate
```

### 5.2. Cài đặt các thư viện cần thiết

```bash
pip install -r requirements.txt
```

*(Nếu chưa có `requirements.txt`, cài đặt nhanh bằng lệnh:)*
```bash
pip install numpy opencv-python scikit-learn scikit-image matplotlib pillow joblib pandas
```

### 5.3. Huấn luyện mô hình & Chạy ứng dụng

```bash
# 1. Huấn luyện bộ phân loại HOG + SVM
python src/train_svm.py

# 2. Mở giao diện phần mềm Tkinter
python src/gui_app.py

# 3. Chạy thực nghiệm đối chứng trên tập kiểm thử
python src/evaluate.py
```

---

## 📊 6. Kế hoạch thực nghiệm & Tiêu chí đánh giá

- **Đối chứng phương pháp tiền xử lý:** So sánh hiệu quả trên cùng tập dữ liệu giữa:
  1. Ảnh gốc (không tăng sáng)
  2. Hiệu chỉnh Gamma
  3. Lọc đồng hình (Homomorphic FFT)
  4. **CLAHE trên kênh $L^*$ (Giải pháp chính)**
- **Chỉ số đánh giá:**
  - *Phát hiện (Detection):* `Precision`, `Recall`, `F1-score`, tỉ lệ báo nhầm (False Positive Rate).
  - *Phân loại (Classification):* `Accuracy`, `Confusion Matrix`.
  - *Hiệu năng:* Thời gian xử lý trung bình trên mỗi ảnh / khung hình (ms).

---

## 🗺️ 7. Tiến độ thực hiện (Roadmap)

- [x] Khảo sát bài toán, chốt đề cương & quy trình thực hiện
- [ ] Thu thập, chuẩn hóa và gán nhãn dữ liệu (đủ sáng / thiếu sáng / ngược sáng / `Non-sign`)
- [ ] Xây dựng & tinh chỉnh module tiền xử lý ánh sáng (`CLAHE`, `Gamma`, `Homomorphic FFT`)
- [ ] Xây dựng module phát hiện vùng biển báo (`HSV` + Hình thái học + Lọc hình học)
- [ ] Huấn luyện và tối ưu bộ phân loại `HOG + SVM`
- [ ] Tích hợp pipeline hoàn chỉnh & Giao diện `Tkinter`
- [ ] Thực nghiệm đối chứng, tổng hợp số liệu và hoàn thiện báo cáo cuối kỳ
