# Xây dựng hệ thống phân loại khuôn mặt bằng HOG + SVM

Dự án xây dựng hệ thống **phân loại danh tính khuôn mặt** bằng cách trích xuất đặc trưng **Histogram of Oriented Gradients (HOG)** và sử dụng thuật toán **Support Vector Machine (SVM)**. Bộ dữ liệu được sử dụng là Labeled Faces in the Wild (LFW) từ thư viện scikit-learn.

> **Tình trạng đánh giá hiện tại:** mô hình tối ưu đạt Accuracy 93,02% và Macro F1 91,12% trên tập kiểm tra. Tuy nhiên, Macro Recall mới đạt 88,26%. Vì vậy, mô hình hiện tại **chưa đáp ứng đầy đủ** yêu cầu cả Precision, Recall và F1-score đều từ 90% trở lên.

## 1. Mục tiêu dự án

- Khảo sát và tiền xử lý bộ dữ liệu ảnh khuôn mặt thực tế.
- Trích xuất đặc trưng HOG từ ảnh khuôn mặt grayscale.
- Huấn luyện mô hình SVM đa lớp để phân loại danh tính.
- Tối ưu siêu tham số bằng kiểm định chéo có phân tầng.
- Đánh giá mô hình bằng các chỉ số theo từng lớp, Macro và Weighted.
- Đóng gói mô hình đã huấn luyện cùng metadata để phục vụ dự đoán.
- Tổ chức mã nguồn thành các module có thể tái sử dụng và kiểm thử tự động.

Đây là bài toán **phân loại đóng (closed-set classification)**: mô hình chỉ dự đoán một trong bảy danh tính đã xuất hiện trong dữ liệu huấn luyện. Dự án hiện không phải hệ thống nhận diện mở (open-set), không phát hiện khuôn mặt từ ảnh/video thô và không có chức năng từ chối người lạ.

## 2. Bộ dữ liệu

Bộ dữ liệu: [Labeled Faces in the Wild (LFW)](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_lfw_people.html), được tải bằng hàm `sklearn.datasets.fetch_lfw_people`.

| Thuộc tính | Giá trị |
|---|---:|
| Số ảnh tối thiểu mỗi danh tính | 70 |
| Tổng số ảnh | 1.288 |
| Số danh tính | 7 |
| Kích thước ảnh | 62 × 47 pixel |
| Loại ảnh | Ảnh xám (grayscale) |
| Tỷ lệ train/test | 80% / 20% |
| Chia dữ liệu phân tầng | Có |
| Random state | 42 |
| Số mẫu huấn luyện | 1.030 |
| Số mẫu kiểm tra | 258 |

Dữ liệu mất cân bằng giữa các lớp. George W. Bush chiếm khoảng 41,15% tổng số ảnh, trong khi Hugo Chavez chỉ chiếm khoảng 5,51%. Vì vậy, cần quan tâm đến các chỉ số trung bình Macro: mỗi danh tính được tính trọng số như nhau, không phụ thuộc số lượng ảnh.

### Chia tập dữ liệu

Dữ liệu được chia bằng `train_test_split(..., stratify=labels, random_state=42)`. Việc lựa chọn siêu tham số được thực hiện bằng kiểm định chéo trên tập huấn luyện. Tập kiểm tra được giữ riêng để đánh giá cuối cùng, không sử dụng để lựa chọn tham số hoặc ngưỡng dự đoán.

Đây là cách chia phân tầng theo **ảnh**, không phải chia tách hoàn toàn theo **danh tính**. Do đó, mỗi danh tính trong bảy lớp có thể xuất hiện ở cả tập huấn luyện và tập kiểm tra. Cách chia này phù hợp với bài toán phân loại đóng các danh tính đã biết.

## 3. Phương pháp thực hiện

### 3.1. Trích xuất đặc trưng HOG

HOG mô tả cấu trúc hình dạng cục bộ của ảnh thông qua histogram hướng gradient. Cấu hình đang sử dụng:

| Tham số | Giá trị |
|---|---|
| Orientations | 9 |
| Pixels per cell | 8 × 8 |
| Cells per block | 2 × 2 |
| Chuẩn hóa block | L2-Hys |
| Số chiều vector đặc trưng | 864 |

Mỗi ảnh đầu vào kích thước 62 × 47 pixel được chuyển thành vector đặc trưng gồm 864 phần tử.

### 3.2. Mô hình SVM

Mô hình tối ưu sử dụng SVM với kernel RBF:

| Tham số | Giá trị được chọn |
|---|---|
| Kernel | RBF |
| C | 10 |
| Gamma | scale |
| Chuẩn hóa đặc trưng | passthrough (không sử dụng StandardScaler) |

### 3.3. Tối ưu siêu tham số

GridSearchCV đã đánh giá 40 tổ hợp tham số bằng StratifiedKFold 5 folds, tương ứng 200 lượt huấn luyện. Quá trình tìm kiếm so sánh kernel Linear và RBF, nhiều giá trị C, gamma và hai lựa chọn tiền xử lý: có hoặc không sử dụng StandardScaler.

Tiêu chí lựa chọn mô hình là Macro F1. Kết quả Macro F1 tốt nhất trên cross-validation đạt **0,8521 (85,21%)**.

Cấu hình tốt nhất đồng thời có Train Macro F1 bằng 1,0 trong quá trình cross-validation. Khoảng cách giữa điểm trên dữ liệu huấn luyện và điểm kiểm định là dấu hiệu cảnh báo khả năng overfitting; cần cân nhắc khi diễn giải kết quả.

## 4. Kết quả đánh giá

Các chỉ số dưới đây được tính trên tập kiểm tra độc lập gồm 258 ảnh.

### 4.1. So sánh mô hình Baseline và Optimized

| Chỉ số | Baseline | Optimized | Mức cải thiện |
|---|---:|---:|---:|
| Accuracy | 86,82% | 93,02% | +6,20 điểm % |
| Macro Precision | 84,12% | 95,36% | +11,24 điểm % |
| Macro Recall | 83,55% | 88,26% | +4,71 điểm % |
| Macro F1 | 83,62% | 91,12% | +7,50 điểm % |
| Weighted Precision | 86,69% | 93,34% | +6,65 điểm % |
| Weighted Recall | 86,82% | 93,02% | +6,20 điểm % |
| Weighted F1 | 86,64% | 92,80% | +6,16 điểm % |

*Điểm % là điểm phần trăm, biểu thị chênh lệch trực tiếp giữa hai tỷ lệ.*

### 4.2. Kết quả mô hình tối ưu theo từng danh tính

| Danh tính | Precision | Recall | F1-score | Số ảnh kiểm tra |
|---|---:|---:|---:|---:|
| Ariel Sharon | 100,00% | 100,00% | 100,00% | 16 |
| Colin Powell | 95,83% | 97,87% | 96,84% | 47 |
| Donald Rumsfeld | 95,45% | 87,50% | 91,30% | 24 |
| George W. Bush | 89,74% | 99,06% | 94,17% | 106 |
| Gerhard Schroeder | 90,48% | 86,36% | 88,37% | 22 |
| Hugo Chavez | 100,00% | 64,29% | 78,26% | 14 |
| Tony Blair | 96,00% | 82,76% | 88,89% | 29 |

Mô hình dự đoán đúng 240/258 ảnh và dự đoán sai 18 ảnh. Điểm yếu chính là Recall của Hugo Chavez (9/14 ảnh được phân loại đúng), tiếp theo là Tony Blair và Gerhard Schroeder.

Precision 100% của Hugo Chavez không có nghĩa mô hình nhận diện được tất cả ảnh Hugo Chavez. Điều đó chỉ cho biết các ảnh được mô hình dự đoán là Hugo Chavez đều đúng; mô hình vẫn bỏ sót một số lượng đáng kể ảnh thuộc danh tính này, dẫn đến Recall thấp.

### 4.3. Kết luận đánh giá hiện tại

Mô hình tối ưu vượt 90% ở Accuracy, Macro Precision và Macro F1. Tuy nhiên, **Macro Recall chỉ đạt 88,26%**, thấp hơn mục tiêu 90%. Dự án ghi nhận rõ giới hạn này, không kết luận rằng tất cả chỉ số đã đạt yêu cầu.

## 5. Cấu trúc thư mục dự án

```text
Face-Recognition-HOG-SVM/
├── notebooks/
│   └── 01_face_recognition_hog_svm.ipynb
├── src/
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── model.py
│   └── prediction.py
├── models/
│   ├── svm_hog_optimized.joblib
│   └── model_metadata.json
├── reports/
│   ├── figures/
│   └── evaluation_results/
├── tests/
│   ├── test_feature_extraction.py
│   ├── test_preprocessing.py
│   ├── test_model.py
│   └── test_prediction.py
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## 6. Cài đặt môi trường

Mở PowerShell tại thư mục gốc của repository và thực hiện:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

Nếu PowerShell chặn việc kích hoạt môi trường ảo, có thể sử dụng trực tiếp Python nằm trong thư mục môi trường ảo hoặc kích hoạt bằng Command Prompt.

## 7. Chạy kiểm thử tự động

Tại thư mục gốc dự án, chạy lệnh:

```powershell
python -m pytest -v
```

Kết quả kiểm thử cục bộ hiện tại: **25/25 test PASSED**. Các test bao phủ trích xuất HOG, kiểm tra dữ liệu đầu vào, chia tập dữ liệu, cấu hình mô hình, tải mô hình đã đóng gói và kiểm tra chức năng dự đoán.

Lưu ý: các bài test xác nhận hành vi của mã nguồn và luồng dự đoán; chúng không thay thế việc đánh giá chất lượng mô hình trên tập kiểm tra độc lập.

## 8. Sử dụng mô hình để dự đoán

Mô hình đã đóng gói nhận đầu vào là một ảnh khuôn mặt grayscale có kích thước 62 × 47 pixel và được tiền xử lý nhất quán với dữ liệu huấn luyện.

Ví dụ chạy từ thư mục gốc dự án:

```python
import json
import joblib
import numpy as np

from src.prediction import predict_face

model = joblib.load("models/svm_hog_optimized.joblib")

with open("models/model_metadata.json", encoding="utf-8-sig") as file:
    metadata = json.load(file)

class_names = metadata["dataset_config"]["class_names"]

# Thay ảnh mẫu này bằng ảnh khuôn mặt thật đã được tiền xử lý.
face_image = np.zeros((62, 47), dtype=np.float32)

prediction = predict_face(face_image, model, class_names)
print("Danh tính dự đoán:", prediction)
```

Ảnh toàn số 0 trong ví dụ chỉ dùng để kiểm tra luồng chạy (smoke test), không phải ảnh khuôn mặt có ý nghĩa. Khi sử dụng thực tế, ảnh đầu vào cần là ảnh khuôn mặt đã được cắt, căn chỉnh và chuyển grayscale theo quy trình nhất quán với dữ liệu LFW.

## 9. Định hướng cải thiện Macro Recall lên 90%

Mô hình hiện tại được lựa chọn theo Macro F1, không phải Macro Recall. Các thí nghiệm tiếp theo cần được thực hiện **chỉ trên tập huấn luyện**, giữ nguyên tập kiểm tra và không sử dụng tập kiểm tra để lựa chọn mô hình.

Thứ tự thí nghiệm đề xuất:

1. **Thiết lập mốc cross-validation cho nhiều chỉ số.** Sử dụng cùng các folds phân tầng để ghi nhận Macro Precision, Macro Recall và Macro F1 của từng cấu hình. Không so sánh hoặc lựa chọn mô hình dựa trên kết quả tập test.
2. **Thử trọng số theo lớp (class weighting).** So sánh `class_weight=None`, `class_weight="balanced"` và một số trọng số tùy chỉnh có căn cứ. Cách này có thể hỗ trợ các lớp ít ảnh như Hugo Chavez, nhưng cũng có thể làm tăng dự đoán nhầm và giảm Precision.
3. **Thay đổi tiêu chí lựa chọn mô hình.** So sánh kết quả chọn theo `recall_macro` với `f1_macro`. Nên dùng đánh giá nhiều chỉ số để theo dõi đồng thời Precision, Recall và F1; chỉ chọn cấu hình đáp ứng các điều kiện đặt ra trên cross-validation.
4. **Khảo sát cấu hình HOG.** Thử nghiệm có kiểm soát các giá trị orientations, pixels-per-cell và cells-per-block. Tính lại đặc trưng nhất quán cho từng lần chạy; tuyệt đối không dùng tập test để điều chỉnh cấu hình.
5. **Phân tích lỗi out-of-fold.** Xem các danh tính thường bị nhầm lẫn và kiểm tra ảnh hưởng của góc mặt, ánh sáng, chất lượng ảnh hoặc đặc điểm ngoại hình tương đồng. Nếu điều chỉnh ngưỡng dự đoán, ngưỡng phải được xác định từ dự đoán out-of-fold trên dữ liệu huấn luyện.
6. **Đánh giá cuối cùng một lần sau khi khóa mô hình.** Khi đã hoàn tất lựa chọn thuật toán và tham số, đánh giá ứng viên cuối trên tập test độc lập. Báo cáo riêng Precision, Recall, F1 tổng thể và theo từng lớp.

Không thể đảm bảo chắc chắn Macro Recall sẽ đạt 90%. Tập test hiện chỉ có 14 ảnh Hugo Chavez; một ảnh thay đổi từ dự đoán sai sang đúng (hoặc ngược lại) làm Recall của lớp này thay đổi khoảng 7,14 điểm phần trăm. Vì vậy, kết quả của lớp này nhạy với số lượng mẫu nhỏ. Nếu yêu cầu 90% là bắt buộc, cần cân nhắc bộ dữ liệu lớn hơn, cân bằng hơn và một tập đánh giá độc lập bổ sung.

## 10. Hạn chế và lưu ý sử dụng

- Hệ thống chỉ phân loại bảy danh tính có trong dữ liệu huấn luyện.
- Chưa tích hợp bộ phát hiện khuôn mặt, căn chỉnh khuôn mặt, kiểm tra người thật (liveness) hoặc từ chối danh tính không xác định.
- Ảnh LFW có kích thước nhỏ và khác biệt về góc mặt, ánh sáng, chất lượng.
- Bộ dữ liệu mất cân bằng và Macro Recall hiện thấp hơn mục tiêu 90%.
- Ảnh khuôn mặt là dữ liệu sinh trắc học nhạy cảm. Chỉ sử dụng dữ liệu khi có quyền và sự đồng ý phù hợp, đồng thời tuân thủ các yêu cầu về quyền riêng tư.

## 11. Khả năng tái lập kết quả

Thí nghiệm sử dụng random state 42. Môi trường huấn luyện trên Google Colab ghi nhận: Python 3.13.18, NumPy 2.4.6, scikit-learn 1.6.1, scikit-image 0.25.2 và joblib 1.6.0. Bộ test cục bộ được chạy riêng trên Windows 11 với Python 3.12.10 và pytest 9.1.1.

Cấu hình mô hình và metadata đánh giá được lưu tại `models/model_metadata.json`.

**Lưu ý bảo mật:** tệp mô hình Joblib được tuần tự hóa bằng cơ chế pickle. Chỉ tải mô hình từ nguồn đáng tin cậy; không mở các tệp mô hình không rõ nguồn gốc.
