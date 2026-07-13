# LV·TRACE — Web App Demo (Nhóm 23)

Web app thực tế: **người dùng upload video siêu âm tim → backend chạy pipeline
(trích ED/ES → dự đoán keypoints → tính EF theo Simpson → phân loại) → kết quả
hiển thị trực quan (overlay contour + số liệu)**.

Đây là bản khung đã chạy được ngay (đã test end-to-end), ở **DEMO MODE** khi
chưa có file trọng số thật — để bạn thấy toàn bộ luồng UI hoạt động trước khi
gắn model đã train trong notebook vào.

```
lv-trace-app/
├── backend/
│   ├── main.py              # FastAPI: /api/health, /api/analyze, serve frontend
│   ├── model_pipeline.py    # Toàn bộ logic chuyển thể từ notebook
│   ├── requirements.txt
│   └── weights/             # ← copy file .weights.h5 thật vào đây
├── frontend/
│   └── index.html           # Upload UI + hiển thị kết quả (vanilla JS, không cần build)
└── README.md
```

## 1. Chạy thử ngay (demo mode, chưa cần model)

Yêu cầu khuyến nghị: **Python 3.13.x**. Nếu máy đang mặc định sang Python 3.14, hãy tạo virtual environment bằng 3.13 rồi cài dependencies trong môi trường đó.

```bash

py -3.13 -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
```

Mở `http://localhost:8000`, kéo thả 1 file video bất kỳ (mp4/avi/mov) →
bấm "Phân tích video". Vì chưa có trọng số thật, hệ thống tự chuyển sang
DEMO MODE (banner màu cam sẽ hiện rõ) và sinh contour giả lập hợp lý về hình
học để bạn kiểm tra UI/luồng dữ liệu.

## 2. Gắn model thật từ notebook

1. Trong notebook, sau khi train xong, bạn đã có file:
   `Weights/LV_Cavity_Volume_Trace_best.weights.h5`
2. Copy file đó vào `backend/weights/LV_Cavity_Volume_Trace_best.weights.h5`
   (hoặc set biến môi trường `LV_TRACE_WEIGHTS=/đường/dẫn/khác.h5`).
3. Cài thêm TensorFlow (bỏ comment 2 dòng cuối trong `requirements.txt`):
   ```bash
   pip install tensorflow keras
   ```
4. Khởi động lại server. Badge góc phải sẽ chuyển thành **LIVE — model đã nạp**.

> Muốn dùng model Advanced (EfficientNetB3+FPN, Phần 12 notebook) thay vì
> Baseline: sửa `build_model()` trong `model_pipeline.py` để dựng đúng kiến
> trúc `build_advanced_model()` + load file `.keras` tương ứng.

## 3. Vì sao ED/ES được xác định khác với notebook?

Trong notebook, ED/ES lấy từ nhãn có sẵn (`VolumeTracings.csv`). Nhưng khi
người dùng upload một video **mới, chưa có nhãn**, hệ thống phải tự tìm:
pipeline quét tối đa 48 khung trải đều trong video, dự đoán keypoints cho mỗi
khung, tính thể tích, rồi lấy **khung thể tích lớn nhất = ED**, **nhỏ nhất =
ES**. Đây cũng là cách các sản phẩm thương mại (Us2.ai, Caption Health
EchoMD AutoEF, LVivo Seamless) xử lý khi chạy trên toàn bộ clip thay vì
frame đã gán nhãn sẵn — chọn tự động khung/nhịp tim đại diện thay vì bắt
người dùng chỉ tay.

## 4. Tham khảo thiết kế từ các hệ thống thật

Vài mẫu hình UI đáng tham khảo khi tinh chỉnh giao diện (không sao chép, chỉ
lấy ý tưởng bố cục):
- **Us2.ai** — báo cáo "zero-click", contour AI có thể chỉnh tay lại, mọi số
  đo đều theo format hướng dẫn lâm sàng và có thể truy vết nguồn gốc.
- **Caption Health EchoMD AutoEF** — tự chấm điểm chất lượng clip trước khi
  chọn ra clip tốt nhất để tính EF, giảm thao tác thủ công.
- **GE Vivid / Philips IntelliSpace** — bảng điều khiển tối màu, số liệu lớn
  dạng mono, layout dạng "báo cáo" nhiều cột.

## 5. Prompt gợi ý để dùng với Stitch AI

Dán đoạn dưới đây vào Stitch AI nếu bạn muốn nó sinh thêm biến thể giao diện
hoặc màn hình con (vd: trang lịch sử ca bệnh, trang so sánh model):

```
Design a clinical web app called "LV·Trace" for automated left-ventricle
ejection-fraction analysis from echocardiography video. Style: dark clinical
monitor theme, near-black background (#0A0E11), cyan-teal accent (#3FE0C5)
for AI predictions, amber (#F5A623) for warnings/ES phase, mono font (IBM
Plex Mono) for all numeric readouts, Space Grotesk for headings. Main screen:
a drag-and-drop video upload zone, an "Analyze" button, and — after
analysis — a two-column result view showing the ED frame and ES frame side
by side with the AI-predicted ventricle contour overlaid in cyan, plus a
large EF% readout with a colored status badge (green=Normal, amber=Mild,
red=Abnormal) and a small line chart of chamber volume across the scanned
frames. Keep the tone clinical and precise, not playful — this is a
diagnostic-support tool demoed to an academic committee, not a consumer app.
```

## 5b. Changelog — 4-Model Ensemble + DIP Fusion + SSE Streaming

| Thay đổi | Chi tiết |
|---|---|
| Model registry 4 model | `Base(10%) / Phase3(15%) / Advanced(30%) / SuperSOTA(45%)` — đặt file vào `backend/weights/`. SuperSOTA chưa có file → tự động dùng dự đoán mô phỏng (`is_mock=True`), không cần sửa code khi có file thật |
| 2 lỗi tương thích Keras đã vá | (1) model Advanced chứa Lambda layer không tự suy ra output_shape ở Keras 3.15 → dựng lại kiến trúc bằng code + `load_weights()` thay vì `load_model()`. (2) file `.h5` weights-only bị route nhầm sang legacy loader do đuôi file → tự copy tạm sang `.weights.h5` trước khi nạp |
| DIP pipeline 7 bước | `alpha_trimmed_filter → butterworth_lowpass → histogram_stretching → CLAHE → morphological_enhancement → unsharp_masking → adaptive_gamma_correction`, dùng chung cho cả 4 model (không tính riêng từng model) |
| Adaptive Late Fusion 2 tầng | (1) mỗi model tự hoà `0.7*raw + 0.3*dip`; (2) hoà giữa 4 model theo trọng số hiệu năng (không theo số tham số) |
| Sanity clamp EF | EF âm (ES>ED, dự đoán không nhất quán) được kẹp về 0% + gắn cờ `is_consistent=False` thay vì hiển thị số âm vô nghĩa |
| SSE streaming | Endpoint `GET /api/analyze-patient-stream?patient_id=...` bắn tiến độ B1→B5 + từng model trong B2/B4 theo thời gian thực; frontend dùng `EventSource` để cập nhật progress bar trực tiếp |
| Bảng so sánh 4 model | UI hiện bảng: mỗi model 1 dòng (EF gốc/EF sau DIP/EF cuối/Δ/phân loại) + 1 dòng Consensus nổi bật |

## 6. Changelog & Setup Instructions — Dataset Viewer + Light Theme

### Những gì đã thay đổi

| # | Thay đổi | File | Trạng thái |
|---|---|---|---|
| 1 | Bỏ hoàn toàn khu vực "Kéo thả upload video" | `frontend/index.html` | Đã xoá |
| 2 | Thêm dropdown "Chọn Patient ID" với danh sách ca mẫu (`0X100009310A3BD7FC`, `0X1002E8FBACD08477`, `0X1005D03EED19C65B`) | `frontend/index.html` + `backend/main.py` | Đã thêm |
| 3 | Chọn Patient ID → tự động nạp video tương ứng lên `<video>` preview | `frontend/index.html` (JS) | Đã nối |
| 4 | Nút "Chạy phân tích (Diagnose)" giờ gọi `/api/analyze-patient` (JSON `{patient_id}`) thay vì `/api/analyze` (multipart upload) | `backend/main.py`, `frontend/index.html` | Đã đổi |
| 5 | Endpoint mới `GET /api/patients` — trả danh sách ca mẫu + trạng thái `available` (đã có file hay chưa) | `backend/main.py` | Mới |
| 6 | Endpoint mới `POST /api/analyze-patient` — chạy pipeline trên file mẫu khớp `patient_id` trong `backend/samples/` | `backend/main.py` | Mới |
| 7 | Serve tĩnh thư mục `backend/samples/` qua route `/samples/*` để `<video>` phát trực tiếp | `backend/main.py` | Mới |
| 8 | Toàn bộ Dark Theme (nền đen, cyan/amber) → Light Theme (nền trắng/xám nhạt, xanh dương `#0056D2` + xanh ngọc `#0CA678`) | `frontend/index.html` (CSS) | Đã đổi |
| 9 | Đồng bộ màu biểu đồ thể tích (`drawVolChart`) theo bảng màu mới | `frontend/index.html` (JS) | Đã đổi |
| 10 | Endpoint cũ `/api/analyze` (multipart upload) **vẫn giữ nguyên** trong backend để không phá API hiện có — chỉ không còn được gọi từ UI Dataset Viewer nữa | `backend/main.py` | Giữ lại, không dùng ở UI |

### Cách thiết lập ca bệnh mẫu

1. Tạo thư mục (nếu chưa có, server tự tạo khi khởi động):
   ```bash
   mkdir -p backend/samples
   ```
2. Đặt file video vào đúng tên khớp Patient ID, đuôi `.avi` hoặc `.mp4` đều được:
   ```
   backend/samples/0X100009310A3BD7FC.mp4
   backend/samples/0X1002E8FBACD08477.avi
   backend/samples/0X1005D03EED19C65B.mp4
   ```
3. Khởi động lại server. Dropdown sẽ tự nhận diện: ca nào có file sẽ chọn được, ca nào chưa có file sẽ hiện mờ (disabled) kèm ghi chú "(chưa có file mẫu)".
4. Muốn thêm/đổi danh sách Patient ID: sửa mảng `DEMO_PATIENT_IDS` trong `backend/main.py`.

### Lưu ý khi đưa cho người khác chạy

`backend/samples/` bị ignore khỏi git (nên thêm vào `.gitignore` nếu dùng git) vì file video echocardiography thường khá nặng và có thể ràng buộc quyền riêng tư dữ liệu bệnh nhân — mỗi máy chạy demo cần tự copy video mẫu vào thư mục này.

## 7. Hướng phát triển tiếp

- **Real-time check**: dùng WebRTC/`getUserMedia` để lấy stream từ máy siêu
  âm cắm qua capture card, chạy inference theo batch nhỏ mỗi ~1 giây — nút
  "Real-time check" trong UI hiện đã có sẵn vị trí, chỉ cần nối logic.
- **Áp DIP pipeline (Phần 10 notebook)** trước khi predict nếu ảnh chất
  lượng thấp — có thể thêm bước `apply_full_pipeline()` ngay trong
  `analyze_video()` trước khi gọi `predict_keypoints`.
- **So sánh 3 model cùng lúc** trên cùng 1 video upload — chạy `analyze_video`
  với 3 model khác nhau và hiển thị cạnh nhau (tái dùng bố cục ở bản mockup
  trước).
