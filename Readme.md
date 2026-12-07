# DermaInsight Smart IS

**Hệ thống Thông tin Quản lý & Tư vấn Chăm sóc Da Thông minh (B2B/B2C)** ứng dụng **Explainable Hybrid AI** (Thị giác máy tính kết hợp Chỉ số quang học giải phẫu vùng chữ T / chữ U) và **RAG (Retrieval-Augmented Generation)** để cá nhân hóa phác đồ điều trị, đối khớp tồn kho mỹ phẩm theo thời gian thực và theo dõi tiến triển làn da qua mã QR.

---

## 1. Tính năng nổi bật

* **Edge AI Kiểm soát chất lượng đầu vào (`SmartSkinCamera`):** Đo độ sáng khung hình theo thời gian thực (chuẩn `75 – 225/255`) kèm khung định vị oval giúp loại bỏ ảnh ngược sáng hoặc quá tối trước khi gửi về máy chủ.
* **Phân tích giải phẫu đa vùng & Explainable AI:** Tự động bóc tách độc lập **Vùng chữ T** (trán, mũi, cằm) và **Vùng chữ U** (hai bên má), xuất bản đồ nhiệt bóng nhờn (Oiliness Heatmap), biểu đồ Radar đối chiếu chỉ số quang học (độ bóng dầu, độ thô ráp, phản xạ sáng, kết cấu vi cấu trúc LBP Entropy) và giải thích định lượng bằng ngôn ngữ tự nhiên.
* **Mô hình Lai 2 Tầng (Two-Stage Hybrid Fusion):** Kết hợp mạng học sâu **MobileNetV3-Large** (tinh chỉnh trên dữ liệu da mặt) với **24 đặc trưng vật lý vùng T/U** qua bộ dung hợp xác suất, đi kèm cơ chế cảnh báo an toàn **Human-in-the-Loop** khi độ tin cậy dưới `75%`.
* **CRM Tự động & Lọc dị ứng cứng (RAG Inventory Matching):** Tự động nhận diện khách quen qua số điện thoại, nạp lại tiền sử kích ứng (cồn khô, hương liệu, BHA...), loại bỏ tuyệt đối các sản phẩm chứa thành phần gây dị ứng và truy xuất mỹ phẩm phù hợp đang còn tồn kho tại Spa kết hợp **Gemini API** để sinh chu trình Sáng/Tối.
* **Theo dõi tiến triển B2C qua mã QR (`/my-skin/[id]`):** Khách hàng quét mã QR tại quầy để xem hồ sơ cá nhân trên điện thoại, theo dõi biểu đồ biến thiên chỉ số dầu/ẩm qua từng lần khám và tải ảnh tái kiểm tra tại nhà.
* **Báo cáo Quản trị BI cho Chủ Spa (`/analytics`):** Thống kê tổng lượt soi da, cơ cấu phân bố loại da khách hàng và cảnh báo các mã SKU sắp hết hàng.

---

## 2. Kiến trúc & Công nghệ sử dụng

| Phân hệ | Công nghệ / Thư viện chính | Vai trò trong hệ thống |
| :--- | :--- | :--- |
| **AI Engine** | PyTorch (`MobileNetV3-Large`), OpenCV, Scikit-image, Scikit-learn, Joblib | Tiền xử lý ảnh, phân vùng T/U, trích xuất đặc trưng vật lý (HSV, LAB, LBP) và suy luận lai. |
| **Backend & RAG** | FastAPI, Uvicorn, SQLAlchemy, Pydantic, Google GenAI SDK (`gemini-2.5-flash`) | Cung cấp RESTful API, bộ lọc dị ứng cứng, truy xuất tương đồng TF-IDF và sinh phác đồ tư vấn. |
| **Database & Storage** | SQLite (`derma_local.db`), Local Static Storage (`local_storage/skin-scans/`) | Lưu trữ hồ sơ khách hàng, lịch sử quét da, danh mục SKU tồn kho và hình ảnh trực quan hóa. |
| **Frontend (B2B/B2C)** | Next.js (App Router), TypeScript, Tailwind CSS, Recharts, `qrcode.react`, Lucide | Giao diện quầy tư vấn POS, biểu đồ Radar/Line/Pie/Bar và trang theo dõi tiến triển qua mã QR. |

---

## 3. Cấu trúc thư mục dự án

```text
DermaInsight-SmartIS/
├── ai_engine/                         # Lõi Explainable Hybrid AI
│   ├── weights/                       # Lưu trọng số mô hình (.pt và .joblib)
│   ├── __init__.py
│   ├── white_balance.py               # Chuẩn hóa cân bằng trắng Gray World
│   ├── anatomical_segmenter.py        # Bóc tách vùng chữ T & chữ U + Vẽ Heatmap
│   ├── hybrid_extractor.py            # Trích xuất 24 đặc trưng vật lý + đặc trưng CNN
│   ├── train_hybrid.py                # Huấn luyện & tinh chỉnh mô hình lai 2 tầng
│   └── inference.py                   # Pipeline suy luận xuất JSON + ảnh trực quan
├── backend/                           # Máy chủ API, Cơ sở dữ liệu & Động cơ RAG
│   └── app/
│       ├── __init__.py
│       ├── database.py                # Định nghĩa bảng Customer, SkinScan, ProductSKU (SQLite)
│       ├── storage.py                 # Lưu trữ ảnh gốc, ảnh phân vùng ROI và Heatmap
│       ├── rag_engine.py              # Lọc dị ứng + Truy xuất SKU + Tư vấn Gemini RAG
│       ├── seed_skus.py               # Khởi tạo dữ liệu mỹ phẩm mẫu trong kho Spa
│       └── main.py                    # Toàn bộ RESTful API Endpoints
├── frontend/                          # Ứng dụng Web Next.js (B2B POS, BI & B2C QR)
│   ├── src/
│   │   ├── components/
│   │   │   ├── SmartSkinCamera.tsx    # Camera WebRTC kiểm tra độ sáng thời gian thực
│   │   │   ├── RadarZoneChart.tsx     # Biểu đồ Radar đối chiếu vùng chữ T và chữ U
│   │   │   └── SpaBiDashboard.tsx     # Bảng biểu đồ thống kê BI cho chủ Spa
│   │   └── app/
│   │       ├── page.tsx               # Tự động điều hướng sang quầy tư vấn (/counter)
│   │       ├── counter/page.tsx       # Màn hình tư vấn tại quầy B2B
│   │       ├── analytics/page.tsx     # Màn hình báo cáo quản trị BI
│   │       └── my-skin/[id]/page.tsx  # Trang theo dõi tiến triển qua mã QR cho khách
│   └── package.json
├── data/                              # (Tùy chọn) Bộ dữ liệu ảnh train / valid / test
├── local_storage/                     # Thư mục tự động sinh để lưu ảnh kết quả quét
└── derma_local.db                     # Tệp cơ sở dữ liệu SQLite tự động sinh
```

---

## 4. Hướng dẫn cài đặt & Khởi chạy

### Yêu cầu môi trường
* **Python:** Phiên bản `3.10` – `3.13`
* **Node.js:** Phiên bản `18.x` trở lên

### Bước 1: Cài đặt thư viện Python & Nạp dữ liệu kho mỹ phẩm mẫu
Mở Terminal tại thư mục gốc của dự án và chạy lần lượt:

```bash
pip install fastapi "uvicorn[standard]" python-multipart sqlalchemy pydantic opencv-python scikit-image scikit-learn lightgbm torch torchvision joblib numpy google-genai
python -m backend.app.seed_skus
```

### Bước 2: Huấn luyện mô hình AI (Tùy chọn nếu có sẵn thư mục `data/`)
Đặt bộ dữ liệu ảnh gồm 4 thư mục con (`combination`, `dry`, `normal`, `oily`) bên trong `data/train/`, `data/valid/` và `data/test/`, sau đó chạy:

```bash
python -m ai_engine.train_hybrid
```
*(Nếu bỏ qua bước này, hệ thống vẫn hoạt động bình thường bằng bộ suy luận chỉ số quang học vật lý dự phòng).*

### Bước 3: Khởi chạy Backend API (Terminal 1)
Khai báo khóa Gemini API (tùy chọn — nếu không khai báo, hệ thống tự dùng mẫu phác đồ chuẩn) và bật máy chủ FastAPI:

```powershell
# Trên Windows PowerShell:
$env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
uvicorn backend.app.main:app --reload --port 8000
```
* Kiểm tra tài liệu API tương tác (Swagger UI) tại: `http://127.0.0.1:8000/docs`

### Bước 4: Cài đặt & Khởi chạy Frontend Next.js (Terminal 2)
Mở một cửa sổ Terminal mới, di chuyển vào thư mục `frontend/` và chạy:

```bash
cd frontend
npm install
npm install recharts lucide-react qrcode.react
npm run dev
```

---

## 5. Danh sách API Endpoints chính

| Phương thức | Đường dẫn | Chức năng |
| :--- | :--- | :--- |
| `POST` | `/api/v1/scans/analyze` | Nhận ảnh khuôn mặt, phân tích vùng T/U, lưu ảnh Heatmap và trả về kết quả định lượng. |
| `POST` | `/api/v1/consultations/recommend` | Lưu/cập nhật hồ sơ khách, lọc dị ứng, đối khớp kho SKU và sinh phác đồ RAG + link QR. |
| `GET` | `/api/v1/customers/lookup` | Tra cứu nhanh khách hàng quen qua số điện thoại để tự động điền thông tin tại quầy. |
| `GET` | `/api/v1/customers/{customer_id}/history` | Truy xuất lịch sử các lần soi da của khách hàng để hiển thị trên trang quét mã QR. |
| `GET` | `/api/v1/analytics/spa/{spa_id}/dashboard` | Tổng hợp số lượt soi da, tỷ trọng nhóm da và danh sách sản phẩm sắp hết tồn kho. |

---

## 6. Luồng vận hành & Kiểm thử End-to-End

1. **Soi da tại quầy (`http://localhost:3000/counter`):** Chụp ảnh qua webcam khi khung oval chuyển xanh hoặc tải trực tiếp ảnh khuôn mặt từ máy tính để xem kết luận loại da, bản đồ nhiệt bóng nhờn và biểu đồ Radar.
2. **Tư vấn & Xuất mã QR:** Nhập số điện thoại khách hàng, tick chọn các thành phần cần tránh (nếu có) và bấm **Tạo Phác Đồ Chăm Sóc & Đối Khớp Kho Mỹ Phẩm**.
3. **Theo dõi tiến triển B2C (`http://localhost:3000/my-skin/<customer_id>`):** Bấm **Mở thử trang khách** ngay cạnh mã QR để xem biểu đồ diễn biến chỉ số da và tải ảnh cập nhật tiến triển tại nhà.
4. **Quản trị Spa (`http://localhost:3000/analytics`):** Theo dõi thống kê phân bố tệp khách hàng và cảnh báo tồn kho theo thời gian thực.