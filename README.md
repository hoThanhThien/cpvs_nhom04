# 🛡️ Violence Detection AI System

Hệ thống AI phát hiện bạo lực và vũ khí thời gian thực sử dụng Deep Learning và Computer Vision.

## 📋 Tính năng chính

- **Phát hiện bạo lực** trong video sử dụng ConvLSTM + EfficientNet backbone
- **Phát hiện vũ khí** sử dụng YOLOv8
- **Theo dõi đối tượng** (Object Tracking) với DeepSort
- **Phân tích Optical Flow** để nhận diện chuyển động hỗn loạn
- **Giao diện web** trực quan với Streamlit
- **Hỗ trợ nhiều nguồn video**: Webcam, Video file, RTSP stream

## 🏗️ Kiến trúc

```
Violence_Detection_Project/
├── app.py                 # Giao diện Streamlit chính
├── train_local.py         # Script training với đầy đủ tính năng
├── inference.py           # Script inference độc lập
├── evaluate.py            # Đánh giá model với metrics
├── export_model.py        # Export model sang ONNX/TorchScript
├── prepare_data.py        # Tiền xử lý dữ liệu
├── requirements.txt       # Dependencies
│
├── src/
│   ├── __init__.py
│   ├── model.py           # Model architecture (ViolenceDetectorModel)
│   ├── dataset.py         # Dataset classes với augmentation
│   └── processor.py       # Video/Image processing utilities
│
├── models/                # Trained models
│   ├── violence_model_final.pth
│   ├── yolov8n.pt
│   └── best.pt            # Weapon detection model
│
├── data/
│   ├── raw/               # Raw video data
│   └── processed/         # Preprocessed .npy files
│       ├── train/
│       └── val/
│
└── logs/                  # TensorBoard logs
```

## 🚀 Cài đặt

### 1. Clone repository

```bash
git clone https://github.com/your-repo/Violence_Detection_Project.git
cd Violence_Detection_Project
```

### 2. Tạo môi trường ảo

```bash
python -m venv venv
venv\Scripts\activate  # Windows
# hoặc: source venv/bin/activate  # Linux/Mac
```

### 3. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

### 4. Tải model pretrained (nếu có)

```bash
# YOLOv8 sẽ tự động download khi chạy lần đầu
# Weapon detection model cần download riêng
```

## 📊 Training

### Chuẩn bị dữ liệu

1. Đặt video vào `data/raw/RWF-2000/`
2. Chạy tiền xử lý:

```bash
python prepare_data.py
```

### Huấn luyện model

```bash
python train_local.py
```

**Cấu hình training** trong `train_local.py`:

```python
class Config:
    BACKBONE = 'efficientnet_b0'  # hoặc 'resnet18', 'mobilenet_v3'
    BATCH_SIZE = 2                # Tăng nếu có nhiều VRAM
    LR = 1e-4
    EPOCHS = 30
    USE_AUGMENTATION = True
    USE_AMP = True                # Mixed Precision Training
```

### Theo dõi training với TensorBoard

```bash
tensorboard --logdir logs
```

## 🎮 Sử dụng

### 1. Chạy giao diện web

```bash
streamlit run app.py
```

### 2. Inference với script

```bash
# Webcam
python inference.py --source webcam

# Video file
python inference.py --source video.mp4 --output output.mp4

# Với lite model cho máy yếu
python inference.py --source webcam --lite
```

### 3. Đánh giá model

```bash
python evaluate.py --model models/violence_model_final.pth --data data/processed/val
```

### 4. Export model

```bash
# Export ONNX
python export_model.py --model models/violence_model_final.pth --format onnx

# Export TorchScript
python export_model.py --model models/violence_model_final.pth --format torchscript
```

## 🧠 Model Architecture

### ViolenceDetectorModel

```
Input: [B, T, C, H, W] - Batch of video sequences (30 frames)
       ↓
Feature Extractor (EfficientNet-B0 pretrained)
       ↓
ConvLSTM (2 layers, 128 hidden channels)
       ↓
Spatial Attention
       ↓
Global Average Pooling
       ↓
Classifier (MLP with dropout)
       ↓
Output: Violence probability [0, 1]
```

### Detection Pipeline

1. **YOLO Detection**: Phát hiện người, điện thoại, vũ khí
2. **DeepSort Tracking**: Theo dõi từng người qua các frame
3. **Optical Flow**: Phân tích chuyển động
4. **Violence Model**: Dự đoán scene có bạo lực hay không
5. **Rule-based Logic**: Kết hợp thông tin để quyết định cuối cùng

## 📈 Metrics

Model được đánh giá với các metrics:

- **Accuracy**: Độ chính xác tổng thể
- **Precision**: Tỉ lệ dự đoán đúng trong các dự đoán positive
- **Recall**: Tỉ lệ phát hiện được các trường hợp positive
- **F1-Score**: Harmonic mean của Precision và Recall
- **AUC-ROC**: Area under ROC curve
- **Confusion Matrix**: Ma trận nhầm lẫn chi tiết

## ⚙️ Cấu hình nâng cao

### Thay đổi backbone

```python
# Trong train_local.py hoặc app.py
model = ViolenceDetectorModel(
    backbone='resnet18',      # Nhẹ hơn EfficientNet
    pretrained=True,
    hidden_dim=128,
    dropout=0.5,
    use_attention=True
)
```

### Sử dụng model nhẹ

```python
from src.model import ViolenceDetectorLite

model = ViolenceDetectorLite(hidden_dim=64, dropout=0.3)
```

### Custom Dataset

```python
from src.dataset import ViolenceDatasetAugmented

dataset = ViolenceDatasetAugmented(
    root_dir="data/processed/train",
    seq_len=30,
    img_size=224
)
```

## 🔧 Troubleshooting

### CUDA out of memory

- Giảm `BATCH_SIZE` xuống 1 hoặc 2
- Sử dụng `ViolenceDetectorLite` thay vì model đầy đủ
- Tắt `USE_ATTENTION`

### Video không load được

- Kiểm tra codec video (nên dùng H.264)
- Cài đặt FFmpeg

### Model không hội tụ

- Giảm learning rate
- Tăng số epoch
- Thử backbone khác
- Kiểm tra data augmentation

## 📝 License

MIT License

## 🤝 Contributing

Pull requests are welcome!


"# cpvs_nhom04" 
"# cpvs_nhom04" 
