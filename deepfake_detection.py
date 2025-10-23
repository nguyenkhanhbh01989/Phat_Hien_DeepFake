# deepfake_detection.py

import torch
import torch.nn as nn
from facenet_pytorch import MTCNN
from torchvision.transforms import Normalize
import numpy as np
import cv2
import timm
from collections import deque

class DeepfakeDetector:
    """
    Phiên bản cuối cùng: Sử dụng một mô hình đáng tin cậy (EfficientNet)
    với trọng số tương thích 100% (từ ImageNet).
    """
    def __init__(self, device="auto"):
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        print(f"[*] Sử dụng thiết bị: {self.device.upper()}")

        # 1. MTCNN để phát hiện khuôn mặt
        self.mtcnn = MTCNN(
            keep_all=True, post_process=False, min_face_size=40, device=self.device
        ).eval()

        # 2. Tải mô hình EfficientNet và trọng số từ ImageNet
        self.model = self._load_model()
        self.model.to(self.device).eval()
        
        # 3. Các thông số cần thiết
        self.prediction_buffer = deque(maxlen=15)
        # Kích thước ảnh đầu vào chuẩn cho EfficientNet-B0
        self.image_size = 224 
        # Chuẩn hóa theo ImageNet stats
        self.pre_process = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def _load_model(self):
        """
        Tải mô hình EfficientNet-B0 đã được huấn luyện trước trên ImageNet.
        Đây là cách đảm bảo mô hình và trọng số khớp nhau 100%.
        """
        try:
            # pretrained=True sẽ tự động tải trọng số tương thích
            model = timm.create_model('tf_efficientnet_b0_ns', pretrained=True)
            
            # Thay thế lớp phân loại cuối cùng để phù hợp với bài toán deepfake
            # Lớp cuối của EfficientNet có tên là 'classifier'
            n_features = model.classifier.in_features
            model.classifier = nn.Linear(n_features, 1)

            print("[*] Tải mô hình EfficientNet-B0 và trọng số ImageNet thành công.")
            return model
        except Exception as e:
            print(f"[!] Lỗi nghiêm trọng khi tải mô hình từ timm: {e}")
            # Nếu bước này thất bại, không có gì để tiếp tục
            exit()

    def predict(self, frame):
        """
        Thực hiện phát hiện deepfake trên một khung hình.
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        boxes, _ = self.mtcnn.detect(frame_rgb)

        if boxes is not None:
            for box in boxes:
                face = self._extract_face(frame_rgb, box)
                
                if face is None:
                    continue

                input_tensor = face.unsqueeze(0).to(self.device)

                with torch.no_grad():
                    output = torch.sigmoid(self.model(input_tensor)).item()

                self.prediction_buffer.append(output)
                smoothed_output = np.mean(self.prediction_buffer)

                frame = self._draw_result(frame, box, smoothed_output)
                
        return frame

    def _extract_face(self, image, box):
        """Trích xuất, resize và chuẩn hóa tensor khuôn mặt."""
        x1, y1, x2, y2 = [int(p) for p in box]
        face_img = image[y1:y2, x1:x2]

        if face_img.size == 0:
            return None
        
        # Resize về kích thước chuẩn của EfficientNet
        resized_face = cv2.resize(face_img, (self.image_size, self.image_size))
        
        # Chuyển thành tensor, chuẩn hóa về [0, 1] và áp dụng Normalize
        face_tensor = torch.from_numpy(resized_face).permute(2, 0, 1).float() / 255.0
        face_tensor = self.pre_process(face_tensor)
        
        return face_tensor

    def _draw_result(self, frame, box, smoothed_output):
        """Vẽ bounding box và nhãn dự đoán lên khung hình."""
        x1, y1, x2, y2 = [int(p) for p in box]
        prediction = "FAKE" if smoothed_output < 0.5 else "REAL"
        confidence = (1 - smoothed_output) if prediction == "FAKE" else smoothed_output
        label = f"{prediction}: {confidence:.2%}"
        color = (0, 0, 255) if prediction == "FAKE" else (0, 255, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1 - 10), color, cv2.FILLED)
        cv2.putText(frame, label, (x1, y1 - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame