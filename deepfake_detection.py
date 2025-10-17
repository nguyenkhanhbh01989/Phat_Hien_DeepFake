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
    Class để đóng gói tất cả các thành phần cần thiết cho việc phát hiện deepfake.
    """
    def __init__(self, weights_path="weights/xception_faceforensics.pth", device="auto"):
        """
        Khởi tạo detector.

        Args:
            weights_path (str): Đường dẫn tới file trọng số của mô hình XceptionNet.
            device (str): Thiết bị để chạy mô hình ('auto', 'cpu', 'cuda').
        """
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        print(f"[*] Sử dụng thiết bị: {self.device.upper()}")

        self.mtcnn = MTCNN(
            keep_all=True,
            post_process=True, # Tự động chuẩn hóa tensor về khoảng [-1, 1]
            min_face_size=20,
            device=self.device
        ).eval()

        self.model = self._load_model(weights_path)
        self.model.to(self.device).eval()
        
        self.pre_process = Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

        self.prediction_buffer = deque(maxlen=15)

    def _load_model(self, weights_path):
        """Tải mô hình XceptionNet và thay thế lớp phân loại cuối cùng."""
        # Sử dụng legacy_xception để khớp với trọng số được cung cấp
        model = timm.create_model('legacy_xception', pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, 1)

        try:
            state_dict = torch.load(weights_path, map_location=torch.device('cpu'))
            model.load_state_dict(state_dict['model'])
            print(f"[*] Tải trọng số mô hình từ '{weights_path}' thành công.")
        except Exception as e:
            print(f"[!] Lỗi khi tải trọng số: {e}")
            print("[!] Chạy với mô hình chưa được huấn luyện. Kết quả sẽ không chính xác.")
        
        return model

    def predict(self, frame):
        """
        Thực hiện phát hiện deepfake trên một khung hình.
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Bước 1: Chỉ phát hiện tọa độ các khuôn mặt
        boxes, _ = self.mtcnn.detect(frame_rgb)

        # Chỉ xử lý nếu phát hiện có khuôn mặt
        if boxes is not None:
            # Bước 2: Trích xuất các tensor khuôn mặt đã được tiền xử lý
            # mtcnn(frame_rgb) sẽ trả về một list các tensor khuôn mặt
            face_tensors = self.mtcnn(frame_rgb)

            if face_tensors is not None:
                # Lặp qua từng khuôn mặt và tọa độ tương ứng
                for i, face_tensor in enumerate(face_tensors):
                    box = boxes[i]
                    
                    # Thêm chiều batch và chuyển lên device
                    input_tensor = face_tensor.unsqueeze(0).to(self.device)

                    # Chuẩn hóa tensor. MTCNN trả về tensor trong khoảng [-1, 1].
                    # Chúng ta cần chuẩn hóa nó về cùng khoảng giá trị mà mô hình XceptionNet mong đợi.
                    input_tensor = self.pre_process(input_tensor)

                    with torch.no_grad():
                        output = torch.sigmoid(self.model(input_tensor)).item()

                    self.prediction_buffer.append(output)
                    smoothed_output = np.mean(self.prediction_buffer)

                    frame = self._draw_result(frame, box, smoothed_output)
                
        return frame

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