# video_detection.py

import cv2
import argparse
import time
from deepfake_detection import DeepfakeDetector

def main(args):
    """
    Hàm chính để chạy chương trình phát hiện deepfake từ video.
    """
    # 1. Khởi tạo đối tượng DeepfakeDetector
    # Tất cả các model sẽ được tải lên một lần duy nhất ở đây.
    detector = DeepfakeDetector(weights_path=args.weights_path, device=args.device)

    # 2. Xác định nguồn video đầu vào
    # Nếu source là số, nó là chỉ số của webcam. Nếu là chuỗi, nó là đường dẫn file.
    try:
        source = int(args.source)
    except ValueError:
        source = args.source
    
    video_capture = cv2.VideoCapture(source)
    if not video_capture.isOpened():
        print(f"[!] Lỗi: Không thể mở nguồn video '{source}'. Vui lòng kiểm tra lại.")
        return

    # 3. Khởi tạo các biến để tính FPS (Frames Per Second)
    frame_count = 0
    start_time = time.time()
    fps_text = "FPS: N/A"

    # 4. Bắt đầu vòng lặp xử lý video
    while True:
        # Đọc một khung hình từ video
        result, video_frame = video_capture.read()
        
        # Nếu đọc thất bại (hết video hoặc lỗi), thoát vòng lặp
        if not result:
            break

        # Tăng bộ đếm khung hình
        frame_count += 1
        
        # 5. Gọi phương thức predict từ detector
        # Đây là nơi toàn bộ quá trình xử lý diễn ra
        processed_frame = detector.predict(video_frame)

        # 6. Tính toán và hiển thị FPS
        elapsed_time = time.time() - start_time
        if elapsed_time > 1.0: # Cập nhật FPS mỗi giây
            fps = frame_count / elapsed_time
            fps_text = f"FPS: {fps:.2f}"
            frame_count = 0
            start_time = time.time()
        
        # Vẽ FPS lên khung hình đã xử lý
        cv2.putText(processed_frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # 7. Hiển thị khung hình kết quả
        cv2.imshow("Deepfake Detection (Nhan 'q' de thoat)", processed_frame)

        # Thoát nếu người dùng nhấn phím 'q'
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Dọn dẹp sau khi kết thúc
    video_capture.release()
    cv2.destroyAllWindows()
    print("[*] Chuong trinh da ket thuc.")

if __name__ == "__main__":
    # Sử dụng argparse để tạo các đối số dòng lệnh linh hoạt
    parser = argparse.ArgumentParser(description="Real-time Deepfake Detection")
    parser.add_argument(
        "--source", 
        type=str, 
        default="0", 
        help="Nguon video dau vao. '0' cho webcam mac dinh, hoac duong dan den file video."
    )
    parser.add_argument(
        "--weights-path", 
        type=str, 
        default="weights/xception_faceforensics.pth", 
        help="Duong dan den file trong so cua mo hinh."
    )
    parser.add_argument(
        "--device", 
        type=str, 
        default="auto", 
        choices=["auto", "cpu", "cuda"], 
        help="Thiet bi de chay mo hinh."
    )
    
    args = parser.parse_args()
    main(args)