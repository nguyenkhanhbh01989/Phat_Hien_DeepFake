# # video_detection.py Phat hien deepfake qua webcam

import cv2
import argparse
import time
from deepfake_detection import DeepfakeDetector

def main(args):
    """
    Hàm chính để chạy chương trình phát hiện deepfake từ video.
    """
    # 1. Khởi tạo đối tượng DeepfakeDetector
    # SỬA LỖI: Bỏ `weights_path` vì class không còn cần nó nữa
    detector = DeepfakeDetector(device=args.device)

    # 2. Xác định nguồn video đầu vào
    try:
        source = int(args.source)
    except ValueError:
        source = args.source
    
    video_capture = cv2.VideoCapture(source)
    if not video_capture.isOpened():
        print(f"[!] Lỗi: Không thể mở nguồn video '{source}'. Vui lòng kiểm tra lại.")
        return

    # 3. Khởi tạo các biến để tính FPS
    frame_count = 0
    start_time = time.time()
    fps_text = "FPS: N/A"

    # 4. Bắt đầu vòng lặp xử lý video
    while True:
        result, video_frame = video_capture.read()
        if not result:
            break

        frame_count += 1
        processed_frame = detector.predict(video_frame)

        # 6. Tính toán và hiển thị FPS
        elapsed_time = time.time() - start_time
        if elapsed_time > 1.0:
            fps = frame_count / elapsed_time
            fps_text = f"FPS: {fps:.2f}"
            frame_count = 0
            start_time = time.time()
        
        cv2.putText(processed_frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow("Deepfake Detection (Nhan 'q' de thoat)", processed_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video_capture.release()
    cv2.destroyAllWindows()
    print("[*] Chuong trinh da ket thuc.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time Deepfake Detection")
    parser.add_argument(
        "--source", 
        type=str, 
        default="0", 
        help="Nguon video dau vao. '0' cho webcam mac dinh, hoac duong dan den file video."
    )
    
    # SỬA LỖI: Bỏ đối số dòng lệnh --weights-path không còn cần thiết
    # parser.add_argument(
    #     "--weights-path", 
    #     type=str, 
    #     default="weights/resnetinceptionv1_epoch_32.pth", 
    #     help="Duong dan den file trong so cua mo hinh."
    # )

    parser.add_argument(
        "--device", 
        type=str, 
        default="auto", 
        choices=["auto", "cpu", "cuda"], 
        help="Thiet bi de chay mo hinh."
    )
    
    args = parser.parse_args()
    main(args)
