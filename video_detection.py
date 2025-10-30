# # # video_detection.py Phat hien deepfake qua webcam

# import cv2
# import argparse
# import time
# from deepfake_detection import DeepfakeDetector

# def main(args):
#     """
#     Hàm chính để chạy chương trình phát hiện deepfake từ video.
#     """
#     # 1. Khởi tạo đối tượng DeepfakeDetector
#     # SỬA LỖI: Bỏ `weights_path` vì class không còn cần nó nữa
#     detector = DeepfakeDetector(device=args.device)

#     # 2. Xác định nguồn video đầu vào
#     try:
#         source = int(args.source)
#     except ValueError:
#         source = args.source
    
#     video_capture = cv2.VideoCapture(source)
#     if not video_capture.isOpened():
#         print(f"[!] Lỗi: Không thể mở nguồn video '{source}'. Vui lòng kiểm tra lại.")
#         return

#     # 3. Khởi tạo các biến để tính FPS
#     frame_count = 0
#     start_time = time.time()
#     fps_text = "FPS: N/A"

#     # 4. Bắt đầu vòng lặp xử lý video
#     while True:
#         result, video_frame = video_capture.read()
#         if not result:
#             break

#         frame_count += 1
#         processed_frame = detector.predict(video_frame)

#         # 6. Tính toán và hiển thị FPS
#         elapsed_time = time.time() - start_time
#         if elapsed_time > 1.0:
#             fps = frame_count / elapsed_time
#             fps_text = f"FPS: {fps:.2f}"
#             frame_count = 0
#             start_time = time.time()
        
#         cv2.putText(processed_frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
#         cv2.imshow("Deepfake Detection (Nhan 'q' de thoat)", processed_frame)

#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break

#     video_capture.release()
#     cv2.destroyAllWindows()
#     print("[*] Chuong trinh da ket thuc.")

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Real-time Deepfake Detection")
#     parser.add_argument(
#         "--source", 
#         type=str, 
#         default="0", 
#         help="Nguon video dau vao. '0' cho webcam mac dinh, hoac duong dan den file video."
#     )
    
#     # SỬA LỖI: Bỏ đối số dòng lệnh --weights-path không còn cần thiết
#     # parser.add_argument(
#     #     "--weights-path", 
#     #     type=str, 
#     #     default="weights/resnetinceptionv1_epoch_32.pth", 
#     #     help="Duong dan den file trong so cua mo hinh."
#     # )

#     parser.add_argument(
#         "--device", 
#         type=str, 
#         default="auto", 
#         choices=["auto", "cpu", "cuda"], 
#         help="Thiet bi de chay mo hinh."
#     )
    
#     args = parser.parse_args()
#     main(args)






#video_detection.py Phat hien deepfake tren man hinh

# import cv2
# import argparse
# import time
# import numpy as np
# import mss 
# from deepfake_detection import DeepfakeDetector

# def main(args):
#     """
#     Hàm chính để chạy chương trình phát hiện deepfake từ màn hình.
#     """
#     detector = DeepfakeDetector(device=args.device)

#     # --- PHẦN NÂNG CẤP BẮT ĐẦU ---

#     # Vùng màn hình cần chụp (top, left, width, height)
#     # Đây là ví dụ chụp một vùng 800x600 ở góc trên bên trái màn hình.
#     # CHÚNG TA SẼ TÙY CHỈNH PHẦN NÀY SAU.
#     bounding_box = {'top': 0, 'left': 0, 'width': 800, 'height': 600}
#     # Khởi tạo đối tượng mss
#     sct = mss.mss()

#     print("[*] Bắt đầu chụp màn hình. Nhấn 'q' trên cửa sổ hiển thị để thoát.")

#     # --- PHẦN NÂNG CẤP KẾT THÚC ---

#     frame_count = 0
#     start_time = time.time()
#     fps_text = "FPS: N/A"

#     while True:
#         # --- THAY THẾ LOGIC WEBCAM BẰNG LOGIC CHỤP MÀN HÌNH ---
        
#         # Chụp ảnh màn hình tại vùng đã định nghĩa
#         sct_img = sct.grab(bounding_box)
        
#         # Chuyển đổi ảnh từ định dạng của mss sang NumPy array mà OpenCV hiểu được
#         # mss trả về ảnh BGRA, chúng ta cần chuyển nó thành BGR
#         video_frame = np.array(sct_img)
#         video_frame = cv2.cvtColor(video_frame, cv2.COLOR_BGRA2BGR)

#         # --- KẾT THÚC PHẦN THAY THẾ ---

#         frame_count += 1
#         processed_frame = detector.predict(video_frame)

#         elapsed_time = time.time() - start_time
#         if elapsed_time > 1.0:
#             fps = frame_count / elapsed_time
#             fps_text = f"FPS: {fps:.2f}"
#             frame_count = 0
#             start_time = time.time()
        
#         cv2.putText(processed_frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
#         cv2.imshow("Deepfake Detection Screen (Nhan 'q' de thoat)", processed_frame)

#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break

#     cv2.destroyAllWindows()
#     print("[*] Chuong trinh da ket thuc.")

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Real-time Deepfake Detection from Screen")
#     parser.add_argument(
#         "--device", 
#         type=str, 
#         default="auto", 
#         choices=["auto", "cpu", "cuda"], 
#         help="Thiet bi de chay mo hinh."
#     )
#     # Chúng ta sẽ thêm các đối số để tùy chỉnh vùng màn hình sau khi đã xác định được
    
#     args = parser.parse_args()
#     main(args)























import argparse
import sys
import time
import platform
import ctypes

import cv2
import numpy as np
import mss

# Lấy danh sách/thuộc tính cửa sổ
try:
    import pygetwindow as gw
except ImportError:
    gw = None

# Dùng pywin32 cho một số tiện ích RECT/HWND (không dùng PrintWindow ở đây)
import win32gui
import win32con
import win32ui

# Gọi Win32 API trực tiếp qua ctypes (PrintWindow, ClientToScreen, v.v.)
user32 = ctypes.windll.user32
gdi32  = ctypes.windll.gdi32

# Bật DPI-aware để toạ độ chuẩn pixel
def _set_dpi_aware_windows():
    if platform.system() == "Windows":
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass

# ===== Deepfake Detector của bạn =====
from deepfake_detection import DeepfakeDetector


def get_hwnd_by_title_substr(substr: str):
    """Tìm HWND cửa sổ có tiêu đề chứa chuỗi con 'substr' (ưu tiên active)."""
    if gw is None:
        raise RuntimeError("Thiếu pygetwindow. Cài: pip install pygetwindow")
    wins = gw.getWindowsWithTitle(substr)
    wins = [w for w in wins if w and getattr(w, "width", 0) > 0 and getattr(w, "height", 0) > 0]
    if not wins:
        all_titles = [w.title for w in gw.getAllWindows() if getattr(w, "title", None)]
        raise RuntimeError(
            f"Không tìm thấy cửa sổ chứa: \"{substr}\".\n"
            f"Các cửa sổ đang có: {all_titles[:20]}{'...' if len(all_titles)>20 else ''}"
        )
    try:
        wins.sort(key=lambda w: (not getattr(w, "isActive", False), w.title))
    except Exception:
        pass
    hwnd = getattr(wins[0], "_hWnd", None)
    if not hwnd:
        raise RuntimeError("Không lấy được HWND của cửa sổ.")
    return hwnd


def bring_to_front(hwnd):
    try:
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        win32gui.SetForegroundWindow(hwnd)
    except Exception:
        pass


def get_rect(hwnd, include_frame: bool, inset: int):
    """
    Lấy toạ độ vùng cần chụp theo pixel màn hình:
      - include_frame=True: full window (viền + tiêu đề)
      - include_frame=False: chỉ vùng client
    """
    if include_frame:
        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    else:
        # client rect -> screen coords
        cl = win32gui.GetClientRect(hwnd)  # (0,0,w,h)
        pt = win32gui.ClientToScreen(hwnd, (0, 0))
        left, top = pt[0], pt[1]
        right = left + cl[2]
        bottom = top + cl[3]

    # inset (cắt viền/tiêu đề nếu muốn)
    left += inset
    top += inset
    right -= inset
    bottom -= inset

    w = max(1, right - left)
    h = max(1, bottom - top)
    return {"left": left, "top": top, "width": w, "height": h}


def grab_printwindow_ctypes(hwnd, include_frame: bool, inset: int):
    """
    Chụp ảnh chính xác CỬA SỔ bằng PrintWindow (ctypes) -> numpy BGR.
    Không bị dính app khác dù che lên. Trả None nếu thất bại.
    """
    # Lấy kích thước mong muốn
    rc = get_rect(hwnd, include_frame, inset)
    w, h = rc["width"], rc["height"]

    # Lấy DC của cửa sổ
    hwnd_dc = win32gui.GetWindowDC(hwnd)
    mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
    save_dc = mfc_dc.CreateCompatibleDC()

    # Bitmap đích
    save_bitmap = win32ui.CreateBitmap()
    save_bitmap.CreateCompatibleBitmap(mfc_dc, w, h)
    save_dc.SelectObject(save_bitmap)

    # Gọi PrintWindow qua ctypes (tránh phụ thuộc win32gui.PrintWindow)
    PW_RENDERFULLCONTENT = 0x00000002
    result = user32.PrintWindow(ctypes.wintypes.HWND(hwnd),
                                save_dc.GetSafeHdc(),
                                ctypes.wintypes.UINT(PW_RENDERFULLCONTENT))

    # Lấy dữ liệu bitmap
    try:
        signed_bytes = save_bitmap.GetBitmapBits(True)
        img = np.frombuffer(signed_bytes, dtype=np.uint8)
        img.shape = (h, w, 4)  # BGRA
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    finally:
        # cleanup GDI
        win32gui.DeleteObject(save_bitmap.GetHandle())
        save_dc.DeleteDC()
        mfc_dc.DeleteDC()
        win32gui.ReleaseDC(hwnd, hwnd_dc)

    if result != 1:
        return None
    return img


def main(args):
    _set_dpi_aware_windows()

    if not args.window:
        print('[!] Cần truyền --window "Zalo" (hoặc chuỗi tiêu đề app khác).')
        return

    # Tạo detector
    detector = DeepfakeDetector(device=args.device)

    # Tìm cửa sổ Zalo (hoặc app khác)
    hwnd = get_hwnd_by_title_substr(args.window)
    if args.bring_front:
        bring_to_front(hwnd)

    # MSS (fallback nếu PrintWindow lỗi)
    sct = mss.mss()

    print("[*] Bắt đầu. Nhấn 'q' trong preview để thoát (hoặc Ctrl+C trong terminal).")
    print(f'    Ứng dụng mục tiêu: "{args.window}" (ưu tiên: PrintWindow)')

    frame_count = 0
    t0 = time.time()
    fps_text = "FPS: N/A"

    while True:
        # 1) Thử PrintWindow để lấy đúng CỬA SỔ
        frame = grab_printwindow_ctypes(hwnd, args.include_frame, args.inset)

        # 2) Nếu thất bại, fallback sang MSS cắt bbox cửa sổ
        if frame is None and args.fallback_region:
            rc = get_rect(hwnd, args.include_frame, args.inset)
            bbox = {"left": rc["left"], "top": rc["top"], "width": rc["width"], "height": rc["height"]}
            sct_img = sct.grab(bbox)
            frame = cv2.cvtColor(np.array(sct_img), cv2.COLOR_BGRA2BGR)

        if frame is None:
            print("\n[!] PrintWindow thất bại và không bật --fallback-region. Thoát.")
            break

        frame_count += 1
        processed = detector.predict(frame)

        # FPS
        dt = time.time() - t0
        if dt > 1.0:
            fps = frame_count / dt
            fps_text = f"FPS: {fps:.2f}"
            frame_count = 0
            t0 = time.time()

        # Hiển thị duy nhất 1 preview, nội dung CHỈ của Zalo
        cv2.putText(processed, fps_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if not args.no_preview:
            cv2.imshow("Deepfake Detection (Chi lay dung cua so Zalo)", processed)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            print(fps_text, end="\r", flush=True)

    if not args.no_preview:
        cv2.destroyAllWindows()
    print("\n[*] Ket thuc.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Chỉ lấy đúng cửa sổ ứng dụng (vd: Zalo) và chạy Deepfake detect."
    )
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cpu", "cuda"])
    parser.add_argument("--window", type=str, required=True,
                        help='Chuỗi con tiêu đề cửa sổ (vd: "Zalo", "Visual Studio").')
    parser.add_argument("--include-frame", action="store_true",
                        help="Chụp cả viền + thanh tiêu đề; mặc định chỉ client.")
    parser.add_argument("--inset", type=int, default=0,
                        help="Cắt bớt viền/tiêu đề theo pixel (0..32).")
    parser.add_argument("--bring-front", action="store_true",
                        help="Đưa cửa sổ lên trước khi chụp.")
    parser.add_argument("--fallback-region", action="store_true",
                        help="Nếu PrintWindow lỗi, fallback dùng MSS theo bbox cửa sổ.")
    parser.add_argument("--no-preview", action="store_true",
                        help="Không mở preview; xem FPS trong terminal.")

    args = parser.parse_args()
    main(args)
