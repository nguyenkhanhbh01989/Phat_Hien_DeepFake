import argparse
import sys
import time
import platform
import ctypes
import threading
import subprocess
import signal
from ctypes import wintypes

import cv2
import numpy as np
import mss
import tkinter as tk
from tkinter import ttk, messagebox

# Lấy danh sách/thuộc tính cửa sổ
try:
    import pygetwindow as gw
except ImportError:
    gw = None

# Win32 (không dùng win32gui.PrintWindow để tránh lỗi thiếu symbol)
import win32gui
import win32con
import win32ui

# Gọi Win32 API trực tiếp qua ctypes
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
# Yêu cầu có deepfake_detection.py với class DeepfakeDetector
from deepfake_detection import DeepfakeDetector

# ------------------------ Window helpers ------------------------

def list_window_titles(filter_substr=None, limit=300):
    titles = []
    if gw is None:
        return titles
    try:
        for w in gw.getAllWindows():
            t = getattr(w, "title", "") or ""
            if not t:
                continue
            if filter_substr is None or filter_substr.lower() in t.lower():
                titles.append(t)
            if len(titles) >= limit:
                break
    except Exception:
        pass
    # unique + non-empty
    uniq, seen = [], set()
    for t in titles:
        if t and t not in seen:
            uniq.append(t); seen.add(t)
    return uniq

def get_hwnd_by_title_exact_or_substr(title_or_substr: str):
    if gw is None:
        raise RuntimeError("Thiếu pygetwindow. Cài: pip install pygetwindow")

    candidates = gw.getAllWindows()
    best = []

    # ưu tiên exact
    for w in candidates:
        t = getattr(w, "title", "") or ""
        if t.strip().lower() == title_or_substr.strip().lower():
            best.append(w)
    if not best:
        # rồi đến substring
        for w in candidates:
            t = getattr(w, "title", "") or ""
            if title_or_substr.lower() in t.lower():
                best.append(w)

    best = [w for w in best if w and getattr(w, "width", 0) > 0 and getattr(w, "height", 0) > 0]
    if not best:
        all_titles = [w.title for w in candidates if getattr(w, "title", None)]
        raise RuntimeError(
            f"Không tìm thấy cửa sổ chứa: \"{title_or_substr}\".\n"
            f"Các cửa sổ đang có: {all_titles[:20]}{'...' if len(all_titles)>20 else ''}"
        )

    try:
        best.sort(key=lambda w: (not getattr(w, "isActive", False), w.title))
    except Exception:
        pass

    hwnd = getattr(best[0], "_hWnd", None)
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
    if include_frame:
        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    else:
        cl = win32gui.GetClientRect(hwnd)  # (0,0,w,h)
        pt = win32gui.ClientToScreen(hwnd, (0, 0))
        left, top = pt[0], pt[1]
        right = left + cl[2]
        bottom = top + cl[3]

    left += inset; top += inset; right -= inset; bottom -= inset
    w = max(1, right - left); h = max(1, bottom - top)
    return {"left": left, "top": top, "width": w, "height": h}

def grab_printwindow_ctypes(hwnd, include_frame: bool, inset: int):
    rc = get_rect(hwnd, include_frame, inset)
    w, h = rc["width"], rc["height"]

    hwnd_dc = win32gui.GetWindowDC(hwnd)
    mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
    save_dc = mfc_dc.CreateCompatibleDC()

    save_bitmap = win32ui.CreateBitmap()
    save_bitmap.CreateCompatibleBitmap(mfc_dc, w, h)
    save_dc.SelectObject(save_bitmap)

    PW_RENDERFULLCONTENT = 0x00000002
    result = user32.PrintWindow(wintypes.HWND(hwnd),
                                save_dc.GetSafeHdc(),
                                wintypes.UINT(PW_RENDERFULLCONTENT))

    try:
        signed_bytes = save_bitmap.GetBitmapBits(True)
        img = np.frombuffer(signed_bytes, dtype=np.uint8)
        img.shape = (h, w, 4)  # BGRA
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    finally:
        win32gui.DeleteObject(save_bitmap.GetHandle())
        save_dc.DeleteDC()
        mfc_dc.DeleteDC()
        win32gui.ReleaseDC(hwnd, hwnd_dc)

    if result != 1:
        return None
    return img

# ------------------------ Capture worker (App Window) ------------------------

class CaptureWorker:
    def __init__(self, device="auto"):
        self.stop_event = threading.Event()
        self.thread = None
        self.device = device
        self.detector = None

    def start(self, window_title, method, bring_front, include_frame, inset,
              fallback_region, no_preview):
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(
            target=self._run,
            args=(window_title, method, bring_front, include_frame, inset, fallback_region, no_preview),
            daemon=True
        )
        self.thread.start()

    def stop(self):
        self.stop_event.set()

    def _run(self, window_title, method, bring_front, include_frame, inset, fallback_region, no_preview):
        _set_dpi_aware_windows()

        print("[*] Khởi tạo mô hình…")
        self.detector = DeepfakeDetector(device=self.device)

        try:
            hwnd = get_hwnd_by_title_exact_or_substr(window_title)
        except Exception as e:
            print(f"[!] Lỗi lấy cửa sổ: {e}")
            return

        if bring_front:
            bring_to_front(hwnd)

        sct = mss.mss()

        print("[*] Bắt đầu. Nhấn 'q' trong preview để thoát (hoặc bấm Dừng trong GUI).")
        print(f'    Ứng dụng: "{window_title}" | method: {method}')

        frame_count = 0
        t0 = time.time()
        fps_text = "FPS: N/A"

        while not self.stop_event.is_set():
            rc = get_rect(hwnd, include_frame, inset)

            frame = None
            if method == "printwindow":
                frame = grab_printwindow_ctypes(hwnd, include_frame, inset)

            if frame is None:
                if fallback_region:
                    bbox = {"left": rc["left"], "top": rc["top"], "width": rc["width"], "height": rc["height"]}
                    sct_img = sct.grab(bbox)
                    frame = cv2.cvtColor(np.array(sct_img), cv2.COLOR_BGRA2BGR)
                else:
                    print("\n[!] PrintWindow thất bại và không bật fallback. Dừng.")
                    break

            frame_count += 1
            processed = self.detector.predict(frame)

            dt = time.time() - t0
            if dt > 1.0:
                fps = frame_count / dt
                fps_text = f"FPS: {fps:.2f}"
                frame_count = 0
                t0 = time.time()

            if not no_preview:
                cv2.putText(processed, fps_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow("Deepfake Detection - Preview", processed)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            else:
                print(fps_text, end="\r", flush=True)

        if not no_preview:
            cv2.destroyAllWindows()
        print("\n[*] Dừng capture.")

# ------------------------ Webcam process runner ------------------------

class WebcamRunner:
    """
    Chạy file webcam_detection.py trong subprocess,
    truyền đúng tham số --source (phù hợp code bạn cung cấp).
    """
    def __init__(self, device="auto"):
        self.proc = None
        self.device = device

    def start(self, script_path, source_value):
        if self.proc and self.proc.poll() is None:
            return
        if not script_path:
            messagebox.showwarning("Thiếu đường dẫn", "Chưa có đường dẫn tới webcam_detection.py")
            return

        # Nếu người dùng nhập số -> giữ nguyên (webcam index); nếu nhập đường dẫn -> cũng OK
        source_arg = str(source_value).strip()
        if source_arg == "":
            source_arg = "0"

        cmd = [sys.executable, script_path, "--source", source_arg, "--device", self.device]

        try:
            # CREATE_NEW_PROCESS_GROUP để gửi tín hiệu dừng gọn gàng
            self.proc = subprocess.Popen(cmd, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            print(f"[*] Đã chạy webcam script: {' '.join(cmd)}")
        except Exception as e:
            messagebox.showerror("Lỗi chạy webcam", f"Không chạy được script:\n{e}")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.send_signal(signal.CTRL_BREAK_EVENT)
                time.sleep(0.5)
            except Exception:
                pass
            try:
                self.proc.terminate()
                time.sleep(0.5)
            except Exception:
                pass
            try:
                if self.proc.poll() is None:
                    self.proc.kill()
            except Exception:
                pass
        self.proc = None

# ------------------------ GUI (Waiting Screen) ------------------------

class AppGUI:
    def __init__(self, device="auto"):
        self.root = tk.Tk()
        self.root.title("Chọn chế độ & cửa sổ rồi bắt đầu")

        self.worker = CaptureWorker(device=device)
        self.webcam_runner = WebcamRunner(device=device)

        frm = ttk.Frame(self.root, padding=16)
        frm.grid(row=0, column=0, sticky="nsew")

        # ==== Chế độ ====
        ttk.Label(frm, text="Chế độ:").grid(row=0, column=0, sticky="w")
        self.mode_var = tk.StringVar(value="window")
        rb1 = ttk.Radiobutton(frm, text="Cửa sổ ứng dụng", variable=self.mode_var, value="window", command=self._toggle_mode)
        rb2 = ttk.Radiobutton(frm, text="Webcam", variable=self.mode_var, value="webcam", command=self._toggle_mode)
        rb1.grid(row=0, column=1, sticky="w", padx=(8,0))
        rb2.grid(row=0, column=2, sticky="w", padx=(8,0))

        # ==== Khối chọn cửa sổ (mode=window) ====
        self.lbl_win = ttk.Label(frm, text="Chọn cửa sổ:")
        self.lbl_win.grid(row=1, column=0, sticky="w", pady=(10,0))
        self.cbo_var = tk.StringVar()
        self.cbo = ttk.Combobox(frm, textvariable=self.cbo_var, width=60, state="readonly")
        self.cbo.grid(row=1, column=1, columnspan=3, sticky="ew", padx=(8,0), pady=(10,0))
        self.btn_refresh = ttk.Button(frm, text="Làm mới", command=self.refresh_windows)
        self.btn_refresh.grid(row=1, column=4, sticky="e", padx=(8,0), pady=(10,0))

        self.method_var = tk.StringVar(value="printwindow")
        ttk.Label(frm, text="Phương thức:").grid(row=2, column=0, sticky="w")
        self.cbo_method = ttk.Combobox(frm, textvariable=self.method_var, values=["printwindow", "mss"], width=20, state="readonly")
        self.cbo_method.grid(row=2, column=1, sticky="w", padx=(8,0))

        self.bring_front_var = tk.BooleanVar(value=True)
        self.chk_bring_front = ttk.Checkbutton(frm, text="Đưa cửa sổ lên trước", variable=self.bring_front_var)
        self.chk_bring_front.grid(row=2, column=2, sticky="w", padx=(8,0))

        self.include_frame_var = tk.BooleanVar(value=False)
        self.chk_include_frame = ttk.Checkbutton(frm, text="Gồm viền + tiêu đề", variable=self.include_frame_var)
        self.chk_include_frame.grid(row=2, column=3, sticky="w", padx=(8,0))

        ttk.Label(frm, text="Inset (px):").grid(row=3, column=0, sticky="w")
        self.inset_var = tk.IntVar(value=0)
        self.spn_inset = ttk.Spinbox(frm, from_=0, to=64, textvariable=self.inset_var, width=6)
        self.spn_inset.grid(row=3, column=1, sticky="w", padx=(8,0))

        self.fallback_var = tk.BooleanVar(value=True)
        self.chk_fallback = ttk.Checkbutton(frm, text="Fallback MSS nếu PrintWindow lỗi", variable=self.fallback_var)
        self.chk_fallback.grid(row=3, column=2, columnspan=2, sticky="w", padx=(8,0))

        self.no_preview_var = tk.BooleanVar(value=False)
        self.chk_no_preview = ttk.Checkbutton(frm, text="Không mở preview (in FPS trong terminal)", variable=self.no_preview_var)
        self.chk_no_preview.grid(row=4, column=0, columnspan=3, sticky="w", pady=(8,0))

        # ==== Khối webcam (mode=webcam) ====
        self.lbl_cam_script = ttk.Label(frm, text="Webcam script:")
        self.lbl_cam_script.grid(row=5, column=0, sticky="w", pady=(16,0))
        self.webcam_script_var = tk.StringVar(
            value=r"F:\Đồ án\codekanh\Phat_Hien_DeepFake\webcam_detection.py"
        )
        self.ent_cam_script = ttk.Entry(frm, textvariable=self.webcam_script_var, width=68)
        self.ent_cam_script.grid(row=5, column=1, columnspan=3, sticky="ew", padx=(8,0), pady=(16,0))

        ttk.Label(frm, text="--source (0,1,.. hoặc đường dẫn video):").grid(row=6, column=0, sticky="w")
        self.cam_source_var = tk.StringVar(value="0")
        self.ent_cam_source = ttk.Entry(frm, textvariable=self.cam_source_var, width=24)
        self.ent_cam_source.grid(row=6, column=1, sticky="w", padx=(8,0))

        # ==== Nút điều khiển chung ====
        self.btn_start = ttk.Button(frm, text="Bắt đầu", command=self.on_start)
        self.btn_start.grid(row=10, column=0, sticky="w", pady=(16,0))

        self.btn_stop = ttk.Button(frm, text="Dừng", command=self.on_stop)
        self.btn_stop.grid(row=10, column=1, sticky="w", padx=(8,0), pady=(16,0))

        # Layout
        for c in range(5):
            frm.grid_columnconfigure(c, weight=1)
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        self.refresh_windows()
        self._toggle_mode()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _toggle_mode(self):
        mode = self.mode_var.get()
        # Bật/tắt nhóm controls theo mode
        state_win = ("!disabled" if mode == "window" else "disabled")
        for w in [self.lbl_win, self.cbo, self.btn_refresh, self.cbo_method,
                  self.chk_bring_front, self.chk_include_frame, self.spn_inset,
                  self.chk_fallback, self.chk_no_preview]:
            try:
                w.configure(state=state_win)
            except Exception:
                pass

        state_cam = ("!disabled" if mode == "webcam" else "disabled")
        for w in [self.lbl_cam_script, self.ent_cam_script, self.ent_cam_source]:
            try:
                w.configure(state=state_cam)
            except Exception:
                pass

    def refresh_windows(self):
        titles = list_window_titles(None, 300)
        self.cbo["values"] = titles
        self.cbo_var.set("")
        if titles:
            # gợi ý: Zalo/Chrome/VS
            pref = None
            for key in ["Zalo", "Google Chrome", "Chrome", "Visual Studio", "Visual Studio Code"]:
                for t in titles:
                    if key.lower() in t.lower():
                        pref = t; break
                if pref: break
            self.cbo_var.set(pref or titles[0])

    def on_start(self):
        mode = self.mode_var.get()
        if mode == "window":
            title = self.cbo_var.get().strip()
            if not title:
                messagebox.showwarning("Thiếu lựa chọn", "Hãy chọn một cửa sổ trước khi bắt đầu.")
                return
            self.worker.start(
                window_title=title,
                method=self.method_var.get(),
                bring_front=self.bring_front_var.get(),
                include_frame=self.include_frame_var.get(),
                inset=int(self.inset_var.get()),
                fallback_region=self.fallback_var.get(),
                no_preview=self.no_preview_var.get()
            )
        else:
            # Webcam mode -> chạy subprocess với --source theo đúng code webcam của bạn
            script = self.webcam_script_var.get().strip()
            source_value = self.cam_source_var.get().strip()  # "0" hoặc đường dẫn video
            self.webcam_runner.start(script_path=script, source_value=source_value)

    def on_stop(self):
        # Stop cả hai chế độ (safe)
        self.worker.stop()
        self.webcam_runner.stop()

    def on_close(self):
        try:
            self.on_stop()
        finally:
            self.root.destroy()

    def run(self):
        self.root.mainloop()

# ------------------------ Entrypoint ------------------------

def main():
    parser = argparse.ArgumentParser(description="Trang chờ + chọn chế độ (Cửa sổ ứng dụng / Webcam) rồi mới bắt đầu.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"],
                        help="Thiết bị cho DeepfakeDetector (chỉ áp dụng với chế độ Cửa sổ).")
    args = parser.parse_args()

    gui = AppGUI(device=args.device)
    gui.run()

if __name__ == "__main__":
    main()
