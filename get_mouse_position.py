# get_mouse_position.py
import pyautogui
import time

print("Chuong trinh se in toa do chuot moi giay.")
print("Di chuyen chuot den vi tri can lay toa do.")
print("Nhan Ctrl + C de dung chuong trinh.")

try:
    while True:
        x, y = pyautogui.position()
        position_str = f"X: {str(x).rjust(4)} Y: {str(y).rjust(4)}"
        print(position_str, end='\r')
        time.sleep(1)
except KeyboardInterrupt:
    print("\nDa dung.")