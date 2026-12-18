"""畫面擷取：從 QtScrcpy 視窗擷取，或用 adb screencap。

QtScrcpy 視窗擷取速度快（幾十毫秒），但視窗不能被遮住或最小化；
adb screencap 是手機原始解析度，可靠但較慢（約 0.5~1 秒）。
"""
import ctypes
import ctypes.wintypes as wt
import os
import subprocess
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ADB = os.path.join(os.path.dirname(HERE), "QtScrcpy-win-x64-v4.1.1", "adb.exe")

user32 = ctypes.windll.user32
try:  # 讓座標以實際像素計算（避免 Windows 縮放 125%/150% 時位置偏移）
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass


def find_window(title_prefix="Phone-"):
    """找出 QtScrcpy 的手機畫面視窗（標題是 Phone-<序號>），回傳 hwnd。"""
    found = []
    EnumProc = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)

    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            if buf.value.startswith(title_prefix):
                found.append(hwnd)
        return True

    user32.EnumWindows(EnumProc(cb), 0)
    return found[0] if found else None


def client_rect_on_screen(hwnd):
    rc = wt.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rc))
    pt = wt.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return pt.x, pt.y, rc.right - rc.left, rc.bottom - rc.top


def crop_phone_area(img):
    """QtScrcpy 視窗內可能有黑邊或側邊工具列，裁掉接近純黑的邊緣，只留手機畫面。
    回傳 (裁切後影像, 左上角在原圖的 x, y)。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cols = np.where(gray.max(axis=0) > 20)[0]
    rows = np.where(gray.max(axis=1) > 20)[0]
    if len(cols) == 0 or len(rows) == 0:
        return img, 0, 0
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1], int(cols[0]), int(rows[0])


# 最近一次視窗擷取的資訊，滑鼠轉珠用來把截圖座標換算成螢幕座標
LAST_WINDOW = {"hwnd": None, "crop_x": 0, "crop_y": 0, "title": ""}


def window_title(hwnd):
    n = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


gdi32 = ctypes.windll.gdi32
PW_CLIENTONLY_RENDERFULL = 3   # PrintWindow：只取工作區，並要求完整繪製（OpenGL/D3D 視窗也能取到）


class _BMI(ctypes.Structure):
    _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
                ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG),
                ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD)]


def _print_window(hwnd, w, h):
    """用 PrintWindow 擷取視窗內容：視窗被其他視窗蓋住也能正確擷取。失敗回傳 None。"""
    hdc = user32.GetDC(hwnd)
    mdc = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
    old = gdi32.SelectObject(mdc, bmp)
    try:
        if not user32.PrintWindow(hwnd, mdc, PW_CLIENTONLY_RENDERFULL):
            return None
        bmi = _BMI(ctypes.sizeof(_BMI), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
        buf = ctypes.create_string_buffer(w * h * 4)
        if not gdi32.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(bmi), 0):
            return None
        img = np.frombuffer(buf, np.uint8).reshape(h, w, 4)[:, :, :3].copy()
        return img if img.mean() > 3 else None   # 全黑代表擷取失敗
    finally:
        gdi32.SelectObject(mdc, old)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mdc)
        user32.ReleaseDC(hwnd, hdc)


def grab_qtscrcpy(title_prefix="Phone-"):
    hwnd = find_window(title_prefix)
    if not hwnd:
        raise RuntimeError(f"找不到標題以 {title_prefix!r} 開頭的 QtScrcpy 視窗，請先在 QtScrcpy 開啟手機畫面")
    if user32.IsIconic(hwnd):
        raise RuntimeError("QtScrcpy 視窗被最小化了，請還原視窗")
    x, y, w, h = client_rect_on_screen(hwnd)
    shot = _print_window(hwnd, w, h)
    if shot is None:   # 退回螢幕擷取（此時視窗不能被遮住）
        import mss
        with getattr(mss, "MSS", mss.mss)() as sct:
            shot = cv2.cvtColor(np.array(sct.grab({"left": x, "top": y, "width": w, "height": h})),
                                cv2.COLOR_BGRA2BGR)
    img, cx, cy = crop_phone_area(shot)
    LAST_WINDOW.update(hwnd=hwnd, crop_x=cx, crop_y=cy, title=window_title(hwnd))
    return img


def window_image_origin():
    """最近一次擷取的手機畫面左上角，目前在螢幕上的座標（視窗被移動也會跟著更新）。"""
    hwnd = LAST_WINDOW["hwnd"]
    if not hwnd or not user32.IsWindow(hwnd):
        raise RuntimeError("還沒擷取過 QtScrcpy 視窗")
    x, y, _, _ = client_rect_on_screen(hwnd)
    return hwnd, x + LAST_WINDOW["crop_x"], y + LAST_WINDOW["crop_y"]


LAST_ADB_SECS = 0.0   # 上一張 adb 截圖花了幾秒（GUI 太慢時警告：2026-12-17 USB 只剩約 0.5 MB/s，一張 20 秒）


def grab_adb(adb=DEFAULT_ADB, serial=None):
    global LAST_ADB_SECS
    t0 = time.time()
    try:
        return _grab_adb_raw(adb, serial)
    finally:
        LAST_ADB_SECS = time.time() - t0


def _grab_adb_raw(adb=DEFAULT_ADB, serial=None):
    """adb 截圖。預設抓未壓縮的原始像素（screencap 不加 -p）：手機上不用壓 PNG，
    實測 1080x2340 每張 0.8~0.9 秒（PNG 要 2.9 秒）。格式不認得時改用 PNG。"""
    base = [adb] + (["-s", serial] if serial else []) + ["exec-out", "screencap"]
    data = subprocess.run(base, capture_output=True, check=True).stdout
    if len(data) >= 12:
        w, h, fmt = (int(v) for v in np.frombuffer(data[:12], np.uint32))
        hdr = len(data) - w * h * 4          # 舊版 Android 標頭 12 bytes、新版 16 bytes（多了色彩空間）
        if fmt in (1, 2) and hdr in (12, 16) and 0 < w < 10000 and 0 < h < 10000:   # RGBA_8888 / RGBX_8888
            px = np.frombuffer(data, np.uint8, offset=hdr).reshape(h, w, 4)
            return cv2.cvtColor(px, cv2.COLOR_RGBA2BGR)
    return _grab_adb_png(adb, serial)


def _grab_adb_png(adb=DEFAULT_ADB, serial=None):
    cmd = [adb] + (["-s", serial] if serial else []) + ["exec-out", "screencap", "-p"]
    data = subprocess.run(cmd, capture_output=True, check=True).stdout
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("adb screencap 失敗，請確認手機已連線（adb devices）")
    return img


def grab(source="window", **kw):
    if source == "window":
        return grab_qtscrcpy(**kw)
    if source == "adb":
        return grab_adb(**kw)
    img = cv2.imread(source)  # 也可以直接給圖片路徑
    if img is None:
        raise FileNotFoundError(source)
    return img
