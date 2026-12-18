"""用滑鼠在 QtScrcpy 視窗上拖曳轉珠（Windows）。

QtScrcpy 會把視窗上的滑鼠按住 / 移動 / 放開轉成手機的觸控事件，
所以不需要另外的 adb 觸控通道。注意：拖曳期間會接管滑鼠游標，結束後放回原位。
"""
import ctypes
import ctypes.wintypes as wt
import time

import capture  # 載入時已設定 DPI awareness，座標是實際像素

user32 = ctypes.windll.user32
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004


def _cursor():
    pt = wt.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y


def _move(x, y):
    user32.SetCursorPos(int(round(x)), int(round(y)))


def _button(flag):
    user32.mouse_event(flag, 0, 0, 0, 0)


def drag(points, step_ms=60, substeps=3, hold_ms=80):
    """points 是「最近一次視窗截圖」裡的像素座標；換算成螢幕座標後用滑鼠拖曳。"""
    hwnd, ox, oy = capture.window_image_origin()
    screen = [(ox + x, oy + y) for x, y in points]
    old_pos = _cursor()
    old_fg = user32.GetForegroundWindow()
    user32.SetForegroundWindow(hwnd)          # 讓 QtScrcpy 接收滑鼠
    time.sleep(0.05)
    # 安全檢查：路徑上每個點都必須落在 QtScrcpy 視窗上，否則滑鼠會點到蓋在上面的其他視窗
    for x, y in screen:
        under = user32.WindowFromPoint(wt.POINT(int(x), int(y)))
        if user32.GetAncestor(under, 2) != hwnd:   # GA_ROOT
            raise RuntimeError("QtScrcpy 視窗被其他視窗擋住或超出螢幕，無法用滑鼠轉珠；"
                               "請把 QtScrcpy 視窗移到不被遮住的位置")
    try:
        _move(*screen[0])
        time.sleep(0.03)
        _button(MOUSEEVENTF_LEFTDOWN)
        time.sleep(hold_ms / 1000)
        for (xa, ya), (xb, yb) in zip(screen, screen[1:]):
            n = 1 if (xa != xb and ya != yb) else substeps   # 斜線直接跳，避免擦過角落
            for i in range(1, n + 1):
                t = i / n
                _move(xa + (xb - xa) * t, ya + (yb - ya) * t)
                time.sleep(step_ms / 1000 / n)
        time.sleep(hold_ms / 1000)
    finally:
        _button(MOUSEEVENTF_LEFTUP)           # 一定要放開，避免遊戲以為手指一直按著
        time.sleep(0.03)
        _move(*old_pos)
        if old_fg:
            user32.SetForegroundWindow(old_fg)


def click(x, y):
    """在「最近一次視窗截圖」的像素座標 (x, y) 點一下（例如點按鈕）。"""
    hwnd, ox, oy = capture.window_image_origin()
    sx, sy = ox + x, oy + y
    old_pos = _cursor()
    old_fg = user32.GetForegroundWindow()
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.05)
    under = user32.WindowFromPoint(wt.POINT(int(sx), int(sy)))
    if user32.GetAncestor(under, 2) != hwnd:
        raise RuntimeError("QtScrcpy 視窗被擋住，無法用滑鼠點按鈕")
    try:
        _move(sx, sy)
        time.sleep(0.03)
        _button(MOUSEEVENTF_LEFTDOWN)
        time.sleep(0.08)
    finally:
        _button(MOUSEEVENTF_LEFTUP)
        time.sleep(0.03)
        _move(*old_pos)
        if old_fg:
            user32.SetForegroundWindow(old_fg)


class Holder:
    """分段拖曳（按住 → 移動 → 放開），座標是「最近一次視窗截圖」的像素。
    ?號珠要先移動一格、等盤面顯示後再辨識，所以手指（滑鼠）要一直按著。"""

    def __init__(self):
        self.hwnd, self.ox, self.oy = capture.window_image_origin()
        self.old_pos = _cursor()
        self.old_fg = user32.GetForegroundWindow()
        self.pressed = False

    def down(self, x, y):
        user32.SetForegroundWindow(self.hwnd)
        time.sleep(0.05)
        sx, sy = self.ox + x, self.oy + y
        under = user32.WindowFromPoint(wt.POINT(int(sx), int(sy)))
        if user32.GetAncestor(under, 2) != self.hwnd:
            raise RuntimeError("QtScrcpy 視窗被擋住，無法用滑鼠轉珠")
        _move(sx, sy)
        time.sleep(0.03)
        _button(MOUSEEVENTF_LEFTDOWN)
        self.pressed = True

    def move(self, x, y):
        _move(self.ox + x, self.oy + y)

    def up(self, x=None, y=None):
        if x is not None:
            _move(self.ox + x, self.oy + y)
        if self.pressed:
            _button(MOUSEEVENTF_LEFTUP)
            self.pressed = False
        time.sleep(0.03)
        _move(*self.old_pos)
        if self.old_fg:
            user32.SetForegroundWindow(self.old_fg)
