"""畫面上的按鈕辨識與點擊（自動重複刷關用）。

templates/ 資料夾裡每張圖是一個按鈕（從 1080 寬的手機截圖裁下來），檔名就是按鈕名稱。
只有在畫面上「確實找到」按鈕（相似度 ≥ MATCH_MIN）時才會點，不會盲點固定位置——
其他畫面同一個角落可能是「召喚」之類的按鈕。

目前的按鈕 / 畫面：
    confirm_btn.png      戰鬥準備畫面右下角的「確定」（按下後進入關卡）
    prep_btn.png         戰鬥結算畫面右下角的「戰鬥準備」（回到戰鬥準備畫面）
    result_complete.png  戰鬥結算畫面的「Complete」標題（只用來辨識畫面，不點）
    levelup.png          過關升級時的「LEVEL UP!」盾牌（點視窗中間的橫幅關掉）
"""
import glob
import os
import subprocess

import cv2

import capture
from touch import ADB

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(HERE, "templates")
MATCH_MIN = 0.75          # 實測：正確畫面 1.00，其他畫面（戰鬥、讀取、選單）≤ 0.20
BASE_WIDTH = 1080         # 範本是從 1080 寬的截圖裁的

_templates = {}


def templates():
    """讀取（並快取）templates/*.png。"""
    for path in glob.glob(os.path.join(TEMPLATE_DIR, "*.png")):
        name = os.path.splitext(os.path.basename(path))[0]
        if name not in _templates:
            img = cv2.imread(path)
            if img is not None:
                _templates[name] = img
    return _templates


def find_button(img, name):
    """在畫面上找按鈕，回傳 (相似度, (中心 x, 中心 y))；座標是 img 的像素。"""
    tpl = templates().get(name)
    if tpl is None:
        return 0.0, None
    s = img.shape[1] / BASE_WIDTH
    if abs(s - 1) > 0.01:
        tpl = cv2.resize(tpl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if tpl.shape[0] > img.shape[0] or tpl.shape[1] > img.shape[1]:
        return 0.0, None
    res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    return float(mx), (loc[0] + tpl.shape[1] // 2, loc[1] + tpl.shape[0] // 2)


def tap(point, img, source, drag, touch=None):
    """點擊畫面上的一點（img 的像素座標）。
    - 滑鼠模式（QtScrcpy 視窗）：換算成螢幕座標後用滑鼠點
    - 其他：有觸控通道就用它，否則用 adb shell input tap"""
    x, y = point
    if source == "window" and drag == "mouse":
        import mouse
        mouse.click(x, y)
        return
    if touch is not None:
        scale = touch.width / img.shape[1]
        touch.down(x * scale, y * scale)
        touch.up(x * scale, y * scale)
        return
    if source == "window":   # 視窗截圖座標 → 手機座標（用 adb 解析度換算）
        out = subprocess.run([ADB, "shell", "wm", "size"], capture_output=True, text=True).stdout
        w = int(out.strip().split()[-1].split("x")[0])
        x, y = x * w / img.shape[1], y * w / img.shape[1]
    subprocess.run([ADB, "shell", "input", "tap", str(int(x)), str(int(y))], capture_output=True)


def find_record(img):
    """結算畫面上蓋的「刷新個人紀錄」提示（2026-12-12 實機第一次打出新紀錄時跳出，不關掉就找不到「戰鬥準備」）。
    模板 templates/record_half.png 是半解析度（540 寬）截圖裁的標題字 → 把畫面縮到 540 寬比對（畫面高度 35~60%）。
    回傳 (分數, 點擊位置〔原圖座標，標題字的位置〕)。"""
    t = cv2.imread(os.path.join(TEMPLATE_DIR, "record_half.png"), cv2.IMREAD_GRAYSCALE)
    k = 540 / img.shape[1]
    small = cv2.resize(img, (540, int(round(img.shape[0] * k))), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    y0, y1 = int(g.shape[0] * 0.35), int(g.shape[0] * 0.60)
    r = cv2.matchTemplate(g[y0:y1], t, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(r)
    return float(mx), ((loc[0] + t.shape[1] / 2) / k, (y0 + loc[1] + t.shape[0] / 2) / k)
