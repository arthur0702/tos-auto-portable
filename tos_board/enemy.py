"""敵人狀態的辨識：「Num N」盾 = 這一關首消要剛好消 N 顆符石。

做法：
1. 在敵人區域找「Num」圖示（templates/num_icon.png，從 1080 寬截圖裁的）
2. 圖示右邊的白色數字：依欄位切成一個個數字，縮成固定大小後和 templates/digits/<數字>_<n>.png 比對
3. 還沒學過的數字讀不出來時，可以用 learn() 把正確答案存成新的數字範本（GUI 會用手動設定的值自動學）
"""
import glob
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ICON_PATH = os.path.join(HERE, "templates", "num_icon.png")
DIGIT_DIR = os.path.join(HERE, "templates", "digits")
ICON_MIN = 0.75        # 圖示比對門檻
DIGIT_MIN = 0.70       # 數字比對門檻
DIGIT_SIZE = (16, 24)  # 數字正規化大小（寬, 高）
BASE_WIDTH = 1080


def _icon():
    return cv2.imread(ICON_PATH)


def find_num_icons(img):
    """回傳畫面上所有「Num」圖示的 (x, y, w, h)（敵人區域：畫面高度 8%~55%）。"""
    tpl = _icon()
    if tpl is None:
        return []
    s = img.shape[1] / BASE_WIDTH
    if abs(s - 1) > 0.01:
        tpl = cv2.resize(tpl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h = img.shape[0]
    y0, y1 = int(h * 0.08), int(h * 0.55)
    area = img[y0:y1]
    if area.shape[0] < tpl.shape[0] or area.shape[1] < tpl.shape[1]:
        return []
    res = cv2.matchTemplate(area, tpl, cv2.TM_CCOEFF_NORMED)
    boxes = []
    th, tw = tpl.shape[:2]
    while True:
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx < ICON_MIN:
            break
        boxes.append((loc[0], loc[1] + y0, tw, th))
        x, y = loc
        res[max(0, y - th):y + th, max(0, x - tw):x + tw] = -1   # 同一個圖示不要重複找
    return boxes


def _digit_crops(img, box):
    """圖示右邊的白色數字，依欄位切開，回傳正規化後的二值圖列表（由左到右）。"""
    x, y, w, h = box
    region = img[y:y + h, x + w:x + w + int(w * 2.2)]
    if region.size == 0:
        return []
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 2] > 190) & (hsv[..., 1] < 80)).astype(np.uint8)
    cols = white.sum(axis=0) > 0
    crops, start, gap = [], None, 0
    for i, on in enumerate(list(cols) + [False, False, False]):
        if on:
            if start is None:
                start = i
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= 2 or i >= len(cols):       # 連續 2 欄沒有白色 → 一個數字結束
                end = i - gap + 1
                piece = white[:, start:end]
                rows = np.where(piece.sum(axis=1) > 0)[0]
                if len(rows) and piece.sum() >= 15:
                    piece = piece[rows[0]:rows[-1] + 1]
                    crops.append(cv2.resize(piece * 255, DIGIT_SIZE, interpolation=cv2.INTER_AREA))
                start, gap = None, 0
    return crops


def _digit_templates():
    out = []
    for path in glob.glob(os.path.join(DIGIT_DIR, "*.png")):
        t = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if t is not None:
            out.append((int(os.path.basename(path)[0]), t.astype(np.float32)))
    return out


def _match(crop, templates):
    best, digit = -1.0, None
    a = crop.astype(np.float32)
    a = (a - a.mean()) / (a.std() + 1e-6)
    for d, t in templates:
        b = (t - t.mean()) / (t.std() + 1e-6)
        score = float((a * b).mean())
        if score > best:
            best, digit = score, d
    return digit, best


def read_number(img, box):
    """讀「Num」圖示右邊的數字；有任何一位讀不出來就回傳 None。"""
    crops = _digit_crops(img, box)
    templates = _digit_templates()
    if not crops or not templates:
        return None
    digits = []
    for c in crops:
        d, score = _match(c, templates)
        if d is None or score < DIGIT_MIN:
            return None
        digits.append(str(d))
    return int("".join(digits))


def learn(img, box, value):
    """用已知的正確數字（例如手動設定的值）把這次的數字圖存成範本。位數對不上就不存。"""
    crops = _digit_crops(img, box)
    text = str(int(value))
    if len(crops) != len(text):
        return False
    os.makedirs(DIGIT_DIR, exist_ok=True)
    for ch, crop in zip(text, crops):
        n = len(glob.glob(os.path.join(DIGIT_DIR, f"{ch}_*.png")))
        cv2.imwrite(os.path.join(DIGIT_DIR, f"{ch}_{n}.png"), crop)
    return True


def first_runes_requirement(img):
    """回傳 (有沒有「Num」盾, 讀到的數字或 None, 圖示位置列表)。多隻敵人時取讀到的最大值。"""
    boxes = find_num_icons(img)
    values = [v for v in (read_number(img, b) for b in boxes) if v is not None]
    return bool(boxes), (max(values) if values else None), boxes
