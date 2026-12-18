"""角色技能視窗：點角色卡後跳出的視窗（「確定」「取消」兩個按鈕）。

- find_window(img)：視窗開著 → {"confirm": (x, y), "cancel": (x, y), "two": 有兩個技能嗎}，座標是 img 的像素
- panel_point(img, win, k)：兩個技能時，第 k（1/2）個技能框的點擊位置（技能名稱那一列，避開右上角的 i）
- selected(img, win)：兩個技能時，目前選的是第幾個（選中的框比較亮：實測 78 vs 57）

視窗高度會依技能說明長短變（確定鈕 y = 1776~1795 @1080 寬），所以位置都從確定鈕往上算。
兩個技能：技能框 1 在確定鈕上方 986~581 px、框 2 在 561~156 px（中間 20 px 是暗的縫，亮度 25；一個技能時那裡是框內 65~77）。
樣本 samples/skill/card1_two.png（兩個技能）、card2_one / card3_one（一個技能）、battle0 / battle1（沒開視窗）。
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TPL = os.path.join(HERE, "templates", "skill")
BTN_MIN = 0.85
_cache = {}


def _tpl(name):
    if name not in _cache:
        _cache[name] = cv2.imread(os.path.join(TPL, f"{name}.png"))
    return _cache[name]


def _norm(img):
    s = img.shape[1] / 1080
    if abs(s - 1) > 0.01:
        img = cv2.resize(img, (1080, int(round(img.shape[0] / s))), interpolation=cv2.INTER_AREA)
    return img, s


def _match(img, name):
    t = _tpl(name)
    h = img.shape[0]
    y0 = int(h * 0.6)   # 按鈕在畫面下半部（1776 / 2340 = 76%）
    r = cv2.matchTemplate(img[y0:], t, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(r)
    return mx, (loc[0] + t.shape[1] // 2, loc[1] + y0 + t.shape[0] // 2)


def find_window(img):
    n, s = _norm(img)
    c, cp = _match(n, "confirm")
    x, xp = _match(n, "cancel")
    if c < BTN_MIN or x < BTN_MIN or abs(cp[1] - xp[1]) > 6 or not 300 < xp[0] - cp[0] < 500:
        return None
    hsv_v = cv2.cvtColor(n, cv2.COLOR_BGR2HSV)[..., 2]
    cy = cp[1]
    gap = hsv_v[cy - 580:cy - 562, 140:940].mean()
    # 第一個技能框（確定鈕往上 930 px）要在視窗裡：卡 6 的單一技能視窗比較矮（確定鈕 y=1557），上面還有一條暗暗的
    # 「ACT」狀態欄，gap 那一列剛好落在它下面的暗處（28）→ 被當成兩個技能（2026-12-16 實機）。
    # 那裡是視窗外的戰鬥畫面（亮度 163）；兩個技能的視窗那裡是技能框（71~101）
    top = hsv_v[max(0, cy - 930):max(0, cy - 912), 140:940]
    p1 = top.mean() if top.size else 255
    win = {"confirm": (cp[0] * s, cp[1] * s), "cancel": (xp[0] * s, xp[1] * s), "two": bool(gap < 40 and p1 < 135),
           "cy": cy, "scale": s}
    return win


def panel_point(win, k):
    """第 k 個技能框（1 / 2）技能名稱那一列的中間。"""
    cy, s = win["cy"], win["scale"]
    off = 930 if k == 1 else 496
    return 540 * s, (cy - off) * s


def selected(img, win):
    if not win["two"]:
        return 1
    n, _ = _norm(img)
    v = cv2.cvtColor(n, cv2.COLOR_BGR2HSV)[..., 2]
    cy = win["cy"]
    p1 = v[cy - 900:cy - 650, 140:940].mean()
    p2 = v[cy - 480:cy - 230, 140:940].mean()
    return 1 if p1 >= p2 else 2


# ---- 技能放完（按確定）之後的「選擇畫面」（2026-12-16 實機：卡6 太陽神之翼神龍 / 天空龍 / 巨神兵三選一，samples/skill/choose3_live0~2）
# 三個圓形頭像（上 / 左 / 右），選中的轉到上面、下面寫它的名字和說明，最下面只有一個「確定」。
# 名字字樣模板 templates/skill/choose_name_*.png（從截圖切的，名字那一列 x 410~670、y 1535~1590 @1080×2340）：
# 實機 0.85~1.00，其他所有截圖 ≤0.49；確定鈕 choose_confirm.png 和別的視窗的確定很像（0.94），所以要兩個都對上。
CHOICE_NAMES = {"翼神龍": "wingdragon"}          # script 寫的名字（其中一段） → 名字字樣模板（選中時下面寫的名字）
CHOICE_NAME_MIN = 0.7
CHOICE_SIDES = ((237, 967), (843, 967))          # 左、右兩個頭像 @1080 寬
# 使用者 2026-12-16：位置固定——上面翼神龍、左邊天空龍、右邊巨神兵 → 點名字對應的頭像
CHOICE_POS = {"翼神龍": (530, 600), "天空龍": (237, 967), "巨神兵": (843, 967)}


def choice_pos(img, pick):
    """pick 的頭像位置（原圖座標）；不認得的名字回傳 None。"""
    s = img.shape[1] / 1080
    for k, (x, y) in CHOICE_POS.items():
        if k in pick or pick in k:
            return x * s, y * s
    return None


def choice_template(pick):
    for k, v in CHOICE_NAMES.items():
        if k in pick or pick in k:
            return v
    return None


def find_choice(img, pick):
    """選擇畫面上目前選的是不是 pick：回傳 (分數, 確定鈕座標) ；不是選擇畫面（沒有只有一顆的確定鈕）回傳 (0, None)。"""
    key = choice_template(pick)
    n, s = _norm(img)
    if find_window(img) is not None:
        return 0.0, None
    t = _tpl("choose_confirm")
    y0 = int(n.shape[0] * 0.75)
    r = cv2.matchTemplate(n[y0:], t, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(r)
    if mx < BTN_MIN or choice_state(img) != "on":
        return 0.0, None
    btn = ((loc[0] + t.shape[1] / 2) * s, (loc[1] + y0 + t.shape[0] / 2) * s)
    if key is None:
        return 0.0, btn
    tn = _tpl(f"choose_name_{key}")
    y1 = int(n.shape[0] * 0.5)
    r = cv2.matchTemplate(n[y1:int(n.shape[0] * 0.8)], tn, cv2.TM_CCOEFF_NORMED)
    return float(r.max()), btn


CHOICE_OFF_MIN = 0.9   # 灰色確定鈕：實機 1.00，其他 1083 張截圖 ≤0.80


def choice_state(img):
    """三選一畫面：還沒選（確定鈕是灰的，2026-12-16 實機一開始就是這樣）→ "off"；選了（確定鈕亮、下面有名字）→ "on"；不是 → None。"""
    if find_window(img) is not None:
        return None
    n, _ = _norm(img)
    y0 = int(n.shape[0] * 0.75)
    on = cv2.matchTemplate(n[y0:], _tpl("choose_confirm"), cv2.TM_CCOEFF_NORMED).max()
    off = cv2.matchTemplate(n[y0:], _tpl("choose_confirm_off"), cv2.TM_CCOEFF_NORMED).max()
    if off >= CHOICE_OFF_MIN and off > on:
        return "off"
    if on >= BTN_MIN:
        return "on"
    return None


def choice_side(img, i):
    s = img.shape[1] / 1080
    x, y = CHOICE_SIDES[i]
    return x * s, y * s
