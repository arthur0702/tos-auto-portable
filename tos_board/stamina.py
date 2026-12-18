"""體力不足時用體力藥水（從 element-chain-solver-main/index.html 的 useStaminaPotion 移植，2026-12-06 實機用過 50 點藥水）。

使用者規則（不要改）：先用小藥水 pot_50 → pot_100 → pot_full；**絕不點魔法石**（付費貨幣），只剩魔法石就停下。
流程：
  1. `dialog(img)`：「體力不足」對話框標題 stamina_title ≥0.85
  2. `pick_potion(img)`：藥水列（細比對 ≥0.92；自己那列 1.00、其他列 ≤0.76）→ 點那列（文字往下 40 px）
  3. 重新截圖 `verify(img, pick_y)`：選中那列右側變暖色（R−B >8）、魔法石那列沒被選（≤4）、「確定」按鈕亮（飽和度中位數 >150），
     三項都成立才回傳確定鈕的位置，否則回傳 None（呼叫端停下、存截圖）
  4. 用完會出現「回復體力：體力已回復至 N 點」橫幅，不會自己消失 → `recovered(img)` 比對到就點掉
模板 templates/stamina/（從 SM-S731B 1080×2340 實機截圖裁的），樣本 samples/stamina/。座標都是截圖像素。
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR = os.path.join(HERE, "templates", "stamina")
POTIONS = (("pot_50", "體力藥水 50 點"), ("pot_100", "體力藥水 100 點"), ("pot_full", "體力藥水（回滿）"))
LIST_AREA = (0.25, 0.2, 0.85, 0.86)
_T = {}


def _tpl(name):
    if name not in _T:
        _T[name] = cv2.cvtColor(cv2.imread(os.path.join(TDIR, name + ".png")), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return _T[name]


def find(img, name, area, f=2):
    """在 area（畫面比例 x0,y0,x1,y1）裡找模板：先縮小 f 倍粗找，再原尺寸在 ±2f px 細找。回傳 (分數, (x, y))。"""
    h, w = img.shape[:2]
    k = w / 1080
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    t = _tpl(name)

    def match(x0, y0, x1, y1, ff):
        x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
        sc = 1 / (ff * k)
        roi = cv2.resize(gray[y0:y1, x0:x1], None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        tt = cv2.resize(t, None, fx=1 / ff, fy=1 / ff, interpolation=cv2.INTER_AREA) if ff != 1 else t
        if roi.shape[0] < tt.shape[0] or roi.shape[1] < tt.shape[1]:
            return 0.0, (0, 0)
        r = cv2.matchTemplate(roi, tt, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        return float(mx), (x0 + (loc[0] + tt.shape[1] / 2) / sc, y0 + (loc[1] + tt.shape[0] / 2) / sc)

    s, (cx, cy) = match(area[0] * w, area[1] * h, area[2] * w, area[3] * h, f)
    if s <= 0:
        return s, (cx, cy)
    hw, hh = t.shape[1] * k / 2 + 2 * f * k, t.shape[0] * k / 2 + 2 * f * k
    return match(cx - hw, cy - hh, cx + hw, cy + hh, 1)


def dialog(img):
    """「體力不足」對話框：回傳標題位置或 None。"""
    s, p = find(img, "stamina_title", (0.3, 0.1, 0.7, 0.2))
    return p if s >= 0.85 else None


def pick_potion(img):
    """最小的藥水那一列：回傳 (名稱, 說明, 分數, (點擊 x, y), 文字 y) 或 None（沒有藥水，可能只剩魔法石）。"""
    k = img.shape[1] / 1080
    for name, label in POTIONS:
        s, (x, y) = find(img, name, LIST_AREA)
        if s >= 0.92:
            return name, label, s, (x, y + 40 * k), y
    return None


def _row_warm(img, title_y):
    """該列右側空白處的 R−B 平均（文字中心往上 29 ~ 往下 9、x 840~900，1080 寬的像素）。"""
    k = img.shape[1] / 1080
    y0, x0 = int(round(title_y - 29 * k)), int(round(840 * k))
    p = img[max(0, y0):y0 + int(round(38 * k)), x0:x0 + int(round(60 * k))].astype(np.float32)
    return float((p[:, :, 2] - p[:, :, 0]).mean()) if p.size else 0.0


def _ok_active(img, pt):
    """「確定」：沒選時灰（飽和度中位數約 8），選了變亮藍（255）。"""
    k = img.shape[1] / 1080
    x0, y0 = int(round(pt[0] - 100 * k)), int(round(pt[1] - 25 * k))
    w, h = int(round(200 * k)), int(round(50 * k))
    if x0 < 0 or y0 < 0 or x0 + w > img.shape[1] or y0 + h > img.shape[0]:
        return False
    return float(np.median(cv2.cvtColor(img[y0:y0 + h, x0:x0 + w], cv2.COLOR_BGR2HSV)[:, :, 1])) > 150


def verify(img, pick_y):
    """點了藥水之後：回傳 (確定鈕位置 或 None, 說明)。"""
    t = dialog(img)
    if t is None:
        return None, "點了藥水後「體力不足」對話框不見了"
    k = img.shape[1] / 1080
    ok = (t[0] - 200 * k, t[1] + 1669 * k)
    ss, (_, sy) = find(img, "pot_stone", LIST_AREA)
    warm = _row_warm(img, pick_y)
    stone_warm = _row_warm(img, sy) if ss >= 0.9 else 0.0
    active = _ok_active(img, ok)
    why = f"藥水列 {warm:.1f}、魔法石列 {stone_warm:.1f}、確定{'亮' if active else '暗'}"
    if warm > 8 and stone_warm <= 4 and active:
        return ok, why
    return None, why


def recovered(img):
    """「回復體力：體力已回復至 N 點」橫幅：回傳點擊位置（關掉它）或 None。"""
    s, (x, y) = find(img, "recovered_title", (0.3, 0.38, 0.75, 0.53))
    return (x, y + 95 * img.shape[1] / 1080) if s >= 0.9 else None


def stone_revive(img):
    """戰鬥失敗「確定以 1 粒魔法石復活？」對話框（templates/stamina/defeat_revive.png，從元素連鎖實機截圖裁的；
    2026-12-12 一般關卡半解析度 0.92、全解析度 1.00；鬥技場「扣除 30% 總戰力點」復活 0.18）。絕不按確定。"""
    s, _ = find(img, "defeat_revive", (0.1, 0.42, 0.6, 0.57))
    return s >= 0.85
