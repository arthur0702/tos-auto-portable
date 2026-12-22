"""神魔之塔 盤面辨識（6 欄 x 5 列）。

數值編碼和 bfs.txt / estimate_point.txt 的 C 程式一致（1~6，消除標記 +6）：
    0 = 無法辨識  1 = 水  2 = 火  3 = 木  4 = 光  5 = 暗  6 = 心

用法：
    python board.py                     # 從 QtScrcpy 視窗擷取並辨識
    python board.py --source adb        # 改用 adb screencap
    python board.py --source shot.png   # 辨識現成截圖
    python board.py --watch 0.5         # 每 0.5 秒辨識一次，盤面變化時印出
    python board.py --debug out.png     # 輸出標註過的偵錯圖
"""
import argparse
import json
import os
import time

import sys

import cv2
import numpy as np

from capture import grab

try:  # Windows 主控台預設 cp950，強制 UTF-8 才不會出現亂碼
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

H, W = 5, 6
# 7 = 二重石化（暗色岩漿格）、8 = 一重石化（燒紅的岩漿格）：可移動、可經過、不會被消除
# 9 = 凍結符石（第 2、3 階段）：只能移動，不能消除。
# 冰凍第 1 階段（符石下半部被冰塊包住、上半部看得到顏色）可以消除，辨識成該顏色，
# 並在 read_board_full 的 ice1 遮罩標記出來（要優先首消）。
NAMES = {0: "?", 1: "水", 2: "火", 3: "木", 4: "光", 5: "暗", 6: "心", 7: "石2", 8: "石1", 9: "冰",
         10: "凝2", 11: "凝1"}   # 10 雙重凝結、11 凝結（一重）：和石化一樣，但一回合最多解一重
LETTERS = {0: "?", 1: "W", 2: "F", 3: "E", 4: "L", 5: "D", 6: "H", 7: "P", 8: "p", 9: "I"}
DRAW_BGR = {0: (128, 128, 128), 1: (255, 128, 0), 2: (0, 0, 255), 3: (0, 200, 0),
            4: (0, 220, 255), 5: (200, 0, 160), 6: (180, 105, 255), 7: (40, 40, 90), 8: (0, 90, 220),
            9: (230, 210, 170)}

# OpenCV 的 Hue 範圍是 0~179。數值取自實機截圖（1080x2340）每顆符石中心的平均色相。
REF_HUE = {1: 100, 2: 3, 3: 59, 4: 21, 5: 146, 6: 164}
MAX_HUE_DIST = 12   # 距離最近的參考色相超過這個值就判為 0（無法辨識）
MIN_SAT = 80        # 飽和度低於此值的像素不列入色相計算（排除符紋、高光、背景）

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "board_config.json")


# ---------------------------------------------------------------- 盤面定位
def _cell_patches(hsv, top, cell, left=0):
    """回傳 30 個格子中心區塊（格子中間 1/2 x 1/2）。"""
    q = int(cell // 4)
    size = int(cell) - 2 * q
    for r in range(H):
        for c in range(W):
            y0, x0 = int(top + r * cell) + q, int(left + c * cell) + q
            yield r, c, hsv[y0:y0 + size, x0:x0 + size]


def locate_board(img):
    """自動找盤面位置。盤面寬度等於畫面寬度、高度為 5/6 寬，
    只需要找上緣 top：在畫面下半部掃描，取 30 個格子都呈現高飽和符石色的位置。"""
    h, w = img.shape[:2]
    cell = w / W
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    board_h = cell * H
    best, best_top = -1.0, None
    for top in range(h // 3, int(h - board_h), 2):
        q = int(cell // 4)
        score = 0.0
        for r in range(H):
            y0 = int(top + r * cell)
            for c in range(W):
                x0 = int(c * cell)
                patch = sat[y0 + q:y0 + int(cell) - q, x0 + q:x0 + int(cell) - q]
                score += float((patch > MIN_SAT).mean())
        if score > best:
            best, best_top = score, top
    return {"top": best_top, "left": 0, "cell": cell, "width": w, "height": h}


BOARD_BOTTOM_MARGIN = 0.0872   # 盤面下緣到畫面底部的距離 / 畫面高度（實測 1080x2340 與 387x840 都一樣）


def board_geometry(img):
    """盤面位置由畫面比例直接算出：寬度 = 畫面寬、格寬 = 寬 / 6、下緣在畫面高度 91.28% 處。
    以前用飽和度掃描自動定位，遇到特殊符石（電擊、冰、岩漿）會偏掉一列的一部分，所以改用固定比例。"""
    h, w = img.shape[:2]
    cell = w / W
    top = h * (1 - BOARD_BOTTOM_MARGIN) - H * cell
    return {"top": int(round(top)), "left": 0, "cell": cell, "width": w, "height": h}


def load_or_locate(img, recalibrate=False):
    """回傳盤面位置。board_config.json 裡可以手動指定某個解析度的位置（"manual": true 才會採用），
    否則一律用畫面比例計算（不再自動掃描、也不再快取，避免存到錯的位置）。"""
    h, w = img.shape[:2]
    key = f"{w}x{h}"
    if os.path.exists(CONFIG):
        try:
            with open(CONFIG, encoding="utf-8") as f:
                cfg = json.load(f)
            if cfg.get(key, {}).get("manual"):
                return cfg[key]
        except Exception:
            pass
    return board_geometry(img)


# ---------------------------------------------------------------- 符石分類
def _circular_mean_hue(hues):
    ang = hues.astype(np.float32) / 180.0 * 2 * np.pi
    m = np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2.0
    return m % 180


def _hue_dist(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


# 鎖定符石（被藤蔓纏住、顏色變淡變暗）：飽和度與亮度都明顯較低，用 (色相, 亮度) 判斷顏色。
# 心（149, 140）和暗（138, 99）色相接近，靠亮度區分。
LOCKED_REF = {1: (92, 117), 2: (179, 107), 3: (54, 109), 4: (21, 107), 5: (138, 99), 6: (149, 140)}
LOCKED_MAX_SAT = 150   # 中位數飽和度低於此值、亮度低於 LOCKED_MAX_VAL → 視為鎖定符石
LOCKED_MAX_VAL = 175
LOCKED_MAX_DIST = 16
# 變淡的冰透出的底色色相（實測）：水 104、火 171~175、木 75~79、光 22~24、暗 136、心 147~148
FADED_ICE_HUE = {1: 104, 2: 173, 3: 77, 4: 23, 5: 136, 6: 148}


# 最淡的冰（剩 1 回合）：符石顏色清楚，只是飽和度變低、亮度略暗。
# 依顏色判斷：飽和度中位數低於門檻且亮度中位數 < 235 → 仍是凍結。
# 實測（一般 → 最淡的冰）：水 181~190 → 153~159、火 239~243 → 196~199、木 221~232 → 179~185、
# 光 221~255 → 204~209、心 178~203 → 135~140、暗 手機解析度 209 → 178、視窗 179~182 → 153~156。
# 發光 / 強化的符石亮度約 247~255，不會被當成冰。
LIGHT_ICE_MAX_SAT = {1: 170, 2: 220, 3: 205, 4: 215, 6: 160}
LIGHT_ICE_MAX_SAT_DARK = {"phone": 195, "window": 168}
LIGHT_ICE_MAX_VAL = 235


def classify_patch(patch):
    """回傳 (編碼, 色相, 有效像素比例或冰下顏色, 是否鎖定)。編碼 9（凍結）時第 3 個值是冰下的顏色。"""
    code, hue, extra, locked = _classify_raw(patch)
    if 1 <= code <= 6 and not locked:
        px = patch.reshape(-1, 3)
        med_s, med_v = float(np.median(px[:, 1])), float(np.median(px[:, 2]))
        limit = (LIGHT_ICE_MAX_SAT_DARK["phone" if patch.shape[0] > 50 else "window"]
                 if code == 5 else LIGHT_ICE_MAX_SAT[code])
        if med_s < limit and med_v < LIGHT_ICE_MAX_VAL:
            return 9, hue, code, False   # 最淡的冰：仍不能消除，底下顏色 = code
    return code, hue, extra, locked


def _classify_raw(patch):
    """回傳 (編碼, 色相, 有效像素比例, 是否鎖定)。攻下降心回傳 (6, 色相, "atkdown", False)。"""
    px = patch.reshape(-1, 3)
    med_s, med_v = float(np.median(px[:, 1])), float(np.median(px[:, 2]))
    bright = (px[:, 2] >= 250).mean()
    if bright >= 0.70:
        # 攻下降心：整顆發亮的粉紅心（亮度 ≥250 的像素 86%~100%，一般 / 被冰的心 ≤ 32%）。
        # 仍然是心、可以配對消除，但消掉會降低攻擊力，所以另外標記。
        m = px[px[:, 1] > 30]
        if len(m) >= 0.02 * len(px):
            hue = _circular_mean_hue(m[:, 0])
            # 攻下降心偏洋紅（色相 155~160）；另一種白邊淡粉的亮心（色相 171~174）只是一般心，不是攻下降心
            # 攻下降心閃白光的那一格幾乎純白（飽和度 0~5），也算攻下降心；淡粉亮心飽和度約 69~77
            if 145 <= hue <= 166 or med_s < 30:
                return 6, hue, "atkdown", False
            if 166 < hue <= 180:
                return 6, hue, len(m) / len(px), False
    white = ((px[:, 1] < 60) & (px[:, 2] > 200)).mean()
    sat = px[px[:, 1] > 80]
    # 發光（強化）但沒被冰的符石：大片接近純白的高光（亮度 ≥250 約 75%）且冰紋很少（約 14%），用來排除。
    # 冰底下的強化符石一樣很亮（約 60%~70%），但冰紋多（約 29%~32%），仍算凍結。
    glowing = (px[:, 2] >= 250).mean() >= 0.65 and white < 0.20
    if med_v >= 165 and 0.10 <= white < 0.42 and len(sat) >= 0.40 * len(px) and not glowing:
        # 變淡的冰：底下符石的顏色透出來，但還有白色冰紋（約 19%~37%；一般符石約 1%~2%）。
        # 仍然是凍結（不能消除）。完整的冰白紋約 46%~64%，發光的心有色像素只有約 26%，都不會進到這裡。
        hue = _circular_mean_hue(sat[:, 0])
        code, dist = min(((k, _hue_dist(hue, v)) for k, v in FADED_ICE_HUE.items()),
                         key=lambda t: t[1])
        return 9, hue, (code if dist <= 8 else 0), False   # 第 3 個值放底下的顏色
    if med_v >= 200 and med_s < 100 and (px[:, 1] < 60).mean() > 0.35:
        # 凍結符石：藍白色冰晶，約一半像素接近灰白（水珠飽和度中位數約 185、灰白像素約 1%）
        m = px[px[:, 1] > 30]
        # 冰的色調會透出底下符石的顏色（實測 92~136，偏紫的約 136），所以範圍放寬到 80~155。
        # 一般暗珠飽和度約 200，不會進到這裡；發光的心色相約 174，也不在範圍內。
        if len(m) and 80 <= _circular_mean_hue(m[:, 0]) <= 155:
            return 9, None, 0.0, False
    if 35 <= med_s < LOCKED_MAX_SAT and med_v < LOCKED_MAX_VAL:
        m = px[px[:, 1] > 30]
        if len(m) < 0.3 * len(px):
            return 0, None, len(m) / max(len(px), 1), True
        hue = _circular_mean_hue(m[:, 0])
        code, dist = min(((k, _hue_dist(hue, h) + abs(med_v - v) * 0.3)
                          for k, (h, v) in LOCKED_REF.items()), key=lambda t: t[1])
        return (code if dist <= LOCKED_MAX_DIST else 0), hue, len(m) / len(px), True
    if med_v >= 200 and med_s < LOCKED_MAX_SAT:
        # 發光 / 強化符石：整顆偏白，只用還有顏色的像素判斷色相
        m = px[px[:, 1] > 25]
        if len(m) >= 0.3 * len(px):
            hue = _circular_mean_hue(m[:, 0])
            # 發光的心偏粉白，色相約 174（一般心 164、火 3），所以用另一組參考值
            # 心有兩個參考：發光的心約 174、一般 / 被淡冰蓋住的心約 164
            refs = list(REF_HUE.items()) + [(6, 174)]
            code, dist = min(((k, _hue_dist(hue, v)) for k, v in refs), key=lambda t: t[1])
            return (code if dist <= MAX_HUE_DIST else 0), hue, len(m) / len(px), False
    if med_v < 200 and (px[:, 2] < 80).mean() > 0.07:
        # 有一片黑色區域 → 岩漿格（石化）。一般符石黑色像素最多約 4%（木），岩漿格約 10%~35%。
        # 暗色（亮度約 110）是二重石化；旁邊消除過一次後會燒紅（亮度約 180）＝一重石化
        return (7 if med_v < 150 else 8), None, 0.0, False
    m = px[px[:, 1] > MIN_SAT]
    ratio = len(m) / max(len(px), 1)
    if ratio < 0.3:          # 大部分是暗色/灰色 → 空格、轉場動畫或特殊符石
        return 0, None, ratio, False
    hue = _circular_mean_hue(m[:, 0])
    code, dist = min(((k, _hue_dist(hue, v)) for k, v in REF_HUE.items()), key=lambda t: t[1])
    if dist > MAX_HUE_DIST:
        return 0, hue, ratio, False
    return code, hue, ratio, False


def _white(a):
    return float(((a[..., 1] < 60) & (a[..., 2] > 200)).mean())


def is_ice_stage1(hsv, geo, r, c):
    """冰凍第 1 階段：冰塊只在下半部。取格子中間 70% 區域，下半部白色冰紋比上半部多很多。
    實測：第 1 階段 下-上 = 0.22~0.41；完整的冰、變淡的冰、最淡的冰、一般符石、岩漿格都 ≤ 0.01。"""
    cell = geo["cell"]
    y0, x0, q = int(geo["top"] + r * cell), int(geo["left"] + c * cell), int(cell * 0.15)
    p = hsv[y0 + q:y0 + int(cell) - q, x0 + q:x0 + int(cell) - q]
    h = p.shape[0]
    top, bottom = _white(p[:h // 2]), _white(p[h // 2:])
    return bottom - top > 0.15 and bottom > 0.25


def is_electric(hsv, geo, r, c):
    """電擊珠：整格發亮，而且藍白色閃電延伸到格子外圈（電擊珠會閃，單張畫面可能看不到閃電）。
    實測：電擊珠 外圈藍色閃電 38%~47%、中心亮度 ≥250 的像素 97%~100%；
    攻下降心外圈 0%；完整的冰中心亮像素只有 52%~61%；一般水珠外圈約 15%。"""
    cell = geo["cell"]
    C = int(cell)
    y0, x0 = int(geo["top"] + r * cell), int(geo["left"] + c * cell)
    full = hsv[y0:y0 + C, x0:x0 + C]
    q = int(C * 0.25)
    inner = full[q:C - q, q:C - q].reshape(-1, 3)
    if (inner[:, 2] >= 250).mean() < 0.80:
        return False
    ring = np.ones(full.shape[:2], bool)
    q12 = int(C * 0.12)
    ring[q12:C - q12, q12:C - q12] = False
    rp = full[ring]
    arc = ((rp[:, 0] >= 100) & (rp[:, 0] <= 140) & (rp[:, 1] > 40) & (rp[:, 2] > 170)).mean()
    if arc < 0.25:
        return False
    # 冰也是藍白色、外圈也亮，但外圈有大片灰白冰紋（完整的冰 25%~27%、變淡的冰 16%）；電擊珠只有 5%~7%
    return ((rp[:, 1] < 60) & (rp[:, 2] > 200)).mean() < 0.12


ELEC_REFS = {2: 3, 3: 59, 4: 21, 5: 146, 6: 164}


def core_votes(hsv, geo, r, c):
    """電擊珠本身的顏色線索：只看珠子中心（中間 40%），避開外圈的閃電與鄰格顏色。
    回傳 {"votes": {顏色: 像素數}, "blue": 飽和藍色像素數, "n": 總像素數}，多張畫面可以相加。"""
    cell = geo["cell"]
    C = int(cell)
    y0, x0 = int(geo["top"] + r * cell), int(geo["left"] + c * cell)
    q = int(C * 0.30)
    m = hsv[y0 + q:y0 + C - q, x0 + q:x0 + C - q].reshape(-1, 3).astype(int)
    blue = int(((m[:, 0] >= 95) & (m[:, 0] <= 140) & (m[:, 1] > 120) & (m[:, 2] > 120)).sum())
    col = m[(m[:, 1] > 80) & (m[:, 2] > 120) & ((m[:, 0] < 95) | (m[:, 0] > 140))]
    votes = {k: 0 for k in ELEC_REFS}
    for h in col[:, 0]:
        votes[min(ELEC_REFS, key=lambda k: _hue_dist(h, ELEC_REFS[k]))] += 1
    return {"votes": votes, "blue": blue, "n": len(m)}


def _votes_to_color(v):
    """中心飽和藍 > 40% → 水（一般水珠約 80%，其他電擊珠 ≤ 13%）；
    否則取票數最多的顏色；完全沒有顏色（閃白光）→ 光（實測發白光的是光電擊珠）。"""
    if v["n"] and v["blue"] / v["n"] > 0.40:
        return 1
    if sum(v["votes"].values()) >= 0.004 * max(v["n"], 1):   # 太少（零星幾個像素）視為雜訊
        return max(v["votes"], key=v["votes"].get)
    return 4


def electric_color(hsv, geo, r, c):
    """單張畫面：是電擊珠就回傳它的顏色，否則 0。"""
    return _votes_to_color(core_votes(hsv, geo, r, c)) if is_electric(hsv, geo, r, c) else 0


WEATHER_MIN_CORE = 0.62   # 中心白色比例 ≥ 這個才是風化石；0.50~0.62 是強化符石的大白符號（暗強化的白月亮 52%）


def weathered_color(hsv, geo, r, c):
    """風化石的顏色（不是風化石回傳 0）。"""
    code, core = weathered_info(hsv, geo, r, c)
    return code if core >= WEATHER_MIN_CORE else 0


def weathered_info(hsv, geo, r, c):
    """風化石：一般顏色的符石，中間有一團白色裂紋星芒。不是風化石回傳 0，是的話回傳它的顏色。
    實測：風化石 中心（中間 24%）白色 73%~77%、外圍 4%~12%；暗強化（白月亮）中心 52%；
    冰、攻下降心、一般符石的中心與外圍白色差距都 ≤ 2%。"""
    cell = geo["cell"]
    C = int(cell)
    y0, x0 = int(geo["top"] + r * cell), int(geo["left"] + c * cell)
    full = hsv[y0:y0 + C, x0:x0 + C]
    core = np.zeros((C, C), bool)
    q = int(C * 0.38)
    core[q:C - q, q:C - q] = True
    mid = np.zeros((C, C), bool)
    q2 = int(C * 0.22)
    mid[q2:C - q2, q2:C - q2] = True
    mid &= ~core
    white = (full[..., 1] < 60) & (full[..., 2] > 200)
    w_core, w_mid = white[core].mean(), white[mid].mean()
    # 回傳 (顏色, 中心白色比例)：中心白 0.50~0.62 是強化符石的大白符號（暗強化的白月亮 52%，samples/weather_fp，
    # 使用者確認不是風化），顏色一樣用外圍判斷（一般規則會把發白光的暗看成心 / 攻下降）
    if not (w_core > 0.50 and w_core - w_mid > 0.40):
        return 0, 0.0
    ring = full[mid]
    m = ring[(ring[:, 1] > 80) & (ring[:, 2] > 100)]
    if len(m) < 0.05 * len(ring):
        return 0, 0.0
    hue = _circular_mean_hue(m[:, 0])
    code, dist = min(((k, _hue_dist(hue, v)) for k, v in REF_HUE.items()), key=lambda t: t[1])
    return (code, float(w_core)) if dist <= MAX_HUE_DIST + 4 else (0, 0.0)


def is_enhanced(hsv, geo, r, c):
    """強化符石：珠子中心的符號是白色（不是暗色）。"""
    cell = geo["cell"]
    C = int(cell)
    y0, x0 = int(geo["top"] + r * cell), int(geo["left"] + c * cell)
    q = int(C * 0.30)
    p = hsv[y0 + q:y0 + C - q, x0 + q:x0 + C - q].reshape(-1, 3).astype(int)
    white = ((p[:, 1] < 70) & (p[:, 2] > 200)).mean()
    dark = (p[:, 2] < 110).mean()
    # 實測 samples/cross（使用者逐格確認 24 顆強化）：強化 白 0.08~0.27、暗 0.030~0.047（白色符號的描邊）；
    # 一般符石 白 ≤0.01。原本「暗 ≤0.005」把這些強化符石全部排除 → 放寬到 ≤0.06，白 ≥0.06
    return white >= 0.06 and dark <= 0.06


_GRAY_REFS = None


def _gray_refs():
    """templates/gray/<顏色>_<n>.png：黑白（黑色珠）時各屬性的外形參考圖（64x64 灰階）。"""
    global _GRAY_REFS
    if _GRAY_REFS is None:
        import glob
        _GRAY_REFS = []
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "gray")
        for path in glob.glob(os.path.join(folder, "*.png")):
            t = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if t is not None:
                _GRAY_REFS.append((int(os.path.basename(path)[0]), _normalize(t)))
    return _GRAY_REFS


def _normalize(a):
    a = a.astype(np.float32)
    a -= a.mean()
    return a / (a.std() + 1e-6)


_BANNED_TPL = None


def banned_color(img_gray, patch, geo, r, c):
    """禁消珠：顏色變暗沉、中間有「⊘」禁止符號；只能移動，該顏色不能消除。不是回傳 0，是的話回傳顏色。
    實測（禁消暗）：飽和度 180~193、亮度中位數 132~140、亮度 >200 的像素 0%；
    「⊘」符號比對 0.97~1.00，其他所有盤面的格子最高 0.79。
    顏色：目前只有暗的樣本（暗沉後色相 156~159，會偏向心），色相 148~162 視為暗，其他取最接近的顏色。"""
    global _BANNED_TPL
    px = patch.reshape(-1, 3)
    med_s, med_v = float(np.median(px[:, 1])), float(np.median(px[:, 2]))
    if not (med_s >= 140 and 105 <= med_v <= 175 and (px[:, 2] > 200).mean() < 0.05
            and (px[:, 2] < 80).mean() < 0.15):
        return 0
    if _BANNED_TPL is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "banned_symbol.png")
        t = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if t is None:
            return 0
        _BANNED_TPL = _normalize(t)
    C = int(geo["cell"])
    y0, x0 = int(geo["top"] + r * geo["cell"]), int(geo["left"] + c * geo["cell"])
    q = int(C * 0.2)
    x = _normalize(cv2.resize(img_gray[y0 + q:y0 + C - q, x0 + q:x0 + C - q], (64, 64),
                              interpolation=cv2.INTER_AREA))
    if float((x * _BANNED_TPL).mean()) < 0.9:
        return 0
    m = px[px[:, 1] > 30]
    hue = _circular_mean_hue(m[:, 0])
    if 148 <= hue <= 162:
        return 5
    return min(REF_HUE, key=lambda k: _hue_dist(hue, REF_HUE[k]))


_SEAL_TPL = None


def _seal_edges(img_gray, geo, r, c):
    C = int(geo["cell"])
    y0, x0 = int(geo["top"] + r * geo["cell"]), int(geo["left"] + c * geo["cell"])
    q = int(C * 0.1)
    cell = cv2.resize(img_gray[y0 + q:y0 + C - q, x0 + q:x0 + C - q], (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx, gy = cv2.Sobel(cell, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(cell, cv2.CV_32F, 0, 1, ksize=3)
    m = np.sqrt(gx * gx + gy * gy)
    m[:30, 38:] = 0          # 右上角種族徽章
    m = cv2.GaussianBlur(m, (5, 5), 1.5)
    m -= m.mean()
    return m / (m.std() + 1e-6)


def ban_seal_color(img_gray, hsv, geo, r, c):
    """紅色⊘禁消珠（2026-12-18 實機 samples/ban_water/w0~2：火珠蓋紅色圓圈＋斜線，敵人圖示「火禁消」SKI107；
    舊版看成冰 9）：和舊的「禁消暗」（暗沉＋灰色 ⊘，banned_color）長得不一樣。
    邊緣（Sobel 強度，不看顏色，遮掉右上角種族徽章）和 templates/ban_seal_<顏色>.npy 相關 ≥0.85
    （實測 0.99~1.00；同盤其他格 ≤0.40；其他截圖 ≤0.80，都是一般火珠）＋暗沉沒有亮光（中間 2/3 亮度中位數 120~190、
    亮度 >220 <5%；實測 148~164 / ≤0.01，一般符石 >220 的 ≥0.6；暗沉的其他格子比對最多 0.71）。
    不是回傳 0；是的話回傳底下的顏色（比對最高的模板的顏色）。"""
    global _SEAL_TPL
    C = int(geo["cell"])
    y0, x0 = int(geo["top"] + r * geo["cell"]), int(geo["left"] + c * geo["cell"])
    a = int(C / 6)
    px = hsv[y0 + a:y0 + C - a, x0 + a:x0 + C - a].reshape(-1, 3)
    v = px[:, 2]
    if not (120 <= float(np.median(v)) <= 190 and (v > 220).mean() < 0.05):
        return 0
    if _SEAL_TPL is None:
        # 每種顏色一張（底下符石的外形也在邊緣上，對自己的顏色 ≥0.97、對別的顏色 ≤0.55），比對最高的那張就是顏色。
        # 2026-12-18 實機 samples/ban_water：火 w0~2（6 格）、水 water0~2（5 格）、暗 dark0~2（15 格；
        # 色相判斷會把變淡的暗看成心，所以不用色相）
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
        names = {"water": 1, "fire": 2, "wood": 3, "light": 4, "dark": 5, "heart": 6}
        _SEAL_TPL = [(names[f[9:-4]], np.load(os.path.join(d, f))) for f in sorted(os.listdir(d))
                     if f.startswith("ban_seal_") and f.endswith(".npy") and f[9:-4] in names]
    if not _SEAL_TPL:
        return 0
    e = _seal_edges(img_gray, geo, r, c)
    score, color = max((float((e * t).mean()), col) for col, t in _SEAL_TPL)
    if score < 0.85:
        return 0
    return color


def black_rune_color(img_gray, patch, geo, r, c):
    """黑色珠：顏色變成黑白（飽和度幾乎是 0），但外形和符號還在，可移動、可消除。
    不是黑色珠回傳 0；是的話用外形比對出屬性。
    實測：黑色珠 飽和度中位數 0~6、飽和度 >40 的像素 ≤ 5%；冰 31~65；一般符石更高。
    外形比對（排除自己）30/30 正確：正確屬性相似度 0.99，其他屬性最高 0.54。"""
    px = patch.reshape(-1, 3)
    if np.median(px[:, 1]) >= 20 or (px[:, 1] > 40).mean() >= 0.12 or (px[:, 2] >= 250).mean() >= 0.5:
        return 0
    refs = _gray_refs()
    if not refs:
        return 0
    C = int(geo["cell"])
    y0, x0 = int(geo["top"] + r * geo["cell"]), int(geo["left"] + c * geo["cell"])
    q = int(C * 0.08)
    cell = img_gray[y0 + q:y0 + C - q, x0 + q:x0 + C - q]
    x = _normalize(cv2.resize(cell, (64, 64), interpolation=cv2.INTER_AREA))
    score, color = max(((x * t).mean(), k) for k, t in refs)
    return color if score >= 0.5 else 0


BW_MIN_CELLS = 12   # 至少這麼多格是黑色珠 → 整版黑白（samples/music：18 格）


def bw_special(hsv, geo, r, c):
    """黑白石盤面上不能消除的珠子（只在整版黑白時用；彩色盤面的火珠、特效也是紅 / 青色）：
    「music」音樂石：紫色玻璃球＋青色音符（中心 35% 內青色 色相 80~100、飽和 ≥100、亮度 ≥150 ≥0.03；實測 0.04~0.23）
    「ban」禁消石：紅色「⊘」（半徑 22~40% 的圓環上紅色 色相 ≤10 或 ≥170、飽和 ≥120、亮度 ≥90 ≥0.05；實測 0.09~0.41）
    同一盤的其他黑白珠兩個都是 0。音樂石和禁消石疊在一起的（音符＋⊘）算音樂石。不是回傳 None。"""
    C = geo["cell"]
    p = hsv[int(geo["top"] + r * C):int(geo["top"] + (r + 1) * C), int(geo["left"] + c * C):int(geo["left"] + (c + 1) * C)]
    n = p.shape[0]
    if n < 10 or p.shape[1] < 10:
        return None
    yy, xx = np.mgrid[:n, :p.shape[1]]
    rr = np.hypot(yy - n / 2, xx - n / 2) / n
    cyan = (p[..., 0] >= 80) & (p[..., 0] <= 100) & (p[..., 1] >= 100) & (p[..., 2] >= 150)
    if cyan[rr <= 0.35].mean() >= 0.03:
        return "music"
    red = ((p[..., 0] <= 10) | (p[..., 0] >= 170)) & (p[..., 1] >= 120) & (p[..., 2] >= 90)
    if red[(rr >= 0.22) & (rr <= 0.40)].mean() >= 0.05:
        return "ban"
    return None


_RINGS = {}


def _bubble_rings(n):
    """半徑 40~44% / 48~52% / 52~56% 的環（格子邊長 n）。"""
    if n not in _RINGS:
        yy, xx = np.mgrid[:n, :n]
        rr = np.hypot(yy - n / 2, xx - n / 2) / n
        _RINGS[n] = [(rr >= a) & (rr < a + 0.04) for a in (0.40, 0.48, 0.52)]
    return _RINGS[n]


def music_bubble(hsv, geo, r, c):
    """彩色盤面的音樂石：一般符石外面包一顆透明泡泡（中間常有一條青色亮線）。不能消除、可以移動。
    淡色像素（飽和 <90、亮度 >130）在半徑 40~44% / 48~52% / 52~56% 的環上的比例 a40 / a48 / a52：
    泡泡的邊緣剛好在格子邊上 → a48 ≥0.40、a48 ≥ a40 − 0.02（越往外越亮）、a52 ≥0.25、a48 − a52 ≥0.08（samples/cardzone 的水泡泡 0.10）。
    實測 samples/music/live0 的 6 顆 a48 0.43~0.61；冰、鎖定心、變淡盤面都是越往中心越亮（a40 > a48）。
    消除動畫偶爾會誤判（那種盤面本來就不採用）。"""
    C = geo["cell"]
    n = int(C)
    y0, x0 = int(geo["top"] + r * C), int(geo["left"] + c * C)
    p = hsv[y0:y0 + n, x0:x0 + n]
    if p.shape[:2] != (n, n) or n < 10:
        return False
    rings = _bubble_rings(n)
    a40 = a48 = 0.0
    for i, ring in enumerate(rings):
        pp = p[ring]
        v = float(((pp[:, 1] < 90) & (pp[:, 2] > 130)).mean())
        if i == 0:
            a40 = v
        elif i == 1:
            a48 = v
            if a48 < 0.40:
                return False
        else:
            a52 = v
    return a48 >= 0.40 and a48 >= a40 - 0.02 and a52 >= 0.25 and a48 - a52 >= 0.08


_BAN_T64 = None


def ban_heart(hsv, img_gray, geo, r, c):
    """彩色盤面的禁消石（心珠上蓋一個淡色「⊘」）：不能消除、可以移動。
    「⊘」符號比對（中間 60%，遮掉右上角種族徽章）≥0.40：禁消心 0.44~0.53，一般心 ≤0.26；
    暗珠的月亮形狀也會到 0.8 → 只看粉紅 / 紅色的格子（飽和 >60 像素的平均色相 ≥165 或 ≤5，有徽章的會偏紅到 0）。
    其他顏色的禁消石沒看過。"""
    global _BAN_T64
    if _BAN_T64 is None:
        t = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "banned_symbol.png"),
                       cv2.IMREAD_GRAYSCALE)
        if t is None:
            return False
        _BAN_T64 = cv2.resize(t, (64, 64)).astype(np.float32)
    C = geo["cell"]
    n = int(C)
    y0, x0 = int(geo["top"] + r * C), int(geo["left"] + c * C)
    h = hsv[y0 + n // 4:y0 + 3 * n // 4, x0 + n // 4:x0 + 3 * n // 4].reshape(-1, 3)
    m = h[h[:, 1] > 60]
    if len(m) < 0.5 * len(h):
        return False
    hue = _circular_mean_hue(m[:, 0])
    if 5 < hue < 165:
        return False
    q = int(n * 0.2)
    x = cv2.resize(img_gray[y0 + q:y0 + n - q, x0 + q:x0 + n - q], (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    k = 64 / (n - 2 * q)
    yy, xx = np.mgrid[:64, :64]
    msk = np.hypot(xx - (149 / 180 * n - q) * k, yy - (46 / 180 * n - q) * k) > 48 / 180 * n * k
    a, t = x[msk], _BAN_T64[msk]
    a = (a - a.mean()) / (a.std() + 1e-6)
    t = (t - t.mean()) / (t.std() + 1e-6)
    return float((a * t).mean()) >= 0.40


def miasma_cell(hsv, geo, r, c):
    """瘴氣珠：符石上（和周圍）撒滿黃綠色小亮點。不能經過（路徑不能走進去，也就不會被移動）。
    亮點 = 色相 35~80、飽和 ≥100、亮度 ≥200 的小連通區塊（3~40 px，以 180 px 格子為準），區塊平均色相 ≤64
    （冰凍 / 變淡的木珠白色裂紋旁邊的綠是 69~75）。至少 11 個、分布在 3x3 九宮格的 ≥6 格（起點「GO」的光芒、
    結界格線最多 5 格）、白色（飽和 <40、亮度 ≥240）<10%（「GO」字 0.21~0.29）。
    實測 samples/miasma/m0~2：6 顆 11~31 個 / 5~8 格（一張截圖的一顆只有 5 格 → GUI 用多張截圖取聯集）；
    其他截圖的格子最多 18 個（GO）、12 個 / 5 格（結界）。"""
    C = geo["cell"]
    n = int(C)
    y0, x0 = int(geo["top"] + r * C), int(geo["left"] + c * C)
    p = hsv[y0:y0 + n, x0:x0 + n]
    if p.shape[:2] != (n, n) or n < 10:
        return False
    gm = ((p[..., 0] >= 35) & (p[..., 0] <= 80) & (p[..., 1] >= 100) & (p[..., 2] >= 200)).astype(np.uint8)
    if gm.sum() < 20:
        return False
    k, lab, st, cen = cv2.connectedComponentsWithStats(gm)
    a = (n / 180) ** 2
    hs = np.bincount(lab.ravel(), weights=p[..., 0].ravel().astype(np.float64), minlength=k)
    cnt = np.bincount(lab.ravel(), minlength=k)
    ids = [i for i in range(1, k) if 3 * a <= st[i, 4] <= 40 * a and hs[i] / cnt[i] <= 64]
    if len(ids) < 11:
        return False
    spread = {(int(cen[i][1] * 3 // n), int(cen[i][0] * 3 // n)) for i in ids}
    white = float(((p[..., 1] < 40) & (p[..., 2] >= 240)).mean())
    return len(spread) >= 6 and white < 0.10


def miasma_color(patch):
    """瘴氣珠的顏色：綠色亮點和綠霧會讓一般判斷變成冰 / 光 / 火，排除綠色像素再看色相。
    幾乎全是綠 → 木；色相 80~125 水、125~155 暗；紅 / 粉紅色系：飽和中位數 <170 → 心（實測 135~141），
    色相 18~35 → 光，其他 → 火（實測火 13、飽和 195）。只看過火、木、水、心。"""
    px = patch.reshape(-1, 3)
    s = px[(px[:, 1] >= 80) & (px[:, 2] >= 90)]
    if len(s) == 0:
        return 0
    ng = s[(s[:, 0] < 30) | (s[:, 0] > 85)]
    if len(ng) < 0.2 * len(s):
        return 3
    h = _circular_mean_hue(ng[:, 0])
    if 80 <= h < 125:
        return 1
    if 125 <= h < 155:
        return 5
    if float(np.median(ng[:, 1])) < 170 or 155 <= h <= 170:
        return 6
    if 18 <= h <= 35:
        return 4
    return 2


def black_rune_masked(img_gray, geo, r, c):
    """黑色珠的外形比對，但遮掉右上角的種族徽章（徽章蓋住外形 → 一般比對只有 0.40~0.57）。
    不看飽和度（徽章是金色）。"""
    refs = _gray_refs()
    if not refs:
        return 0
    C = int(geo["cell"])
    y0, x0 = int(geo["top"] + r * geo["cell"]), int(geo["left"] + c * geo["cell"])
    q = int(C * 0.08)
    cell = cv2.resize(img_gray[y0 + q:y0 + C - q, x0 + q:x0 + C - q], (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    yy, xx = np.mgrid[:64, :64]
    k = 64 / (C - 2 * q)
    m = np.hypot(xx - (149 * C / 180 - q) * k, yy - (46 * C / 180 - q) * k) > 44 * C / 180 * k
    def nz(a):
        v = a[m]
        return (v - v.mean()) / (v.std() + 1e-6)
    x = nz(cell)
    best = {}
    for kk, t in refs:
        best[kk] = max(best.get(kk, -1.0), float((x * nz(t)).mean()))
    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    # 種族徽章的黑色珠整顆比較暗、符號淡：正確屬性 0.66~0.76，其他屬性 ≤0.40 → ≥0.5 且領先 ≥0.2
    if ranked[0][1] >= 0.5 and ranked[0][1] - ranked[1][1] >= 0.2:
        return ranked[0][0]
    return 0


def is_shattered(hsv, geo, r, c):
    """碎裂位置：格子裡是黑洞＋裂痕，看不到珠子顏色。位置固定不會變；珠子可以正常移動、經過，
    但轉完後停在這個位置裡的珠子不能消除。
    實測：中心 30% 幾乎全黑（亮度 <40 佔 88~89%），整格（去掉外圈 10%）亮度 <40 佔 70%；
    黑色珠中心最多 42%、?號珠 42%，其他戰鬥盤面的格子都更低。"""
    C = geo["cell"]
    y0, x0 = int(geo["top"] + r * C), int(geo["left"] + c * C)
    core = hsv[int(y0 + C * .35):int(y0 + C * .65), int(x0 + C * .35):int(x0 + C * .65), 2]
    full = hsv[int(y0 + C * .1):int(y0 + C * .9), int(x0 + C * .1):int(x0 + C * .9), 2]
    return bool((core < 40).mean() >= 0.75 and (full < 40).mean() >= 0.6)


def burning_color(hsv, geo, r, c):
    """燃燒地形：位置固定，格子裡的珠子中心發出很亮的光，格子邊緣（珠子外面的底板）有橘色火光。
    珠子可以消、可以經過，但經過會扣血。不是回傳 0，是的話回傳珠子顏色。
    實測：中心 40% 亮度 >245 佔 97~100%（一般珠子最多 53%）；
    格子外圈 10% 的橘色像素（色相 5~28、飽和 ≥120、亮度 ≥110）10~33%；
    其他中心很亮的格子（電擊、攻下降、強化）最多 4.4%。
    顏色：中心被光蓋掉（暗會看成心），改用中心以外、飽和度夠的珠身像素的色相。"""
    C = int(geo["cell"])
    y0, x0 = int(geo["top"] + r * geo["cell"]), int(geo["left"] + c * geo["cell"])
    cell = hsv[y0:y0 + C, x0:x0 + C].astype(int)
    core = cell[int(C * .3):int(C * .7), int(C * .3):int(C * .7)]
    if (core[:, :, 2] > 245).mean() < 0.9:
        return 0
    edge = np.ones((C, C), bool)
    b = int(C * .1)
    edge[b:C - b, b:C - b] = False
    band = cell[edge]
    orange = ((band[:, 0] >= 5) & (band[:, 0] <= 28) & (band[:, 1] >= 120) & (band[:, 2] >= 110)).mean()
    if orange < 0.07:
        return 0
    return _body_color(cell)


def _body_color(cell):
    """珠子中心被光蓋住時，用中心以外、飽和度夠的珠身像素判斷顏色。cell：整格的 HSV。看不出來回傳 0。"""
    C = cell.shape[0]
    body = np.zeros(cell.shape[:2], bool)
    body[int(C * .15):int(C * .85), int(C * .15):int(C * .85)] = True
    body[int(C * .3):int(C * .7), int(C * .3):int(C * .7)] = False
    px = cell[body].astype(int)
    px = px[(px[:, 1] >= 120) & (px[:, 2] >= 100)]
    if len(px) < 20:
        return 0
    hue = _circular_mean_hue(px[:, 0])
    return min(REF_HUE, key=lambda k: _hue_dist(hue, REF_HUE[k]))


def is_condensed(img, hsv, geo, r, c):
    """雙重凝結：整顆珠子被紅色多面寶石包住（裡面的符號只隱約看得到）。和二重石化一樣：可以移動、經過，
    旁邊有消除就減一重，但一回合最多解一重（不能疊珠）。盤面值 10。
    實測：中心紅色（色相 ≤8 或 ≥168、飽和 ≥150）94~96%、外圈白色刻面線 8.5~10.3%、
    中心亮度 <185 只有 7~8%（火珠有暗色火焰符號 ≥30%）、中心細紋 3.6~4.0（其他紅色格子 ≥5.3）。"""
    C = int(geo["cell"])
    y0, x0 = int(geo["top"] + r * geo["cell"]), int(geo["left"] + c * geo["cell"])
    cell = hsv[y0:y0 + C, x0:x0 + C].astype(int)
    core = cell[int(C * .25):int(C * .75), int(C * .25):int(C * .75)].reshape(-1, 3)
    if (((core[:, 0] <= 8) | (core[:, 0] >= 168)) & (core[:, 1] >= 150)).mean() < 0.8:
        return False
    if (core[:, 2] < 185).mean() > 0.18:
        return False
    ringm = np.zeros((C, C), bool)
    ringm[int(C * .08):int(C * .92), int(C * .08):int(C * .92)] = True
    ringm[int(C * .25):int(C * .75), int(C * .25):int(C * .75)] = False
    ring = cell[ringm]
    if ((ring[:, 1] < 110) & (ring[:, 2] > 190)).mean() < 0.06:
        return False
    gray = cv2.resize(cv2.cvtColor(img[y0:y0 + C, x0:x0 + C], cv2.COLOR_BGR2GRAY), (96, 96)).astype(float)[24:72, 24:72]
    return float(np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 2.0)).mean()) < 4.8


def is_condensed1(img, hsv, geo, r, c):
    """凝結只剩一重：珠子露出來了，只剩底部一圈紅色寶石座。盤面值 11（還不能消，旁邊消除一次就解除）。
    實測（光珠，3 張）：底部 21% 高的帶狀區紅色（色相 ≤8 或 ≥165、S≥110、V≥120）79%、細紋 16.2；
    其他所有截圖底部紅的格子細紋最多 11.6（起結盾格，紅色只有 51%）。兩重的寶石在這之前已經判斷過。"""
    C = int(geo["cell"])
    y0, x0 = int(geo["top"] + r * geo["cell"]), int(geo["left"] + c * geo["cell"])
    ys, ye, xs, xe = y0 + int(C * .76), y0 + int(C * .97), x0 + int(C * .08), x0 + int(C * .92)
    band = hsv[ys:ye, xs:xe].reshape(-1, 3).astype(int)
    red = (((band[:, 0] <= 8) | (band[:, 0] >= 165)) & (band[:, 1] >= 110) & (band[:, 2] >= 120)).mean()
    if red < 0.6:
        return False
    gray = cv2.resize(cv2.cvtColor(img[ys:ye, xs:xe], cv2.COLOR_BGR2GRAY), (80, 20)).astype(float)
    return float(np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.5)).mean()) >= 13.5


_GUARD_TPL = None


def guard_color(hsv, geo, r, c):
    """加護石：珠子外面套一個白色盾牌框。跟著珠子移動、落下；所有消除結束後盤面上至少要留一顆。
    不是回傳 0，是的話回傳珠子顏色（盾牌裡面、飽和度夠的像素的色相）。
    判斷：白色像素（S<70、V>190）縮成 48x48 後和 templates/guard_shield.png 的相關係數 ≥0.53。
    實測：加護石 0.77~0.94，但淡粉紅的心 0.57~0.64、左上角疊流光符號的 0.65（samples/guard19，原本門檻 0.7 漏掉 4 顆）；
    其他所有截圖沒有加護石的格子最多 0.48（冰也不像，冰紋是佈滿整格）。"""
    global _GUARD_TPL
    if _GUARD_TPL is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "guard_shield.png")
        t = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if t is None:
            return 0
        t = t.astype(np.float32) / 255
        _GUARD_TPL = t - t.mean()
    C = int(geo["cell"])
    y0, x0 = int(geo["top"] + r * geo["cell"]), int(geo["left"] + c * geo["cell"])
    cell = hsv[y0:y0 + C, x0:x0 + C]
    m = ((cell[:, :, 1] < 70) & (cell[:, :, 2] > 190)).astype(np.float32)
    m = cv2.resize(m, (48, 48), interpolation=cv2.INTER_AREA)
    m -= m.mean()
    d = float(np.sqrt((m * m).sum() * (_GUARD_TPL * _GUARD_TPL).sum()))
    if d == 0 or float((m * _GUARD_TPL).sum()) / d < 0.53:
        return 0
    core = cell[int(C * .25):int(C * .75), int(C * .25):int(C * .75)].reshape(-1, 3).astype(int)
    px = core[(core[:, 1] >= 120) & (core[:, 2] >= 80)]
    if len(px) < 20:
        return 0
    hue = _circular_mean_hue(px[:, 0])
    return min(REF_HUE, key=lambda k: _hue_dist(hue, REF_HUE[k]))


def sticky_color(img, hsv, geo, r, c, patch):
    """黏附地形：位置固定，珠子上蓋一層有細碎白點的霧白光（符號還看得到）。可以當起點、可以消，但路徑不能走進去。
    不是回傳 0，是的話回傳珠子顏色（中心被白光蓋住，用珠身顏色）。
    白光會一明一暗地閃。實測（心、暗各一格，9 張）：中心白 54~88%、外圈飽和 27~59%、細紋 10.2~16.2；
    風化中心白 ≤35%；攻下降、電擊閃光、拖曳殘影：外圈飽和 ≤14%（唯一例外 31% 的細紋只有 7.1）、細紋 ≤9.2；
    一般珠子中心白 0%。
    完整的冰數字很像 → classify_patch 判成冰（9）的不算。"""
    C = int(geo["cell"])
    y0, x0 = int(geo["top"] + r * geo["cell"]), int(geo["left"] + c * geo["cell"])
    cell = hsv[y0:y0 + C, x0:x0 + C]
    core = cell[int(C * .3):int(C * .7), int(C * .3):int(C * .7)].reshape(-1, 3).astype(int)
    wcore = ((core[:, 1] < 60) & (core[:, 2] > 220)).mean()
    if not 0.45 <= wcore <= 0.95:
        return 0
    ringm = np.zeros((96, 96), bool)
    ringm[14:82, 14:82] = True
    ringm[34:62, 34:62] = False
    ring = cv2.resize(cell, (96, 96))[ringm].astype(int)
    if (ring[:, 1] >= 120).mean() < 0.22:
        return 0
    gray = cv2.resize(cv2.cvtColor(img[y0:y0 + C, x0:x0 + C], cv2.COLOR_BGR2GRAY), (96, 96)).astype(float)
    hf = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 2.0))[ringm].mean()
    if hf < 9.5:
        return 0
    if classify_patch(patch)[0] == 9:   # 冰
        return 0
    return _body_color(cell)


def barrier_board(img, geo=None):
    """結界地型：整個盤面蓋一層綠色格線，盤面左右邊緣有綠色光框（只能首消）。
    判斷：盤面左右兩邊 x=12~28 px（1080 寬）的細條，有綠色像素的列比例兩邊都 ≥0.7。
    實測：結界 0.79~0.82；其他所有戰鬥截圖最多 0.58（?號珠盤面）。"""
    g = geo or load_or_locate(img)
    C, W = g["cell"], img.shape[1]
    k = W / 1080.0
    y0, y1 = int(g["top"] + 0.1 * C), int(g["top"] + (H - 0.1) * C)
    hsv = cv2.cvtColor(img[y0:y1], cv2.COLOR_BGR2HSV)
    for a, b in ((int(12 * k), int(28 * k)), (W - int(28 * k), W - int(12 * k))):
        p = hsv[:, a:b]
        gm = (p[..., 0] >= 35) & (p[..., 0] <= 90) & (p[..., 1] >= 50) & (p[..., 2] >= 80)
        if gm.any(1).mean() < 0.7:
            return False
    return True


def _hue_color(patch):
    """只看色相判斷顏色（飽和度 ≥70、亮度 ≥90 的像素）。結界地型的格線讓外圈的珠子變淡，原本的規則會看成冰。"""
    p = patch.reshape(-1, 3).astype(int)
    q = p[(p[:, 1] >= 70) & (p[:, 2] >= 90)]
    if len(q) < 20:
        return 0
    hue = _circular_mean_hue(q[:, 0])
    return min(REF_HUE, key=lambda k: _hue_dist(hue, REF_HUE[k]))


def read_board_full(img, geo):
    """回傳 (盤面, 鎖定遮罩, 冰下顏色, 冰凍第1階段遮罩, 攻下降心遮罩, 電擊珠遮罩, 風化石遮罩, 強化符石遮罩, 禁消遮罩, 碎裂遮罩, 燃燒地形遮罩, 黏附地形遮罩, 加護石遮罩)。
    碎裂位置的盤面值是 0（看不到裡面珠子的顏色）。
    冰下顏色：凍結格（9）底下透出的符石顏色，看不出來是 0。
    冰凍第 1 階段的格子在盤面上是它的顏色（可以消除），ice1 為 True（應優先首消）。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    board = np.zeros((H, W), dtype=int)
    locked = np.zeros((H, W), dtype=bool)
    under = np.zeros((H, W), dtype=int)
    ice1 = np.zeros((H, W), dtype=bool)
    atk = np.zeros((H, W), dtype=bool)
    elec = np.zeros((H, W), dtype=bool)
    weather = np.zeros((H, W), dtype=bool)
    enh = np.zeros((H, W), dtype=bool)
    banned = np.zeros((H, W), dtype=bool)
    shatter = np.zeros((H, W), dtype=bool)
    burn = np.zeros((H, W), dtype=bool)
    sticky = np.zeros((H, W), dtype=bool)
    guard = np.zeros((H, W), dtype=bool)
    bw_ok = np.zeros((H, W), dtype=bool)   # 黑白石（黑色珠）判斷成功的格子
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for r, c, patch in _cell_patches(hsv, geo["top"], geo["cell"], geo["left"]):
        if is_shattered(hsv, geo, r, c):   # 碎裂位置：黑洞，顏色看不到（0）
            shatter[r, c] = True
            continue
        ec = electric_color(hsv, geo, r, c)
        if ec:   # 電擊珠：先判斷，避免被當成攻下降心或冰
            board[r, c], elec[r, c] = ec, True
            continue
        fc = burning_color(hsv, geo, r, c)
        if fc:   # 燃燒地形：中心強光會被當成攻下降 / 心，顏色改看珠身；要在風化之前（中心也是白光）
            board[r, c], burn[r, c] = fc, True
            continue
        kc = sticky_color(img, hsv, geo, r, c, patch)
        if kc:   # 黏附地形：霧白光會被當成風化 / 攻下降，要在它們之前判斷
            board[r, c], sticky[r, c] = kc, True
            continue
        if is_condensed(img, hsv, geo, r, c):   # 雙重凝結：紅色寶石，會被當成火或冰
            board[r, c] = 10
            continue
        if is_condensed1(img, hsv, geo, r, c):  # 凝結剩一重：底部紅色寶石座
            board[r, c] = 11
            continue
        gc = guard_color(hsv, geo, r, c)
        if gc:   # 加護石：白色盾牌框會被當成冰
            board[r, c], guard[r, c] = gc, True
            enh[r, c] = is_enhanced(hsv, geo, r, c)   # 盾牌底下的強化符號照樣看得到（samples/guard19 19 顆都是強化）
            continue
        wc, wcore = weathered_info(hsv, geo, r, c)
        if wc and wcore < WEATHER_MIN_CORE:
            # 強化符石的大白符號（例如暗強化的白月亮）：不是風化，顏色用外圍判斷
            board[r, c], enh[r, c] = wc, True
            continue
        if wc and race_badge(hsv, geo, r, c):
            # 種族符石的強化符號也是白光（會被當成風化），但不是風化石：顏色用風化的判斷（一般規則會把發光的暗看成心）
            board[r, c] = wc
            enh[r, c] = is_enhanced(hsv, geo, r, c)
            continue
        if wc:   # 風化石：中間白色星芒，避免被當成冰
            board[r, c], weather[r, c] = wc, True
            continue
        nc = banned_color(gray, patch, geo, r, c) or ban_seal_color(gray, hsv, geo, r, c)
        if nc:   # 禁消珠：暗沉＋「⊘」，要在岩漿、冰等規則之前判斷
            board[r, c], banned[r, c] = nc, True
            continue
        bc = black_rune_color(gray, patch, geo, r, c)
        if bc:   # 黑色珠：黑白的，用外形判斷屬性（行為和一般符石一樣）
            board[r, c] = bc
            bw_ok[r, c] = True
            continue
        code, _, extra, lk = classify_patch(patch)
        if isinstance(extra, str) and extra == "atkdown":
            atk[r, c] = True
            board[r, c] = code
            continue
        if code == 9 and isinstance(extra, (int, np.integer)):
            under[r, c] = extra
        if not lk and is_ice_stage1(hsv, geo, r, c):
            ice1[r, c] = True
            if code == 9:
                code = int(under[r, c])   # 第 1 階段可以消除：用透出的顏色（看不出來則為 0）
                under[r, c] = 0
        board[r, c], locked[r, c] = code, lk
        # 強化符石：中間的符號是白色發光的（一般符石的符號是暗色）。
        # 實測珠子中心 40%：強化符石 白色 8%~25%、暗色 0%；一般符石 白色 ≤1%、暗色 1%~16%。
        if 1 <= code <= 6 and not lk and not ice1[r, c] and is_enhanced(hsv, geo, r, c):
            enh[r, c] = True
    # 種族符石的符號常是白色發光的（強化），會被當成冰 / 未知 → 有種族徽章的格子改用色相重新判斷
    # （samples/race/grey2.png：發白光的火 ×3、光 ×1 原本被看成冰）
    # 徽章的深色圓盤也會讓顏色較暗的珠子（木、火）黑色像素超過門檻，被當成石化（samples/green8：木 ×6、火 ×1 看成 8）
    for r, c, patch in _cell_patches(hsv, geo["top"], geo["cell"], geo["left"]):
        if board[r, c] in (0, 7, 8, 9) and not shatter[r, c] and race_badge(hsv, geo, r, c):
            hc = _hue_color(patch)
            if hc:
                board[r, c], under[r, c] = hc, 0
                enh[r, c] = is_enhanced(hsv, geo, r, c)   # 白光符號通常就是強化（samples/cross 的白光火）
    if bw_ok.sum() < BW_MIN_CELLS:
        # 瘴氣珠：綠點讓顏色被看成冰 / 看不到 / 別的顏色 → 排除綠色重新判斷（位置另外由 find_miasma 回報）
        for r, c, patch in _cell_patches(hsv, geo["top"], geo["cell"], geo["left"]):
            if not shatter[r, c] and miasma_cell(hsv, geo, r, c):
                mc = miasma_color(patch)
                if mc:
                    board[r, c], under[r, c] = mc, 0
                    for m in (locked, ice1, atk, elec, weather, banned, burn, sticky):
                        m[r, c] = False
        # 彩色盤面的音樂石（透明泡泡包著符石）、禁消石（心上蓋淡色 ⊘）：不能消除 → 0（會被當成冰 / 鎖定 / 看不到 / 一般心）
        for r in range(H):
            for c in range(W):
                if not shatter[r, c] and (music_bubble(hsv, geo, r, c) or ban_heart(hsv, gray, geo, r, c)):
                    board[r, c], under[r, c] = 0, 0
                    for m in (locked, ice1, atk, elec, weather, enh, banned, burn, sticky, guard):
                        m[r, c] = False
    if bw_ok.sum() >= BW_MIN_CELLS:
        # 黑白石盤面（敵人技能把整版變黑白）：音樂石 / 禁消石（不能消除）→ 0；種族徽章擋住外形的格子用遮掉徽章的外形比對
        for r in range(H):
            for c in range(W):
                if bw_ok[r, c]:
                    continue
                sp = bw_special(hsv, geo, r, c)
                col = 0 if sp else black_rune_masked(gray, geo, r, c)
                if sp or col:
                    board[r, c], under[r, c] = col, 0
                    # 有種族徽章的黑色珠中心很暗，會被當成碎裂位置
                    for m in (locked, ice1, atk, elec, weather, enh, banned, burn, sticky, guard, shatter):
                        m[r, c] = False
    if barrier_board(img, geo):
        # 結界地型：格線讓珠子變淡（尤其外圈），被看成冰 / 未知的格子改用色相重新判斷
        for r, c, patch in _cell_patches(hsv, geo["top"], geo["cell"], geo["left"]):
            if board[r, c] in (0, 9) and not shatter[r, c]:
                hc = _hue_color(patch)
                if hc:
                    board[r, c], under[r, c] = hc, 0
    return board, locked, under, ice1, atk, elec, weather, enh, banned, shatter, burn, sticky, guard


def read_board_ex(img, geo):
    """回傳 (盤面, 鎖定遮罩)。鎖定遮罩是 5x6 的 bool 陣列。"""
    board, locked = read_board_full(img, geo)[:2]
    return board, locked


def read_board(img, geo):
    return read_board_ex(img, geo)[0]


# ---------------------------------------------------------------- 輸出
def board_to_text(board, letters=False):
    table = LETTERS if letters else NAMES
    return "\n".join(" ".join(table[int(v)] for v in row) for row in board)


def board_to_c(board):
    rows = ",\n".join("    {" + ",".join(str(int(v)) for v in row) + "}" for row in board)
    return "int data[H][W] = {\n" + rows + "\n};"


def draw_debug(img, geo, board):
    out = img.copy()
    cell, top, left = geo["cell"], geo["top"], geo["left"]
    for r in range(H):
        for c in range(W):
            x0, y0 = int(left + c * cell), int(top + r * cell)
            x1, y1 = int(x0 + cell), int(y0 + cell)
            v = int(board[r, c])
            cv2.rectangle(out, (x0, y0), (x1, y1), DRAW_BGR[v], 3)
            cv2.putText(out, LETTERS[v], (x0 + 8, y0 + 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1.4, (0, 0, 0), 6)
            cv2.putText(out, LETTERS[v], (x0 + 8, y0 + 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1.4, (255, 255, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser(description="神魔之塔盤面辨識")
    ap.add_argument("--source", default="window", help="window（QtScrcpy 視窗）、adb 或圖片路徑")
    ap.add_argument("--recalibrate", action="store_true", help="重新偵測盤面位置")
    ap.add_argument("--watch", type=float, metavar="SEC", help="持續辨識，間隔秒數")
    ap.add_argument("--debug", metavar="PNG", help="輸出標註圖")
    ap.add_argument("--c", action="store_true", help="以 C 陣列格式輸出")
    args = ap.parse_args()

    img = grab(args.source)
    geo = load_or_locate(img, args.recalibrate)
    last = None
    while True:
        board = read_board(img, geo)
        if last is None or not np.array_equal(board, last):
            print(board_to_c(board) if args.c else board_to_text(board))
            unknown = int((board == 0).sum())
            if unknown:
                print(f"（有 {unknown} 格無法辨識）")
            print()
            last = board
        if args.debug:
            cv2.imwrite(args.debug, draw_debug(img, geo, board))
        if not args.watch:
            break
        time.sleep(args.watch)
        img = grab(args.source)
        if img.shape[:2] != (geo["height"], geo["width"]):  # 視窗大小改變 → 重新定位
            geo = load_or_locate(img)


if __name__ == "__main__":
    main()


def read_board_multi(imgs, geo=None):
    """多張畫面合併辨識（電擊珠會閃，單張容易看錯）。回傳格式同 read_board_full。
    - 電擊珠：在足夠多張（至少 1/4，最少 1 張）看到閃電就算；顏色用所有看到的畫面的票數加總決定。
    - 黏附地形：白光會閃，任一張看到就算（電擊珠之前判斷）。
    - 其他格子：(編碼, 鎖定, 冰1, 攻下降心) 多數決；冰下顏色取任一張有讀到的。"""
    from collections import Counter
    frames = []
    for img in imgs:
        g = geo or load_or_locate(img)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        frames.append((read_board_full(img, g), hsv, g))
    n = len(frames)
    board = np.zeros((H, W), dtype=int)
    locked = np.zeros((H, W), dtype=bool)
    under = np.zeros((H, W), dtype=int)
    ice1 = np.zeros((H, W), dtype=bool)
    atk = np.zeros((H, W), dtype=bool)
    elec = np.zeros((H, W), dtype=bool)
    weather = np.zeros((H, W), dtype=bool)
    enh = np.zeros((H, W), dtype=bool)
    banned = np.zeros((H, W), dtype=bool)
    shatter = np.zeros((H, W), dtype=bool)
    burn = np.zeros((H, W), dtype=bool)
    sticky = np.zeros((H, W), dtype=bool)
    guard = np.zeros((H, W), dtype=bool)
    need = max(1, n // 4)
    for r in range(H):
        for c in range(W):
            sk = [f for f in frames if f[0][11][r, c]]
            if sk:
                # 黏附地形的白光一明一暗：最暗時像冰、最亮時像攻下降，任一張看到就算，顏色用看到的那幾張多數決
                board[r, c] = Counter(int(f[0][0][r, c]) for f in sk).most_common(1)[0][0]
                sticky[r, c] = True
                continue
            seen = [f for f in frames if f[0][5][r, c]]
            if len(seen) >= need:
                # 顏色線索從「所有」畫面加總（沒在閃的畫面反而最看得清楚顏色）
                total = {"votes": Counter(), "blue": 0, "n": 0}
                for _, hsv, g in frames:
                    v = core_votes(hsv, g, r, c)
                    total["votes"].update(v["votes"])
                    total["blue"] += v["blue"]
                    total["n"] += v["n"]
                board[r, c], elec[r, c] = _votes_to_color(total), True
                continue
            key, _ = Counter((int(f[0][0][r, c]), bool(f[0][1][r, c]), bool(f[0][3][r, c]),
                              bool(f[0][4][r, c]), bool(f[0][6][r, c]), bool(f[0][7][r, c]),
                              bool(f[0][8][r, c]), bool(f[0][9][r, c]),
                              bool(f[0][10][r, c]), bool(f[0][11][r, c]),
                              bool(f[0][12][r, c]))
                             for f in frames).most_common(1)[0]
            (board[r, c], locked[r, c], ice1[r, c], atk[r, c], weather[r, c], enh[r, c], banned[r, c],
             shatter[r, c], burn[r, c], sticky[r, c], guard[r, c]) = key
            if key[0] == 9:
                under[r, c] = max((int(f[0][2][r, c]) for f in frames), default=0)
    return board, locked, under, ice1, atk, elec, weather, enh, banned, shatter, burn, sticky, guard


# ---------------------------------------------------------------- 是否在關卡中 / 盤面是否合理
def board_dimmed(img, geo=None):
    """關卡 / 波次切換（畫面中間出現「Battle 03/10」）時整個盤面會變暗：這時還不能轉珠，暗掉的珠子也會被看成岩漿、冰。
    判斷：盤面區域亮度的第 90 百分位 <150。
    實測：切換中 107~123；所有正常戰鬥盤面（含黑色珠、鎖定、?號珠盤面、消除動畫）≥181。"""
    g = geo or load_or_locate(img)
    y0, y1 = int(g["top"]), int(g["top"] + H * g["cell"])
    v = cv2.cvtColor(img[y0:y1], cv2.COLOR_BGR2HSV)[..., 2]
    return float(np.percentile(v, 90)) < 150


def in_battle(img, geo=None):
    """是否在戰鬥畫面：盤面正上方有粉紅色的血條。
    實測：戰鬥畫面血條區域粉紅像素 51%~64%；召喚獸背包等選單畫面約 2%。"""
    g = geo or load_or_locate(img)
    C, t, w = g["cell"], g["top"], img.shape[1]
    band = img[int(t - 0.22 * C):int(t - 0.08 * C), int(w * 0.12):int(w * 0.80)]
    if band.size == 0:
        return False
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    pinkm = ((hsv[:, 0] >= 150) | (hsv[:, 0] <= 10)) & (hsv[:, 1] > 80) & (hsv[:, 2] > 150)
    if pinkm.mean() >= 0.30:
        return True
    # 血量很少（2026-12-17 實機 10%：samples/lowhp）：血條空的部分是黑的，只剩最左端粉紅 → 舊版當成不在戰鬥，
    # 「敵人不見了」把場次多算兩次、等了 3 分鐘。改看：血條這一段幾乎都是粉紅或黑（≥0.7）且血條最左端
    # （畫面寬 9.5~11.5%，心形徽章右邊）粉紅 ≥0.5。低血量 0.81~0.84；其他不在戰鬥、這段很暗的畫面最左端都是 0
    dark = hsv[:, 2] < 45
    if (pinkm | dark).mean() < 0.7:
        return False
    le = img[int(t - 0.22 * C):int(t - 0.08 * C), int(w * 0.095):int(w * 0.115)]
    lh = cv2.cvtColor(le, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    left = (((lh[:, 0] >= 165) | (lh[:, 0] <= 15)) & (lh[:, 1] > 80) & (lh[:, 2] > 150)).mean()
    return left >= 0.5


def board_problems(board, ignore=()):
    """盤面不合理的地方（空的代表合理）：
    - 已經有三顆同色連成一線：等待轉珠時的盤面不會這樣，多半是辨識到消除 / 落珠動畫
    - 有無法辨識的格子"""
    problems = []
    b = board
    lines = 0
    for r in range(H):
        for c in range(W - 2):
            v = b[r][c]
            if 1 <= v <= 6 and b[r][c + 1] == v and b[r][c + 2] == v:
                lines += 1
    for c in range(W):
        for r in range(H - 2):
            v = b[r][c]
            if 1 <= v <= 6 and b[r + 1][c] == v and b[r + 2][c] == v:
                lines += 1
    if lines:
        problems.append(f"已有 {lines} 組三顆相連")
    unknown = int((np.asarray(board) == 0).sum()) - sum(1 for r, c in ignore if board[r][c] == 0)   # 碎裂位置本來就看不到
    if unknown:
        problems.append(f"{unknown} 格無法辨識")
    return problems


def is_qmark_board(img, geo=None, min_cells=15):
    """「?」號珠盤面：符石都被蓋成綠色的「?」圓球，要開始轉（移動一格）才會全部顯示。
    用 templates/qmark_cell.png 比對每一格，相似的格子 ≥ min_cells 就算。"""
    g = geo or load_or_locate(img)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "qmark_cell.png")
    tpl = cv2.imread(path)
    if tpl is None:
        return False
    C = int(g["cell"])
    q = int(C * 0.12)
    size = C - 2 * q
    tpl = cv2.resize(tpl, (size, size), interpolation=cv2.INTER_AREA)
    hits = 0
    for r in range(H):
        for c in range(W):
            y0, x0 = int(g["top"] + r * g["cell"]) + q, int(g["left"] + c * g["cell"]) + q
            cell = img[y0:y0 + size, x0:x0 + size]
            if cell.shape[:2] != tpl.shape[:2]:
                continue
            if cv2.matchTemplate(cell, tpl, cv2.TM_CCOEFF_NORMED)[0, 0] >= 0.75:
                hits += 1
    return hits >= min_cells


def _spark_levels(img, geo):
    """每一格「小顆、分散」的綠色 / 紅色火花像素比例（大片的同色是符石本體，不算）。"""
    # 只處理盤面那一段（上下各多留 0.2 格讓邊緣的火花完整），不用整張畫面轉 HSV、找連通區塊（快 2~3 倍）
    C = int(geo["cell"])
    y0 = max(0, int(geo["top"] - 0.2 * geo["cell"]))
    y1 = min(img.shape[0], int(geo["top"] + H * geo["cell"] + 0.2 * geo["cell"]))
    img = img[y0:y1]
    geo = dict(geo, top=geo["top"] - y0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    masks = {"red": (((h <= 8) | (h >= 172)) & (s > 150) & (v > 170)).astype(np.uint8),
             "green": ((h >= 40) & (h <= 85) & (s > 120) & (v > 170)).astype(np.uint8)}
    out = {}
    for name, m in masks.items():
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        area = stats[:, cv2.CC_STAT_AREA]
        keep = (area >= max(2, C * C * 0.0004)) & (area <= C * C * 0.02)
        keep[0] = False
        small = keep[lab]
        grid = np.zeros((H, W))
        # 只看格子外圈的上、下、左、右四條邊（火花會噴到符石本體外面；木珠紋路、強化心閃光在本體裡面）。
        # 火花從標記格往四周噴，所以標記格四邊都有；隔壁格只有面向它的那一邊有。
        # 分數 = 最弱的兩條邊相加，隔壁格（只有一邊）就會接近 0。
        q = int(C * 0.12)
        for r in range(H):
            for c in range(W):
                y0, x0 = int(geo["top"] + r * geo["cell"]), int(geo["left"] + c * geo["cell"])
                cell = small[y0:y0 + C, x0:x0 + C]
                sides = sorted([cell[:q, :].mean(), cell[-q:, :].mean(), cell[:, :q].mean(), cell[:, -q:].mean()])
                grid[r, c] = sides[0] + sides[1]
        out[name] = grid
    return out


def find_start_end(imgs, geo, board=None):
    """起結盾：綠色火花（加「GO」字）的格子是起點、紅色火花的格子是終點。回傳 (起點, 終點)，沒有就是 None。
    做法：只算小顆分散的火花（火珠、心珠本體是大片紅色，不算），多張畫面相加，取最多的格子，
    而且要明顯多於第二名（火花會稍微噴到隔壁格）。岩漿格（石化）的裂紋也是小紅點，排除。
    分數 = 格子外圈最弱的兩條邊的火花比例（見 _spark_levels）。
    實測（單張）：起點 0.032~0.114、終點 0.046~0.092，隔壁格大多 0；其他盤面都低於門檻 0.025。"""
    total = {"red": np.zeros((H, W)), "green": np.zeros((H, W))}
    for img in imgs:
        lv = _spark_levels(img, geo)
        for k in total:
            total[k] += lv[k]
    n = max(len(imgs), 1)
    if board is not None:   # 岩漿格、凝結（紅色寶石的白刻面線也像小紅點）不算
        lava = np.isin(np.asarray(board), (7, 8, 10, 11))
        for k in total:
            total[k][lava] = 0

    def pick(grid, minimum, ratio):
        flat = sorted(((grid[r, c] / n, (r, c)) for r in range(H) for c in range(W)), reverse=True)
        (best, cell), (second, _) = flat[0], flat[1]
        return cell if best >= minimum and best > second * ratio else None

    return pick(total["green"], 0.025, 1.0), pick(total["red"], 0.025, 1.0)


def _gold_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    return (h >= 14) & (h <= 30) & (s >= 70) & (s <= 140) & (v >= 145)


def puzzle_walls(img, geo):
    """拼圖盾的金色框線：每一條格線兩側（約 2~4 px）都有亮金色細線、中間是暗縫。
    格線位置可能偏幾個像素，所以在 ±8 px 內找。回傳 (垂直邊分數, 水平邊分數) 兩個 dict：
    垂直邊 (r, c) = (r, c) 與 (r, c+1) 之間；水平邊 (r, c) = (r, c) 與 (r+1, c) 之間。
    實測：有框的邊 0.7 以上；其他盤面所有邊都是 0。"""
    # 只轉盤面那一段（框線都在盤面內），其他地方填 False，座標不變
    y0 = max(0, int(geo["top"] - 0.1 * geo["cell"]))
    y1 = min(img.shape[0], int(geo["top"] + H * geo["cell"] + 0.1 * geo["cell"]))
    G = np.zeros(img.shape[:2], bool)
    G[y0:y1] = _gold_mask(img[y0:y1])
    C, t, left = geo["cell"], geo["top"], geo["left"]
    d1, d2 = max(1, int(C * 0.011)), max(2, int(C * 0.025))
    shift = max(3, int(C * 0.045))
    hh, ww = G.shape
    vert, horiz = {}, {}
    for r in range(H):
        y0, y1 = int(t + (r + 0.15) * C), int(t + (r + 0.85) * C)
        for c in range(W - 1):
            x = int(left + (c + 1) * C)
            best = 0.0
            for o in range(-shift, shift + 1):
                xa, xb = x + o - d2, x + o + d2 + 1
                if xa < 0 or xb > ww:
                    continue
                L = G[y0:y1, x + o - d2:x + o - d1 + 1].any(axis=1)
                Rr = G[y0:y1, x + o + d1:x + o + d2 + 1].any(axis=1)
                best = max(best, float((L & Rr).mean()))
            vert[(r, c)] = best
    for r in range(H - 1):
        y = int(t + (r + 1) * C)
        for c in range(W):
            x0, x1 = int(left + (c + 0.15) * C), int(left + (c + 0.85) * C)
            best = 0.0
            for o in range(-shift, shift + 1):
                ya, yb = y + o - d2, y + o + d2 + 1
                if ya < 0 or yb > hh:
                    continue
                U = G[y + o - d2:y + o - d1 + 1, x0:x1].any(axis=0)
                D = G[y + o + d1:y + o + d2 + 1, x0:x1].any(axis=0)
                best = max(best, float((U & D).mean()))
            horiz[(r, c)] = best
    return vert, horiz


_BOMB_TPL = None


def race_badge(hsv, geo, r, c, shielded=False):
    """種族符石：珠子右上角的圓形種族徽章（深色圓盤＋金色外圈，中間白色的種族符號，符號依種族不同）。
    只看外圈金色和圓盤深色，不看中間的符號 → 每個種族都適用。
    徽章中心在格子左上角往右 149、往下 46 px（1080 寬），外圈半徑 33~39、圓盤半徑 ≤27；最右欄的徽章會被畫面邊緣切掉一點。
    實測（samples/race/r3.png，11 顆）：金色外圈 0.58~0.61、圓盤深色+白 0.90；
    其他格子圓盤 ≥0.82 時金色外圈最多 0.43（消除動畫中的截圖）→ 門檻 金 ≥0.50 且 圓盤 ≥0.82。
    shielded（加護石）：半透明白盾牌蓋住徽章，金 0.34~0.41、圓盤 0.56~0.59（samples/guard19、cross2）；
    沒有種族的加護石金 ≤0.23（samples/guard/g0）→ 門檻 金 ≥0.30 且 圓盤 ≥0.50。"""
    C = geo["cell"]
    k = C / 180.0
    Hh, Ww = hsv.shape[:2]
    yy, xx = np.mgrid[-42:43, -42:43] * k
    rr = np.hypot(yy, xx)
    ring_m, disk_m = (rr >= 33 * k) & (rr <= 39 * k), rr <= 27 * k
    best = 0.0, 0.0
    for dy in range(-6, 7, 3):
        for dx in range(-6, 7, 3):
            cx = geo["left"] + c * C + (149 + dx) * k
            cy = geo["top"] + r * C + (46 + dy) * k
            Y, X = (cy + yy).astype(int), (cx + xx).astype(int)
            ok = (X >= 0) & (X < Ww) & (Y >= 0) & (Y < Hh)
            p = hsv[Y.clip(0, Hh - 1), X.clip(0, Ww - 1)]
            ring, disk = ok & ring_m, ok & disk_m
            if not ring.any() or not disk.any():
                continue
            gold = (p[..., 0] >= 12) & (p[..., 0] <= 35) & (p[..., 1] >= 50) & (p[..., 2] >= 110)
            dark = (p[..., 2] < 90) | ((p[..., 1] < 60) & (p[..., 2] > 190))
            g, d = float(gold[ring].mean()), float(dark[disk].mean())
            if g * d > best[0] * best[1]:
                best = g, d
    if shielded:
        return best[0] >= 0.30 and best[1] >= 0.50
    return best[0] >= 0.50 and best[1] >= 0.82


def _nfold(hsv, cx, cy, k, ns=(6, 8)):
    """以 (cx, cy) 為中心繞圈取亮度，回傳 {n: 「每圈 n 個週期」的成分佔全部變化的比例}（取半徑 9~19 px 中最大的）。
    流光的 8 角星 / 6 角星對應的 n 很高（8 角 0.62~0.86；6 角 0.93、它的 8 只有 0.05），圓形的黑洞、黑色珠很低（≤0.38）。"""
    th = np.radians(np.arange(0, 360, 3))
    Hh, Ww = hsv.shape[:2]
    best = {n: 0.0 for n in ns}
    for rad in (9, 11, 13, 15, 17, 19):
        X = (cx + rad * k * np.cos(th)).astype(int).clip(0, Ww - 1)
        Y = (cy + rad * k * np.sin(th)).astype(int).clip(0, Hh - 1)
        v = hsv[Y, X, 2].astype(float)
        if v.std() < 1:
            continue
        f = np.abs(np.fft.rfft(v - v.mean()))
        tot = np.sqrt((f[1:] ** 2).sum()) + 1e-6
        for n in ns:
            best[n] = max(best[n], f[n] / tot)
    return best


def find_streamer(img, geo=None):
    """流光符號：某一顆珠子左上角的星形（目前 8 角；也有 4 角的），每回合隨機出現在一格。
    每個角是暗灰色（還沒充能，淺色描邊）或亮藍色（已充能）；消除那顆珠子會多 1 角能量，全部藍色 = 能量滿，
    這時轉珠最後可以移到選定的角色牌上放開（使用流光牌的能力）。
    星星中心在格子左上角往右 32、往下 42 px（1080 寬）：中心是純黑（亮度 0），盤面其他地方最暗的背景約 30~40。
    → 半徑 5 px 內亮度 <15 佔 ≥80% 就是星星；角在半徑 12~26 px，8 個扇形（每 45°）藍色（色相 92~110、飽和 ≥170、
    亮 ≥180）≥30% 就是亮的角。
    實測：samples/race/r3.png 8 角全藍（扇形藍 0.59~0.83）；samples/race/grey*.png 8 角全灰（暗灰 V≈41，藍 0）。
    碎裂位置的黑洞、黑色珠也有純黑的點 → 再看星形：繞中心一圈（半徑 9~19 px）的亮度，8 個週期的成分佔比 ≥0.5
    （_nfold；實測星星 0.62~0.86，黑洞 / 黑色珠 ≤0.38）。
    6 角星（samples/star6，6 角全藍）：一樣的位置、中心黑；6 週期 0.93 → 角數取 6 / 8 週期比較大的那個。
    亮的角 = 半徑 8~30 px 內分開的亮藍色塊（角和角之間有黑線隔開；面積 ≥25 px），不看方向（6 角星的角不在 45° 扇形上）。
    實測 8 角全藍 8 塊（35~138 px）、6 角全藍 6 塊（162~194 px）。4 角星還沒看過（不偵測）。
    回傳 {"cell": (r, c), "lit": 亮的角數, "points": 6 或 8, "full": 全部的角都藍}；沒有星星回傳 None。"""
    g = geo or load_or_locate(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    k = g["cell"] / 180.0
    yy, xx = np.mgrid[-30:31, -30:31] * k
    rr = np.hypot(yy, xx)
    ang = (np.degrees(np.arctan2(yy, xx)) + 360) % 360
    core = rr <= 5 * k
    ring = (rr >= 8 * k) & (rr <= 30 * k)
    min_area = 25 * k * k
    best = None
    for r in range(H):
        for c in range(W):
            for dy in range(-6, 7, 2):
                for dx in range(-6, 7, 2):
                    cx = g["left"] + c * g["cell"] + (32 + dx) * k
                    cy = g["top"] + r * g["cell"] + (42 + dy) * k
                    Y = (cy + yy).astype(int).clip(0, hsv.shape[0] - 1)
                    X = (cx + xx).astype(int).clip(0, hsv.shape[1] - 1)
                    p = hsv[Y, X]
                    black = float((p[..., 2] < 15)[core].mean())
                    if black < 0.8:
                        continue
                    fold = _nfold(hsv, cx, cy, k)
                    pts = max(fold, key=fold.get)
                    if fold[pts] < 0.5:
                        continue
                    blue = (p[..., 0] >= 92) & (p[..., 0] <= 110) & (p[..., 1] >= 170) & (p[..., 2] >= 180) & ring
                    n, _, stats, _ = cv2.connectedComponentsWithStats(blue.astype(np.uint8), 8)
                    lit = min(pts, int((stats[1:, 4] >= min_area).sum()))
                    # 位置取星形週期最明顯的（真正的中心；偏幾 px 時 8 角星會出現假的 6 週期 ≈0.5，部分充能時更明顯）
                    if best is None or fold[pts] > best[0]:
                        best = (fold[pts], lit, (r, c), pts)
    if best is None:
        return None
    _, lit, cell, pts = best
    return {"cell": cell, "lit": lit, "points": pts, "full": lit >= pts}


def find_noclear(img, geo=None):
    """黑白石盤面上不能消除、可以移動的珠子：{(r, c): "music" 音樂石 / "ban" 禁消石}。
    整版黑色珠 ≥ BW_MIN_CELLS 格才看（和 read_board_full 一樣），read_board_full 把這些格子讀成 0。"""
    g = geo or load_or_locate(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    n = sum(1 for r, c, patch in _cell_patches(hsv, g["top"], g["cell"], g["left"])
            if black_rune_color(gray, patch, g, r, c))
    if n < BW_MIN_CELLS:   # 彩色盤面：音樂石（泡泡）、禁消石（心上的 ⊘）
        out = {}
        for r in range(H):
            for c in range(W):
                if music_bubble(hsv, g, r, c):
                    out[(r, c)] = "music"
                elif ban_heart(hsv, gray, g, r, c):
                    out[(r, c)] = "ban"
        return out
    out = {}
    for r in range(H):
        for c in range(W):
            sp = bw_special(hsv, g, r, c)
            if sp:
                out[(r, c)] = sp
    return out


_SEAL = None


def find_seals(img, geo=None):
    """虛印珠：珠子右上角紫色圓框＋淡粉色花的徽章（跟著珠子走）。消除 10 顆 HP 歸 0 → 一律不要消。
    回傳 {(r, c)}。徽章中心在格子 (145/180, 45/180)、半徑 37/180；templates/seal_badge.png（BGR＋圓形遮罩）
    在中心 ±5 px 內比對（標準化相關）：虛印珠 0.98~1.00，其他所有截圖的格子 ≤0.30 → ≥0.6。
    樣本 samples/virtual/v0~2（3 顆，都在光珠上）。"""
    global _SEAL
    if _SEAL is None:
        t = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "seal_badge.png"),
                       cv2.IMREAD_UNCHANGED)
        if t is None:
            return set()
        _SEAL = (t[:, :, :3], (t[:, :, 3] > 128).astype(np.uint8))
    g = geo or load_or_locate(img)
    C = g["cell"]
    size = max(8, int(round(_SEAL[0].shape[0] * C / 180)))
    t = cv2.resize(_SEAL[0], (size, size), interpolation=cv2.INTER_AREA)
    m = cv2.resize(_SEAL[1], (size, size), interpolation=cv2.INTER_NEAREST)
    out = set()
    for r in range(H):
        for c in range(W):
            cx, cy = int(g["left"] + c * C + 145 / 180 * C), int(g["top"] + r * C + 45 / 180 * C)
            w = size // 2 + 5
            win = img[max(0, cy - w):cy + w, max(0, cx - w):min(img.shape[1], cx + w)]
            if win.shape[0] < size or win.shape[1] < size:
                continue
            res = np.nan_to_num(cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED, mask=m), nan=0, posinf=0, neginf=0)
            if float(res.max()) >= 0.6:
                out.add((r, c))
    return out


def find_miasma(img, geo=None):
    """瘴氣珠的位置 {(r, c)}（不能經過）。見 miasma_cell。"""
    g = geo or load_or_locate(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return {(r, c) for r in range(H) for c in range(W) if miasma_cell(hsv, g, r, c)}


def find_card_zone(img, geo=None):
    """角色地型盾的「地型」：格子四個角落各有一個黃色 L 形框。回傳 {(r, c)}。
    每個角落 7% x 7% 的方塊裡黃色（色相 15~40、飽和 ≥100、亮度 ≥120）的比例，四角都 ≥0.9 才算
    （實測地型格 0.92~1.00；框會跨到隔壁格的角落 → 隔壁 ≤0.70；光珠碰不到角落；其他截圖四角最小值 ≤0.50）。
    樣本 samples/cardzone/z0~2（6 格）。"""
    g = geo or load_or_locate(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    C = g["cell"]
    n = int(C)
    k = max(4, int(0.07 * n))
    out = set()
    for r in range(H):
        for c in range(W):
            y0, x0 = int(g["top"] + r * C), int(g["left"] + c * C)
            p = hsv[y0:y0 + n, x0:x0 + n]
            if p.shape[:2] != (n, n):
                continue
            yel = (p[..., 0] >= 15) & (p[..., 0] <= 40) & (p[..., 1] >= 100) & (p[..., 2] >= 120)
            if min(yel[:k, :k].mean(), yel[:k, -k:].mean(), yel[-k:, :k].mean(), yel[-k:, -k:].mean()) >= 0.9:
                out.add((r, c))
    return out


CARD_HUE = {1: 105, 2: 3, 3: 47, 4: 24, 5: 141, 6: 165}   # 角色卡上緣框的色相（火、心沒看過，用符石的）


def card_colors(img, geo=None):
    """上方 6 張角色卡的屬性（拖曳人物卡起手時手上拿的顏色）：卡片上緣框（盤面上緣往上 1.23 格、卡片中間 42~78%）
    飽和 >90、亮度 >90 的平均色相，取最近的 CARD_HUE（差 >15 → 0 不知道）。
    實測 samples/cardzone：光 23~25、暗 140~142、水 104~105、木 46~47。回傳長度 6 的 list。"""
    g = geo or load_or_locate(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    C = g["cell"]
    y0 = int(g["top"] - 1.23 * C)
    out = []
    for c in range(W):
        x0 = int(g["left"] + c * C)
        p = hsv[max(0, y0):max(0, y0) + max(3, int(C * 0.035)), x0 + int(0.42 * C):x0 + int(0.78 * C)].reshape(-1, 3)
        s = p[(p[:, 1] > 90) & (p[:, 2] > 90)]
        if len(s) < 20:
            out.append(0)
            continue
        h = _circular_mean_hue(s[:, 0])
        k = min(CARD_HUE, key=lambda q: _hue_dist(h, CARD_HUE[q]))
        out.append(k if _hue_dist(h, CARD_HUE[k]) <= 15 else 0)
    return out


_BUOY = None


def find_buoys(img, geo=None):
    """起動浮標：角色卡上浮著的金色菱形（會上下飄）→ 只能從有浮標的角色卡起手（人物卡起點）。回傳 {欄 0~5}。
    templates/buoy.png（從 samples/buoy/b0 第 4 張卡切的，遮罩 = 菱形）在每張卡那一欄、盤面上緣往上 1.75~0.45 格的範圍比對：
    浮標 0.86~1.00（飄到卡片上方的也找得到），其他卡 / 其他截圖 ≤0.42 → ≥0.65。"""
    global _BUOY
    if _BUOY is None:
        t = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "buoy.png"), cv2.IMREAD_UNCHANGED)
        if t is None:
            return set()
        _BUOY = (t[:, :, :3], (t[:, :, 3] > 128).astype(np.uint8))
    g = geo or load_or_locate(img)
    C = g["cell"]
    k = C / 180
    t = cv2.resize(_BUOY[0], None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    m = cv2.resize(_BUOY[1], (t.shape[1], t.shape[0]), interpolation=cv2.INTER_NEAREST)
    y0, y1 = max(0, int(g["top"] - 1.75 * C)), int(g["top"] - 0.45 * C)
    out = set()
    for c in range(W):
        x0 = int(g["left"] + c * C)
        win = img[y0:y1, x0:x0 + int(C)]
        if win.shape[0] < t.shape[0] or win.shape[1] < t.shape[1]:
            continue
        r = np.nan_to_num(cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED, mask=m), nan=0, posinf=0, neginf=0)
        if float(r.max()) >= 0.65:
            out.add(c)
    return out


def read_board_hue(img, geo=None):
    """只看色相的盤面（起動浮標時整個盤面蓋一層灰暗，一般判斷會變成冰 / 鎖定；色相不受影響）。
    samples/buoy：30/30 正確。看不出來的格子是 0。特殊符石（鎖定、強化…）在這種盤面看不到。"""
    g = geo or load_or_locate(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    b = np.zeros((H, W), dtype=int)
    for r, c, patch in _cell_patches(hsv, g["top"], g["cell"], g["left"]):
        b[r, c] = _hue_color(patch) or 0
    return b


def is_blood_domain(img, geo=None):
    """全版血域地型：整個盤面蓋一層暗紅（board_dimmed 也會成立），但**可以轉珠**，不是關卡切換。
    判斷：30 格的 42 個交界處（珠子之間的背景，12/60 格寬的小方塊）暗紅像素（色相 ≤8 或 ≥172、飽和 ≥170、亮度 20~130）平均 ≥0.5，
    而且盤面亮度第 90 百分位 ≥65（血域 83~85；再暗就是關卡切換又蓋一層）。
    實測 samples/blood/b0~3：0.90~0.93；其他 972 張截圖 ≤0.13。"""
    g = geo or load_or_locate(img)
    t, l, C = int(g["top"]), int(g["left"]), g["cell"]
    bd = img[t:t + int(H * C), l:l + int(W * C)]
    if bd.size == 0:
        return False
    hsv = cv2.cvtColor(cv2.resize(bd, (360, 300), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if np.percentile(v, 90) < 65:
        return False
    red = ((h <= 8) | (h >= 172)) & (s >= 170) & (v >= 20) & (v <= 130)
    return float(np.mean([red[max(0, r * 60 - 6):r * 60 + 6, max(0, c * 60 - 6):c * 60 + 6].mean()
                          for r in range(H + 1) for c in range(W + 1)])) >= 0.5


def read_board_blood(img, geo=None):
    """血域地型盤面的顏色：暗紅蓋在珠子上，色相全部偏紅 → 看格子中間一半的 B / G / R 平均互相差多少（血域一明一暗，中位數會跳）。
    看不出來、禁消石（⊘）是 0；心珠沒有樣本（多半是 0）。特殊符石看不到。samples/blood/b0~3：30 格都對。"""
    g = geo or load_or_locate(img)
    out = np.zeros((H, W), dtype=int)
    C = g["cell"]
    for r in range(H):
        for c in range(W):
            y0, x0 = g["top"] + r * C, g["left"] + c * C
            patch = img[int(y0 + C / 4):int(y0 + C * 3 / 4), int(x0 + C / 4):int(x0 + C * 3 / 4)]
            B_, G_, R_ = patch.reshape(-1, 3).mean(axis=0)
            if R_ - G_ <= 32 and B_ >= 24 and B_ - G_ >= -6:
                out[r, c] = 1                       # 水：藍 40~53，紅只比綠多 7~16
            elif R_ - G_ <= 25 and G_ - B_ >= 12:
                out[r, c] = 3                       # 木：紅 − 綠 −7~18，綠 − 藍 19~32
            elif G_ - B_ >= 9:
                out[r, c] = 4                       # 光：紅 − 綠 35~47，綠 − 藍 14~39
            elif B_ - G_ >= 14:
                out[r, c] = 5                       # 暗：藍 − 綠 18~40（禁消石 4~9）
            elif B_ <= 13 and abs(B_ - G_) <= 6 and R_ >= 45:
                out[r, c] = 2                       # 火：藍 6~7（禁消石 23~33）
    return out


def scorch_cell(cell):
    """灼熱地型：珠子上蓋一對黑紅色、帶橘黃火焰的翅膀（2026-12-16 實機 samples/scorch，第 1、6 欄）。
    看格子中間 70%：深色（亮度 <70、飽和 >60）0.18~0.33（實測 0.22~0.27）、橘黃火焰（色相 5~30、飽和 ≥150、亮度 ≥180）≥0.14
    （實測 0.17~0.36）、細紋（灰階減高斯模糊 σ2 的平均差）5~10（實測 6.1~8.1）。其他所有戰鬥截圖只有連擊文字動畫的格子接近
    （細紋 16~19 或火焰 ≤0.12）。"""
    h, s, v = [x.astype(int) for x in cv2.split(cv2.cvtColor(cell, cv2.COLOR_BGR2HSV))]
    n = cell.shape[0]
    m = slice(int(n * .15), int(n * .85))
    hh, ss, vv = h[m, m], s[m, m], v[m, m]
    dark = ((vv < 70) & (ss > 60)).mean()
    flame = ((hh >= 5) & (hh <= 30) & (ss >= 150) & (vv >= 180)).mean()
    g = cv2.cvtColor(np.ascontiguousarray(cell[m, m]), cv2.COLOR_BGR2GRAY).astype(float)
    tex = np.abs(g - cv2.GaussianBlur(g, (0, 0), 2 * n / 180)).mean()
    return 0.18 <= dark <= 0.33 and flame >= 0.14 and 5 <= tex <= 10


def scorch_color(cell):
    """灼熱地型底下的珠子顏色：翅膀沒蓋到的邊緣和中間縫隙。飽和 ≥110、亮度 ≥130 的像素的色相：
    木 35~75、水 85~130、暗 140~159、心 160~180 各自 ≥ 一定比例；剩下火 / 光（翅膀火焰也是紅橘色）→ 色相 <10 比 10~19 多兩倍以上 = 火
    （實測火 70:19、光 42:43）。看不出來回傳 0。"""
    h, s, v = [x.astype(int) for x in cv2.split(cv2.cvtColor(cell, cv2.COLOR_BGR2HSV))]
    k = max(1, cell.shape[0] // 15)
    m = (s >= 110) & (v >= 130)
    m[:k] = m[-k:] = False
    m[:, :k] = m[:, -k:] = False
    hv = h[m]
    if hv.size < 50:
        return 0
    f = lambda a, b: float(((hv >= a) & (hv < b)).mean())
    if f(35, 76) >= 0.06:
        return 3
    if f(85, 131) >= 0.06:
        return 1
    if f(140, 160) >= 0.08:
        return 5
    if f(160, 181) >= 0.15:
        return 6
    return 2 if f(0, 10) >= 2 * f(10, 20) else 4


def find_scorch(img, geo=None):
    """灼熱地型的格子 → {(r, c): 底下珠子的顏色}。"""
    g = geo or load_or_locate(img)
    out = {}
    C = g["cell"]
    for r in range(H):
        for c in range(W):
            y0, x0 = int(g["top"] + r * C), int(g["left"] + c * C)
            cell = img[y0:y0 + int(C), x0:x0 + int(C)]
            if cell.shape[0] >= 20 and cell.shape[1] >= 20 and scorch_cell(cell):
                out[(r, c)] = scorch_color(cell)
    return out


def seal_array_color(cell):
    """封印石陣底下的珠子顏色：光帶只蓋住格子中間，看下緣（高 78~93%、寬 28~72%）飽和像素的平均色相。
    實測（samples/seal_array 三張）：水 102~105、火 175~176、木 68~77、光 15~17、心 154~166、強化心 175~177；暗還沒看過
    （一般盤面 134~141）。火和強化心色相一樣（強化火下緣也發白，飽和比例 0.82~0.91 分不開；2026-12-22 實機強化火都讀成心）
    → 看上緣（高 8~19%、寬 28~61%，光帶和種族徽章都蓋不到）飽和的紅色像素：火 0.20~0.39（強化也是）、心 0。看不出來回傳 0。"""
    n = cell.shape[0]
    hsv = cv2.cvtColor(cell[int(n * .78):int(n * .93), int(n * .28):int(n * .72)], cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    m = (hsv[:, 1] >= 110) & (hsv[:, 2] >= 90)
    if m.mean() < 0.15:
        return 0
    a = hsv[m, 0] * np.pi / 90
    h = (np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) / 2) % 180
    if h >= 168 or h < 10:
        t = cv2.cvtColor(cell[int(n * .08):int(n * .19), int(n * .28):int(n * .61)], cv2.COLOR_BGR2HSV).astype(int)
        red = ((t[..., 0] <= 22) | (t[..., 0] >= 172)) & (t[..., 1] >= 110) & (t[..., 2] >= 90)
        return 2 if red.mean() >= 0.10 else 6
    return 4 if h < 39 else 3 if h < 88 else 1 if h < 122 else 5 if h < 149 else 6


def find_seal_array(img, geo=None):
    """封印石陣地型（使用者 2026-12-22；實機 samples/seal_array，第 4、5 列）：整列蓋一條會左右流動的亮藍色符文光帶，
    中間圓圈的數字 = 還維持幾回合，數完就解除。→ {(r, c): 底下珠子的顏色}。
    整列判斷亮藍色（色相 88~112、飽和 ≥60、亮度 ≥200）：中間 25~61% 高 ≥0.5（實測 0.6~0.8）、上下緣 ≤0.12（0~0.03）、
    珠子之間的縫隙（珠子本身再藍也不會有）平均 ≥0.4（0.57~0.63）。只看過橫的整列。"""
    g = geo or load_or_locate(img)
    C, out = g["cell"], {}
    for r in range(H):
        y0, x0 = int(g["top"] + r * C), int(g["left"])
        row = img[y0:y0 + int(C), x0:x0 + int(C * W)]
        if row.shape[0] < 20 or row.shape[0] < int(C) - 2:
            continue
        h, s, v = cv2.split(cv2.cvtColor(row, cv2.COLOR_BGR2HSV))
        cy = (h >= 88) & (h <= 112) & (s >= 60) & (v >= 200)
        a, b, k, w = int(C * .25), int(C * .61), int(C * .08), max(1, int(C * .067))
        if cy[a:b].mean() < 0.5 or max(cy[:k].mean(), cy[-k:].mean()) > 0.12:
            continue
        if np.mean([cy[a:b, int(c * C) - w:int(c * C) + w].mean() for c in range(1, W)]) < 0.4:
            continue
        for c in range(W):
            out[(r, c)] = seal_array_color(row[:, int(c * C):int((c + 1) * C)])
    return out


def find_holes(img, geo=None, board=None):
    """黑洞地形：珠子後面（格子背景）有一圈深紫色漩渦。可以正常轉珠、經過，但轉珠不能在黑洞格結束。
    回傳 {(r, c)}。判斷（1080 寬，實測 samples/hole/h0~2，6 格）：
    - 格子四邊各 12% 寬的邊條裡「深紫」像素（色相 125~165、飽和 ≥60、亮度 35~140）的比例，取第二低的那條邊
      （漩渦在珠子四周；隔壁黑洞噴過來的只會在一邊）：黑洞 0.21~0.52，同盤其他格 ≤0.08，其他截圖的穩定盤面 ≤0.14 → ≥0.18
    - 珠子中心 40% 的深紫 <0.10：鎖定的暗、變淡發灰的珠子本身就是灰紫色會滿到邊（0.20），黑洞的漩渦只在背景
    - 那格要讀得到一般顏色（board 1~6）
    消除爆炸動畫的紫色碎片會到 0.33（samples/burst），那種盤面本來就不採用（有三連 / 無法辨識）；誤判也只是不在那格結束。
    沒看過暗珠在黑洞上（暗珠的月亮是深紫，可能被中心條件排除）。"""
    g = geo or load_or_locate(img)
    if board is None:
        board = read_board_full(img, g)[0]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    out = set()
    for r in range(H):
        for c in range(W):
            if not 1 <= board[r, c] <= 6:
                continue
            C = g["cell"]
            y0, x0 = int(g["top"] + r * C), int(g["left"] + c * C)
            p = hsv[y0:y0 + int(C), x0:x0 + int(C)]
            n = p.shape[0]
            if n < 10 or p.shape[1] < 10:
                continue
            w, q = int(n * 0.12), int(n * 0.3)
            m = (p[..., 0] >= 125) & (p[..., 0] <= 165) & (p[..., 1] >= 60) & (p[..., 2] >= 35) & (p[..., 2] <= 140)
            side2 = sorted([m[:w].mean(), m[-w:].mean(), m[:, :w].mean(), m[:, -w:].mean()])[1]
            if side2 >= 0.18 and m[q:n - q, q:n - q].mean() < 0.10:
                out.add((r, c))
    return out


def find_race(img, geo=None):
    """所有種族符石的位置（5x6 bool）。"""
    g = geo or load_or_locate(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    out = np.zeros((H, W), dtype=bool)
    for r in range(H):
        for c in range(W):
            out[r, c] = race_badge(hsv, g, r, c) or (bool(guard_color(hsv, g, r, c))
                                                    and race_badge(hsv, g, r, c, shielded=True))
    return out


_EB_TPL = None


def elec_ban_cell(img, hsv, geo, r, c):
    """電擊＋禁止珠（2026-12-17 實機 samples/elec_ban/e0~2，第 5 欄 5 格）：淡白透明的珠子＋淡紅「⊘」，外圈藍色閃電在跑。
    一般判斷會看成冰 / 未知 / 心，每張都不一樣。三個條件都要：
    外圈（半徑 >38%）藍色閃電（色相 95~130、S≥100、V≥170）≥0.25（實測 0.31~0.63；水珠 ≈0.23）、
    中心 20% 飽和度 <100 且亮度 >220（淡白：17~72 / 235~245）、
    中間 70% 縮 64x64 BGR 和 templates/elec_ban.png（e0 五格平均）相關 ≥0.6（實測 0.77~0.90；
    符合前兩個條件的其他 954 張截圖格子最多 0.44）。"""
    global _EB_TPL
    if _EB_TPL is None:
        t = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "elec_ban.png"))
        if t is None:
            return False
        _EB_TPL = _normalize(t.astype(np.float32))
    n = int(geo["cell"])
    y0, x0 = int(geo["top"] + r * geo["cell"]), int(geo["left"] + c * geo["cell"])
    hc = hsv[y0:y0 + n, x0:x0 + n]
    h, s, v = (hc[..., i].astype(int) for i in range(3))
    yy, xx = np.mgrid[:n, :n]
    d = np.hypot(yy - n / 2, xx - n / 2) / n
    blue = (h >= 95) & (h <= 130) & (s >= 100) & (v >= 170)
    core = d < 0.2
    if blue[d > 0.38].mean() < 0.25 or s[core].mean() >= 100 or v[core].mean() <= 220:
        return False
    q = int(n * 0.15)
    x = cv2.resize(img[y0 + q:y0 + n - q, x0 + q:x0 + n - q], (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    return float((_normalize(x) * _EB_TPL).mean()) >= 0.6


def find_elec_ban(img, geo=None):
    """電擊＋禁止珠的格子 {(r, c)}：不能碰、不能消（和炸彈一樣當障礙）。"""
    g = geo or load_or_locate(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return {(r, c) for r in range(H) for c in range(W) if elec_ban_cell(img, hsv, g, r, c)}


def find_bombs(img, geo=None):
    """炸彈：灰色六角形金屬地雷、中間紅點，蓋在珠子上。不可觸碰（路徑不能經過、不能當起點）。
    回傳 {(r, c)}。判斷：整格灰階縮成 64x64 和 templates/bomb.png 的相關係數 ≥0.85。
    實測：炸彈 0.94~0.98；其他所有截圖的格子最多 0.67。"""
    global _BOMB_TPL
    if _BOMB_TPL is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "bomb.png")
        t = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if t is None:
            return set()
        _BOMB_TPL = _normalize(t)
    g = geo or load_or_locate(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    C = int(g["cell"])
    out = set()
    for r in range(H):
        for c in range(W):
            y0, x0 = int(g["top"] + r * g["cell"]), int(g["left"] + c * g["cell"])
            x = _normalize(cv2.resize(gray[y0:y0 + C, x0:x0 + C], (64, 64), interpolation=cv2.INTER_AREA))
            if float((x * _BOMB_TPL).mean()) >= 0.85:   # 兩邊都標準化過，平均乘積就是相關係數
                out.add((r, c))
    return out


def find_wind_columns(img, geo=None):
    """爆風地形：整欄被灰色旋風蓋住，那一欄的珠子不能移動、不能碰（路徑不能經過、不能當起點）。
    一般在最左或最右一欄，有時兩邊同時出現。回傳被蓋住的欄（0 和 / 或 5）。
    實測：爆風那一欄灰色（S<70、亮度 90~235）69~75%，旁邊那欄 4~7%；
    其他所有盤面最邊的欄最多 38%（黑色珠盤面，但它旁邊的欄也是灰的 ≥42%）。"""
    g = geo or load_or_locate(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    C, y0 = int(g["cell"]), int(g["top"])

    def gray(c):
        x0 = int(g["left"] + c * g["cell"])
        p = hsv[y0:y0 + H * C, x0:x0 + C].reshape(-1, 3)
        return float(((p[:, 1] < 70) & (p[:, 2] >= 90) & (p[:, 2] <= 235)).mean())

    return [edge for edge, inner in ((0, 1), (W - 1, W - 2)) if gray(edge) >= 0.5 and gray(inner) < 0.25]


def find_puzzle_zone(img, geo=None, wall_min=0.35):
    """拼圖盾的限制區域：金色框線當牆，把盤面分成幾塊，取被框起來的那一塊（3 格以上、不是最大塊）。
    沒有框線回傳空集合。"""
    g = geo or load_or_locate(img)
    vert, horiz = puzzle_walls(img, g)
    if max(list(vert.values()) + list(horiz.values()) + [0]) < wall_min:
        return set()
    seen, comps = set(), []
    for r0 in range(H):
        for c0 in range(W):
            if (r0, c0) in seen:
                continue
            comp, stack = set(), [(r0, c0)]
            seen.add((r0, c0))
            while stack:
                r, c = stack.pop()
                comp.add((r, c))
                nbrs = []
                if c + 1 < W and vert[(r, c)] < wall_min: nbrs.append((r, c + 1))
                if c > 0 and vert[(r, c - 1)] < wall_min: nbrs.append((r, c - 1))
                if r + 1 < H and horiz[(r, c)] < wall_min: nbrs.append((r + 1, c))
                if r > 0 and horiz[(r - 1, c)] < wall_min: nbrs.append((r - 1, c))
                for n in nbrs:
                    if n not in seen:
                        seen.add(n)
                        stack.append(n)
            comps.append(comp)
    if len(comps) < 2:
        return set()
    comps.sort(key=len)
    zone = comps[0]
    return zone if len(zone) >= 3 else set()
