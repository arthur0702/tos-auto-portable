"""敵人技能圖示辨識：每隻敵人「CD n」下面那一排小圖示 → 對應的轉珠條件。

圖示參考圖在 templates/enemy_skills/（從 ToS 維基下載的 60 個，manifest.json 記每個圖示的意思）。
做法：
1. 在畫面上半部找紅色「CD」字（只看紅色像素的形狀，不受背景影響）。
2. 每個「CD」正下方那一欄，用所有圖示參考圖比對（遮罩掉透明的部分，標準化相關係數）。
   遊戲裡圖示約是維基圖的 0.82 倍（1080 寬的畫面約 52 px）。
3. 同一個位置只留分數最高的圖示；分數 ≥ MATCH_MIN 才算。

detect(img) 回傳 [{"icon": "SI102", "score": 0.83, "pos": (x, y), "family": ..., ...manifest 的欄位}]，
requirements(found) 把它們整理成轉珠條件（給 GUI 用）。
"""
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TPL_DIR = os.path.join(HERE, "templates", "enemy_skills")
MATCH_MIN = 0.70          # 圖示比對門檻
CD_MIN = 0.60             # 「CD」字比對門檻
ICON_SCALE = 0.82         # 遊戲裡的圖示 / 維基圖（64 px）的大小比例，以 1080 寬的畫面為準（約 52 px）
WORK = 26                 # 比對時把圖示欄縮放到圖示約 26 px（一半解析度）：一隻敵人約 0.2 秒，
                          # 實測正確圖示 0.84、第二名 0.56（全解析度要 1 秒，三種大小要 2.5 秒）

_icons = None
_manifest = None
_cd = None


def _load():
    global _icons, _manifest, _cd
    if _icons is not None:
        return
    _manifest = json.load(open(os.path.join(TPL_DIR, "manifest.json"), encoding="utf-8"))
    _icons = {}
    for k in _manifest:
        t = cv2.imread(os.path.join(TPL_DIR, k + ".png"), cv2.IMREAD_UNCHANGED)
        if t is None or t.ndim != 3 or t.shape[2] != 4:
            continue
        # 先縮成比對用的大小（透明部分當遮罩）
        _icons[k] = (cv2.resize(t[:, :, :3], (WORK, WORK), interpolation=cv2.INTER_AREA),
                     (cv2.resize(t[:, :, 3], (WORK, WORK), interpolation=cv2.INTER_AREA) > 128).astype(np.uint8))
    cd = cv2.imread(os.path.join(TPL_DIR, "cd_label.png"), cv2.IMREAD_GRAYSCALE)
    _cd = None if cd is None else (cd > 128).astype(np.float32)


def _red_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (((h <= 10) | (h >= 170)) & (s > 120) & (v > 150)).astype(np.float32)


def find_cd_labels(img):
    """紅色「CD」字的左上角位置列表（畫面上方 5%~42%）。"""
    _load()
    if _cd is None:
        return []
    H, W = img.shape[:2]
    k = W / 1080.0
    y0, y1 = int(H * 0.05), int(H * 0.42)
    mask = _red_mask(img[y0:y1])
    t = cv2.resize(_cd, (max(4, int(_cd.shape[1] * k)), max(4, int(_cd.shape[0] * k))))
    r = cv2.matchTemplate(mask, t, cv2.TM_CCOEFF_NORMED)
    r = np.nan_to_num(r, nan=0, posinf=0, neginf=0)
    out = []
    while True:
        _, mx, _, (x, y) = cv2.minMaxLoc(r)
        if mx < CD_MIN:
            break
        out.append((x, y + y0))
        r[max(0, y - t.shape[0]):y + t.shape[0], max(0, x - t.shape[1] * 2):x + t.shape[1] * 2] = 0
    return out


def detect(img, cds=None):
    """所有「CD」下面那一欄的技能圖示。"""
    _load()
    H, W = img.shape[:2]
    k = W / 1080.0
    found = []
    for cx, cy in (cds if cds is not None else find_cd_labels(img)):
        # 圖示欄：「CD」字左邊一點到右邊，往下約 5 個圖示高
        x0, x1 = max(0, int(cx - 25 * k)), min(W, int(cx + 85 * k))
        y0, y1 = int(cy + 25 * k), min(H, int(cy + 330 * k))
        f = WORK / (64 * ICON_SCALE * k)          # 縮放到圖示約 WORK px
        col = cv2.resize(img[y0:y1, x0:x1], None, fx=f, fy=f,
                         interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
        if col.shape[0] <= WORK or col.shape[1] <= WORK:
            continue
        hits = []
        s = WORK
        for name, (tb, m) in _icons.items():
            r = cv2.matchTemplate(col, tb, cv2.TM_CCOEFF_NORMED, mask=m)
            r = np.nan_to_num(r, nan=0, posinf=0, neginf=0)
            ys, xs = np.nonzero(r >= MATCH_MIN)
            for y, x in zip(ys, xs):
                hits.append((float(r[y, x]), name, x0 + (x + s / 2) / f, y0 + (y + s / 2) / f, s / f))
        # 同一個位置（中心距離 < 半個圖示）只留最高分
        hits.sort(reverse=True)
        kept = []
        for sc_, name, x, y, s in hits:
            if all(abs(x - kx) > s * 0.5 or abs(y - ky) > s * 0.5 for _, _, kx, ky, _ in kept):
                kept.append((sc_, name, x, y, s))
        for sc_, name, x, y, s in kept:
            found.append(dict(_manifest[name], icon=name, score=round(sc_, 3), pos=(int(x), int(y))))
    return found


def cross_sparkles(img):
    """十字盾要消幾個十字：敵人身旁轉動的大白色十字光芒有幾個（單 = 1、雙 = 2；圖示本身一樣）。
    做法：畫面 y 250~1050、x 150~950（1080 寬；左右兩邊的亮天空不算）亮度 ≥250、飽和度 ≤30 的連通區塊，
    面積 ≥8000 px 的個數。實測 samples/cross（單）每張 1 個（23000~29500 px）；samples/cross2（雙）每張 2 個
    （11300~20700 px，在圓環兩側）；其他固定的亮點 ≤6300。"""
    H, W = img.shape[:2]
    k = W / 1080.0
    y0, y1, x0, x1 = int(250 * k), int(1050 * k), int(150 * k), int(950 * k)
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 2] >= 250) & (hsv[..., 1] <= 30)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    return int((st[1:, 4] >= 8000 * k * k).sum())


def detect_any(imgs):
    """多張截圖依序找，回傳第一張有找到圖示的結果。敵人技能圖示會一明一暗地閃（samples/cross/c0 暗掉時 0.43，
    亮的時候 0.90），只看一張可能剛好暗掉 → 這回合的技能盾就漏掉了。
    十字盾：再看所有截圖裡敵人身旁轉動的十字光芒最多幾個（會轉到重疊 → 取最多的），決定要消幾個十字。"""
    found = []
    for im in imgs:
        found = detect(im)
        if found:
            break
    for f in found:
        if f.get("family") == "shape":
            f["count"] = max(1, max(cross_sparkles(im) for im in imgs))
            if f["count"] > 1:
                f["name"] = f["name"].replace("十字盾", "十字盾-" + {2: "雙"}.get(f["count"], f"{f['count']}個"))
    return found


NAMES = {1: "水", 2: "火", 3: "木", 4: "光", 5: "暗", 6: "心"}


def explain(req):
    """條件的中文說明（給 log 用）。"""
    out = []
    if req["combo_min"]:
        out.append(f"至少 {req['combo_min']} combo" + ("（只算首消）" if req["first_only"] else ""))
    elif req["first_only"]:
        out.append("只算首消")
    if req["first_combo_min"]:
        out.append(f"首消至少 {req['first_combo_min']} combo")
    if req.get("first_combo_exact"):
        out.append(f"首消剛好 {req['first_combo_exact']} combo")
    if req["combo_max"]:
        out.append(f"最多 {req['combo_max']} combo")
    if req["must_colors"]:
        out.append("要消 " + "".join(NAMES[c] for c in sorted(req["must_colors"])))
    if req["colors_min"]:
        out.append(f"至少消 {req['colors_min']} 種屬性")
    if req["clear_all"]:
        out.append("首消全消 " + "".join(NAMES[c] for c in sorted(req["clear_all"])))
    if req["same_combo"]:
        out.append("".join(NAMES[c] for c in sorted(req["same_combo"])) + " 首消 combo 數相同")
    if req["ban_colors"]:
        out.append("禁消 " + "".join(NAMES[c] for c in sorted(req["ban_colors"])))
    for c, n in req["group"]:
        out.append(f"{NAMES[c]}單次一組 " + (f"≥{n} 顆" if n else "越多越好"))
    if req.get("shape"):
        shp, col, cnt = req["shape"]
        out.append({"cross": "十字", "line5": "一直線", "l": "L 字", "t": "T 字"}.get(shp, shp)
                   + "消除 5 顆（" + (NAMES[col] if col else "任意色") + "）" + (f" × {cnt} 組" if cnt > 1 else ""))
    if req.get("count_color"):
        out.append(f"{NAMES[req['count_color']]}珠消越多越好（累計消夠才會受傷）")
    return "、".join(out) or "（不影響轉珠）"


def requirements(found):
    """把偵測到的圖示整理成轉珠條件。多隻敵人時取最嚴格的。
    回傳 dict：combo_min, first_combo_min, combo_max, must_colors, colors_min, clear_all, same_combo,
    ban_colors, first_only, group（[(顏色, 最少顆數或 None)]）、shape（(形狀, 顏色, 幾組) 或 None），以及 desc（說明文字列表）。"""
    req = {"combo_min": 0, "first_combo_min": 0, "first_combo_exact": 0, "combo_max": 0, "must_colors": set(), "colors_min": 0,
           "clear_all": set(), "same_combo": set(), "ban_colors": set(), "first_only": False,
           "group": [], "shape": None, "count_color": 0, "desc": []}
    for f in found:
        fam = f["family"]
        if fam == "combo_plus":
            req["combo_min"] = max(req["combo_min"], f["n"])
        elif fam == "first_combo":   # 「≥N」（五屬星圖示）：首消至少 N combo
            req["first_combo_min"] = max(req["first_combo_min"], f["n"])
        elif fam == "first_combo_exact":   # 只有數字 N 的圓形圖示：首消只能剛好 N combo（使用者確認）
            req["first_combo_exact"] = f["n"]
        elif fam == "combo_cap":
            req["combo_max"] = f["n"] if not req["combo_max"] else min(req["combo_max"], f["n"])
        elif fam == "attr5":
            req["must_colors"] |= set(f["colors"])
        elif fam in ("attr3", "attr4"):
            req["colors_min"] = max(req["colors_min"], f["n_colors"])
        elif fam == "clear_all":
            req["clear_all"].add(f["color"])
        elif fam == "equal_combo":
            req["same_combo"] |= set(f["colors"])
        elif fam == "ban":
            req["ban_colors"].add(f["color"])
        elif fam == "first_only":
            req["first_only"] = True
        elif fam == "single_group":
            req["group"].append((f["color"], f["n"]))
        elif fam == "color_count":   # 暗石護盾等：累計消除 N 顆指定顏色才會受傷 → 這個顏色消越多越好
            req["count_color"] = f["color"]
        elif fam == "shape":   # 形狀盾（例如十字盾）：要消一組指定形狀的 5 顆（color 0 = 任意色）
            req["shape"] = (f["shape"], f.get("color", 0), f.get("count", 1))
        req["desc"].append(f["name"])
    return req
