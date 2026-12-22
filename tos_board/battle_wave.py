"""波次切換橫幅：讀出現在第幾場、總共幾場。兩種樣式：
- 「Battle 03/10」：黑色筆刷底、米白色字（samples/transition/f117、f172）
- 「WAVE 2/6」：黑色字、白色光暈，從左邊滑進來（samples/wave/，2026-12-11 二人一體的暴風之舞）；
  數字停好的位置固定（1080 寬：目前場次 x 660~750、斜線 755~827、總場數 845~935，y 518~650），
  灰階模板比對：斜線 ≥0.85 才算橫幅（實測 0.93~1.00，故障閃爍畫面 ≤0.54）、數字 ≥0.8（對的 0.93~1.00，錯的 ≤0.57）。
  Boss 那一場顯示「WARNING」沒有 WAVE 橫幅 → GUI 用「變暗 ≥2 秒」當成下一場。

「Battle」樣式：

橫幅只出現約 1 秒（盤面變暗時，GUI 的等待迴圈每 0.4 秒拍一張）。
做法：畫面高度 20~30% 那一段的黑色筆刷底 → 米白色文字（亮度 >170、飽和 <130）的連通區塊，
由左到右排好，最後 5 個要是「數字 數字 / 數字 數字」（斜線最高、最窄）。
數字縮成 24×36 和 templates/wave_digits/<數字>_<n>.png 比對；不認得的數字可以用 learn() 學（GUI 用「上一場 + 1」當答案）。
"""
import glob
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DIGIT_DIR = os.path.join(HERE, "templates", "wave_digits")
SIZE = (24, 36)
MATCH_MIN = 0.75


def _glyphs(img):
    """回傳 [(x, y, w, h, mask)]（由左到右），或 None（不是橫幅）。座標換算成 1080 寬。"""
    s = img.shape[1] / 1080
    if abs(s - 1) > 0.01:
        img = cv2.resize(img, (1080, int(round(img.shape[0] / s))), interpolation=cv2.INTER_AREA)
    H = img.shape[0]
    y0, y1 = int(H * 0.20), int(H * 0.30)
    hsv = cv2.cvtColor(img[y0:y1], cv2.COLOR_BGR2HSV)
    dark = (hsv[..., 2] < 40).mean(1)
    rows = np.where(dark > 0.25)[0]
    if len(rows) < 60:      # 黑色筆刷底至少 60 px 高（實測約 110）
        return None
    a, b = max(0, rows.min() - 15), min(hsv.shape[0], rows.max() + 15)
    txt = ((hsv[a:b, :, 2] > 170) & (hsv[a:b, :, 1] < 130)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(txt, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area >= 150 and h >= 55:
            out.append((x, y, w, h, (lab[y:y + h, x:x + w] == i).astype(np.uint8) * 255))
    out.sort(key=lambda g: g[0])
    return out


def _norm(mask):
    return cv2.resize(mask, SIZE, interpolation=cv2.INTER_AREA)


_cache = None


def _templates():
    global _cache
    if _cache is None:
        _cache = []
        for f in sorted(glob.glob(os.path.join(DIGIT_DIR, "*.png"))):
            t = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            if t is not None:
                _cache.append((int(os.path.basename(f).split("_")[0]), t.astype(np.float32)))
    return _cache


def _digit(mask):
    a = _norm(mask).astype(np.float32)
    best, val = None, -1.0
    for d, t in _templates():
        r = cv2.matchTemplate(a, t, cv2.TM_CCOEFF_NORMED)[0, 0]
        if r > val:
            best, val = d, r
    return best if val >= MATCH_MIN else None


def _number_glyphs(img):
    g = _glyphs(img)
    if not g or len(g) < 5:
        return None
    last = g[-5:]
    slash = last[2]
    digits = last[:2] + last[3:]
    if not all(slash[3] > d[3] * 1.08 for d in digits):   # 斜線比數字高（118 vs 94；「4」是 116 vs 102）
        return None
    hs = [d[3] for d in digits]
    if max(hs) - min(hs) > 14:   # 「4」比其他數字高 10 px（2026-12-22 實機 Battle 04/05，原本 8 → 整個橫幅沒看到）
        return None
    return digits


WAVE_DIR = os.path.join(HERE, "templates", "wave_digits2")
WAVE_BOX = {"cur": (660, 518, 90, 132), "slash": (755, 515, 72, 138), "tot": (845, 518, 90, 132)}
WAVE_SLASH_MIN = 0.85
WAVE_DIGIT_MIN = 0.80
_wcache = None


def _wave_templates():
    global _wcache
    if _wcache is None:
        _wcache = {"slash": None, "digits": []}
        for f in sorted(glob.glob(os.path.join(WAVE_DIR, "*.png"))):
            t = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            name = os.path.basename(f)
            if t is None:
                continue
            if name.startswith("slash"):
                _wcache["slash"] = t
            elif name[0].isdigit():
                _wcache["digits"].append((int(name.split("_")[0]), t))
    return _wcache


def _wave_gray(img):
    if abs(img.shape[1] - 1080) > 2:
        img = cv2.resize(img, (1080, int(round(img.shape[0] * 1080 / img.shape[1]))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _wave_crop(g, key, d=0):
    x, y, w, h = WAVE_BOX[key]
    return g[y - d:y + h + d, x - d:x + w + d]


def _wave_present(g):
    t = _wave_templates()["slash"]
    if t is None:
        return False
    return cv2.matchTemplate(_wave_crop(g, "slash", 10), t, cv2.TM_CCOEFF_NORMED).max() >= WAVE_SLASH_MIN


def _wave_digit(g, key):
    reg = _wave_crop(g, key, 10)
    best, val = None, -1.0
    for d, t in _wave_templates()["digits"]:
        r = cv2.matchTemplate(reg, t, cv2.TM_CCOEFF_NORMED).max()
        if r > val:
            best, val = d, r
    return best if val >= WAVE_DIGIT_MIN else None


WAVE_GLITCH_SLASH = 0.40   # 故障特效（彩色錯位、角色擋住「WA」）的橫幅：斜線 0.48~0.65
WAVE_GLITCH_DIGIT = 0.50   # 數字第一名 0.52~0.77、比第二名高 ≥0.16
WAVE_GLITCH_MARGIN = 0.10   # 2026-12-17 學了 7 8 9 之後 glitch 1212_095405 的 3 只比 8 高 0.12；0.10 在全部截圖只多讀到這一張（對）


def _wave_digit_scores(g, key):
    reg = _wave_crop(g, key, 10)
    sc = sorted(((float(cv2.matchTemplate(reg, t, cv2.TM_CCOEFF_NORMED).max()), d)
                 for d, t in _wave_templates()["digits"]), reverse=True)
    return sc


def read_wave(img):
    """「WAVE 2/6」樣式：回傳 (第幾場, 總場數) 或 None。
    2026-12-12 實機「二人一體的暴風之舞」：橫幅有彩色錯位的故障特效、左邊被角色擋住，斜線只有 0.48~0.65 →
    斜線 ≥0.40 時，兩個數字都要 ≥0.50 且比第二名高 ≥0.10 才算（全部 988 張截圖只有真的橫幅符合，數字都對）。"""
    g = _wave_gray(img)
    if _wave_present(g):
        return _wave_digit(g, "cur"), _wave_digit(g, "tot")
    t = _wave_templates()["slash"]
    if t is None or not _wave_templates()["digits"]:
        return None
    if cv2.matchTemplate(_wave_crop(g, "slash", 10), t, cv2.TM_CCOEFF_NORMED).max() < WAVE_GLITCH_SLASH:
        return None
    out = []
    for key in ("cur", "tot"):
        sc = _wave_digit_scores(g, key)
        if len(sc) < 2 or sc[0][0] < WAVE_GLITCH_DIGIT or sc[0][0] - sc[1][0] < WAVE_GLITCH_MARGIN:
            return None
        out.append(sc[0][1])
    if out[0] > out[1]:
        return None
    return tuple(out)


def learn_wave(img, cur, tot=None):
    g = _wave_gray(img)
    if not _wave_present(g):
        return 0
    n = 0
    os.makedirs(WAVE_DIR, exist_ok=True)
    for key, want in (("cur", cur), ("tot", tot)):
        if want is None or want > 9 or _wave_digit(g, key) == want:
            continue
        k = len(glob.glob(os.path.join(WAVE_DIR, f"{want}_*.png")))
        cv2.imwrite(os.path.join(WAVE_DIR, f"{want}_{k}.png"), _wave_crop(g, key))
        n += 1
    global _wcache
    _wcache = None
    return n


def read_banner(img):
    """回傳 (第幾場, 總場數)；有橫幅但數字不認得的位置是 None；沒有橫幅回傳 None。"""
    digits = _number_glyphs(img)
    if digits is None:
        return read_wave(img)
    ds = [_digit(d[4]) for d in digits]
    tot = None if None in ds[2:] else ds[2] * 10 + ds[3]
    if ds[0] is None and ds[1] is not None and tot is not None and tot < 10:
        ds[0] = 0   # 總場數不到 10 場 → 十位一定是 0（2026-12-22 實機：橫幅滑動中，第一個 0 被畫面左邊切掉一半）
    cur = None if None in ds[:2] else ds[0] * 10 + ds[1]
    return cur, tot


def learn(img, cur, tot=None):
    """把這張橫幅的數字存成範本（cur / tot 是正確答案）。回傳學到幾個新數字。"""
    digits = _number_glyphs(img)
    if digits is None:
        return learn_wave(img, cur, tot)
    want = [cur // 10, cur % 10] + ([tot // 10, tot % 10] if tot is not None else [None, None])
    seen = [_digit(d[4]) for d in digits]
    if any(w is not None and s is not None and s != w for s, w in zip(seen, want)):
        return 0   # 有認得的數字和答案不一樣 = 答案（上一場 + 1 猜的）是錯的，不能學
        # （2026-12-22 實機：「03」的 0 被切掉、猜成第 2 場，把 3 學成 2，之後每局第 3 場都讀成第 2 場）
    known = {t[0] for t in _templates()}
    os.makedirs(DIGIT_DIR, exist_ok=True)
    n = 0
    for d, w in zip(digits, want):
        if w is None or w in known:   # 已經有範本的數字不再學（認不得通常是被切掉 / 蓋住）
            continue
        k = len(glob.glob(os.path.join(DIGIT_DIR, f"{w}_*.png")))
        cv2.imwrite(os.path.join(DIGIT_DIR, f"{w}_{k}.png"), _norm(d[4]))
        n += 1
    global _cache
    _cache = None
    return n


WARNING_MIN = 0.70


def read_warning(img):
    """Boss 那一場的「WARNING」橫幅（藍色帶、黑字，samples/wave/r059；比對 1.00，其他截圖 ≤0.37）。"""
    g = _wave_gray(img)
    band = g[int(g.shape[0] * 0.19):int(g.shape[0] * 0.31)]
    for name in ("warning.png", "warning_red.png"):   # 紅底黑字的樣式：2026-12-22 實機 samples/wave_fast/1222_214110
        t = cv2.imread(os.path.join(WAVE_DIR, name), cv2.IMREAD_GRAYSCALE)
        if t is not None and band.shape[0] >= t.shape[0] \
                and cv2.matchTemplate(band, t, cv2.TM_CCOEFF_NORMED).max() >= WARNING_MIN:
            return True
    return False


def _fill_run(row):
    """一列 HSV 像素裡，血條顏色（飽和 >120、亮度 >110；血條顏色跟敵人屬性：黃、綠、青…）最長的一段：(起點, 長度)。"""
    fill = (row[:, 1] > 120) & (row[:, 2] > 110)
    best, bx, cur, cx = 0, 0, 0, 0
    for i, v in enumerate(fill):
        if v:
            if cur == 0:
                cx = i
            cur += 1
            if cur > best:
                best, bx = cur, cx
        else:
            cur = 0
    return bx, best


def enemy_bars(img):
    """敵人血條有幾條還沒打完（Boss 多條血時血條往上疊，間隔約 32 px；打完的那條會消失）。
    1080×2340：最下面那條在 y≈898，第二條 y≈866（samples/wave 的 Boss r061：2 條，r069：1 條）。
    做法：每條找 ±6 px 內血條顏色（飽和、亮）最長的一段；最下面那條要 ≥120 px，上面的要左端和最下面那條對齊（±25 px）、
    ≥40 px、色相和最下面那條差 ≤10、而且是細長條（上面 14 px 不是同色大塊）。
    看不到血條（動畫遮住、不在戰鬥）回傳 0。"""
    if abs(img.shape[1] - 1080) > 2:
        img = cv2.resize(img, (1080, int(round(img.shape[0] * 1080 / img.shape[1]))), interpolation=cv2.INTER_AREA)
    y0 = int(round(898 * img.shape[0] / 2340))
    hsv = cv2.cvtColor(img[y0 - 32 * 4 - 8:y0 + 8, 100:1000], cv2.COLOR_BGR2HSV)
    base = hsv.shape[0] - 8 - 1

    def band(k):
        best, by = (0, 0), None
        for dy in range(-6, 7, 2):
            y = base - 32 * k + dy
            if 0 <= y < hsv.shape[0]:
                r = _fill_run(hsv[y])
                if r[1] > best[1]:
                    best, by = r, y
        if by is not None and k > 0:
            # 血條是細長條（約 12 px 高）：上下 14 px 那兩列同一段不能也是血條顏色（綠色煙霧之類的大塊會）
            x, ln = best
            for yy in (by - 14, by + 14):
                if 0 <= yy < hsv.shape[0]:
                    seg = hsv[yy, x:x + ln]
                    f = ((seg[:, 1] > 120) & (seg[:, 2] > 110)).mean() if ln else 0
                    if f > 0.5 and yy < by:
                        return (0, 0)
        return best

    def hue(k, x, ln):
        """那條血條的色相（中位數，那一段最亮的一列）。"""
        rows = [base - 32 * k + dy for dy in range(-6, 7, 2) if 0 <= base - 32 * k + dy < hsv.shape[0]]
        y = max(rows, key=lambda yy: _fill_run(hsv[yy])[1])
        return float(np.median(hsv[y, x:x + ln, 0]))

    bx, blen = band(0)
    if blen < 120:
        return 0
    bh = hue(0, bx, blen)
    n = 1
    for k in range(1, 4):
        x, ln = band(k)
        # 疊在上面的血條：左端對齊、≥40 px、和最下面那條同顏色（血條左端的金色裝飾 43 px 會被當成一段，顏色不同）
        if ln >= 40 and abs(x - bx) <= 25 and min(abs(hue(k, x, ln) - bh), 180 - abs(hue(k, x, ln) - bh)) <= 10:
            n += 1
        else:
            break
    return n


def bottom_bar_len(img):
    """最下面那條敵人血條的長度（px @1080 寬；血量越少越短）。看不到回傳 0。"""
    if abs(img.shape[1] - 1080) > 2:
        img = cv2.resize(img, (1080, int(round(img.shape[0] * 1080 / img.shape[1]))), interpolation=cv2.INTER_AREA)
    y0 = int(round(898 * img.shape[0] / 2340))
    hsv = cv2.cvtColor(img[y0 - 6:y0 + 7, 100:1000], cv2.COLOR_BGR2HSV)
    return max(_fill_run(hsv[y])[1] for y in range(0, hsv.shape[0], 2))


def full_bar(img):
    """最下面那一列是不是一隻敵人滿血的血條：血量從右邊扣，滿血時血條右端（x 855~875）還有顏色；
    左端（215~240）也有、兩隻並排時第一條的位置（115~160）沒有。中間被光柱 / 閃電擋住也沒關係
    （2026-12-18 實機第 7 場的龍：魔法陣光柱穿過滿血的血條，bottom_bar_len 最長一段只剩 224 →
    金幣補救以為血條變短、沒換場、GAME OVER）。全部截圖：原本 ≥660 的不受影響（這只是另外加的條件）；
    新認得的都是被光擋住的滿血血條（cross / green8 / guard19 的白光、龍的光柱）。
    兩隻敵人剛好排滿 190~880（samples/blood/b0）也會是 True：同一場只死幾隻有 partial_kill 擋。"""
    if abs(img.shape[1] - 1080) > 2:
        img = cv2.resize(img, (1080, int(round(img.shape[0] * 1080 / img.shape[1]))), interpolation=cv2.INTER_AREA)
    y0 = int(round(898 * img.shape[0] / 2340))
    hsv = cv2.cvtColor(img[y0 - 6:y0 + 7], cv2.COLOR_BGR2HSV)
    f = ((hsv[..., 1] > 120) & (hsv[..., 2] > 110)).any(axis=0)
    return bool(f[215:240].mean() >= 0.8 and f[855:875].mean() >= 0.8 and f[115:160].mean() <= 0.2)


def bar_starts(img):
    """最下面那一列敵人血條各段的左端 x（px @1080 寬）。一場有好幾隻敵人時血條左右並排（2026-12-17 實機第 5 場
    兩隻：105 / 545；一隻：200），打短時左端不動 → 用來判斷「只死了幾隻、還是同一場」。"""
    if abs(img.shape[1] - 1080) > 2:
        img = cv2.resize(img, (1080, int(round(img.shape[0] * 1080 / img.shape[1]))), interpolation=cv2.INTER_AREA)
    y0 = int(round(898 * img.shape[0] / 2340))
    hsv = cv2.cvtColor(img[y0 - 6:y0 + 7, 60:905], cv2.COLOR_BGR2HSV)   # 右邊 920 以後是角色卡的金框
    fill = ((hsv[..., 1] > 120) & (hsv[..., 2] > 110)).any(axis=0)
    out, cur, cx = [], 0, 0
    for i, v in enumerate(list(fill) + [False]):
        if v:
            if cur == 0:
                cx = i
            cur += 1
        else:
            if cur >= 60:
                out.append(cx + 60)
            cur = 0
    return out


def partial_kill(before, after):
    """回合開始的血條左端：before（上一回合）→ after（這回合）。敵人變少、剩下的每條都在原本的位置（±15 px）
    = 同一場只打死幾隻，不是換場。"""
    if not before or not after or len(after) >= len(before):
        return False
    return all(any(abs(a - b) <= 15 for b in before) for a in after)


def bar_row_clear(img):
    """敵人血條那一列（最下面那條，y≈898@2340）是不是乾淨的背景（敵人真的不見了）。
    2026-12-17 實機第 5 場：兩隻敵人只死一隻，攻擊特效（紫色閃電、傷害數字）蓋住剩下那隻的血條 2 張 →
    enemy_bars = 0，被當成「敵人不見了」換場，script 從此差一場、GAME OVER。
    彩色像素（S>100、V>100）比例：所有讀到橫幅的換場畫面 ≤0.08，那 3 張被蓋住的 0.22~0.23 → <0.15 才算乾淨。"""
    if abs(img.shape[1] - 1080) > 2:
        img = cv2.resize(img, (1080, int(round(img.shape[0] * 1080 / img.shape[1]))), interpolation=cv2.INTER_AREA)
    y0 = int(round(898 * img.shape[0] / 2340))
    hsv = cv2.cvtColor(img[y0 - 6:y0 + 7, 100:1000], cv2.COLOR_BGR2HSV).reshape(-1, 3)
    return float(((hsv[:, 1] > 100) & (hsv[:, 2] > 100)).mean()) < 0.15


def loot_mask(img):
    """左上角寶箱數 / 金幣數的字（白字、黃字）遮罩，48×12 小圖。敵人死掉時數字會變（2026-12-12 實機：每打倒一隻 +40~150 金幣）。"""
    h, w = img.shape[:2]
    k = w / 1080.0
    y1, y2 = int(205 * h / 2340), int(265 * h / 2340)
    roi = img[y1:y2, int(60 * k):int(420 * k)]
    roi = cv2.resize(roi, (360, 60), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    white = (hsv[..., 1] < 60) & (hsv[..., 2] > 200)
    yellow = (hsv[..., 0] >= 15) & (hsv[..., 0] <= 35) & (hsv[..., 1] > 100) & (hsv[..., 2] > 200)
    return (white | yellow).astype(np.uint8)


def loot_changed(a, b):
    """兩個 loot_mask 的數字不一樣（有敵人被打倒）。"""
    if a is None or b is None:
        return False
    diff = int((a != b).sum())
    return diff >= 60 and diff >= 0.15 * max(int(a.sum()), int(b.sum()), 1)
