"""鬥技場重複戰鬥：認出目前是哪個畫面，決定下一步點哪裡（純影像判斷，點擊由 GUI 做）。

流程（使用者指定）：
    競技場大廳「挑戰競技場」→ 對手列表選第 1 關 → 「挑戰」→ 對話框「挑戰」→ 戰鬥準備點空的戰友格（選戰友）
    → 選擇戰友列表點第 1 個 → 「選擇」→ 戰鬥準備「確定」→ 轉珠 5 關 → 結算 →「返回選單」→ 回到大廳再來一次

templates/arena/ 的參考圖都是從 1080×2340 實機截圖裁的（samples/arena/a0~a7；結算畫面 samples/arena/end/）。
每張圖在自己的畫面 1.00，其他畫面（含 68 張戰鬥 / 結算截圖）最高 0.71 → 門檻 MATCH_MIN = 0.85。
「戰鬥準備」標題一般關卡也有，所以用下方「競技場關卡」字樣（footer）認出是鬥技場的戰鬥準備。

next_action(img) 回傳 (動作名稱, (x, y) 或 None, 說明)，或 None（不是鬥技場的畫面 / 不用動作）。
"""
import glob
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TPL_DIR = os.path.join(HERE, "templates", "arena")
MATCH_MIN = 0.85
BASE_WIDTH = 1080

# 「第 1 個」的位置：從畫面標題的中心點算偏移（1080 寬的像素）
STAGE1_FROM_TITLE = (445, 315)      # 對手列表「挑戰競技場」標題 → 第 1 關的卡片
FRIEND1_FROM_TITLE = (208, 186)     # 「選擇戰友」標題 → 第 1 個戰友的名字
BANNER_TAP_FROM_TITLE = (73, 108)   # 通知橫幅的標題（左上角對齊 x=465）→ 橫幅下半部（點了關閉）
REVIVE_TAP_FROM_TEXT = (121, 155)   # 「復活扣除」字 → 下面的「確定」
BANNERS = {"banner_rankup": "競技場級別提升", "banner_broken": "競技場已被擊破"}
# 大廳右上角的 5 顆挑戰次數水晶（亮青色 = 還有次數），1080 寬的像素中心
TICKET_X = (787, 829, 871, 912, 954)
TICKET_Y = 255

_tpl = {}


def _templates():
    if not _tpl:
        for p in glob.glob(os.path.join(TPL_DIR, "*.png")):
            img = cv2.imread(p)
            if img is not None:
                _tpl[os.path.splitext(os.path.basename(p))[0]] = img
    return _tpl


def find(img, name):
    """(相似度, 中心點) ；座標是 img 的像素。"""
    t = _templates().get(name)
    if t is None:
        return 0.0, None
    s = img.shape[1] / BASE_WIDTH
    if abs(s - 1) > 0.01:
        t = cv2.resize(t, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if t.shape[0] > img.shape[0] or t.shape[1] > img.shape[1]:
        return 0.0, None
    _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED))
    return float(mx), (loc[0] + t.shape[1] // 2, loc[1] + t.shape[0] // 2)


def tickets(img):
    """右上角剩餘的鬥技場挑戰次數（亮青色水晶的數量，0~5）。"""
    s = img.shape[1] / BASE_WIDTH
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    n = 0
    for x in TICKET_X:
        x0, x1 = int((x - 8) * s), int((x + 8) * s)
        y0, y1 = int((TICKET_Y - 15) * s), int((TICKET_Y + 15) * s)
        p = hsv[y0:y1, x0:x1]
        cyan = (p[..., 0] >= 78) & (p[..., 0] <= 100) & (p[..., 1] >= 100) & (p[..., 2] >= 120)
        n += cyan.mean() >= 0.3
    return int(n)


def _offset(center, d, img):
    s = img.shape[1] / BASE_WIDTH
    return int(center[0] + d[0] * s), int(center[1] + d[1] * s)


def next_action(img):
    """看畫面決定下一步。順序：先看蓋在最上面的對話框，再看整個畫面。"""
    def hit(name):
        sc, c = find(img, name)
        return c if sc >= MATCH_MIN else None

    # 戰鬥中的角色技能 / 龍刻視窗（確定 + 取消）：確定鈕和對話框「挑戰」鈕長得一樣（0.9+），不是鬥技場畫面
    import skills
    if skills.find_window(img) is not None:
        return None

    # 戰敗 GAME OVER：「復活扣除 30% 總戰力點」＋「確定」（鬥技場用戰力點復活；一般關卡是用魔法石，字不一樣，不會中）
    c = hit("revive_a")
    if c and hit("revive_b"):
        return "revive", _offset(c, REVIVE_TAP_FROM_TEXT, img), "戰敗（GAME OVER）：按「確定」復活（扣除 30% 總戰力點）"
    # 結算後的通知橫幅（標題都在同一個位置，會一個接一個出現）：點橫幅關掉。
    # templates/arena/banner_*.png 每張是一種橫幅的標題字：rankup「競技場級別提升」、broken「競技場已被擊破！」
    for name in sorted(n for n in _templates() if n.startswith("banner_")):
        c = hit(name)
        if c:
            return "banner", _offset(c, BANNER_TAP_FROM_TITLE, img), BANNERS.get(name, "通知") + "：點一下關閉"
    c = hit("back_menu")                     # 戰鬥結算的「返回選單」：一般關卡的結算也有，
    if c and hit("result_arena"):            # 所以還要看到上方「競技場」標題（一般關卡那裡是關卡名稱，≤0.59）
        return "back_menu", c, "競技場結算：按「返回選單」"
    c = hit("friend_select")                 # 戰友資料視窗的「選擇」
    if c:
        return "select_friend", c, "選擇戰友：按「選擇」"
    c = hit("friend_title")                  # 選擇戰友列表
    if c:
        return "pick_friend", _offset(c, FRIEND1_FROM_TITLE, img), "選擇戰友：選第 1 個戰友"
    c = hit("dialog_challenge")              # 對手隊伍對話框的「挑戰」
    if c:
        return "dialog_challenge", c, "對手隊伍：按「挑戰」"
    if hit("title_attack"):                  # 競技場 - 進攻
        c = hit("challenge")
        if c:
            return "challenge", c, "競技場 - 進攻：按「挑戰」"
        return None
    c = hit("title_list")                    # 挑戰競技場（對手列表）
    if c:
        return "pick_stage", _offset(c, STAGE1_FROM_TITLE, img), "挑戰競技場：選第 1 關"
    if hit("footer"):                        # 鬥技場的戰鬥準備
        c = hit("helper_empty")
        if c:
            return "helper", c, "戰鬥準備：選戰友"
        return "confirm", None, "戰鬥準備：按「確定」"   # 「確定」由 GUI 用 confirm_btn 找
    c = hit("lobby_btn")                     # 競技場大廳
    if c:
        return "lobby", c, "競技場大廳：按「挑戰競技場」"
    return None
