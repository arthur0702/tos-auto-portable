"""神魔之塔 自動轉珠：擷取畫面 → 辨識盤面 → Rust 求最佳路徑 → 透過 adb + scrcpy-server 拖曳。

    python autoplay.py --dry-run          # 只算路徑、不動手機
    python autoplay.py                    # 轉一次
    python autoplay.py --loop             # 每回合自動轉，Ctrl+C 停止
    python autoplay.py --diag --steps 40  # 允許斜轉、最多 40 步
    python autoplay.py --prefer 6         # 偏好多消除心符石（1 水 2 火 3 木 4 光 5 暗 6 心）
"""
import argparse
import os
import subprocess
import sys
import time

import cv2
import numpy as np

from board import NAMES, board_to_text, load_or_locate, read_board, draw_debug
from capture import grab
from touch import Touch

SOLVER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "solver", "target", "release", "solver.exe")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


SHAPES = {"none": "最多 Combo", "line5": "消 5 珠（一直線）", "cross": "十字", "l": "L 字", "t": "T 字",
          "onecombo": "1 Combo 消最少珠", "nomove": "只動 1 步完全不消珠"}
SPECIAL_GOALS = ("onecombo", "nomove")   # 不是形狀，而是特殊的轉珠目標


def _cells(cells):
    return ";".join(f"{r},{c}" for r, c in cells)


def solve_full(board, steps=30, beam=4000, diag=False, prefer=0, start=None, no_repeat=False,
               shape="none", shape_color=0, shape_count=1, end=None, forbid=(), must=(),
               first_combos=0, first_runes=0, direction="", must_colors=(),
               must_clear=(), clear_all=(), zone=(), zone_color=0, zone_combos=1,
               clear_first=False, first_avoid=(), min_combo=False, same_combo=(),
               unpetrify=False, avoid=(), enh=(), enh_bonus=False, first_enh="", card=None, ban_colors=(), dead=(), burn=(), burn_max=4, sticky=(), guard=(), race=(), no_end=(), combo_min=0, first_combo_min=0, combo_max=0, colors_min=0,
               first_only=False, groups=(), count_color=0, card_clear=False):
    """呼叫 Rust 求解器。
    start / end = (r, c) 起點 / 終點；forbid / must = 不能經過 / 必須經過的格子；
    shape 為轉珠目標（見 SHAPES）；first_combos / first_runes = 首消 combo / 顆數限定剛好多少（0 不限）；
    direction = "v" 直行優先 / "h" 橫行優先；must_colors = 必須消除的顏色（1~6）；
    must_clear = 這些格子的珠子必須被消除；clear_first = 這些珠子以首消為優先（鎖定符石）；
    clear_all = 首消必須全部消除的顏色；
    zone / zone_color / zone_combos = 區域內消除規則（該色 combo 須完全在區域內，至少 zone_combos 個）。
    回傳 dict：combos, runes, first_combos, first_runes, shapes, colors, valid,
              must_cleared, must_total, cleared_all, zone_in, zone_cross, path, after"""
    cmd = [SOLVER, "".join("0123456789ab"[int(v)] for v in board.flatten()),   # a / b：雙重凝結 / 凝結
           "--steps", str(steps), "--beam", str(beam)]
    if diag:
        cmd.append("--diag")
    if prefer:
        cmd += ["--prefer", str(prefer)]
    if start is not None:
        cmd += ["--start", f"{start[0]},{start[1]}"]
    if no_repeat:
        cmd.append("--no-repeat")
    if shape == "onecombo":               # 總共只能 1 combo，消最少珠
        cmd.append("--one-combo")
    elif shape == "nomove":               # 只動 1 步，完全不消珠
        cmd += ["--no-clear", "--exact-steps", "1"]
    elif shape and shape != "none":
        cmd += ["--shape", shape, "--shape-color", str(shape_color), "--shape-count", str(shape_count)]
    if end is not None:
        cmd += ["--end", f"{end[0]},{end[1]}"]
    if forbid:
        cmd += ["--forbid", _cells(forbid)]
    if must:
        cmd += ["--must", _cells(must)]
    if first_combos:
        cmd += ["--first-combos", str(first_combos)]
    if first_runes:
        cmd += ["--first-runes", str(first_runes)]
    if direction in ("v", "h"):
        cmd += ["--dir", direction]
    if must_colors:
        cmd += ["--must-colors", "".join(str(c) for c in must_colors)]
    if must_clear:
        cmd += ["--must-clear", _cells(must_clear)]
        if clear_first:
            cmd.append("--clear-first")
    # 敵人技能（敵人圖示自動判斷）
    if combo_min:
        cmd += ["--combo-min", str(int(combo_min))]
    if first_combo_min:
        cmd += ["--first-combo-min", str(int(first_combo_min))]
    if combo_max:
        cmd += ["--combo-max", str(int(combo_max))]
    if colors_min:
        cmd += ["--colors-min", str(int(colors_min))]
    if first_only:
        cmd.append("--first-only")
    for c, n in groups:
        cmd += ["--group", f"{int(c)},{int(n or 0)}"]
    if count_color:                       # 累計消除盾（暗石護盾）：這個顏色消越多越好
        cmd += ["--count-color", str(int(count_color))]
    if guard:                             # 加護石：盤面上至少要留一顆不能消
        cmd += ["--guard", _cells(guard)]
    if race:                              # 種族符石：消掉時對應種族攻擊力上升（軟性加分，跟著珠子走）
        cmd += ["--race", _cells(race)]
    if no_end:                            # 黑洞地形：可以經過，但轉珠不能在這些格子結束
        cmd += ["--no-end", _cells(no_end)]
    if sticky:                            # 黏附地形：可以當起點、可以消，但路徑不能走進去
        cmd += ["--sticky", _cells(sticky)]
    if burn:                              # 燃燒地形：可以消、可以經過，但經過次數有上限（扣血）
        cmd += ["--burn", _cells(burn), "--burn-max", str(int(burn_max))]
    if dead:                              # 碎裂位置：停在這些格子裡的珠子不能消除（位置固定）
        cmd += ["--dead", _cells(dead)]
    if ban_colors:                        # 禁消珠：這些顏色可以移動，但連成線也不會消除
        cmd += ["--ban-colors", "".join(str(c) for c in sorted(set(ban_colors)))]
    if first_avoid:                       # 首消不能消的顏色
        cmd += ["--first-avoid", "".join(str(c) for c in first_avoid)]
    if min_combo:                         # 首消 combo 越少越好、消珠越多越好
        cmd.append("--min-combo")
    if avoid:                             # 盡量不要消的珠子（攻下降心）
        cmd += ["--avoid", _cells(avoid)]
    if unpetrify:                         # 優先解除石化（岩漿格）
        cmd.append("--unpetrify")
    if same_combo:                        # 這些顏色首消的 combo 數必須相同（各至少 1）
        cmd += ["--same-combo", "".join(str(c) for c in same_combo)]
    if clear_all:
        cmd += ["--clear-all", "".join(str(c) for c in clear_all)]
    if zone:                              # 拼圖盾：區域要在首消同色同一組一起消
        cmd += ["--zone", _cells(zone), "--zone-color", str(zone_color)]
    if enh:                               # 強化符石位置（一般符石 ≥5 顆的一組會生成強化符石）
        cmd += ["--enh", _cells(enh)]
    if enh_bonus:
        cmd.append("--enh-bonus")
    if card:                              # 從人物卡開始：(欄 0~5, 顏色 1~6)
        cmd += ["--card", f"{card[0]},{card[1]}"]
        if card_clear:                    # 人物卡拿的那顆珠（角色珠）要首消
            cmd.append("--card-clear")
    if first_enh == "only":               # 首消只能消強化符石
        cmd.append("--first-enh-only")
    elif first_enh == "none":             # 首消不能消強化符石
        cmd.append("--first-no-enh")
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError("求解器錯誤：" + proc.stderr.strip())
    res = dict(line.split(" ", 1) for line in proc.stdout.splitlines())
    return {
        "combos": int(res["combos"]), "runes": int(res["runes"]), "shapes": int(res["shapes"]),
        "first_combos": int(res["first_combos"]), "first_runes": int(res["first_runes"]),
        "colors": {int(c) for c in res["colors"] if c.isdigit()}, "valid": res["valid"] == "1",
        "must_cleared": int(res["must_clear"].split("/")[0]),
        "must_total": int(res["must_clear"].split("/")[1]),
        "must_first": int(res["must_clear_first"]),
        "first_cc": dict(zip(range(1, 7), map(int, res["first_cc"].split(",")))),
        "avoid_cleared": int(res["avoid"].split("/")[0]),
        "avoid_total": int(res["avoid"].split("/")[1]),
        "petrify_hits": int(res["petrify"].split()[0]),
        "petrify_freed": int(res["petrify"].split()[1]),
        "petrify_total": int(res["petrify"].split()[2]),
        "cleared_all": {int(c) for c in res["clear_all"] if c.isdigit()},
        "zone_ok": res["zone"].split()[0] == "1", "zone_best": int(res["zone"].split()[1]),
        "zone_size": int(res["zone"].split()[2]),
        "enh_cleared": int(res["enh"].split()[0]), "enh_spawned": int(res["enh"].split()[1]),
        "enh_first": int(res["enh"].split()[2]),
        "burns": int(res.get("burns", 0)),
        "guard_cleared": int(res.get("guard", "0/0").split("/")[0]),
        "guard_total": int(res.get("guard", "0/0").split("/")[1]),
        "race_cleared": int(res.get("race", "0/0").split()[0].split("/")[0]),
        "race_total": int(res.get("race", "0/0").split()[0].split("/")[1]),
        "race_first": int((res.get("race", "0/0 0").split() + ["0"])[1]),
        "per_color": dict(zip(range(1, 7), map(int, res.get("per_color", "0,0,0,0,0,0").split(",")))),
        "max_group": dict(zip(range(1, 7), map(int, res.get("max_group", "0,0,0,0,0,0").split(",")))),
        "path": [tuple(map(int, p.split(","))) for p in res["path"].split()],
        "after": np.array([int(c, 16) for c in res["board"]]).reshape(5, 6),
    }


def ensure_move(res, forbid=(), no_end=()):
    """沒有任何可消除的珠子時（例如全版凍結），只移動一格讓回合過去：
    求解器回傳「不移動」就往旁邊（不是禁止格的方向）移一格；回傳了長路徑也只走第一步。
    no_end：黑洞地形，那一格不能當終點（第一步會停在黑洞上 → 保留求解器的整條路徑）。
    會設定 res["pass_move"]。"""
    res["pass_move"] = False
    path = res["path"]
    no_end = set(map(tuple, no_end))
    if res["combos"] == 0 and len(path) > 2 and tuple(path[1]) not in no_end:
        (r, c), (nr, nc) = path[0], path[1]
        after = res["after"].copy()
        for (a, b), (x, y) in zip(reversed(path[:-1]), reversed(path[1:])):   # 還原成原盤面
            after[a, b], after[x, y] = after[x, y], after[a, b]
        after[r, c], after[nr, nc] = after[nr, nc], after[r, c]
        res.update(path=[(r, c), (nr, nc)], after=after, pass_move=True)
        return res
    if len(path) >= 2:
        res["pass_move"] = res["combos"] == 0
        return res
    r, c = path[0]
    blocked = set(map(tuple, forbid)) | no_end
    for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < 5 and 0 <= nc < 6 and (nr, nc) not in blocked:
            after = res["after"].copy()
            after[r, c], after[nr, nc] = after[nr, nc], after[r, c]
            res.update(path=[(r, c), (nr, nc)], after=after, pass_move=True)
            break
    return res


def _has_match(b):
    """盤面上有沒有三顆（含）以上同色（1~6）直 / 橫相連。"""
    for r in range(5):
        for c in range(6):
            v = b[r][c]
            if not 1 <= v <= 6:
                continue
            if c <= 3 and b[r][c + 1] == v and b[r][c + 2] == v:
                return True
            if r <= 2 and b[r + 1][c] == v and b[r + 2][c] == v:
                return True
    return False


def pass_move(board, blocked=(), no_end=(), visible=False, allow_clear=False):
    """空轉：移動一格但不消除任何珠子。回傳路徑 [(r, c), (r2, c2)]，找不到回傳 None。
    優先交換兩顆同色的相鄰珠子（盤面完全不變）；沒有就找交換後不會三連的一對。
    blocked：不能碰的格子（爆風、炸彈、瘴氣、黏附…）；no_end：不能當終點（黑洞）。
    visible=True：優先交換兩顆不同色、交換後不會三連的珠子（轉完看得出盤面變了，用來確認遊戲有接受這次轉珠）。
    allow_clear=True（script「空轉」：消到珠也沒關係）：都找不到時隨便交換一對（不碰 blocked、終點不在 no_end）。"""
    import numpy as np
    b = np.asarray(board).tolist()
    blocked = set(map(tuple, blocked))
    no_end = set(map(tuple, no_end))
    pairs = []
    for r in range(5):
        for c in range(6):
            for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                r2, c2 = r + dr, c + dc
                if 0 <= r2 < 5 and 0 <= c2 < 6 and (r, c) not in blocked and (r2, c2) not in blocked \
                        and (r2, c2) not in no_end:
                    pairs.append(((r, c), (r2, c2)))
    def same(a, z):
        return 1 <= b[a[0]][a[1]] <= 6 and b[a[0]][a[1]] == b[z[0]][z[1]]

    def no_match(a, z):
        if b[a[0]][a[1]] == 0 or b[z[0]][z[1]] == 0:   # 未知格 0 不碰，不知道會不會連
            return False
        t = [row[:] for row in b]
        t[a[0]][a[1]], t[z[0]][z[1]] = t[z[0]][z[1]], t[a[0]][a[1]]
        return not _has_match(t)

    if visible:
        # 不同色、交換後沒有三連：盤面看得出有沒有轉成功（GUI 用來確認遊戲有接受這次轉珠）
        for a, z in pairs:
            if not same(a, z) and no_match(a, z):
                return [a, z]
    for a, z in pairs:   # 同色交換：盤面不變
        if same(a, z):
            return [a, z]
    for a, z in pairs:   # 交換後沒有三連
        if no_match(a, z):
            return [a, z]
    if allow_clear and pairs:
        return list(pairs[0])
    return None


def solve(board, steps, beam, diag, prefer):
    r = solve_full(board, steps, beam, diag, prefer)
    return r["combos"], r["runes"], r["path"], r["after"]


CARD_Y = 0.82   # 人物卡中心在盤面上緣往上 0.82 格（實測 1080x2340：上緣 1236、人物卡中心約 1088）


def path_to_points(path, geo, scale):
    """格子 (r, c) → 畫面座標。r = -1 代表盤面上方的人物卡。"""
    cell = geo["cell"]
    return [((geo["left"] + (c + 0.5) * cell) * scale,
             (geo["top"] + ((r + 0.5) * cell if r >= 0 else -CARD_Y * cell)) * scale)
            for r, c in path]


def stable_board(source, geo, tries=40, interval=0.4):
    """等盤面穩定（完全辨識且連續兩次相同），用來跳過消除與敵人攻擊的動畫。"""
    last = None
    for _ in range(tries):
        img = grab(source)
        b = read_board(img, geo)
        if (b != 0).all() and last is not None and np.array_equal(b, last):
            return img, b
        last = b
        time.sleep(interval)
    return None, last


def main():
    ap = argparse.ArgumentParser(description="神魔之塔自動轉珠")
    ap.add_argument("--source", default="adb", help="畫面來源：adb（預設）、window（QtScrcpy 視窗）或圖片路徑")
    ap.add_argument("--steps", type=int, default=45, help="路徑最多幾步（預設 45）")
    ap.add_argument("--beam", type=int, default=4000, help="搜尋寬度，越大越好但越慢")
    ap.add_argument("--diag", action="store_true", help="允許斜轉")
    ap.add_argument("--prefer", type=int, default=0, help="偏好消除的屬性 1~6")
    ap.add_argument("--step-ms", type=int, default=60, help="每走一格的時間（毫秒）")
    ap.add_argument("--loop", action="store_true", help="每回合自動轉珠，Ctrl+C 停止")
    ap.add_argument("--dry-run", action="store_true", help="只計算路徑，不操作手機")
    ap.add_argument("--debug", metavar="PNG", help="輸出標上路徑的偵錯圖")
    args = ap.parse_args()

    touch = None
    try:
        if not args.dry_run:
            touch = Touch().start()
        img = grab(args.source)
        geo = load_or_locate(img)
        while True:
            board = read_board(img, geo)
            print(board_to_text(board))
            if (board == 0).any():
                print(f"有 {(board == 0).sum()} 格無法辨識（可能在動畫中或不在戰鬥畫面）")
                if not args.loop:
                    return 1
            else:
                t0 = time.time()
                r = ensure_move(solve_full(board, args.steps, args.beam, args.diag, args.prefer))
                combos, runes, path, after = r["combos"], r["runes"], r["path"], r["after"]
                if r["pass_move"]:
                    print("沒有可消除的珠子，移動一格讓回合過去")
                print(f"→ {combos} combo / 消除 {runes} 顆 / {len(path) - 1} 步"
                      f"（計算 {time.time() - t0:.2f}s），從 {path[0]} {NAMES[int(board[path[0]])]} 開始")
                print("轉完後：\n" + board_to_text(after))
                if args.debug:
                    vis = draw_debug(img, geo, board)
                    pts = np.array(path_to_points(path, geo, 1.0), np.int32)
                    cv2.polylines(vis, [pts], False, (255, 255, 255), 6)
                    cv2.circle(vis, tuple(pts[0]), 18, (0, 255, 0), -1)
                    cv2.circle(vis, tuple(pts[-1]), 18, (0, 0, 255), -1)
                    cv2.imwrite(args.debug, vis)
                if touch and len(path) > 1:
                    scale = touch.width / img.shape[1]   # 視窗截圖與手機實際解析度的比例
                    touch.drag(path_to_points(path, geo, scale), step_ms=args.step_ms)
                    print("已完成轉珠\n")
            if not args.loop:
                return 0
            time.sleep(3)  # 等消除動畫與敵人回合
            img, _ = stable_board(args.source, geo)
            if img is None:
                img = grab(args.source)
    except KeyboardInterrupt:
        print("停止")
    finally:
        if touch:
            touch.close()


if __name__ == "__main__":
    sys.exit(main())
