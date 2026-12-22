"""神魔之塔 自動轉珠 GUI

    python gui.py

自動模式：按「開始」後持續循環：等盤面穩定 → 辨識 → 計算路徑 → 轉珠，直到按「停止」。
手動模式：按「開始」辨識並計算路徑後暫停。這時可以：
          - 修改盤面顏色（色盤選顏色後左鍵點格子；右鍵點格子依序切換顏色）
          - 指定起點（色盤選「起點」後點格子；再點一次同一格取消）
          - 調整轉珠目標（最多 Combo / 消 5 珠 / 十字 / L 字 / T 字，可指定顏色與組數）
          改完會自動重新計算。按「啟動轉珠」轉珠後，會自動等盤面穩定、重新辨識，
          再停在「等待啟動轉珠」，直到按「停止」。
"""
import nowindow  # noqa: F401  （第一個 import：adb.exe / solver.exe 不跳出命令視窗）
import base64
import ctypes
import json
import os
import queue
import re
import threading
from concurrent.futures import ThreadPoolExecutor
import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from autoplay import SHAPES, SPECIAL_GOALS, ensure_move, pass_move, path_to_points, solve_full
from board import (H, W, NAMES, board_problems, in_battle, board_dimmed, is_qmark_board, load_or_locate,
                   read_board_full, read_board_multi, find_start_end, find_puzzle_zone,
                   find_wind_columns, find_bombs, find_elec_ban, barrier_board, find_race, find_streamer, find_holes, find_noclear, find_seals, find_miasma,
                   find_card_zone, card_colors, find_buoys, read_board_hue,
                   is_blood_domain, read_board_blood, find_scorch, find_seal_array)
from capture import grab
import subprocess

import capture
import mouse
import arena
import screens
import enemy
import enemy_skills
import battle_wave
import skills
import stamina
import script as stage_script
from touch import ADB, Touch

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = os.path.join(HERE, "gui_settings.json")

CELL = 64
FILL = {0: "#6b6b6b", 1: "#2f7df6", 2: "#e5392c", 3: "#2fae49",
        4: "#f0bd1e", 5: "#9a3fd0", 6: "#f46db0", 7: "#3a2420", 8: "#b5541c", 9: "#6fa8c8",
        10: "#8b0a1a", 11: "#d9485f"}
DEFAULTS = {"mode": "manual", "source": "adb", "steps": 45, "beam": 4000, "diag": False,
            "prefer": 0, "step_ms": 60, "wait_after": 3.0, "no_repeat": False,
            "shape": "none", "shape_color": 0, "shape_count": 1,
            "first_combos": 0, "first_runes": 0, "direction": "", "must_colors": [],
            "clear_all": [], "zone_color": 0, "zone_combos": 1, "unlock": True,
            "first_avoid": [], "ban_colors": [], "min_combo": False, "same_combo": [], "drag": "adb",
            "unknown_obstacle": True, "unpetrify": True, "time_limit": 0.0, "burn_max": 4,
            "avoid_atk": True, "electric": True, "weathered": True, "enh_bonus": True, "race_bonus": True,
            "first_enh": "", "atk_low_combo": 3, "card_col": 0, "card_color": 1, "streamer_card": 0,
            "repeat": False, "repeat_max": 0, "potion": False, "potion_max": 10, "arena": False, "arena_max": 3, "arena_revive": True, "num_auto": True, "skill_auto": True,
            "script_on": False, "script_text": "", "script_quick": True,
            "shot_secs": 0.5}
CARD_CHOICES = ["不使用"] + [f"第 {i} 張" for i in range(1, 7)]
DEFAULT_WINDOW_SIZE = (1485, 853)   # GUI 啟動時的視窗大小（寬 x 高，工作區像素）
DRAG_OVERHEAD_MS = 300   # 拖曳的額外時間（按住、放開前的停頓等），計算時間上限時預留
MAX_OBSTACLES = 8   # 「?」格超過這個數量，多半是動畫或不在戰鬥畫面，不當作障礙
DRAG_CHOICES = {"adb": "adb 觸控", "mouse": "滑鼠（QtScrcpy 視窗）"}
COLOR_CHOICES = ["0 任意", "1 水", "2 火", "3 木", "4 光", "5 暗", "6 心"]
PREFER_CHOICES = ["0 不指定"] + COLOR_CHOICES[1:]
SHAPE_KEYS = list(SHAPES)               # none, line5, cross, l, t
# 色盤上的標記工具（1~6 是改顏色）
START_TOOL, END_TOOL, FORBID_TOOL, MUST_TOOL, CLEAR_TOOL, ZONE_TOOL, LOCK_TOOL = 0, -1, -2, -3, -4, -5, -6
ELEC_TOOL, WEATHER_TOOL, ENH_TOOL, ATK_TOOL, SHATTER_TOOL, BURN_TOOL, STICKY_TOOL, GUARD_TOOL, RACE_TOOL = -7, -8, -9, -10, -11, -12, -13, -14, -15
MARK_TOOLS = [(START_TOOL, "起點", "#00a844"), (END_TOOL, "終點", "#d62020"),
              (FORBID_TOOL, "禁止", "#000000"), (MUST_TOOL, "必經", "#c99a00"),
              (CLEAR_TOOL, "必消", "#8e44ad"), (ZONE_TOOL, "區域", "#0097a7"),
              (LOCK_TOOL, "鎖定", "#7f8c8d"), (ELEC_TOOL, "電擊", "#d4a017"),
              (WEATHER_TOOL, "風化", "#7f8c8d"), (ENH_TOOL, "強化", "#e67e22"),
              (ATK_TOOL, "攻↓", "#c0392b"), (SHATTER_TOOL, "碎裂", "#333333"), (BURN_TOOL, "燃燒", "#e8590c"), (STICKY_TOOL, "黏附", "#2b8a3e"), (GUARD_TOOL, "加護", "#1c7ed6"), (RACE_TOOL, "種族", "#b8860b")]


def zone_problem(zone):
    """拼圖盾區域必須上下左右相連且至少 3 格；沒問題回傳空字串。"""
    zone = set(map(tuple, zone))
    if not zone:
        return ""
    if len(zone) < 3:
        return f"只有 {len(zone)} 格（至少要 3 格）"
    start = next(iter(zone))
    seen, stack = {start}, [start]
    while stack:
        r, c = stack.pop()
        for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if n in zone and n not in seen:
                seen.add(n)
                stack.append(n)
    return "" if len(seen) == len(zone) else "格子沒有全部相連"


class App:
    def __init__(self, root):
        self.root = root
        root.title("神魔之塔 自動轉珠")
        root.resizable(False, False)

        self.ui_q = queue.Queue()          # 背景執行緒 → 介面 的訊息
        self.stop_evt = threading.Event()
        self.touch = None
        self.touch_lock = threading.Lock()
        self.geo = None
        self.img = None
        self.board = None                  # 目前（可編輯）盤面
        self.start = None                  # 指定的起點 (r, c)
        self.end = None                    # 指定的終點 (r, c)
        self.forbid = set()                # 不能經過的格子
        self.must = set()                  # 必須經過的格子
        self.must_clear = set()            # 這些格子的珠子必須被消除（轉珠後清除）
        self.zone = set()                  # 區域（保留到手動清除）
        self.locked = set()                # 鎖定符石（每次辨識自動偵測，也可用「鎖定」工具修正）
        self._scan_locked = set()
        self.ice1 = set()                  # 冰凍第 1 階段（可以消除，要優先首消）
        self._scan_ice1 = set()
        self.atk = set()                   # 攻下降心（盡量不要消）
        self._scan_atk = set()
        self.elec = set()                  # 電擊珠（不能碰、要消除）
        self._scan_elec = set()
        self.weather = set()               # 風化石（不能碰、優先消除）
        self._scan_weather = set()
        self.banned = set()                # 禁消珠（只能移動、不能消除）
        self.shatter = set()               # 碎裂位置（位置固定；停在裡面的珠子不能消除，可以移動、經過）
        self._scan_shatter = set()
        self._scan_sealarr = {}            # 封印石陣：{(r, c): 底下珠子顏色}（可移動、經過，停在裡面的珠子不能消除）
        self._scan_scorch = {}             # 灼熱地型：{(r, c): 底下珠子顏色}（可起手、可經過，停在裡面的珠子不能消除）
        self._scan_burn = set()
        self.guard = set()                 # 加護石（跟著珠子走；盤面上至少要留一顆）
        self._scan_guard = set()
        self._scan_streamer = None         # 流光符號：{"cell", "lit", "full"}（find_streamer）
        self.race = set()                  # 種族符石（右上角圓形種族徽章；跟著珠子走；消掉時對應種族攻擊力上升）
        self._scan_race = set()
        self._scan_hole = set()            # 黑洞地形：可以經過，但轉珠不能在這些格子結束
        self._scan_cardzone = set()        # 角色地型盾的地型（四角黃色 L 框）：轉珠要結束在這些格子
        self._scan_buoys = set()           # 起動浮標：有金色菱形浮標的角色卡（欄 0~5）→ 只能從這些卡起手
        self._scan_cards = [0] * 6         # 上方 6 張角色卡的屬性（從人物卡起手時手上拿的顏色）
        self._scan_miasma = set()          # 瘴氣珠（黃綠色亮點；不能經過）
        self._scan_seal = set()            # 虛印珠（右上角紫框花徽章；跟著珠子走；累計消除 10 顆 HP 歸 0 → 一律不要消）
        self._scan_noclear = {}            # 黑白石盤面：{(r, c): "music" 音樂石 / "ban" 禁消石}（可移動、不能消除，盤面上是 0）
        self._scan_wind = set()            # 爆風地形（整欄不能移動、不能碰）＋炸彈（不可觸碰）
        self._scan_bomb = set()
        self._scan_elecban = set()         # 電擊＋禁止珠（淡白珠＋淡紅 ⊘＋藍色閃電；不能碰、不能消，和炸彈一樣處理）
        self.wind = set()
        self.sticky = set()                # 黏附地形（位置固定；可以當起點、可以消，但路徑不能走進去）
        self._scan_sticky = set()
        self.burn = set()                  # 燃燒地形（位置固定；可以消、可以經過，但每經過一次扣血）
        self._scan_banned = set()
        self.enh = set()                   # 強化符石
        self._scan_enh = set()
        self._scan_startend = (None, None)   # 起結盾：自動偵測的起點、終點
        self._scan_zone = set()              # 拼圖盾：自動偵測的區域
        self._zone_logged = None
        self.result = None                 # solve_full 的結果 + "secs"
        self.solve_seq = 0                 # 用來丟棄過時的計算結果
        self.state = "idle"
        self._resolve_after = None

        self._load_settings()
        self._build()
        self._update_script_label()
        self._set_state("idle")
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.connected = False
        self._preview_busy = False
        root.after(50, self._poll)
        root.after(1000, self._preview_tick)

    # ------------------------------------------------------------ 設定
    def _load_settings(self):
        s = dict(DEFAULTS)
        try:
            with open(SETTINGS, encoding="utf-8") as f:
                s.update(json.load(f))
        except Exception:
            pass
        self.window_size = list(s.get("window_size") or DEFAULT_WINDOW_SIZE)
        self.v_mode = tk.StringVar(value=s["mode"])
        self.v_source = tk.StringVar(value=s["source"])
        self.v_drag = tk.StringVar(value=DRAG_CHOICES.get(s["drag"], DRAG_CHOICES["adb"]))
        self.v_steps = tk.IntVar(value=s["steps"])
        self.v_beam = tk.IntVar(value=s["beam"])
        self.v_diag = tk.BooleanVar(value=s["diag"])
        self.v_no_repeat = tk.BooleanVar(value=s["no_repeat"])
        self.v_prefer = tk.StringVar(value=PREFER_CHOICES[int(s["prefer"])])
        self.v_step_ms = tk.IntVar(value=s["step_ms"])
        self.v_wait = tk.DoubleVar(value=s["wait_after"])
        # 右邊 App 畫面的更新間隔（待命、自動模式都是；使用者 2026-12-17：原本待命每秒一張，自動模式只在辨識時才更新 → 看起來很慢）
        self.v_shot = tk.DoubleVar(value=s.get("shot_secs", 0.5))
        self._shot_secs = self.params_shot()
        self.v_shot.trace_add("write", lambda *a: setattr(self, "_shot_secs", self.params_shot()))
        self.v_time_limit = tk.DoubleVar(value=s["time_limit"])
        self.v_burn_max = tk.IntVar(value=s.get("burn_max", 4))
        self.v_shape = tk.StringVar(value=s["shape"] if s["shape"] in SHAPES else "none")
        self.v_shape_color = tk.StringVar(value=COLOR_CHOICES[int(s["shape_color"])])
        self.v_shape_count = tk.IntVar(value=s["shape_count"])
        self.v_first_combos = tk.IntVar(value=s["first_combos"])
        self.v_first_runes = tk.IntVar(value=s["first_runes"])
        self.v_dir = tk.StringVar(value=s["direction"])
        self.v_must_colors = {c: tk.BooleanVar(value=c in s["must_colors"]) for c in range(1, 7)}
        self.v_clear_all = {c: tk.BooleanVar(value=c in s["clear_all"]) for c in range(1, 7)}
        self.v_zone_color = tk.StringVar(value=COLOR_CHOICES[int(s["zone_color"])])
        self.v_zone_combos = tk.IntVar(value=s["zone_combos"])
        self.v_unlock = tk.BooleanVar(value=s["unlock"])
        self.v_unknown_obstacle = tk.BooleanVar(value=s["unknown_obstacle"])
        self.v_unpetrify = tk.BooleanVar(value=s["unpetrify"])
        self.v_avoid_atk = tk.BooleanVar(value=s["avoid_atk"])
        self.v_electric = tk.BooleanVar(value=s["electric"])
        self.v_weathered = tk.BooleanVar(value=s["weathered"])
        self.v_enh_bonus = tk.BooleanVar(value=s["enh_bonus"])
        self.v_race_bonus = tk.BooleanVar(value=s.get("race_bonus", True))
        self.v_first_enh = tk.StringVar(value=s["first_enh"])
        self.v_atk_low = tk.IntVar(value=s["atk_low_combo"])
        self.v_card = tk.StringVar(value=CARD_CHOICES[int(s["card_col"])])
        self.v_card_color = tk.StringVar(value=COLOR_CHOICES[int(s["card_color"])])
        self.v_streamer = tk.StringVar(value=CARD_CHOICES[int(s.get("streamer_card", 0))])
        self.v_repeat = tk.BooleanVar(value=s["repeat"])
        self.v_repeat_max = tk.IntVar(value=s["repeat_max"])
        self.v_potion = tk.BooleanVar(value=s["potion"])
        self.v_potion_max = tk.IntVar(value=s["potion_max"])
        self.v_arena = tk.BooleanVar(value=s.get("arena", False))
        self.v_arena_max = tk.IntVar(value=s.get("arena_max", 3))
        self.v_arena_revive = tk.BooleanVar(value=s.get("arena_revive", True))
        self.v_num_auto = tk.BooleanVar(value=s["num_auto"])
        self.v_skill_auto = tk.BooleanVar(value=s.get("skill_auto", True))
        self.v_script_on = tk.BooleanVar(value=s.get("script_on", False))
        self.v_script_quick = tk.BooleanVar(value=s.get("script_quick", True))
        self.v_script_start = tk.IntVar(value=1)
        self._script_text = s.get("script_text", "")
        self._script_runner = None         # 關卡 script（自動模式開始時建立；背景執行緒用）
        self._wave_seen = None             # 等待中讀到的「Battle NN/MM」橫幅：(第幾場, 總場數, 截圖)
        self._dim_since = None             # 換場開始的時間（只用來記錄）
        self._zero_run = self._enemy_run = 0   # 換場中連續幾張沒有 / 有敵人血條
        self._enemy_armed = False          # 這一場看過敵人（敵人不見了才算打完）
        self._scan_skills = []             # 敵人技能圖示（enemy_skills.detect 的結果）
        self._scan_barrier = False         # 結界地型（盤面綠色格線）：只能首消
        self._barrier_logged = False
        self._skills_logged = None
        self._scan_num = (False, None, [], None)   # 敵人「Num」盾：(有沒有, 數字, 圖示位置, 截圖)
        self._num_logged = None
        self._repeat_cfg = None      # (重複刷關的設定) 在按「開始」時從介面讀出，給背景執行緒用
        self._repeat_runs = 0
        self._arena_max = None       # 鬥技場重複戰鬥的次數（None = 沒開）
        self._arena_runs = 0
        self._arena_revive = True
        self._last_tap = 0.0     # 自動重複刷關：這個時間之前不點任何東西
        self._tap_hist = {}      # 每個按鈕上次點的時間（同一個按鈕短時間內不重複點）
        self._qmark = False          # 目前盤面是「?」號珠（要先移動一格才會顯示）
        self._allow_unknown = bool(s["unknown_obstacle"])
        self.v_first_avoid = {c: tk.BooleanVar(value=c in s["first_avoid"]) for c in range(1, 7)}
        self.v_same_combo = {c: tk.BooleanVar(value=c in s["same_combo"]) for c in range(1, 7)}
        self.v_ban_colors = {c: tk.BooleanVar(value=c in s.get("ban_colors", [])) for c in range(1, 7)}
        self.v_min_combo = tk.BooleanVar(value=s["min_combo"])
        self.v_paint = tk.IntVar(value=1)

    def _save_settings(self):
        try:
            with open(SETTINGS, "w", encoding="utf-8") as f:
                json.dump(self.params() | {"mode": self.v_mode.get(), "source": self.v_source.get(),
                                           "window_size": self.window_size},
                          f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def params_shot(self):
        try:
            return max(0.1, min(5.0, float(self.v_shot.get())))
        except (tk.TclError, ValueError):
            return 0.5

    def params(self):
        def num(var, default, lo, hi, cast=int):
            try:
                return max(lo, min(hi, cast(var.get())))
            except (tk.TclError, ValueError):
                return default
        return {
            "steps": num(self.v_steps, 45, 1, 999), "beam": num(self.v_beam, 4000, 50, 100000),
            "diag": bool(self.v_diag.get()), "no_repeat": bool(self.v_no_repeat.get()),
            "prefer": int(self.v_prefer.get()[0]),
            "step_ms": num(self.v_step_ms, 60, 10, 1000),
            "wait_after": num(self.v_wait, 3.0, 0, 60, float),
            "shot_secs": self.params_shot(),
            "time_limit": num(self.v_time_limit, 0.0, 0, 60, float),
            "burn_max": num(self.v_burn_max, 4, 0, 99),
            "shape": self.v_shape.get(), "shape_color": int(self.v_shape_color.get()[0]),
            "shape_count": num(self.v_shape_count, 1, 1, 3),
            "first_combos": num(self.v_first_combos, 0, 0, 10),
            "first_runes": num(self.v_first_runes, 0, 0, 30),
            "direction": self.v_dir.get(),
            "must_colors": [c for c, v in self.v_must_colors.items() if v.get()],
            "clear_all": [c for c, v in self.v_clear_all.items() if v.get()],
            "zone_color": int(self.v_zone_color.get()[0]),
            "zone_combos": num(self.v_zone_combos, 1, 1, 10),
            "unlock": bool(self.v_unlock.get()),
            "first_avoid": [c for c, v in self.v_first_avoid.items() if v.get()],
            "same_combo": [c for c, v in self.v_same_combo.items() if v.get()],
            "ban_colors": [c for c, v in self.v_ban_colors.items() if v.get()],
            "min_combo": bool(self.v_min_combo.get()),
            "drag": self.drag_method(),
            "unknown_obstacle": bool(self.v_unknown_obstacle.get()),
            "unpetrify": bool(self.v_unpetrify.get()),
            "avoid_atk": bool(self.v_avoid_atk.get()),
            "electric": bool(self.v_electric.get()),
            "weathered": bool(self.v_weathered.get()),
            "enh_bonus": bool(self.v_enh_bonus.get()),
            "race_bonus": bool(self.v_race_bonus.get()),
            "first_enh": self.v_first_enh.get(),
            "atk_low_combo": num(self.v_atk_low, 3, 0, 10),
            "card_col": CARD_CHOICES.index(self.v_card.get()) if self.v_card.get() in CARD_CHOICES else 0,
            "card_color": int(self.v_card_color.get()[0]),
            # 流光牌：流光能量滿（流光符號 6 / 8 角全藍）時，轉珠最後從第一列移到這張角色牌上放開（0 = 不使用）
            "streamer_card": CARD_CHOICES.index(self.v_streamer.get()) if self.v_streamer.get() in CARD_CHOICES else 0,
            "repeat": bool(self.v_repeat.get()),
            "repeat_max": num(self.v_repeat_max, 0, 0, 9999),
            "potion": bool(self.v_potion.get()), "potion_max": num(self.v_potion_max, 10, 1, 999),
            "arena": bool(self.v_arena.get()),
            "arena_max": num(self.v_arena_max, 3, 1, 999),
            "arena_revive": bool(self.v_arena_revive.get()),
            "num_auto": bool(self.v_num_auto.get()),
            "skill_auto": bool(self.v_skill_auto.get()),
            "script_on": bool(self.v_script_on.get()), "script_quick": bool(self.v_script_quick.get()),
            "script_text": self._script_text,
            # 只在手動模式使用人物卡起點：(欄 0~5, 顏色)
            "card": ([CARD_CHOICES.index(self.v_card.get()) - 1, int(self.v_card_color.get()[0])]
                     if self.v_mode.get() == "manual" and self.v_card.get() in CARD_CHOICES[1:] else None),
        }

    def markers(self):
        return {"start": self.start, "end": self.end,
                "forbid": sorted(self.forbid), "must": sorted(self.must),
                "must_clear": sorted(self.must_clear), "zone": sorted(self.zone),
                "locked": sorted(self.locked), "ice1": sorted(self.ice1),
                "atk": sorted(self.atk), "elec": sorted(self.elec),
                "weather": sorted(self.weather), "enh": sorted(self.enh),
                "banned": sorted(self.banned), "shatter": sorted(self.shatter),
                "burn": sorted(self.burn), "sticky": sorted(self.sticky), "wind": sorted(self.wind),
                "guard": sorted(self.guard), "race": sorted(self.race),
                "streamer": getattr(self, "_scan_streamer", None),
                "hole": sorted(getattr(self, "_scan_hole", ())),
                "scorch": sorted(getattr(self, "_scan_scorch", {})),
                "sealarr": sorted(getattr(self, "_scan_sealarr", {})),
                "noclear": sorted(getattr(self, "_scan_noclear", {}).items()),
                "seal": sorted(getattr(self, "_scan_seal", ())),
                "miasma": sorted(getattr(self, "_scan_miasma", ())),
                "cardzone": sorted(getattr(self, "_scan_cardzone", ())),
                "cards": list(getattr(self, "_scan_cards", [0] * 6)),
                "buoys": sorted(getattr(self, "_scan_buoys", ()))}

    # ------------------------------------------------------------ 介面
    def _build(self):
        pad = {"padx": 6, "pady": 3}
        outer = ttk.Frame(self.root, padding=8)
        outer.grid(row=0, column=0, sticky="n")
        left = ttk.Frame(outer)          # 第一欄：模式、轉珠目標、消除條件
        left.grid(row=0, column=0, sticky="n")
        left2 = ttk.Frame(outer)         # 第二欄：參數、按鈕
        left2.grid(row=0, column=1, sticky="n")

        box = ttk.LabelFrame(left, text="模式", padding=6)
        box.pack(fill="x", **pad)
        ttk.Radiobutton(box, text="手動（辨識後暫停，可修改盤面）", value="manual",
                        variable=self.v_mode).pack(anchor="w")
        ttk.Radiobutton(box, text="自動（持續辨識並轉珠）", value="auto",
                        variable=self.v_mode).pack(anchor="w")
        ttk.Checkbutton(box, text="自動重複刷關（結算按「戰鬥準備」→ 準備畫面按「確定」）",
                        variable=self.v_repeat).pack(anchor="w", padx=(18, 0))
        rep = ttk.Frame(box)
        rep.pack(anchor="w", padx=(36, 0))
        ttk.Label(rep, text="最多").pack(side="left")
        ttk.Spinbox(rep, from_=0, to=9999, textvariable=self.v_repeat_max, width=5).pack(side="left", padx=2)
        ttk.Label(rep, text="次（0 = 不限）").pack(side="left")
        pot = ttk.Frame(box)
        pot.pack(anchor="w", padx=(36, 0))
        ttk.Checkbutton(pot, text="體力不足時用藥水（先用小的，絕不用魔法石），最多",
                        variable=self.v_potion).pack(side="left")
        ttk.Spinbox(pot, from_=1, to=999, textvariable=self.v_potion_max, width=4).pack(side="left", padx=2)
        ttk.Label(pot, text="支").pack(side="left")
        ttk.Checkbutton(box, text="鬥技場重複戰鬥（大廳 → 第 1 關 → 第 1 個戰友 → 確定 → 返回選單）",
                        variable=self.v_arena).pack(anchor="w", padx=(18, 0))
        ar = ttk.Frame(box)
        ar.pack(anchor="w", padx=(36, 0))
        ttk.Spinbox(ar, from_=1, to=999, textvariable=self.v_arena_max, width=5).pack(side="left", padx=2)
        ttk.Label(ar, text="次（挑戰次數用完也會停）").pack(side="left")
        ttk.Checkbutton(box, text="戰敗時自動按「確定」復活（扣除 30% 總戰力點；不勾 = 停止並通知）",
                        variable=self.v_arena_revive).pack(anchor="w", padx=(36, 0))
        sc = ttk.Frame(box)
        sc.pack(anchor="w", padx=(18, 0))
        ttk.Checkbutton(sc, text="使用關卡 script", variable=self.v_script_on,
                        command=self._update_script_label).pack(side="left")
        ttk.Button(sc, text="編輯…", width=6, command=self.on_edit_script).pack(side="left", padx=4)
        ttk.Label(sc, text="從第").pack(side="left")
        ttk.Spinbox(sc, from_=1, to=99, textvariable=self.v_script_start, width=3).pack(side="left", padx=2)
        ttk.Label(sc, text="場開始").pack(side="left")
        ttk.Checkbutton(box, text="空轉 / 拉隊長回合換場後不做完整辨識（快約 2.5 秒；有炸彈、爆風、瘴氣等地形的關卡請取消）",
                        variable=self.v_script_quick).pack(anchor="w", padx=(36, 0))
        self.lbl_script = ttk.Label(box, text="", foreground="#06c")
        self.lbl_script.pack(anchor="w", padx=(36, 0))

        box = ttk.LabelFrame(left, text="轉珠目標", padding=6)
        box.pack(fill="x", **pad)
        for i, key in enumerate(SHAPE_KEYS):
            ttk.Radiobutton(box, text=SHAPES[key], value=key, variable=self.v_shape).grid(
                row=i // 2, column=i % 2, sticky="w", padx=2)
        sub = ttk.Frame(box)
        sub.grid(row=(len(SHAPE_KEYS) + 1) // 2, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Label(sub, text="顏色").pack(side="left")
        self.cb_shape_color = ttk.Combobox(sub, textvariable=self.v_shape_color, width=6,
                                           values=COLOR_CHOICES, state="readonly")
        self.cb_shape_color.pack(side="left", padx=(2, 8))
        ttk.Label(sub, text="組數").pack(side="left")
        self.sp_shape_count = ttk.Spinbox(sub, from_=1, to=3, textvariable=self.v_shape_count,
                                          width=3, state="readonly")
        self.sp_shape_count.pack(side="left", padx=2)

        box = ttk.LabelFrame(left, text="消除條件", padding=6)
        box.pack(fill="x", **pad)
        ttk.Label(box, text="首消 Combo 限定").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Spinbox(box, from_=0, to=10, textvariable=self.v_first_combos, width=4,
                    state="readonly").grid(row=0, column=1, sticky="w")
        ttk.Label(box, text="（0 不限）").grid(row=0, column=2, sticky="w")
        ttk.Label(box, text="首消珠數 限定").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Spinbox(box, from_=0, to=30, textvariable=self.v_first_runes, width=4,
                    state="readonly").grid(row=1, column=1, sticky="w")
        ttk.Label(box, text="（0 不限）").grid(row=1, column=2, sticky="w")
        ttk.Checkbutton(box, text="自動讀取敵人「Num N」盾（首消剛好 N 顆）",
                        variable=self.v_num_auto).grid(row=21, column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Checkbutton(box, text="依敵人技能圖示自動調整（Combo 盾、屬性盾、禁消…）",
                        variable=self.v_skill_auto).grid(row=22, column=0, columnspan=3, sticky="w")
        sub = ttk.Frame(box)
        sub.grid(row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))
        for val, text in (("", "不指定"), ("v", "直行優先"), ("h", "橫行優先")):
            ttk.Radiobutton(sub, text=text, value=val, variable=self.v_dir).pack(side="left", padx=(0, 4))
        ttk.Checkbutton(box, text="首消 Combo 越少越好（消珠越多越好）",
                        variable=self.v_min_combo).grid(row=3, column=0, columnspan=3, sticky="w",
                                                         pady=(4, 0))
        sub = ttk.Frame(box)
        sub.grid(row=20, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Label(sub, text="強化石首消：").pack(side="left")
        for val, text in (("", "不限"), ("only", "只能消強化石"), ("none", "不能消強化石")):
            ttk.Radiobutton(sub, text=text, value=val, variable=self.v_first_enh).pack(side="left")
        # 顏色條件：每列一個標題 + 六個顏色切換鈕
        color_rows = [("必需消除", self.v_must_colors), ("首消全部消除", self.v_clear_all),
                      ("首消不消", self.v_first_avoid), ("首消同 Combo 數（各色 combo 數相同）", self.v_same_combo),
                      ("禁消（只能移動，不能消除；偵測到禁消珠會自動加上）", self.v_ban_colors)]
        for i, (label, vars_) in enumerate(color_rows):
            ttk.Label(box, text=label).grid(row=4 + 2 * i, column=0, columnspan=3, sticky="w",
                                            pady=(5, 0))
            sub = ttk.Frame(box)
            sub.grid(row=5 + 2 * i, column=0, columnspan=3, sticky="w")
            for c in range(1, 7):
                tk.Checkbutton(sub, text=NAMES[c], variable=vars_[c], indicatoron=False,
                               width=3, bg="#ddd", selectcolor=FILL[c],
                               font=("Microsoft JhengHei", 10, "bold")).pack(side="left", padx=1)

        box = ttk.LabelFrame(left, text="區域消除 / 拼圖盾（用「區域」標記圈出格子）", padding=6)
        box.pack(fill="x", **pad)
        ttk.Label(box, text="顏色").grid(row=0, column=0, sticky="w")
        ttk.Combobox(box, textvariable=self.v_zone_color, width=6, values=COLOR_CHOICES,
                     state="readonly").grid(row=0, column=1, sticky="w", padx=(2, 8))
        ttk.Label(box, text="區域須相連、至少 3 格；整個區域要在首消\n用同色、同一組 combo 一起消除",
                  foreground="#666").grid(row=1, column=0, columnspan=5, sticky="w", pady=(2, 0))

        box = ttk.LabelFrame(left2, text="參數", padding=6)
        box.pack(fill="x", **pad)
        rows = [
            ("畫面來源", ttk.Combobox(box, textvariable=self.v_source, width=10,
                                     values=["adb", "window"], state="readonly")),
            ("轉珠方式", self._make_drag_combo(box)),
            ("最多步數", ttk.Spinbox(box, from_=5, to=999, textvariable=self.v_steps, width=8)),
            ("搜尋寬度", ttk.Spinbox(box, from_=200, to=50000, increment=500,
                                    textvariable=self.v_beam, width=8)),
            ("偏好屬性", ttk.Combobox(box, textvariable=self.v_prefer, width=10,
                                     values=PREFER_CHOICES, state="readonly")),
            ("每格時間 ms", ttk.Spinbox(box, from_=20, to=500, increment=10,
                                      textvariable=self.v_step_ms, width=8)),
            ("轉珠後等待 s", ttk.Spinbox(box, from_=0.5, to=20, increment=0.5,
                                       textvariable=self.v_wait, width=8)),
            ("畫面更新間隔 s", ttk.Spinbox(box, from_=0.1, to=5, increment=0.1,
                                        textvariable=self.v_shot, width=8)),
            ("轉珠時限 s（0 不限）", ttk.Spinbox(box, from_=0, to=20, increment=0.5,
                                            textvariable=self.v_time_limit, width=8)),
            ("燃燒地形最多經過", ttk.Spinbox(box, from_=0, to=99, textvariable=self.v_burn_max, width=8)),
        ]
        for i, (label, w) in enumerate(rows):
            ttk.Label(box, text=label).grid(row=i, column=0, sticky="w", pady=2)
            w.grid(row=i, column=1, sticky="w", pady=2)
        ttk.Checkbutton(box, text="走過的格子不重複", variable=self.v_no_repeat).grid(
            row=len(rows), column=0, columnspan=2, sticky="w", pady=2)
        ttk.Checkbutton(box, text="允許斜轉", variable=self.v_diag).grid(
            row=len(rows) + 1, column=0, columnspan=2, sticky="w", pady=2)
        ttk.Checkbutton(box, text="優先首消鎖定 / 冰凍第1階段符石\n（全部消除才能造成傷害）",
                        variable=self.v_unlock).grid(
            row=len(rows) + 2, column=0, columnspan=2, sticky="w", pady=2)
        ttk.Checkbutton(box, text="無法辨識的格子（如岩漿格）\n視為障礙，路徑不經過",
                        variable=self.v_unknown_obstacle).grid(
            row=len(rows) + 3, column=0, columnspan=2, sticky="w", pady=2)
        ttk.Checkbutton(box, text="優先解除石化（岩漿格）",
                        variable=self.v_unpetrify).grid(
            row=len(rows) + 4, column=0, columnspan=2, sticky="w", pady=2)
        atk_box = ttk.Frame(box)
        atk_box.grid(row=len(rows) + 5, column=0, columnspan=2, sticky="w", pady=2)
        ttk.Checkbutton(atk_box, text="避免消除攻下降石（消 1 顆 -20% 攻擊）",
                        variable=self.v_avoid_atk).pack(anchor="w")
        atk_low = ttk.Frame(atk_box)
        atk_low.pack(anchor="w", padx=(20, 0))
        ttk.Label(atk_low, text="combo ≤").pack(side="left")
        ttk.Spinbox(atk_low, from_=0, to=10, textvariable=self.v_atk_low, width=3,
                    state="readonly").pack(side="left", padx=2)
        ttk.Label(atk_low, text="時改為優先消除（0 = 不改）").pack(side="left")
        ttk.Checkbutton(box, text="電擊珠：路徑不碰，並優先消除",
                        variable=self.v_electric).grid(
            row=len(rows) + 6, column=0, columnspan=2, sticky="w", pady=2)
        ttk.Checkbutton(box, text="風化石：路徑不碰，並優先消除",
                        variable=self.v_weathered).grid(
            row=len(rows) + 7, column=0, columnspan=2, sticky="w", pady=2)
        ttk.Checkbutton(box, text="優先消除 / 生成強化符石\n（一般符石一組消 ≥5 顆會生成 1 顆）",
                        variable=self.v_enh_bonus).grid(
            row=len(rows) + 8, column=0, columnspan=2, sticky="w", pady=2)
        ttk.Checkbutton(box, text="多消種族符石（右上角種族徽章，消掉時該種族攻擊力上升；\n每顆略少於 1 combo，不會為了它少很多 combo）",
                        variable=self.v_race_bonus).grid(
            row=len(rows) + 9, column=0, columnspan=2, sticky="w", pady=2)

        box = ttk.Frame(left2, padding=4)
        box.pack(fill="x", **pad)
        self.btn_connect = ttk.Button(box, text="連線", command=self.on_connect)
        self.btn_start = ttk.Button(box, text="開始", command=self.on_start)
        self.btn_go = ttk.Button(box, text="啟動轉珠", command=self.on_go)
        self.btn_stop = ttk.Button(box, text="停止", command=self.on_stop)
        self.btn_resolve = ttk.Button(box, text="重新計算", command=self.on_resolve)
        self.btn_clear_start = ttk.Button(box, text="清除標記", command=self.on_clear_marks)
        self.btn_recal = ttk.Button(box, text="重新定位盤面", command=self.on_recalibrate)
        self.btn_rescan = ttk.Button(box, text="重新辨識", command=self.on_rescan)
        self.btn_connect.grid(row=0, column=0, columnspan=2, sticky="ew", padx=2, pady=2)
        for i, b in enumerate([self.btn_start, self.btn_go, self.btn_stop,
                               self.btn_resolve, self.btn_clear_start, self.btn_recal, self.btn_rescan]):
            b.grid(row=1 + i // 2, column=i % 2, sticky="ew", padx=2, pady=2)

        # ---- 中間：盤面
        mid = ttk.Frame(self.root, padding=8)
        mid.grid(row=0, column=1, sticky="n")
        ttk.Label(mid, text="目前盤面（左鍵：套用色盤工具　右鍵：切換顏色）").pack(anchor="w")
        self.cv_board = tk.Canvas(mid, width=W * CELL, height=H * CELL, bg="#3a2a1c",
                                  highlightthickness=0)
        self.cv_board.pack()
        self.cv_board.bind("<Button-1>", self.on_left_click)
        self.cv_board.bind("<Button-3>", self.on_cycle)

        # 色盤（顏色 6 個一排，特殊格另一排）與標記工具（每排 5 個），讓中間欄不會超過盤面寬度
        pal = ttk.Frame(mid)
        pal.pack(pady=4)
        for i, v in enumerate(range(1, 12)):
            tk.Radiobutton(pal, text=NAMES[v], value=v, variable=self.v_paint, indicatoron=False,
                           width=5, bg=FILL[v], selectcolor=FILL[v], fg="white",
                           font=("Microsoft JhengHei", 10, "bold"),
                           activebackground=FILL[v]).grid(row=i // 6, column=i % 6, padx=2, pady=1,
                                                          sticky="ew")
        pal2 = ttk.Frame(mid)
        pal2.pack(pady=(0, 4))
        ttk.Label(pal2, text="標記（再點一次取消）：").grid(row=0, column=0, columnspan=5, sticky="w")
        for i, (val, text, color) in enumerate(MARK_TOOLS):
            tk.Radiobutton(pal2, text=text, value=val, variable=self.v_paint, indicatoron=False,
                           width=6, bg="#555", selectcolor=color, fg="white",
                           font=("Microsoft JhengHei", 10, "bold")).grid(row=1 + i // 5, column=i % 5,
                                                                         padx=2, pady=1, sticky="ew")
        card_box = ttk.Frame(mid)
        card_box.pack(pady=(0, 4))
        ttk.Label(card_box, text="人物卡起點（手動，只能往下）：").pack(side="left")
        ttk.Combobox(card_box, textvariable=self.v_card, values=CARD_CHOICES, width=7,
                     state="readonly").pack(side="left", padx=2)
        ttk.Label(card_box, text="顏色").pack(side="left")
        ttk.Combobox(card_box, textvariable=self.v_card_color, values=COLOR_CHOICES[1:], width=5,
                     state="readonly").pack(side="left", padx=2)
        st_box = ttk.Frame(mid)
        st_box.pack(pady=(0, 4))
        ttk.Label(st_box, text="流光牌（流光能量滿時，拿流光符石轉珠，最後放到這張角色牌上）：").pack(side="left")
        ttk.Combobox(st_box, textvariable=self.v_streamer, values=CARD_CHOICES, width=7,
                     state="readonly").pack(side="left", padx=2)

        ttk.Label(mid, text="轉完後（尚未消除）").pack(anchor="w", pady=(6, 0))
        self.cv_after = tk.Canvas(mid, width=W * CELL, height=H * CELL, bg="#3a2a1c",
                                  highlightthickness=0)
        self.cv_after.pack()

        # ---- 右邊：結果與截圖
        right = ttk.Frame(self.root, padding=8)
        right.grid(row=0, column=2, sticky="n")
        self.lbl_combo = tk.Label(right, text="— Combo", font=("Segoe UI", 28, "bold"), fg="#d35400")
        self.lbl_combo.pack(anchor="w")
        self.lbl_detail = ttk.Label(right, text="消除 — 顆 / — 步", font=("Microsoft JhengHei", 11), wraplength=300)
        self.lbl_detail.pack(anchor="w")
        self.lbl_shape = tk.Label(right, text="", font=("Microsoft JhengHei", 12, "bold"), wraplength=300, justify="left")
        self.lbl_shape.pack(anchor="w")
        self.lbl_first = ttk.Label(right, text="", font=("Microsoft JhengHei", 11), wraplength=300)
        self.lbl_first.pack(anchor="w")
        self.lbl_cond = tk.Label(right, text="", font=("Microsoft JhengHei", 11, "bold"),
                                 justify="left", wraplength=300, fg="#1e8e3e")
        self.lbl_cond.pack(anchor="w")
        self.lbl_cond_bad = tk.Label(right, text="", font=("Microsoft JhengHei", 11, "bold"),
                                     justify="left", wraplength=300, fg="#c0392b")
        self.lbl_cond_bad.pack(anchor="w")
        self.lbl_state = ttk.Label(right, text="", font=("Microsoft JhengHei", 11, "bold"),
                                   wraplength=300)
        self.lbl_state.pack(anchor="w", pady=(4, 0))
        self.lbl_conn = tk.Label(right, text="● 未連線（按「連線」）", fg="#999",
                                 font=("Microsoft JhengHei", 10, "bold"), wraplength=300, justify="left")
        self.lbl_conn.pack(anchor="w", pady=(0, 4))
        self._blank_shot = tk.PhotoImage(width=176, height=380)
        self.cv_shot = tk.Label(right, bg="#222", image=self._blank_shot, width=176, height=380)
        self.cv_shot.pack()
        self.txt_log = tk.Text(right, width=38, height=6, font=("Consolas", 9))
        self.txt_log.pack(pady=(6, 0))

        # 轉珠目標或參數改變 → 手動模式暫停中時自動重新計算
        for var in (self.v_shape, self.v_shape_color, self.v_shape_count, self.v_no_repeat,
                    self.v_diag, self.v_prefer, self.v_steps, self.v_beam, self.v_time_limit, self.v_burn_max, self.v_first_combos,
                    self.v_first_runes, self.v_dir, *self.v_must_colors.values(),
                    *self.v_clear_all.values(), self.v_zone_color, self.v_zone_combos,
                    self.v_unlock, self.v_unknown_obstacle, self.v_unpetrify, self.v_avoid_atk, self.v_electric, self.v_weathered, self.v_enh_bonus, self.v_race_bonus, self.v_first_enh, self.v_atk_low, self.v_card, self.v_card_color, self.v_streamer, self.v_mode, self.v_min_combo, *self.v_first_avoid.values(),
                    *self.v_same_combo.values(), *self.v_ban_colors.values()):
            var.trace_add("write", lambda *_: self._options_changed())
        self.v_source.trace_add("write", lambda *_: self._source_changed())
        self._update_drag_widget()
        self._update_shape_widgets()
        self.refresh()

    def _make_drag_combo(self, box):
        self.cb_drag = ttk.Combobox(box, textvariable=self.v_drag, width=18,
                                    values=list(DRAG_CHOICES.values()), state="readonly")
        return self.cb_drag

    def drag_method(self):
        """滑鼠轉珠只在畫面來源是 QtScrcpy 視窗時可用。"""
        if self.v_source.get() == "window" and self.v_drag.get() == DRAG_CHOICES["mouse"]:
            return "mouse"
        return "adb"

    def _update_drag_widget(self):
        if self.v_source.get() == "window":
            self.cb_drag.state(["!disabled", "readonly"])
        else:
            self.v_drag.set(DRAG_CHOICES["adb"])
            self.cb_drag.state(["disabled"])

    def _source_changed(self):
        self._update_drag_widget()
        if self.connected:   # 換了來源要重新連線
            self.connected = False
            self.lbl_conn.configure(text="● 畫面來源已變更，請重新連線", fg="#d35400")
            self.btn_connect.configure(text="連線")

    def _update_shape_widgets(self):
        st = ["disabled"] if self.v_shape.get() in ("none",) + SPECIAL_GOALS else ["!disabled"]
        self.cb_shape_color.state(st + (["readonly"] if st == ["!disabled"] else []))
        self.sp_shape_count.state(st + (["readonly"] if st == ["!disabled"] else []))

    def _options_changed(self):
        self._update_shape_widgets()
        if self.state in ("ready", "idle") and self.board is not None:
            if self._resolve_after:
                self.root.after_cancel(self._resolve_after)
            self._resolve_after = self.root.after(300, self.on_resolve)

    # ------------------------------------------------------------ 畫圖
    def _draw_board(self, cv, board, path=None, marks=None):
        cv.delete("all")
        marks = marks or {}
        zone = set(marks.get("zone", ()))
        for r in range(H):
            for c in range(W):
                x0, y0 = c * CELL, r * CELL
                if (r, c) in zone:   # 區域：青色底
                    bg = "#0e7c86" if (r + c) % 2 else "#0a6870"
                else:
                    bg = "#4a3624" if (r + c) % 2 else "#3a2a1c"
                cv.create_rectangle(x0, y0, x0 + CELL, y0 + CELL, fill=bg, width=0)
                if board is None:
                    continue
                v = int(board[r, c])
                under = marks.get("under")
                hidden = int(under[r, c]) if (v == 9 and under is not None) else 0
                m = 6
                cv.create_oval(x0 + m, y0 + m, x0 + CELL - m, y0 + CELL - m,
                               fill=FILL[hidden or v],
                               outline="#e8f6ff" if v == 9 else "#1b1b1b", width=4 if v == 9 else 2)
                cv.create_text(x0 + CELL / 2, y0 + CELL / 2, text=NAMES[v], fill="white",
                               font=("Microsoft JhengHei", 16, "bold"))
        def frame(cell, color, tag):
            r, c = cell
            cv.create_rectangle(c * CELL + 2, r * CELL + 2, (c + 1) * CELL - 2, (r + 1) * CELL - 2,
                                outline=color, width=4, dash=(6, 3))
            cv.create_rectangle(c * CELL + 3, r * CELL + 3, c * CELL + 21, r * CELL + 21,
                                fill=color, width=0)
            cv.create_text(c * CELL + 12, r * CELL + 12, text=tag, fill="white",
                           font=("Microsoft JhengHei", 8, "bold"))

        st = marks.get("streamer")
        if st:                                   # 流光符號：左上角藍色星「流」＋幾角亮了
            r, c = st["cell"]
            x0, y0 = c * CELL, r * CELL
            cv.create_rectangle(x0 + 2, y0 + 2, x0 + 30, y0 + 20, fill="#1971c2" if st["full"] else "#555", width=0)
            cv.create_text(x0 + 16, y0 + 11, text="流滿" if st["full"] else f"流{st['lit']}", fill="white",
                           font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("hole", ()):    # 黑洞地形：紫色虛線框＋左下角「洞」（不能在這格結束）
            x0, y0 = c * CELL, r * CELL
            cv.create_rectangle(x0 + 6, y0 + 6, x0 + CELL - 6, y0 + CELL - 6, outline="#9c36b5", width=2, dash=(4, 3))
            cv.create_rectangle(x0 + 3, y0 + CELL - 21, x0 + 21, y0 + CELL - 3, fill="#5f3dc4", width=0)
            cv.create_text(x0 + 12, y0 + CELL - 12, text="洞", fill="white", font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("cardzone", ()):   # 角色地型盾的地型：四角黃色 L 框（轉珠要結束在這裡）
            x0, y0 = c * CELL, r * CELL
            for (ax, ay, dx, dy) in ((x0 + 3, y0 + 3, 1, 1), (x0 + CELL - 3, y0 + 3, -1, 1),
                                     (x0 + 3, y0 + CELL - 3, 1, -1), (x0 + CELL - 3, y0 + CELL - 3, -1, -1)):
                cv.create_line(ax, ay, ax + 14 * dx, ay, fill="#fcc419", width=4)
                cv.create_line(ax, ay, ax, ay + 14 * dy, fill="#fcc419", width=4)
        for r, c in marks.get("miasma", ()):   # 瘴氣珠：黃綠色斜線框＋右下角「瘴」（不能經過）
            x0, y0 = c * CELL, r * CELL
            cv.create_rectangle(x0 + 4, y0 + 4, x0 + CELL - 4, y0 + CELL - 4, outline="#94d82d", width=3, dash=(2, 3))
            cv.create_rectangle(x0 + CELL - 21, y0 + CELL - 21, x0 + CELL - 3, y0 + CELL - 3, fill="#5c940d", width=0)
            cv.create_text(x0 + CELL - 12, y0 + CELL - 12, text="瘴", fill="white", font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("seal", ()):   # 虛印珠：左上角紫色「印」（不要消）
            x0, y0 = c * CELL, r * CELL
            cv.create_rectangle(x0 + 3, y0 + 3, x0 + 21, y0 + 21, fill="#ae3ec9", width=0)
            cv.create_text(x0 + 12, y0 + 12, text="印", fill="white", font=("Microsoft JhengHei", 8, "bold"))
        for (r, c), kind in marks.get("noclear", ()):   # 黑白石盤面：音樂石「音」/ 禁消石「禁」（可移動、不能消除）
            x0, y0 = c * CELL, r * CELL
            cv.create_rectangle(x0 + CELL - 21, y0 + CELL - 21, x0 + CELL - 3, y0 + CELL - 3,
                                fill="#0c8599" if kind == "music" else "#c92a2a", width=0)
            cv.create_text(x0 + CELL - 12, y0 + CELL - 12, text="音" if kind == "music" else "禁", fill="white",
                           font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("race", ()):    # 種族符石：右上角金色圓圈「族」
            x0, y0 = c * CELL, r * CELL
            cv.create_oval(x0 + CELL - 22, y0 + 2, x0 + CELL - 2, y0 + 22, fill="#3b2f0b", outline="#e0b84a", width=2)
            cv.create_text(x0 + CELL - 12, y0 + 12, text="族", fill="white",
                           font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("guard", ()):   # 加護石：藍色盾框 + 右下角「護」
            x0, y0 = c * CELL, r * CELL
            cv.create_rectangle(x0 + 3, y0 + 3, x0 + CELL - 3, y0 + CELL - 3, outline="#74c0fc", width=3)
            cv.create_rectangle(x0 + CELL - 21, y0 + CELL - 21, x0 + CELL - 3, y0 + CELL - 3, fill="#1c7ed6", width=0)
            cv.create_text(x0 + CELL - 12, y0 + CELL - 12, text="護", fill="white",
                           font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("wind", ()):   # 爆風地形：灰色斜線 + 中間「風暴」；炸彈：「炸彈」
            x0, y0 = c * CELL, r * CELL
            if (r, c) in self._scan_bomb:
                cv.create_rectangle(x0 + 3, y0 + 3, x0 + CELL - 3, y0 + CELL - 3, outline="#ff3b3b", width=4)
                cv.create_text(x0 + CELL // 2, y0 + CELL // 2, text="電禁" if (r, c) in self._scan_elecban else "炸彈", fill="white",
                               font=("Microsoft JhengHei", 11, "bold"))
                continue
            for k in range(0, CELL, 10):
                cv.create_line(x0 + k, y0, x0, y0 + k, fill="#bbbbbb")
                cv.create_line(x0 + CELL, y0 + k, x0 + k, y0 + CELL, fill="#bbbbbb")
            cv.create_text(x0 + CELL // 2, y0 + CELL // 2, text="風暴", fill="white",
                           font=("Microsoft JhengHei", 11, "bold"))
        for r, c in marks.get("sticky", ()):   # 黏附地形：綠色粗框 + 左下角「黏」
            x0, y0 = c * CELL, r * CELL
            cv.create_rectangle(x0 + 3, y0 + 3, x0 + CELL - 3, y0 + CELL - 3, outline="#40c057", width=4)
            cv.create_rectangle(x0 + 3, y0 + CELL - 21, x0 + 21, y0 + CELL - 3, fill="#2b8a3e", width=0)
            cv.create_text(x0 + 12, y0 + CELL - 12, text="黏", fill="white",
                           font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("burn", ()):   # 燃燒地形：橘紅粗框 + 左下角「燒」
            x0, y0 = c * CELL, r * CELL
            cv.create_rectangle(x0 + 3, y0 + 3, x0 + CELL - 3, y0 + CELL - 3, outline="#ff6a00", width=4)
            cv.create_rectangle(x0 + 3, y0 + CELL - 21, x0 + 21, y0 + CELL - 3, fill="#e8590c", width=0)
            cv.create_text(x0 + 12, y0 + CELL - 12, text="燒", fill="white",
                           font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("shatter", ()):   # 碎裂位置：黑色粗框 + 中間「碎」
            x0, y0 = c * CELL, r * CELL
            cv.create_rectangle(x0 + 3, y0 + 3, x0 + CELL - 3, y0 + CELL - 3, outline="#111", width=4)
            cv.create_text(x0 + CELL // 2, y0 + CELL // 2, text="碎", fill="white",
                           font=("Microsoft JhengHei", 14, "bold"))
        for r, c in marks.get("scorch", ()):   # 灼熱地型：橘色虛線框 + 右下角「灼」
            x0, y0 = c * CELL, r * CELL
            cv.create_rectangle(x0 + 3, y0 + 3, x0 + CELL - 3, y0 + CELL - 3, outline="#ff8c00", width=3, dash=(4, 3))
            cv.create_rectangle(x0 + CELL - 21, y0 + CELL - 21, x0 + CELL - 3, y0 + CELL - 3, fill="#d9480f", width=0)
            cv.create_text(x0 + CELL - 12, y0 + CELL - 12, text="灼", fill="white",
                           font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("sealarr", ()):   # 封印石陣：亮藍虛線框 + 右下角「陣」
            x0, y0 = c * CELL, r * CELL
            cv.create_rectangle(x0 + 3, y0 + 3, x0 + CELL - 3, y0 + CELL - 3, outline="#22d3ee", width=3, dash=(4, 3))
            cv.create_rectangle(x0 + CELL - 21, y0 + CELL - 21, x0 + CELL - 3, y0 + CELL - 3, fill="#0e7490", width=0)
            cv.create_text(x0 + CELL - 12, y0 + CELL - 12, text="陣", fill="white",
                           font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("banned", ()):   # 禁消珠：右下角黑底「禁」
            x0, y0 = c * CELL, r * CELL
            cv.create_rectangle(x0 + CELL - 21, y0 + CELL - 21, x0 + CELL - 3, y0 + CELL - 3, fill="#222", width=0)
            cv.create_text(x0 + CELL - 12, y0 + CELL - 12, text="禁", fill="#ff5555",
                           font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("enh", ()):   # 強化符石：左上角橘色「強」
            x0, y0 = c * CELL, r * CELL
            cv.create_rectangle(x0 + 3, y0 + 3, x0 + 21, y0 + 21, fill="#e67e22", width=0)
            cv.create_text(x0 + 12, y0 + 12, text="強", fill="white", font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("weather", ()):   # 風化石：灰色粗框 + 右上角「風」
            x0, y0 = c * CELL, r * CELL
            cv.create_rectangle(x0 + 3, y0 + 3, x0 + CELL - 3, y0 + CELL - 3, outline="#c8c8c8", width=4)
            cv.create_rectangle(x0 + CELL - 21, y0 + 3, x0 + CELL - 3, y0 + 21, fill="#7f8c8d", width=0)
            cv.create_text(x0 + CELL - 12, y0 + 12, text="風", fill="white",
                           font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("elec", ()):   # 電擊珠：黃色粗框 + 右上角「電」
            x0, y0 = c * CELL, r * CELL
            cv.create_rectangle(x0 + 3, y0 + 3, x0 + CELL - 3, y0 + CELL - 3, outline="#ffe14d", width=4)
            cv.create_rectangle(x0 + CELL - 21, y0 + 3, x0 + CELL - 3, y0 + 21, fill="#d4a017", width=0)
            cv.create_text(x0 + CELL - 12, y0 + 12, text="電", fill="black",
                           font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("atk", ()):   # 攻下降心：紅色粗框 + 右上角「攻↓」
            x0, y0 = c * CELL, r * CELL
            cv.create_oval(x0 + 4, y0 + 4, x0 + CELL - 4, y0 + CELL - 4, outline="#ff2d2d", width=4)
            cv.create_rectangle(x0 + CELL - 27, y0 + 3, x0 + CELL - 3, y0 + 21, fill="#c0392b", width=0)
            cv.create_text(x0 + CELL - 15, y0 + 12, text="攻↓", fill="white",
                           font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("ice1", ()):   # 冰凍第 1 階段：右上角淺藍「冰1」
            x0, y0 = c * CELL, r * CELL
            cv.create_oval(x0 + 7, y0 + 7, x0 + CELL - 7, y0 + CELL - 7, outline="#bfe9ff",
                           width=3, dash=(2, 2))
            cv.create_rectangle(x0 + CELL - 25, y0 + 3, x0 + CELL - 3, y0 + 21, fill="#3c8dbc", width=0)
            cv.create_text(x0 + CELL - 14, y0 + 12, text="冰1", fill="white",
                           font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("locked", ()):   # 鎖定符石：灰色斜紋 + 右上角「鎖」
            x0, y0 = c * CELL, r * CELL
            cv.create_oval(x0 + 7, y0 + 7, x0 + CELL - 7, y0 + CELL - 7, outline="#d0d6d8",
                           width=3, dash=(4, 3))
            cv.create_rectangle(x0 + CELL - 21, y0 + 3, x0 + CELL - 3, y0 + 21, fill="#5d6d6e", width=0)
            cv.create_text(x0 + CELL - 12, y0 + 12, text="鎖", fill="white",
                           font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("must_clear", ()):   # 必消珠：紫色粗圈 + 右下角「消」
            x0, y0 = c * CELL, r * CELL
            cv.create_oval(x0 + 3, y0 + 3, x0 + CELL - 3, y0 + CELL - 3, outline="#c56cf0", width=4)
            cv.create_rectangle(x0 + CELL - 21, y0 + CELL - 21, x0 + CELL - 3, y0 + CELL - 3,
                                fill="#8e44ad", width=0)
            cv.create_text(x0 + CELL - 12, y0 + CELL - 12, text="消", fill="white",
                           font=("Microsoft JhengHei", 8, "bold"))
        for r, c in marks.get("forbid", ()):
            x0, y0 = c * CELL, r * CELL
            cv.create_rectangle(x0, y0, x0 + CELL, y0 + CELL, fill="black", stipple="gray50", width=0)
            cv.create_line(x0 + 10, y0 + 10, x0 + CELL - 10, y0 + CELL - 10, fill="#ff4040", width=4)
            cv.create_line(x0 + CELL - 10, y0 + 10, x0 + 10, y0 + CELL - 10, fill="#ff4040", width=4)
        for cell in marks.get("must", ()):
            frame(cell, "#d4a000", "必")
        if marks.get("end") is not None:
            frame(marks["end"], "#e02020", "終")
        if marks.get("start") is not None:
            frame(marks["start"], "#00b84a", "起")
        if path and len(path) > 1:
            pts = [((c + 0.5) * CELL, (r + 0.5) * CELL if r >= 0 else 10) for r, c in path]
            flat = [v for p in pts for v in p]
            cv.create_line(*flat, fill="white", width=5, capstyle="round", joinstyle="round",
                           arrow="last", arrowshape=(14, 16, 6))
            cv.create_line(*flat, fill="#111", width=1)
            (sx, sy), (ex, ey) = pts[0], pts[-1]
            cv.create_oval(sx - 12, sy - 12, sx + 12, sy + 12, fill="#00e05a", outline="white", width=2)
            cv.create_text(sx, sy, text="卡" if path[0][0] < 0 else "起", fill="black",
                           font=("Microsoft JhengHei", 9, "bold"))
            cv.create_oval(ex - 9, ey - 9, ex + 9, ey + 9, outline="#ff3030", width=3)

    def _show_shot(self, img):
        h = 380
        w = int(img.shape[1] * h / img.shape[0])
        small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        ok, png = cv2.imencode(".png", small)
        self._photo = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
        self.cv_shot.configure(image=self._photo, width=w, height=h)

    def refresh(self):
        res = self.result
        marks = self.markers()
        marks["under"] = getattr(self, "under", None)
        self._draw_board(self.cv_board, self.board, res["path"] if res else None, marks)
        self._draw_board(self.cv_after, res["after"] if res else None)
        if not res:
            self.lbl_combo.configure(text="— Combo")
            self.lbl_detail.configure(text="消除 — 顆 / — 步")
            self.lbl_shape.configure(text="")
            self.lbl_first.configure(text="")
            self.lbl_cond.configure(text="")
            self.lbl_cond_bad.configure(text="")
            return
        frozen = int((self.board == 9).sum()) if self.board is not None else 0
        self.lbl_first.configure(text=f"首消 {res['first_combos']} Combo / {res['first_runes']} 顆"
                                      + (f"　｜　凍結 {frozen} 顆（不能消除）" if frozen else "")
                                      + (f"\n強化符石：消 {res['enh_cleared']} 顆、生成 {res['enh_spawned']} 顆"
                                         if res["enh_cleared"] or res["enh_spawned"] else ""))
        p = res["params"]
        ok_lines, bad_lines = [], []
        def check(cond, text):
            (ok_lines if cond else bad_lines).append(("✔ " if cond else "✘ ") + text)
        if p["first_combos"]:
            check(res["first_combos"] == p["first_combos"],
                  f"首消 Combo = {p['first_combos']}（實際 {res['first_combos']}）")
        if p["first_runes"]:
            check(res["first_runes"] == p["first_runes"],
                  f"首消珠數 = {p['first_runes']}（實際 {res['first_runes']}）")
        for c in p["must_colors"]:
            check(c in res["colors"], f"消除{NAMES[c]}")
        # 敵人技能（圖示自動判斷）
        if p.get("first_only"):
            check(True, f"只能首消：首消 {res['first_combos']} combo（連鎖 {res['combos'] - res['first_combos']} 不算）")
        if p.get("combo_min"):
            n = res["first_combos"] if p.get("first_only") else res["combos"]
            check(n >= p["combo_min"], f"敵人 {p['combo_min']}+Combo 盾（{n} combo）")
        if p.get("first_combo_min"):
            check(res["first_combos"] >= p["first_combo_min"],
                  f"敵人首消 {p['first_combo_min']} Combo 盾（首消 {res['first_combos']}）")
        if p.get("combo_max"):
            check(res["combos"] <= p["combo_max"], f"敵人 ≤{p['combo_max']} Combo 盾（{res['combos']} combo）")
        if p.get("colors_min"):
            kinds = len(set(res["colors"]) - {6})
            check(kinds >= p["colors_min"], f"敵人屬性盾：消到 {kinds}/{p['colors_min']} 種屬性")
        for c, n in p.get("groups", ()):
            g = res.get("max_group", {}).get(c, 0)
            check(g >= (n or 1), f"單次{NAMES[c]}一組 {g} 顆" + (f"（要 ≥{n}）" if n else ""))
        if res["params"].get("streamer_card") and (res["markers"].get("streamer") or {}).get("full"):
            check(bool(res.get("streamer_card")), f"流光能量滿：最後放到第 {res['params']['streamer_card']} 張角色牌上"
                  if res.get("streamer_card") else "流光能量滿，但這回合沒有放到流光牌上")
        holes = set(res["markers"].get("hole", ()))
        if holes:
            last = next((tuple(x) for x in reversed(res["path"]) if x[0] >= 0), None)
            check(last not in holes or last == res["markers"].get("end"),
                  f"轉珠結束在 {last[0] + 1},{last[1] + 1}（黑洞地形 {len(holes)} 格不能結束）" if last else "黑洞地形")
        if res.get("race_total"):
            check(res["race_cleared"] > 0, f"種族符石消 {res['race_cleared']}/{res['race_total']} 顆"
                                           f"（首消 {res.get('race_first', 0)}）")
        if res.get("guard_total"):
            left = res["guard_total"] - res["guard_cleared"]
            check(left >= 1, f"加護石留下 {left}/{res['guard_total']} 顆（至少 1 顆）")
        if res["markers"].get("burn"):
            check(res["burns"] <= p["burn_max"],
                  f"經過燃燒地形 {res['burns']} 次（最多 {p['burn_max']}）")
        for c in res.get("ban_colors", ()):
            check(c not in res["colors"], f"禁消{NAMES[c]}：不能消除（只能移動）")
        m = res["markers"]
        if res["must_total"]:
            if p["unlock"] and (m["locked"] or m.get("ice1")):
                kinds = (["鎖定"] if m["locked"] else []) + (["冰凍第1階段"] if m.get("ice1") else []) \
                    + (["電擊"] if p["electric"] and m.get("elec") else []) \
                    + (["風化"] if p["weathered"] and m.get("weather") else []) \
                    + (["攻下降"] if res.get("atk_mode") == "clear" else []) \
                    + (["必消"] if m["must_clear"] else [])
                name = " / ".join(kinds) + "珠"
                extra = res["must_cleared"] - res["must_first"]
                check(res["must_first"] >= res["must_total"],
                      f"首消{name} {res['must_first']}/{res['must_total']}"
                      + (f"（連鎖再消 {extra}）" if extra else ""))
            else:
                kinds = (["電擊"] if p["electric"] and m.get("elec") else []) \
                    + (["風化"] if p["weathered"] and m.get("weather") else []) \
                    + (["攻下降"] if res.get("atk_mode") == "clear" else []) \
                    + (["必消"] if m["must_clear"] else [])
                check(res["must_cleared"] >= res["must_total"],
                      f"{' / '.join(kinds) or '必消'}珠消除 {res['must_cleared']}/{res['must_total']}")
        for c in p["first_avoid"]:
            n = res["first_cc"][c]
            check(n == 0, f"首消不消{NAMES[c]}" + (f"（消了 {n} combo）" if n else ""))
        if p["same_combo"]:
            counts = [res["first_cc"][c] for c in p["same_combo"]]
            check(min(counts) >= 1 and len(set(counts)) == 1,
                  "首消同 Combo 數：" + "、".join(f"{NAMES[c]} {n}" for c, n in
                                               zip(p["same_combo"], counts)))
        if res.get("atk_mode") == "clear":
            check(True, f"攻下降石：combo ≤ {p['atk_low_combo']}，本回合改為優先消除")
        if p["first_enh"] == "only":
            check(res["first_runes"] > 0 and res["first_runes"] == res["enh_first"],
                  f"首消只消強化石（首消 {res['first_runes']} 顆，強化 {res['enh_first']} 顆）")
        elif p["first_enh"] == "none":
            check(res["enh_first"] == 0, f"首消不消強化石（首消到 {res['enh_first']} 顆）")
        if res["avoid_total"]:
            seal_n = res.get("seal_n", 0)
            what = ("虛印珠" if seal_n == res["avoid_total"] else
                    "攻下降石" if not seal_n else "攻下降石＋虛印珠")
            check(res["avoid_cleared"] == 0,
                  f"{what}消除 {res['avoid_cleared']}/{res['avoid_total']}"
                  + (f"（攻擊 -{20 * res['avoid_cleared']}%）" if res["avoid_cleared"] and not seal_n else "")
                  + ("（虛印珠累計 10 顆 HP 歸 0）" if res["avoid_cleared"] and seal_n else ""))
        if res.get("buoy_cards"):
            pth = res["path"]
            check(pth[0][0] < 0 and pth[0][1] in res["buoy_cards"],
                  "從浮標角色卡起手" + (f"（第 {pth[0][1] + 1} 張）" if pth[0][0] < 0 else ""))
        if res.get("card_zone"):
            pth = res["path"]
            check(pth[0][0] < 0, "從角色卡起手" + (f"（第 {pth[0][1] + 1} 張）" if pth[0][0] < 0 else ""))
            check(tuple(pth[-1]) in set(map(tuple, res["card_zone"])), f"結束在地型（{pth[-1][0] + 1},{pth[-1][1] + 1}）")
        if res.get("count_color"):
            cc = res["count_color"]
            check(True, f"{NAMES[cc]}珠消除 {res.get('per_color', {}).get(cc, 0)} 顆（{NAMES[cc]}石護盾：累計消夠才會受傷）")
        if res["petrify_total"]:
            check(res["petrify_hits"] >= res["petrify_total"],
                  f"石化解除 {res['petrify_hits']}/{res['petrify_total']} 重"
                  f"（完全解除 {res['petrify_freed']} 格）")
        if p["min_combo"]:
            check(res["first_combos"] >= 1,
                  f"首消最少 Combo：{res['first_combos']} combo 消 {res['first_runes']} 顆")
        for c in p["clear_all"]:
            check(c in res["cleared_all"], f"首消全消{NAMES[c]}")
        if m["zone"]:
            zc = "任意色" if p["zone_color"] == 0 else NAMES[p["zone_color"]]
            problem = zone_problem(m["zone"])
            if problem:
                check(False, f"拼圖盾區域無效：{problem}")
            else:
                check(res["zone_ok"], f"拼圖盾（{zc}）{res['zone_best']}/{res['zone_size']} 格同組消除")
        if m["end"] is not None or m["must"]:
            check(res["valid"], "終點 / 必經點" if m["end"] is not None and m["must"]
                  else ("終點" if m["end"] is not None else "必經點"))
        self.lbl_cond.configure(text="　".join(ok_lines))
        self.lbl_cond_bad.configure(text="　".join(bad_lines))
        self.lbl_combo.configure(text=f"{res['combos']} Combo")
        self.lbl_detail.configure(
            text=f"消除 {res['runes']} 顆 / {len(res['path']) - 1} 步　（計算 {res['secs']:.2f}s）"
                 + (f"\n從第 {res['path'][0][1] + 1} 張人物卡開始（拿{NAMES[res['params']['card'][1]]}）"
                    if res["path"][0][0] < 0 and res["params"].get("card") else "")
                 + (f"\n時限 {res['params']['time_limit']:g}s → 最多 {res['max_steps']} 步，"
                    f"預估拖曳 {res['drag_secs']:.1f}s" if res["params"]["time_limit"] else ""))
        if p["shape"] == "none":
            self.lbl_shape.configure(text="")
        elif p["shape"] == "onecombo":
            ok = res["combos"] == 1
            self.lbl_shape.configure(text=f"1 Combo 消最少珠：{res['combos']} combo 消 {res['runes']} 顆"
                                          + ("　✔" if ok else "　✘"), fg="#1e8e3e" if ok else "#c0392b")
        elif p["shape"] == "nomove":
            ok = res["combos"] == 0 and len(res["path"]) == 2
            self.lbl_shape.configure(text=f"只動 1 步不消珠：{len(res['path']) - 1} 步、消 {res['runes']} 顆"
                                          + ("　✔" if ok else "　✘"), fg="#1e8e3e" if ok else "#c0392b")
        else:
            color = "任意色" if p["shape_color"] == 0 else NAMES[p["shape_color"]]
            got, want = min(res["shapes"], p["shape_count"]), p["shape_count"]
            self.lbl_shape.configure(
                text=f"{SHAPES[p['shape']]}（{color}）：{got} / {want}"
                     + ("　✔ 達成" if got >= want else "　✘ 未達成"),
                fg="#1e8e3e" if got >= want else "#c0392b")

    def log(self, msg):
        line = time.strftime("%H:%M:%S ") + msg + "\n"
        self.txt_log.insert("end", line)
        self.txt_log.see("end")
        try:   # log 也存檔：logs/gui_YYYYMMDD.txt（出問題時查）
            d = os.path.join(HERE, "logs")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, time.strftime("gui_%Y%m%d.txt")), "a", encoding="utf-8") as f:
                f.write(line)
        except Exception:
            pass

    # ------------------------------------------------------------ 狀態
    def _set_state(self, state):
        """idle / busy（辨識或計算中）/ ready（等待啟動轉珠）/ dragging / waiting（等盤面）/ auto"""
        self.state = state
        text = {"idle": "待命", "busy": "辨識 / 計算中…",
                "ready": "等待啟動轉珠（可修改盤面、標記、條件）",
                "dragging": "轉珠中…", "waiting": "等待盤面穩定後重新辨識…",
                "auto": "自動模式執行中"}[state]
        self.lbl_state.configure(text="狀態：" + text)
        running = state in ("busy", "dragging", "waiting", "auto")
        self.btn_connect.state(["disabled"] if running else ["!disabled"])
        self.btn_start.state(["disabled"] if running else ["!disabled"])
        self.btn_go.state(["!disabled"] if state == "ready" and (self.result or self._qmark)
                          else ["disabled"])
        self.btn_stop.state(["!disabled"] if running or state == "ready" else ["disabled"])
        editable = state in ("ready", "idle") and self.board is not None
        self.btn_resolve.state(["!disabled"] if editable else ["disabled"])
        has_marks = (self.start is not None or self.end is not None or self.forbid or self.must
                     or self.must_clear or self.zone or self.elec or self.weather or self.atk)
        self.btn_clear_start.state(["!disabled"] if has_marks and not running else ["disabled"])
        self.btn_recal.state(["disabled"] if running else ["!disabled"])
        self.btn_rescan.state(["disabled"] if running else ["!disabled"])

    def post(self, fn, *args):
        """背景執行緒呼叫：把介面更新排進主執行緒。"""
        self.ui_q.put((fn, args))

    def _poll(self):
        try:
            while True:
                fn, args = self.ui_q.get_nowait()
                fn(*args)
        except queue.Empty:
            pass
        self.root.after(50, self._poll)

    def run_bg(self, target, *args):
        threading.Thread(target=self._guard, args=(target,) + args, daemon=True).start()

    def _guard(self, target, *args):
        try:
            target(*args)
        except Exception as e:  # 顯示錯誤，回到待命
            self.post(self.log, f"錯誤：{e}")
            self.post(self._set_state, "idle")

    # ------------------------------------------------------------ 背景工作
    def _ensure_touch(self):
        with self.touch_lock:
            if self.touch is None or self.touch.proc.poll() is not None:
                self.post(self.log, "連線 scrcpy-server…")
                self.touch = Touch().start()
                self.post(self.log, f"已連線，手機解析度 {self.touch.width}x{self.touch.height}")
            return self.touch

    def board_usable(self, board, allow_unknown=None):
        """全部辨識，或（開啟障礙選項時）只有少量「?」格。"""
        allow = self._allow_unknown if allow_unknown is None else allow_unknown
        unknown = int((board == 0).sum()) - sum(1 for r, c in self._scan_shatter | self._scan_wind | set(self._scan_noclear)
                                                if board[r][c] == 0)   # 碎裂位置、爆風地形、音樂石 / 禁消石不算
        return unknown == 0 or (allow and unknown <= MAX_OBSTACLES)

    STAY_FILE = os.path.join(HERE, "stay_awake_orig.txt")   # 手機原本的設定（GUI 當掉也能在下次還原）

    def _stay_awake(self, on):
        """連線後手機螢幕不變暗（使用者 2026-12-17）：Android「充電時保持螢幕開啟」
        settings global stay_on_while_plugged_in = 7（AC / USB / 無線充電都算）。原本的值存檔，關 GUI 時還原。
        只在充電中（USB 線接著）有效。沒有 adb 裝置就略過。"""
        try:
            out = subprocess.run([ADB, "devices"], capture_output=True, text=True, timeout=5).stdout
            devs = [l.split("\t")[0] for l in out.splitlines()[1:] if l.endswith("\tdevice")]
            if not devs:
                return
            sh = [ADB, "-s", devs[0], "shell"]
            if on:
                if not os.path.exists(self.STAY_FILE):   # 上次沒還原（GUI 當掉）→ 保留那時存的原值
                    cur = subprocess.run(sh + ["settings", "get", "global", "stay_on_while_plugged_in"],
                                         capture_output=True, text=True, timeout=5).stdout.strip()
                    with open(self.STAY_FILE, "w", encoding="utf-8") as f:
                        f.write(cur if cur.isdigit() else "0")
                subprocess.run(sh + ["settings", "put", "global", "stay_on_while_plugged_in", "7"], timeout=5)
                subprocess.run(sh + ["input", "keyevent", "KEYCODE_WAKEUP"], timeout=5)
                self.post(self.log, "已設定手機螢幕保持開啟（充電中不會變暗；關閉 GUI 時還原）")
            elif os.path.exists(self.STAY_FILE):
                with open(self.STAY_FILE, encoding="utf-8") as f:
                    orig = f.read().strip() or "0"
                subprocess.run(sh + ["settings", "put", "global", "stay_on_while_plugged_in", orig], timeout=5)
                os.remove(self.STAY_FILE)
        except Exception as e:
            if on:
                self.post(self.log, f"設定手機螢幕保持開啟失敗：{e}")

    def job_connect(self, source, drag):
        """連線並先顯示 App 畫面。
        畫面來源 window：找 QtScrcpy 視窗並擷取；轉珠方式 adb 時另外啟動觸控通道。
        畫面來源 adb：檢查 adb 裝置 → 啟動觸控通道（用滑鼠時不需要）→ adb 截圖。"""
        with self.touch_lock:   # 重新連線：關掉舊的觸控通道
            if self.touch is not None:
                try:
                    self.touch.close()
                except Exception:
                    pass
                self.touch = None
        if source == "window":
            img = grab("window")   # 找不到視窗會丟出錯誤訊息
            self.post(self._show_shot, img)
            name = capture.LAST_WINDOW["title"]
            if drag == "adb":
                touch = self._ensure_touch()
                name += f"，adb 觸控 {touch.width}x{touch.height}"
            else:
                name += "，滑鼠轉珠"
            self._stay_awake(True)
            self.post(self._on_connected, f"QtScrcpy 視窗 {name}", img.shape[1], img.shape[0])
            return
        out = subprocess.run([ADB, "devices"], capture_output=True, text=True).stdout
        devices = [l.split("\t")[0] for l in out.splitlines()[1:] if l.endswith("\tdevice")]
        if not devices:
            raise RuntimeError("找不到手機：請確認 USB 已連接、已開啟 USB 偵錯並允許這台電腦")
        model = subprocess.run([ADB, "-s", devices[0], "shell", "getprop", "ro.product.model"],
                               capture_output=True, text=True).stdout.strip()
        touch = self._ensure_touch()
        self._stay_awake(True)
        img = grab(source)
        self.post(self._show_shot, img)
        self.post(self._on_connected, model or devices[0], touch.width, touch.height)

    def _on_connected(self, model, w, h):
        self.connected = True
        self.lbl_conn.configure(text=f"● 已連線：{model}（{w}x{h}）", fg="#1e8e3e")
        self.btn_connect.configure(text="重新連線")
        self.log(f"已顯示 App 畫面（每 {self._shot_secs:g} 秒更新，可在「畫面更新間隔」改）")
        self._set_state("idle")

    def _preview_tick(self):
        """連線後、待命時持續更新右側的 App 畫面。"""
        if self.connected and self.state == "idle" and not self._preview_busy:
            self._preview_busy = True
            source = self.v_source.get()

            def job():
                try:
                    img = grab(source)
                    if self.state == "idle":
                        self.post(self._show_shot, img)
                except Exception:
                    pass
                finally:
                    self._preview_busy = False
            threading.Thread(target=job, daemon=True).start()
        self.root.after(int(self._shot_secs * 1000), self._preview_tick)

    _shot_secs = 0.5
    _last_show = 0.0

    _slow_warned = 0.0

    def _maybe_show(self, img):
        """自動模式中每拍一張就看看：距離上次更新右邊畫面超過「畫面更新間隔」就更新。"""
        now = time.time()
        if capture.LAST_ADB_SECS > 3 and now - self._slow_warned > 60:
            # 2026-12-17 實機：adb 截圖一張 17~23 秒（平常 0.85）——USB 傳輸只剩約 0.5 MB/s，每一步都等很久，看起來像卡住
            self._slow_warned = now
            self.post(self.log, f"⚠ adb 截圖一張要 {capture.LAST_ADB_SECS:.0f} 秒（平常約 1 秒）：USB 傳輸變慢，"
                                "請重新插 USB 線、改插電腦後面的 USB 3 孔（不要經過 USB 集線器）或換一條線；"
                                "也可以把「畫面來源」改成 QtScrcpy 視窗")
        if img is not None and now - self._last_show >= self._shot_secs:
            self._last_show = now
            self.post(self._show_shot, img)

    def _probe(self, source):
        """拍一張，只用來判斷是不是在戰鬥中（還沒進戰鬥就不做完整辨識）。也會更新盤面位置。"""
        img = grab(source)
        if self.geo is None or (self.geo["width"], self.geo["height"]) != (img.shape[1], img.shape[0]):
            self.geo = load_or_locate(img)
            self.post(self.log, f"盤面位置 top={self.geo['top']} 格寬={self.geo['cell']:.0f}")
        self._maybe_show(img)
        self._see_bars(img)
        return img

    _bars_seen = (None, 0)   # (第幾場, 這一場的截圖看過最多疊幾條血)

    def _see_bars(self, img):
        """script 有寫 R6-2 這種規則的場次：每張截圖都數血條、記住最多幾條。
        2026-12-22 實機：第 6 場 Boss 2 條血，回合開始那張沒讀到 2 條 → 打掉一條後剩 1 條看不出換條，R6-2 的技能沒放、GAME OVER
        （攻擊中的截圖其實讀得到 2 條）。400 張實機截圖讀到多條的都是真的，看到一張就算。"""
        runner = self._script_runner
        if runner is None:
            return
        wave = self._wave_seen[0] if self._wave_seen else runner.wave   # 換場已經看到、還沒套用：算下一場的
        if runner.bars_in_script(wave) < 2 or not in_battle(img, self.geo):   # 攻擊動畫中盤面是暗的，也要數
            return
        n = battle_wave.enemy_bars(img)
        if self._bars_seen[0] != wave or n > self._bars_seen[1]:
            self._bars_seen = (wave, n)

    def _capture(self, source, recalibrate=False, first=None, second=None):
        """完整辨識：連拍幾張合併（電擊珠、黏附地形會閃）。first：已經拍好的第一張（判斷戰鬥時拍的），直接沿用。"""
        # 視窗擷取快，拍 4 張；adb 較慢，拍 2 張
        n = 4 if source == "window" else 2
        imgs = [first] if first is not None else []
        if source == "adb" and first is not None and second is not None:
            imgs = [second, first]      # second：比 first 早拍的那張（已經有兩張，不用再拍）
        elif source == "adb" and first is not None:
            imgs.append(grab(source))   # 判斷戰鬥那張已經隔了一段時間，再拍一張就好
        elif source == "adb":
            # adb 一張約 0.85 秒，大多是手機截圖和傳輸的等待：第二張晚 0.35 秒開始、兩張同時進行（約 1.2 秒，原本 1.7 秒）。
            # 兩張還是隔了 0.35 秒以上，閃爍的電擊珠 / 黏附地形仍可能拍到不同亮度。
            with ThreadPoolExecutor(n) as ex:
                futs = []
                for i in range(n):
                    if i:
                        time.sleep(0.35)
                    futs.append(ex.submit(grab, source))
                imgs = [f.result() for f in futs]
        else:
            while len(imgs) < n:
                if imgs:
                    time.sleep(0.1)
                imgs.append(grab(source))
        img = imgs[-1]
        if self.geo is None or recalibrate or \
                (self.geo["width"], self.geo["height"]) != (img.shape[1], img.shape[0]):
            self.geo = load_or_locate(img, recalibrate)
            self.post(self.log, f"盤面位置 top={self.geo['top']} 格寬={self.geo['cell']:.0f}")
        imgs = [m for m in imgs if m.shape == img.shape]
        with ThreadPoolExecutor(1) as ex:   # 敵人技能圖示（約 0.3 秒 / 隻）和盤面辨識同時做
            fut_skills = ex.submit(enemy_skills.detect_any, [img] + [m for m in imgs if m is not img])   # 圖示會閃：第一張沒找到就看下一張
            board, locked, self._scan_under, ice1, atk, elec, weather, enh, banned, shatter, burn, sticky, guard = read_board_multi(imgs, self.geo)
            try:
                self._scan_skills = fut_skills.result()
            except Exception:
                self._scan_skills = []
        self._scan_barrier = barrier_board(img, self.geo)   # 結界地型：只能首消
        self._scan_race = {(int(r), int(c)) for r, c in zip(*np.nonzero(find_race(img, self.geo)))}
        self._scan_streamer = find_streamer(img, self.geo)
        self._scan_guard = {(int(r), int(c)) for r, c in zip(*np.nonzero(guard))}
        self._scan_burn = {(int(r), int(c)) for r, c in zip(*np.nonzero(burn))}
        self._scan_sticky = {(int(r), int(c)) for r, c in zip(*np.nonzero(sticky))}
        self._scan_banned = {(int(r), int(c)) for r, c in zip(*np.nonzero(banned))}
        self._scan_shatter = {(int(r), int(c)) for r, c in zip(*np.nonzero(shatter))}
        self._scan_startend = find_start_end(imgs, self.geo, board)
        self._scan_zone = find_puzzle_zone(img, self.geo)           # 拼圖盾：金色框線圍起來的區域
        # 爆風地形：整欄不能動、不能碰 → 那幾格當作看不到的障礙（0），其他特殊標記都不算
        self._scan_wind = {(r, c) for c in find_wind_columns(img, self.geo) for r in range(H)}
        self._scan_bomb = find_bombs(img, self.geo) - self._scan_wind   # 炸彈：不可觸碰
        # 電擊＋禁止珠（2026-12-17 實機）：閃電會動 → 所有截圖取聯集；不能碰、不能消 → 和炸彈一樣
        self._scan_elecban = set().union(*(find_elec_ban(x, self.geo) for x in imgs)) - self._scan_wind - self._scan_bomb
        self._scan_bomb |= self._scan_elecban
        self._scan_wind |= self._scan_bomb   # 和爆風地形一樣處理：設 0、禁止格、不算無法辨識
        for r, c in self._scan_wind:
            board[r, c] = 0
        found, value, boxes = enemy.first_runes_requirement(img)   # 敵人「Num N」盾
        self._scan_num = (found, value, boxes, img)
        self._scan_enh = {(int(r), int(c)) for r, c in zip(*np.nonzero(enh))}
        self._scan_weather = {(int(r), int(c)) for r, c in zip(*np.nonzero(weather))}
        self._scan_elec = {(int(r), int(c)) for r, c in zip(*np.nonzero(elec))}
        self._scan_atk = {(int(r), int(c)) for r, c in zip(*np.nonzero(atk))}
        self._scan_ice1 = {(int(r), int(c)) for r, c in zip(*np.nonzero(ice1))}
        self._scan_locked = {(int(r), int(c)) for r, c in zip(*np.nonzero(locked))}
        # 起結盾的起點 / 終點格有火花和「GO」字，會被誤認成攻下降石、強化符石等，這兩格不算特殊符石
        marked = {x for x in self._scan_startend if x is not None}
        if marked:
            self._scan_atk -= marked
            self._scan_enh -= marked
            self._scan_elec -= marked
            self._scan_weather -= marked
            self._scan_sticky -= marked
        for k in ("_scan_locked", "_scan_ice1", "_scan_atk", "_scan_elec", "_scan_weather", "_scan_enh",
                  "_scan_banned", "_scan_shatter", "_scan_burn", "_scan_sticky", "_scan_guard", "_scan_race"):   # 爆風地形那幾格不算其他特殊符石
            setattr(self, k, getattr(self, k) - self._scan_wind)
        self._scan_hole = find_holes(img, self.geo, board) - self._scan_wind   # 黑洞地形
        # 灼熱地型（2026-12-16 實機）：可以起手、經過，停在裡面的珠子不能消除（和碎裂位置一樣，求解器 --dead）；
        # 翅膀蓋住珠子，一般判斷會看成岩漿 / 讀不到 → 顏色用 scorch_color，其他特殊標記清掉
        sc = {}
        for m in imgs:
            for k, v in find_scorch(m, self.geo).items():
                if k not in self._scan_wind and (k not in sc or not sc[k]):
                    sc[k] = v
        self._scan_scorch = sc
        # 封印石陣（使用者 2026-12-22）：裡面的珠子可以移動、經過，不能消除（求解器 --dead）；光帶會流動 → 顏色用多張投票
        votes = {}
        for m in imgs:
            for k, v in find_seal_array(m, self.geo).items():
                if k not in self._scan_wind:
                    votes.setdefault(k, []).append(v)
        sa = {}
        for k, vs in votes.items():
            vs = [v for v in vs if v] or [0]
            sa[k] = max(vs, key=vs.count)
        self._scan_sealarr = sa
        sc = {**sc, **sa}
        for (r, c), v in sc.items():
            board[r, c] = v
            self._scan_under[r, c] = 0
        for k in ("_scan_locked", "_scan_ice1", "_scan_atk", "_scan_elec", "_scan_weather", "_scan_enh",
                  "_scan_banned", "_scan_shatter", "_scan_burn", "_scan_sticky", "_scan_guard", "_scan_hole"):
            setattr(self, k, getattr(self, k) - set(sc))
        # 黑白石盤面：音樂石 / 禁消石（不能消除、可以移動）→ 盤面上是 0，不算無法辨識、不當障礙
        self._scan_noclear = {k: v for k, v in find_noclear(img, self.geo).items() if k not in self._scan_wind}
        for r, c in self._scan_noclear:
            board[r, c] = 0
        self._scan_seal = find_seals(img, self.geo) - self._scan_wind - set(self._scan_noclear)   # 虛印珠
        # 瘴氣珠：亮點會飄，單張偶爾不夠 → 所有截圖取聯集
        self._scan_miasma = set().union(*(find_miasma(m, self.geo) for m in imgs)) - self._scan_wind
        self._scan_cardzone = find_card_zone(img, self.geo)   # 角色地型盾的地型
        # 角色卡屬性：每張截圖讀一次取多數（浮標上下飄時會蓋住卡片上緣框，被看成光）；
        # 沒有浮標的卡記住屬性，之後有浮標蓋住時用記住的（同一場隊伍不會變）
        votes = [card_colors(m, self.geo) for m in imgs]
        buoys_now = set().union(*(find_buoys(m, self.geo) for m in imgs))
        mem = getattr(self, "_card_memory", [0] * 6)
        cards = []
        for c in range(6):
            vs = [v[c] for v in votes if v[c]]
            best = max(set(vs), key=vs.count) if vs else 0
            if c in buoys_now and mem[c]:
                best = mem[c]
            elif best and c not in buoys_now:
                mem[c] = best
            cards.append(best)
        self._card_memory = mem
        self._scan_cards = cards
        self._scan_buoys = find_buoys(img, self.geo)
        if self._scan_buoys and board_dimmed(img, self.geo):
            # 起動浮標：盤面蓋一層灰暗，一般判斷會變成冰 / 鎖定 → 只看色相（特殊符石看不到）
            board[:] = read_board_hue(img, self.geo)
            for r, c in set(self._scan_noclear) | self._scan_wind:
                board[r, c] = 0
            self._scan_under = np.zeros_like(board)
            for k in ("_scan_locked", "_scan_ice1", "_scan_atk", "_scan_elec", "_scan_weather", "_scan_enh",
                      "_scan_banned", "_scan_burn", "_scan_sticky", "_scan_guard"):
                setattr(self, k, set())
        if is_qmark_board(img, self.geo):
            # ?號珠還沒揭開：綠色 ? 圓球會被當成鎖定、有種族徽章的格子被重判成光 → 全部當作還看不到（0），
            # 只留種族徽章、流光符號（揭開前後位置一樣）；揭開後 _qmark_turn 會重新辨識
            board[:] = 0
            self._scan_under = np.zeros_like(board)
            for k in ("_scan_locked", "_scan_ice1", "_scan_atk", "_scan_elec", "_scan_weather", "_scan_enh",
                      "_scan_banned", "_scan_shatter", "_scan_burn", "_scan_sticky", "_scan_guard"):
                setattr(self, k, set())
            self._scan_startend = (None, None)
        return img, board

    def _try_repeat(self, img, source):
        """自動重複刷關：在戰鬥準備畫面找到「確定」就按下去。有按回傳 True。"""
        cfg = self._repeat_cfg
        # 加速（使用者 2026-12-12「優化結算到下一局的時間」）：原本每點一下都睡 1.5~3 秒、再等 3~6 秒才看下一個畫面。
        # 改成：任何兩次點擊至少隔 0.8 秒；同一個按鈕在自己的冷卻時間內不再點（畫面還沒換掉時不會連按）；
        # 換成別的畫面、出現別的按鈕就馬上點。
        if not cfg or time.time() < self._last_tap:
            return False
        # 「體力不足」對話框也有確定 / 取消（會被 skills.find_window 當成技能視窗）→ 先看是不是體力相關畫面
        st = self._stamina_step(img, source, cfg[2])
        if st is not None:
            return st
        if skills.find_window(img) is not None:
            # 戰鬥中的角色技能 / 龍刻視窗（蓋住血條，看起來不在戰鬥中）：確定鈕和戰鬥準備的確定很像（0.73），不要按
            return False
        enabled, max_runs, drag = cfg
        if self._arena_max is not None:
            done = self._arena_step(img, source, drag)
            if done is not None:
                return done
            if not enabled:
                return False
        # 過關剛好升級：「LEVEL UP!」視窗蓋在結算畫面上，點一下視窗中間的橫幅關掉它
        ls, lc = screens.find_button(img, "levelup")
        if ls >= screens.MATCH_MIN and self._tap_ok("levelup", 2.5):
            screens.tap((int(img.shape[1] * 0.62), lc[1]), img, source, drag,
                        self.touch if drag == "adb" else None)
            self._tapped("levelup")
            self.post(self.log, "升級視窗：點一下關閉")
            return True
        # 結算畫面上蓋了「刷新個人紀錄」提示（打出新紀錄時才有）：點一下關掉，下面才是「戰鬥準備」
        rs, rc = screens.find_record(img)
        if rs >= 0.8 and self._tap_ok("record", 2.5):
            screens.tap(rc, img, source, drag, self.touch if drag == "adb" else None)
            self._tapped("record")
            self.post(self.log, f"「刷新個人紀錄」提示：點一下關閉（相似度 {rs:.2f}）")
            return True
        score, center = screens.find_button(img, "confirm_btn")
        if score < screens.MATCH_MIN:
            # 戰鬥結算畫面：右下角有「戰鬥準備」就按它回到戰鬥準備畫面（不算一次）
            ps, pc = screens.find_button(img, "prep_btn")
            if ps >= screens.MATCH_MIN:
                if max_runs and self._repeat_runs >= max_runs:
                    # 次數到了：不按戰鬥準備（按了會跳體力不足、白用一支藥水；2026-12-12 實機最後多用了 1 支）
                    self.post(self.log, f"已刷 {self._repeat_runs} 次，達到設定的上限，停止自動模式")
                    self.stop_evt.set()
                    return False
                if not self._tap_ok("prep", 3):
                    return False
                screens.tap(pc, img, source, drag, self.touch if drag == "adb" else None)
                self._tapped("prep")
                self.post(self.log, "戰鬥結算：按「戰鬥準備」")
                return True
            cs, _ = screens.find_button(img, "result_complete")
            if cs >= screens.MATCH_MIN and not getattr(self, "_warned_no_prep", False):
                self.post(self.log, "戰鬥結算畫面沒有「戰鬥準備」按鈕（例如挑戰任務），無法自動重複，請手動處理")
                self._warned_no_prep = True
            return False
        self._warned_no_prep = False
        if not self._tap_ok("confirm", 8):   # 剛按過「確定」：等讀取，不要再按一次（會多算一次）
            return False
        if max_runs and self._repeat_runs >= max_runs:
            self.post(self.log, f"已刷 {self._repeat_runs} 次，達到設定的上限，停止自動模式")
            self.stop_evt.set()
            return False
        screens.tap(center, img, source, drag, self.touch if drag == "adb" else None)
        self._tapped("confirm", 1.5)
        self._repeat_runs += 1
        self.post(self.log, f"自動重複刷關：按「確定」開始第 {self._repeat_runs} 次"
                            + (f"（上限 {max_runs}）" if max_runs else ""))
        return True

    def _tap_ok(self, name, cooldown):
        """name 這個按鈕距離上次點超過 cooldown 秒（可以再點）。"""
        return time.time() - self._tap_hist.get(name, 0.0) >= cooldown

    def _tapped(self, name, gap=0.8):
        """記下點了 name；gap 秒內不點任何東西（等畫面反應）。"""
        self._tap_hist[name] = time.time()
        self._last_tap = time.time() + gap

    def _stamina_step(self, img, source, drag):
        """體力不足 → 用藥水（stamina.py；使用者規則：先用小藥水，絕不用魔法石）。
        回傳 True = 有點東西；False = 停止了；None = 不是體力相關畫面。"""
        touch = self.touch if drag == "adb" else None
        d = os.path.join(HERE, "samples", "stamina")

        def stop(msg, shot):
            try:
                os.makedirs(d, exist_ok=True)
                cv2.imwrite(os.path.join(d, time.strftime("live_%m%d_%H%M%S.png")), shot)
            except Exception:
                pass
            self.post(self.log, msg + "，停止自動模式（截圖存 samples/stamina/）")
            self.stop_evt.set()
            return False

        rp = stamina.recovered(img)
        if rp is not None:
            if not self._tap_ok("recovered", 2.5):
                return True
            screens.tap(rp, img, source, drag, touch)
            self._tapped("recovered")
            self.post(self.log, "「回復體力」橫幅：點一下關掉")
            return True
        if stamina.dialog(img) is None:
            return None
        rc = self._repeat_cfg
        if rc and rc[1] and self._repeat_runs >= rc[1]:
            return stop(f"體力不足，但已刷 {self._repeat_runs} 次、達到設定的上限，不用藥水", img)
        if not self._tap_ok("potion", 4):
            return True   # 剛用過藥水、對話框還沒關：等，不要再用一支
        use, max_n = getattr(self, "_potion_cfg", (False, 0))
        if not use:
            return stop("體力不足（沒有勾「體力不足時用藥水」）", img)
        if self._potions_used >= max_n:
            return stop(f"體力不足：這次已經用了 {self._potions_used} 支藥水（上限 {max_n}）", img)
        pick = stamina.pick_potion(img)
        if pick is None:
            return stop("體力不足：沒有找到體力藥水（可能只剩魔法石，不會用魔法石）", img)
        name, label, score, pt, text_y = pick
        screens.tap(pt, img, source, drag, touch)
        time.sleep(1.2)
        img2 = grab(source)
        ok, why = stamina.verify(img2, text_y)
        if ok is None:
            return stop(f"體力不足：選了{label}之後檢查不通過（{why}），沒有按確定", img2)
        screens.tap(ok, img2, source, drag, touch)
        self._potions_used += 1
        # 剛才那次「確定」因為體力不足沒有開始戰鬥 → 不算一次。只有最後點的是「確定」才減：
        # 2026-12-12 實機「體力不足」是按「戰鬥準備」時跳出來的（還沒按確定），每用一支藥水次數就被多減一次，上限永遠到不了。
        if self._repeat_runs > 0 and self._tap_hist.get("confirm", 0.0) > self._tap_hist.get("prep", 0.0):
            self._repeat_runs -= 1
        self._tapped("potion", 1.0)
        self.post(self.log, f"體力不足：用了 1 支{label}（相似度 {score:.2f}；{why}；這次共 {self._potions_used} 支）")
        return True

    def _arena_step(self, img, source, drag):
        """鬥技場重複戰鬥的一步。有點東西回傳 True、要停回傳 False、不是鬥技場的畫面回傳 None。"""
        act = arena.next_action(img)
        if act is None:
            self._arena_save_unknown(img)
            return None
        name, point, text = act
        touch = self.touch if drag == "adb" else None
        if name == "lobby":
            if self._arena_runs >= self._arena_max:
                self.post(self.log, f"鬥技場已打 {self._arena_runs} 次，達到設定的次數，停止自動模式")
                self.stop_evt.set()
                return False
            left = arena.tickets(img)
            if left == 0:
                self.post(self.log, f"鬥技場挑戰次數用完（已打 {self._arena_runs} 次），停止自動模式")
                self.stop_evt.set()
                return False
            text += f"（剩餘次數 {left}）"
        if name == "revive" and not self._arena_revive:
            self.post(self.log, "鬥技場戰敗（GAME OVER，復活要扣 30% 總戰力點）：沒有勾自動復活，停止自動模式，請手動處理")
            self.stop_evt.set()
            return False
        if name == "confirm":
            if self._arena_runs >= self._arena_max:
                self.post(self.log, f"鬥技場已打 {self._arena_runs} 次，達到設定的次數，停止自動模式")
                self.stop_evt.set()
                return False
            score, point = screens.find_button(img, "confirm_btn")
            if score < screens.MATCH_MIN:
                return None
            self._arena_runs += 1
            text = f"鬥技場：按「確定」開始第 {self._arena_runs} 次（共 {self._arena_max} 次）"
        screens.tap(point, img, source, drag, touch)
        self.post(self.log, text)
        # 選單之間切換很快，約 2 秒後再看；按「確定」後要讀取關卡，等久一點
        self._last_tap = time.time() + (6 if name == "confirm" else 2)   # 鬥技場維持原本的等待
        time.sleep(3 if name == "confirm" else 1.5)
        return True

    def _arena_save_unknown(self, img):
        """鬥技場模式遇到不認得的畫面（戰鬥後的結算、返回選單…）：存到 samples/arena/unknown/，之後做成參考圖。
        畫面有變化才存，最多 200 張。"""
        try:
            small = cv2.resize(img, (54, 117), interpolation=cv2.INTER_AREA).astype(np.int16)
            prev = getattr(self, "_arena_prev", None)
            if prev is not None and prev.shape == small.shape and np.abs(small - prev).mean() < 3:
                return
            self._arena_prev = small
            d = os.path.join(HERE, "samples", "arena", "unknown")
            os.makedirs(d, exist_ok=True)
            n = len(os.listdir(d))
            if n < 200:
                cv2.imwrite(os.path.join(d, time.strftime("%m%d_%H%M%S") + f"_{n:03d}.jpg"), img,
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
                if n == 0:
                    self.post(self.log, "鬥技場：等待中（勝利動畫、讀取…）；沒看過的畫面會存到 samples/arena/unknown，"
                                        "如果一直停住（例如戰敗畫面）請手動處理並告訴我")
        except Exception:
            pass

    _blood = False        # 這次的盤面是全版血域地型（可以轉珠，這回合隨便空轉）
    _need_full = False    # 血域結束後第一次要完整辨識（血域時看不到特殊符石，標記都清掉了）

    def _is_switching(self, img):
        """關卡 / 波次切換中（盤面變暗、不能轉珠）。起動浮標、全版血域地型盤面也會變暗，但可以轉珠，不算。"""
        return board_dimmed(img, self.geo) and not is_blood_domain(img, self.geo) and not find_buoys(img, self.geo)

    def _read_hue(self, img):
        """只看顏色的快速辨識（血域地型用另一套）。"""
        if is_blood_domain(img, self.geo):
            return read_board_blood(img, self.geo)
        b = read_board_hue(img, self.geo)
        for (r, c), v in find_scorch(img, self.geo).items():   # 灼熱地型：翅膀蓋住，色相讀不準
            b[r, c] = v
        for (r, c), v in find_seal_array(img, self.geo).items():   # 封印石陣：光帶蓋住，都會讀成水
            b[r, c] = v
        return b

    def _clear_scan(self):
        """血域地型：特殊符石 / 地形都看不到，清掉上一次的標記。"""
        self._scan_under = np.zeros((H, W), dtype=int)
        for k in ("_scan_locked", "_scan_ice1", "_scan_atk", "_scan_elec", "_scan_weather", "_scan_enh", "_scan_banned",
                  "_scan_shatter", "_scan_burn", "_scan_sticky", "_scan_guard", "_scan_race", "_scan_wind", "_scan_bomb", "_scan_elecban",
                  "_scan_hole", "_scan_seal", "_scan_miasma", "_scan_cardzone"):
            setattr(self, k, set())
        self._scan_noclear = {}
        self._scan_scorch = {}
        self._scan_sealarr = {}
        self._scan_startend = (None, None)
        self._scan_streamer, self._scan_zone, self._scan_barrier = None, set(), False

    def _blood_scan(self, img, board):
        """血域地型、script 這回合要真的轉珠（1c、用力轉、拉隊長1c…）：補讀血域蓋不到的東西——敵人技能圖示、
        敵人 Num、角色卡屬性，還有流光符號；讀不到顏色的格子（⊘）當禁消石：可以移動、經過，不能消除。"""
        try:
            self._scan_skills = enemy_skills.detect_any([img])
        except Exception:
            self._scan_skills = []
        found, value, boxes = enemy.first_runes_requirement(img)
        self._scan_num = (found, value, boxes, img)
        self._scan_streamer = find_streamer(img, self.geo)
        old = list(self._scan_cards) or [0] * 6
        self._scan_cards = [a or b for a, b in zip(card_colors(img, self.geo), old)]
        self._scan_noclear = {(int(r), int(c)): "ban" for r, c in zip(*np.nonzero(np.asarray(board) == 0))}

    def _wait_stable(self, source, timeout=None, fast=False):
        """等盤面可以轉珠：
        1. 先拍一張確認在關卡中（盤面上方有血條）且盤面沒有變暗（關卡 / 波次切換中），否則一直等：不辨識、不計算、不更新畫面和盤面
           （上一局的盤面保留在畫面上，可以手動修改）；確定在戰鬥中才完整辨識，辨識完才顯示
        2. 盤面不合理（已有三顆相連、有無法辨識的格子）就重新辨識，最多 2 次，之後沿用目前結果；
           已有三顆相連但連續兩次讀到一模一樣 → 不是消除動畫，是盤面本來就有相連的珠子（轉珠後會一起消除），直接採用
        3. 盤面完全辨識且連續兩次相同才回傳
        timeout=None 時一直等到按停止；逾時回傳 (None, None)。
        fast=True（script 的空轉 / 拉隊長回合）：不做完整辨識，每張截圖只用色相讀顏色（read_board_hue），
        連續兩張一樣、沒有讀不到的格子就回傳（約 0.85 秒一張；完整辨識要 2 張 + 特殊符石 + 敵人技能圖示）。
        特殊符石標記沿用上一次完整辨識的結果。self._fast_board 記錄這次是不是快速辨識。"""
        self._fast_board = False
        self._blood = False
        last_blood, blood_tries = None, 0
        last_fast, fast_tries = None, 0
        last_nb, self._x_board = None, False
        if self.geo is None and fast:
            fast = False
        last, t0 = None, time.time()
        retries, waiting_battle, warned = 0, False, False
        last_bad, latest = None, None     # 上一次不合理的盤面；最近一次在戰鬥中讀到的盤面
        dimmed = False                    # 關卡切換中（盤面變暗）
        while not self.stop_evt.is_set():
            if timeout and time.time() - t0 > timeout:
                if waiting_battle:
                    self.post(self.log, "逾時：沒有偵測到戰鬥畫面")
                    return None, None
                return latest if latest is not None else (None, None)
            self._prev_probe, probe = getattr(self, "_last_probe", None), self._probe(source)
            self._last_probe = probe
            self._prev_probe_t, self._last_probe_t = getattr(self, "_last_probe_t", 0.0), time.time()
            if not in_battle(probe, self.geo):
                if stamina.stone_revive(probe):
                    # 戰鬥失敗「確定以 1 粒魔法石復活？」：絕不按確定（魔法石是付費貨幣）→ 停止、請使用者處理
                    try:
                        d = os.path.join(HERE, "samples", "stamina")
                        os.makedirs(d, exist_ok=True)
                        cv2.imwrite(os.path.join(d, time.strftime("live_defeat_%m%d_%H%M%S.png")), probe)
                    except Exception:
                        pass
                    self.post(self.log, "戰鬥失敗（GAME OVER）：復活要用魔法石，不會按，停止自動模式，請手動處理")
                    self.stop_evt.set()
                    continue
                if self._try_repeat(probe, source):
                    last, retries, warned, waiting_battle = None, 0, False, False
                    self._script_restart()
                    continue
                if self._script_runner is not None:
                    # 換場時血條可能不見（2026-12-12 實機：大 combo 之後「WAVE 2/6」時沒有血條）→ 一樣讀換場橫幅
                    if self._dim_since is None:
                        self._dim_since = time.time()
                    self._note_banner(probe)
                    self._save_transition(probe)
                self._card_memory = [0] * 6   # 離開戰鬥：隊伍可能會換，角色卡屬性重新讀
                if not waiting_battle:
                    self.post(self.log, "還沒進入關卡（沒看到血條），等待中…（上一局的盤面保留，可以手動修改）")
                    waiting_battle = True
                last, retries, warned = None, 0, False
                time.sleep(min(0.8, self._shot_secs))
                continue
            if self._is_switching(probe):
                # 起動浮標時盤面也會整個變暗，但可以轉珠（_capture 改用色相辨識）
                # 關卡 / 波次切換中（「Battle 03/10」、盤面變暗）：血條還在，但還不能轉珠，不辨識
                if not dimmed:
                    self.post(self.log, "關卡切換中（盤面變暗），等待…")
                    dimmed = True
                if self._script_runner is not None:   # 關卡 script：讀「Battle NN/MM」/「WAVE N/M」/「WARNING」橫幅
                    if self._dim_since is None:
                        self._dim_since = time.time()
                    self._note_banner(probe)
                    self._save_transition(probe)
                last, retries, warned, last_bad = None, 0, False, None
                time.sleep(0.1)
                continue
            dimmed = False
            if waiting_battle:
                self.post(self.log, "已進入關卡，開始辨識")
                waiting_battle = False
            rn = self._script_runner
            if rn is not None and self.geo is not None \
                    and rn.waits_at(self._wave_seen[0] if self._wave_seen else rn.wave):
                # script 寫 x（等敵人自己死亡）：不轉珠，不用辨識盤面（完整辨識要好幾秒，2026-12-22 實機每場只有約 7 秒，
                # 第 2、3 場的橫幅在辨識時過去）。敵人血條數連續 2 張一樣就回傳
                nb = battle_wave.enemy_bars(probe)
                if nb > 0:
                    self._enemy_armed = True
                if nb == last_nb:
                    self._fast_board, self._qmark, self._x_board = True, False, True
                    self.post(self._show_shot, probe)
                    return probe, self._read_hue(probe)
                last_nb = nb
                time.sleep(0.1)
                continue
            if is_blood_domain(probe, self.geo):
                # 全版血域地型：可以轉珠，這回合隨便空轉（使用者 2026-12-12）。不做完整辨識，連續兩張顏色一樣就轉；
                # 血域會動，一直不一樣時看 5 張就算（空轉不需要每格都對）
                bb = read_board_blood(probe, self.geo)
                exp = self._expect_board
                blood_tries += 1

                def same(x):   # 血域是動畫：珠子一下讀得到一下讀不到（0）→ 讀不到的格子不比，最多容許 4 格只有一邊讀得到
                    return x is not None and x.shape == bb.shape and (x[(x != 0) & (bb != 0)] == bb[(x != 0) & (bb != 0)]).all() \
                        and int(((x != 0) != (bb != 0)).sum()) <= 4
                if same(exp) or same(last_blood) or blood_tries >= 5:
                    self._blood = self._need_full = True
                    self._qmark = False
                    self._clear_scan()
                    self.post(self._show_shot, probe)
                    for x in (last_blood, exp):   # 這張讀不到、前一張讀得到的格子補上
                        if same(x):
                            bb = np.where(bb == 0, x, bb)
                    return probe, bb
                last_blood = bb
                time.sleep(0.2)
                continue
            if self._need_full:
                fast = False
            if fast and fast_tries >= 4:
                fast = False              # 一直不穩定 / 有讀不到的格子（例如碎裂位置）→ 改用完整辨識
            if fast and not is_qmark_board(probe, self.geo):
                fast_tries += 1
                hb = self._read_hue(probe)
                exp = getattr(self, "_expect_board", None)
                if exp is not None and exp.shape == hb.shape and (hb == exp).all():
                    # 和上一次轉完確認過的盤面一模一樣（換場、敵人攻擊都不會動到盤面）→ 一張就夠，不用再等第二張
                    self._fast_board = True
                    self.post(self._show_shot, probe)
                    return probe, hb
                if (hb == 0).any():
                    last_fast = None      # 有讀不到的格子（動畫中）：再等
                elif last_fast is not None and (hb == last_fast).all():
                    self._fast_board = True
                    self.post(self._show_shot, probe)
                    return probe, hb
                else:
                    last_fast = hb
                time.sleep(0.2)
                continue
            img, b = self._capture(source, first=probe)
            self._need_full = False
            self.post(self._show_shot, img)
            self._qmark = is_qmark_board(img, self.geo)
            if self._qmark:   # ?號珠：要開始轉才會顯示，不用等盤面穩定
                return img, b
            latest = (img, b)
            problems = board_problems(b, self._scan_shatter | self._scan_wind | set(self._scan_noclear))
            key = (b.tobytes(), frozenset(self._scan_locked))
            if problems:
                if key == last_bad and self.board_usable(b):
                    self.post(self.log, f"盤面{'、'.join(problems)}，連續兩次相同 → 盤面本來就是這樣，直接採用")
                    return img, b
                last_bad = key
                if retries < 2:
                    retries += 1
                    self.post(self.log, f"盤面不合理（{'、'.join(problems)}），重新辨識（第 {retries} 次）")
                    last = None
                    time.sleep(0.3)
                    continue
                if not warned:
                    self.post(self.log, f"重新辨識 2 次仍不合理（{'、'.join(problems)}），先用目前結果")
                    warned = True
                    after_warn = 0
                after_warn += 1
                if after_warn > 3:
                    # 有格子每張都讀得不一樣（2026-12-17 實機：電擊＋禁止珠一下冰、一下未知、一下心）→ 永遠等不到兩張一樣，
                    # 自動模式整個停住。再看 3 張還不一樣就用最新這張
                    self.post(self.log, f"盤面一直在變（{'、'.join(problems)}），用最新讀到的盤面")
                    return img, b
            if self.board_usable(b) and last is not None and key == last:
                return img, b
            last = key
            time.sleep(0.4)
        return None, None

    def _solve(self, board, p, marks):
        t0 = time.time()
        if marks.get("zone_auto"):
            p = dict(p, zone_color=0)   # 拼圖盾只要求同色，不限定哪個顏色
            key = tuple(marks["zone"])
            if self._zone_logged != key:
                self._zone_logged = key
                self.post(self.log, "拼圖盾：區域 " + "、".join(f"({r + 1},{c + 1})" for r, c in marks["zone"])
                          + "，首消要同色同一組一起消除")
        # 敵人「Num N」盾：這回合首消要剛好 N 顆（不改介面上手動設定的值）
        found, value, boxes, num_img = marks.get("num") or (False, None, [], None)
        if p.get("num_auto") and found:
            if value is None and p["first_runes"] > 0 and num_img is not None and boxes:
                # 數字還沒學過：用手動設定的值當正確答案，把這次的數字圖存起來，下次就認得
                if enemy.learn(num_img, boxes[0], p["first_runes"]):
                    value = p["first_runes"]
                    self.post(self.log, f"敵人 Num：學會數字 {value}（用手動設定的首消珠數）")
            if value is not None:
                p = dict(p, first_runes=value)
                if self._num_logged != value:
                    self._num_logged = value
                    self.post(self.log, f"敵人 Num {value}：這回合首消要剛好 {value} 顆")
            elif self._num_logged != "unknown":
                self._num_logged = "unknown"
                self.post(self.log, "敵人有 Num 盾但數字還不認得：請在「首消珠數 限定」手動輸入一次，之後會自動認得")
        sk = {}
        sk_count = 0
        if p.get("skill_auto") and marks.get("skills"):
            req = enemy_skills.requirements(marks["skills"])
            sk_count = req.get("count_color", 0)   # 暗石護盾等：累計消除指定顏色
            sk = dict(combo_min=req["combo_min"], first_combo_min=req["first_combo_min"],
                      combo_max=req["combo_max"], colors_min=req["colors_min"], first_only=req["first_only"],
                      groups=req["group"])
            p = dict(p, must_colors=sorted(set(p["must_colors"]) | req["must_colors"]),
                     clear_all=sorted(set(p["clear_all"]) | req["clear_all"]),
                     same_combo=sorted(set(p["same_combo"]) | req["same_combo"]),
                     ban_colors=sorted(set(p.get("ban_colors", ())) | req["ban_colors"]))
            if req.get("first_combo_exact") and not p["first_combos"]:   # 首消只能剛好 N combo（手動有設就用手動的）
                p = dict(p, first_combos=req["first_combo_exact"])
            if req.get("shape") and p["shape"] == "none":   # 形狀盾（十字盾等）：手動沒設形狀時才套用
                p = dict(p, shape=req["shape"][0], shape_color=req["shape"][1], shape_count=req["shape"][2])
            key = tuple(sorted(req["desc"]))
            if self._skills_logged != key:
                self._skills_logged = key
                self.post(self.log, "敵人技能：" + "、".join(req["desc"]) + " → " + enemy_skills.explain(req))
        if marks.get("barrier") or any(x["icon"] == "BARRIER" for x in marks.get("skills", ())):
            sk["first_only"] = True     # 結界地型（盤面格線或敵人圖示）：只有首消算，不管有沒有開圖示自動
            if not self._barrier_logged:
                self._barrier_logged = True
                self.post(self.log, "結界地型：只能首消（連鎖不算），以首消 combo 為主")
        else:
            self._barrier_logged = False
        steps = p["steps"]
        if p["time_limit"] > 0:   # 依轉珠時限換算最多能走幾步
            steps = max(1, min(steps, int((p["time_limit"] * 1000 - DRAG_OVERHEAD_MS) // p["step_ms"])))
        # 禁消：手動勾選的顏色 + 偵測到禁消珠的顏色（該顏色整個都不能消）
        ban_colors = sorted(set(p.get("ban_colors", ()))
                            | {int(board[r][c]) for r, c in marks.get("banned", ()) if 1 <= board[r][c] <= 6})
        elec = set(marks.get("elec", ())) if p["electric"] else set()
        elec |= set(marks.get("weather", ())) if p["weathered"] else set()   # 風化石同樣：不碰、要消
        dead = sorted(set(marks.get("shatter", ())) | set(map(tuple, marks.get("scorch", ())))
                      | set(map(tuple, marks.get("sealarr", ()))))   # 灼熱地型、封印石陣：裡面的珠子不能消除
        forbid = sorted(set(marks["forbid"]) | elec | set(marks.get("wind", ())) | set(marks.get("miasma", ())) | (
            {(int(r), int(c)) for r, c in zip(*np.nonzero(board == 0))} - set(dead)   # 碎裂位置可以經過
            - {tuple(x) for x, _ in marks.get("noclear", ())}   # 音樂石 / 禁消石可以移動
            if p["unknown_obstacle"] else set()))
        atk = set(marks.get("atk", ()))
        # 流光能量滿（流光符號 6 / 8 角全藍）＋有選流光牌：**從流光符石那顆開始轉**（拿起流光符石），
        # 最後走到那一欄最上面一格，再往上移到角色牌上放開（使用者確認：不是拿流光符石開始轉就沒用）
        start, end = marks["start"], marks["end"]
        miasma = set(map(tuple, marks.get("miasma", ())))
        if start is not None and tuple(start) in miasma:   # 瘴氣珠不能當起點（使用者確認）、不能經過
            self.post(self.log, f"指定的起點 {start[0] + 1},{start[1] + 1} 是瘴氣珠（不能當起點），這回合改成自動選起點")
            start = None
        if end is not None and tuple(end) in miasma:
            self.post(self.log, f"指定的終點 {end[0] + 1},{end[1] + 1} 是瘴氣珠（不能經過），這回合不指定終點")
            end = None
        if p.get("card") and (0, int(p["card"][0])) in set(map(tuple, forbid)):
            # 人物卡起點：卡片正下方那格（第 1 列）是禁止格（瘴氣珠、電擊、爆風…）→ 求解器會失敗，這回合不從人物卡開始
            self.post(self.log, f"人物卡第 {int(p['card'][0]) + 1} 張正下方那一格不能走（禁止 / 瘴氣珠），這回合不從人物卡開始")
            p = dict(p, card=None)
        # 角色地型盾：要從上方 6 張角色卡任一張起手、轉珠結束在地型（四角黃框）裡
        # → 每張能用的角色卡各算一次（終點限制在地型：其他格子都當「不能結束」），取最好的
        zone_cards = []
        cz = set(map(tuple, marks.get("cardzone", ())))
        if not (p.get("skill_auto") and any(x["icon"] == "CHARZONE" for x in marks.get("skills", ()))):
            cz = set()
        buoys = set(marks.get("buoys", ()))
        if buoys:
            # 起動浮標：只能從有浮標的角色卡起手（和角色地型盾一起出現時取交集）
            blocked0 = set(map(tuple, forbid)) | set(map(tuple, marks.get("sticky", ())))
            zone_cards = [(c, col) for c, col in enumerate(marks.get("cards") or [0] * 6)
                          if c in buoys and col and (0, c) not in blocked0]
            if zone_cards:
                start = None
                if cz and end is not None and tuple(end) not in cz:
                    end = None
                p = dict(p, card=None)
                key = (tuple(sorted(buoys)), tuple(zone_cards), tuple(sorted(cz)))
                if getattr(self, "_buoy_logged", None) != key:
                    self._buoy_logged = key
                    self.post(self.log, "起動浮標：只能從角色卡 " + "、".join(f"{c + 1}({NAMES[col]})" for c, col in zone_cards)
                              + " 起手" + ("，結束在地型 " + "、".join(f"({r + 1},{c + 1})" for r, c in sorted(cz)) if cz else ""))
            else:
                self.post(self.log, "起動浮標：浮標那張角色卡認不出屬性（或卡片下方不能走），照一般方式轉")
        elif cz:
            blocked0 = set(map(tuple, forbid)) | set(map(tuple, marks.get("sticky", ())))
            zone_cards = [(c, col) for c, col in enumerate(marks.get("cards") or [0] * 6)
                          if col and (0, c) not in blocked0]
            if zone_cards:
                start = None
                if end is not None and tuple(end) not in cz:
                    end = None
                p = dict(p, card=None)
                key = (tuple(sorted(cz)), tuple(zone_cards))
                if getattr(self, "_cardzone_logged", None) != key:
                    self._cardzone_logged = key
                    self.post(self.log, "角色地型盾：從角色卡 " + "、".join(f"{c + 1}({NAMES[col]})" for c, col in zone_cards)
                              + " 任一張起手，結束在地型 " + "、".join(f"({r + 1},{c + 1})" for r, c in sorted(cz)))
            else:
                self.post(self.log, "角色地型盾：認不出角色卡屬性（或卡片下方都不能走），照一般方式轉")
        streamer_col = None
        st = marks.get("streamer")
        sc = p.get("streamer_card", 0)
        if st and st["full"] and sc and not zone_cards:   # 角色地型盾的回合不放流光牌（起點已經是角色卡）
            col = sc - 1
            top = (0, col)
            sc_cell = tuple(st["cell"])
            if end is not None and end != top:
                self.post(self.log, f"流光能量滿，但已經有指定終點 {end[0] + 1},{end[1] + 1}，這回合不放流光牌")
            elif start is not None and start != sc_cell:
                self.post(self.log, f"流光能量滿，但起點已經固定在 {start[0] + 1},{start[1] + 1}（不是流光符石），這回合不放流光牌")
            elif p.get("card"):
                self.post(self.log, "流光能量滿，但設定了從人物卡起點，這回合不放流光牌")
            elif top in set(forbid) | set(marks.get("sticky", ())) or sc_cell in set(forbid):
                self.post(self.log, f"流光能量滿，但流光符石或第 {sc} 張角色牌下面那一格不能走（禁止 / 黏附），這回合不放流光牌")
            else:
                start, end, streamer_col = sc_cell, top, col
                if getattr(self, "_streamer_logged", None) != st["cell"]:
                    self.post(self.log, f"流光能量滿（{st['cell'][0] + 1},{st['cell'][1] + 1} 的流光符號 {st.get('points', 8)} 角全藍）："
                                        f"從流光符石開始轉，最後移到第 {sc} 張角色牌上放開")
                self._streamer_logged = st["cell"]

        def run(clear_atk, card=None, end_only=None):
            card = p["card"] if card is None else card
            r = solve_full(board, steps, p["beam"], p["diag"], p["prefer"],
                           start=start, end=end,
                           forbid=forbid,
                           must=marks["must"],
                           no_repeat=p["no_repeat"], shape=p["shape"],
                           shape_color=p["shape_color"], shape_count=p["shape_count"],
                           first_combos=p["first_combos"], first_runes=p["first_runes"],
                           direction=p["direction"], must_colors=p["must_colors"],
                           must_clear=sorted(set(marks["must_clear"])
                                             | (set(marks["locked"]) | set(marks.get("ice1", ()))
                                                if p["unlock"] else set()) | elec
                                             | (atk if clear_atk else set())),
                           clear_first=bool(p["unlock"] and (marks["locked"] or marks.get("ice1"))),
                           first_avoid=p["first_avoid"], min_combo=p["min_combo"],
                           unpetrify=p["unpetrify"],
                           avoid=sorted((set(atk) if p["avoid_atk"] and not clear_atk else set())
                                        | set(marks.get("seal", ()))),   # 虛印珠一律不要消
                           same_combo=p["same_combo"], **sk,
                           clear_all=p["clear_all"],
                           zone=() if zone_problem(marks["zone"]) else marks["zone"],
                           zone_color=p["zone_color"],
                           zone_combos=p["zone_combos"],
                           enh=marks.get("enh", ()), enh_bonus=p["enh_bonus"],
                           first_enh=p["first_enh"], card=card, ban_colors=ban_colors, dead=dead,
                           burn=marks.get("burn", ()), burn_max=p["burn_max"],
                           sticky=marks.get("sticky", ()), guard=marks.get("guard", ()),
                           race=marks.get("race", ()) if p.get("race_bonus", True) else (),
                           no_end=sorted((set(marks.get("hole", ())) - {end})
                                         | ({(rr, cc) for rr in range(H) for cc in range(W)} - end_only
                                            if end_only else set())),
                           count_color=sk_count,   # 黑洞地形：不能在這裡結束（指定的終點除外）
                           card_clear=bool(card) and bool(p.get("card_clear")))   # 拉隊長消除：角色珠要首消
            ensure_move(r, sorted(set(forbid) | set(marks.get("sticky", ()))), no_end=set(marks.get("hole", ())) - {end})   # 沒東西可消（例如全版凍結）→ 移動一格讓回合過去
            if streamer_col is not None and r["path"] and tuple(r["path"][-1]) == (0, streamer_col)                     and tuple(r["path"][0]) == start:
                r["path"] = list(r["path"]) + [(-1, streamer_col)]   # 最後往上移到流光牌上放開
                r["streamer_card"] = streamer_col + 1
            r["ban_colors"] = ban_colors
            r["atk_mode"] = "clear" if clear_atk else ("avoid" if atk and p["avoid_atk"] else "")
            r["seal_n"] = len(marks.get("seal", ()))
            r["count_color"] = sk_count
            r["card_used"] = card
            return r

        def run_best(clear_atk):
            if not zone_cards:
                return run(clear_atk)
            with ThreadPoolExecutor(max_workers=len(zone_cards)) as ex:
                rs = list(ex.map(lambda cc: run(clear_atk, card=cc, end_only=cz), zone_cards))
            for r in rs:
                if cz:
                    r["card_zone"] = sorted(cz)
                r["buoy_cards"] = sorted(buoys)
            need = sk.get("first_combo_min", 0) or 0   # 有首消 N combo 盾：先比首消 combo（最多算到 N）
            return max(rs, key=lambda r: (r["valid"], tuple(r["path"][-1]) in cz, min(r["first_combos"], need),
                                          r["combos"], r["runes"], -len(r["path"])))

        res = run_best(False)
        # 攻下降石：這回合本來就只有 combo ≤ N（傷害不高），改成優先把攻下降石消掉
        if atk and p["avoid_atk"] and p["atk_low_combo"] > 0 and res["combos"] <= p["atk_low_combo"]:
            low = res["combos"]
            res = run_best(True)
            self.post(self.log, f"這回合最多 {low} combo（≤ {p['atk_low_combo']}），改為優先消除攻下降石")
        if res["pass_move"] and p["shape"] != "nomove":
            self.post(self.log, "沒有可消除的珠子，移動一格讓回合過去")
        res["secs"] = time.time() - t0
        res["max_steps"] = steps
        res["drag_secs"] = ((len(res["path"]) - 1) * p["step_ms"] + DRAG_OVERHEAD_MS) / 1000
        res["params"] = dict(p, **sk)
        if res.get("card_used"):
            res["params"]["card"] = res["card_used"]   # 角色地型盾：實際用了哪張角色卡（顯示用）
        res["markers"] = marks
        return res

    def _drag(self, path, p, img=None):
        """img：這次辨識用的截圖。背景執行緒要直接傳進來——self.img 是排進介面執行緒才更新的，
        自動模式一辨識完馬上轉珠時可能還是 None（之前的 'NoneType' has no attribute 'shape' 錯誤）。"""
        if p["drag"] == "mouse":   # 用滑鼠在 QtScrcpy 視窗上拖曳（座標就是視窗截圖的像素）
            mouse.drag(path_to_points(path, self.geo, 1.0), step_ms=p["step_ms"])
            return
        img = img if img is not None else self.img
        if img is None:
            raise RuntimeError("還沒有辨識過的畫面，無法換算轉珠座標")
        touch = self._ensure_touch()
        scale = touch.width / img.shape[1]
        touch.drag(path_to_points(path, self.geo, scale), step_ms=p["step_ms"])

    def _clear_board(self):
        """還沒進入戰鬥：清空「目前盤面」與轉珠結果（不顯示上一關的盤面）。"""
        self.img, self.board, self.result = None, None, None
        self.refresh()

    def _set_board(self, img, board, result, locked=None):
        self.img, self.board, self.result = img, board, result
        self.under = getattr(self, "_scan_under", None)   # 凍結格底下透出的顏色（顯示用）
        if result is not None or locked is not None:
            new_ice1 = set(self._scan_ice1)
            if new_ice1 and new_ice1 != self.ice1:
                self.log(f"偵測到 {len(new_ice1)} 顆冰凍第 1 階段符石（可消除，優先首消）")
            self.ice1 = new_ice1
            new_atk = set(self._scan_atk)
            if new_atk and new_atk != self.atk:
                self.log(f"偵測到 {len(new_atk)} 顆攻下降心（盡量不消）")
            self.atk = new_atk
            new_elec = set(self._scan_elec)
            if new_elec and new_elec != self.elec:
                self.log(f"偵測到 {len(new_elec)} 顆電擊珠（不碰、優先消除）")
            self.elec = new_elec
            new_weather = set(self._scan_weather)
            if new_weather and new_weather != self.weather:
                self.log(f"偵測到 {len(new_weather)} 顆風化石（不碰、優先消除）")
            self.weather = new_weather
            self.enh = set(self._scan_enh)
            new_banned = set(self._scan_banned)
            if new_banned and new_banned != self.banned and board is not None:
                cols = sorted({int(board[r][c]) for r, c in new_banned})
                self.log(f"偵測到 {len(new_banned)} 顆禁消珠：" + "、".join(NAMES[c] for c in cols)
                         + "（只能移動、不能消除）")
            self.banned = new_banned
            new_shatter = set(self._scan_shatter)
            if new_shatter and new_shatter != self.shatter:
                self.log("碎裂位置：" + "、".join(f"({r + 1},{c + 1})" for r, c in sorted(new_shatter))
                         + "（停在裡面的珠子不能消除；裡面的珠子看不到顏色，可以移動、經過）")
            self.shatter = new_shatter
            nc = int(((board == 10) | (board == 11)).sum()) if board is not None else 0
            if nc and nc != getattr(self, "_condense_logged", 0):
                self.log(f"凝結 {nc} 格（可移動、經過；旁邊有消除減一重，一回合最多解一重，不能疊珠）")
            self._condense_logged = nc
            new_sc = set(self._scan_scorch)
            if new_sc != getattr(self, "_scorch_logged", set()):
                if new_sc:
                    self.log(f"灼熱地型 {len(new_sc)} 格：" + "、".join(f"({r + 1},{c + 1})" for r, c in sorted(new_sc))
                             + "（可以起手、經過，停在裡面的珠子不能消除）")
                self._scorch_logged = new_sc
            new_sa = set(self._scan_sealarr)
            if new_sa != getattr(self, "_sealarr_logged", set()):
                self.log("封印石陣：第 " + "、".join(str(r + 1) for r in sorted({r for r, _ in new_sa}))
                         + " 列（可以移動、經過，停在裡面的珠子不能消除）" if new_sa else "封印石陣已解除")
                self._sealarr_logged = new_sa
            new_hole = set(self._scan_hole)
            if new_hole != getattr(self, "_hole_logged", set()):
                if new_hole:
                    self.log(f"黑洞地形 {len(new_hole)} 格：" + "、".join(f"({r + 1},{c + 1})" for r, c in sorted(new_hole))
                             + "（可以經過，轉珠不能在這些格子結束）")
                self._hole_logged = new_hole
            new_mi = set(self._scan_miasma)
            if new_mi != getattr(self, "_miasma_logged", set()):
                if new_mi:
                    self.log(f"瘴氣珠 {len(new_mi)} 顆：" + "、".join(f"({r + 1},{c + 1})" for r, c in sorted(new_mi))
                             + "（不能經過）")
                self._miasma_logged = new_mi
            new_seal = set(self._scan_seal)
            if new_seal != getattr(self, "_seal_logged", set()):
                if new_seal:
                    self.log(f"虛印珠 {len(new_seal)} 顆：" + "、".join(f"({r + 1},{c + 1})" for r, c in sorted(new_seal))
                             + "（累計消除 10 顆 HP 歸 0 → 盡量不消）")
                self._seal_logged = new_seal
            new_nc = dict(self._scan_noclear)
            if new_nc != getattr(self, "_noclear_logged", {}):
                if new_nc:
                    mu = sorted(k for k, v in new_nc.items() if v == "music")
                    ba = sorted(k for k, v in new_nc.items() if v == "ban")
                    self.log("黑白石盤面：" + "；".join(
                        f"{name} {len(cs)} 顆 " + "、".join(f"({r + 1},{c + 1})" for r, c in cs)
                        for name, cs in (("音樂石", mu), ("禁消石", ba)) if cs) + "（可以移動、不能消除）")
                self._noclear_logged = new_nc
            new_race = set(self._scan_race)
            if new_race != self.race:
                if new_race:
                    self.log(f"種族符石 {len(new_race)} 顆（消掉時對應種族攻擊力上升，會盡量多消）")
                self.race = new_race
            new_guard = set(self._scan_guard)
            if new_guard != self.guard:
                if new_guard:
                    self.log(f"偵測到 {len(new_guard)} 顆加護石（盤面上至少要留一顆，不能全部消掉）")
                self.guard = new_guard
            new_wind = set(self._scan_wind)
            if new_wind != self.wind:
                cols = sorted({c for r, c in new_wind - self._scan_bomb})
                if cols:
                    self.log("爆風地形：第 " + "、".join(str(c + 1) for c in cols) + " 欄（不能移動、不能碰）")
                bombs = self._scan_bomb - self._scan_elecban
                if bombs:
                    self.log("炸彈：" + "、".join(f"({r + 1},{c + 1})" for r, c in sorted(bombs))
                             + "（不可觸碰）")
                if self._scan_elecban:
                    self.log("電擊＋禁止珠：" + "、".join(f"({r + 1},{c + 1})" for r, c in sorted(self._scan_elecban))
                             + "（不能碰、不能消）")
                self.wind = new_wind
            new_sticky = set(self._scan_sticky)
            if new_sticky and new_sticky != self.sticky:
                self.log("黏附地形：" + "、".join(f"({r + 1},{c + 1})" for r, c in sorted(new_sticky))
                         + "（可以當起點、可以消，但路徑不能走進去）")
                self.sticky = new_sticky
            new_burn = set(self._scan_burn)
            if new_burn and new_burn != self.burn:
                self.log("燃燒地形：" + "、".join(f"({r + 1},{c + 1})" for r, c in sorted(new_burn))
                         + "（可以消、可以經過，但扣血；整個轉珠最多經過 "
                         + str(self.params()["burn_max"]) + " 次）")
                self.burn = new_burn
            if self._scan_zone:
                self.zone = set(self._scan_zone)
            s0, e0 = self._scan_startend
            if s0 is not None or e0 is not None:
                pos = lambda x: f"第 {x[0] + 1} 列第 {x[1] + 1} 欄"
                self.log("起結盾：" + "、".join(([f"起點 {pos(s0)}"] if s0 else [])
                                               + ([f"終點 {pos(e0)}"] if e0 else [])))
                if s0 is not None:
                    self.start = s0
                if e0 is not None:
                    self.end = e0
        if locked is not None:
            if locked != self.locked and (locked or self.locked):
                self.log(f"偵測到 {len(locked)} 顆鎖定符石" if locked else "已無鎖定符石")
                if len(locked) >= 10 and self.v_no_repeat.get():
                    self.log("提示：鎖定珠多時，關閉「走過的格子不重複」並加大步數，可多消很多顆")
            self.locked = set(locked)
        self.refresh()

    def _marks_with(self, locked):
        m = self.markers()
        m["locked"] = sorted(locked)
        m["ice1"] = sorted(self._scan_ice1)
        m["atk"] = sorted(self._scan_atk)
        m["elec"] = sorted(self._scan_elec)
        m["weather"] = sorted(self._scan_weather)
        m["enh"] = sorted(self._scan_enh)
        m["banned"] = sorted(self._scan_banned)
        m["shatter"] = sorted(self._scan_shatter)
        m["scorch"] = sorted(self._scan_scorch)
        m["sealarr"] = sorted(self._scan_sealarr)
        m["wind"] = sorted(self._scan_wind)
        if self._scan_race:                  # 種族符石：跟著珠子移動，有偵測到就用這次辨識的位置，沒有就用手動標記
            m["race"] = sorted(self._scan_race)
        m["guard"] = sorted(self._scan_guard)   # 加護石會跟著珠子移動，只用這次辨識的位置（手動修改走 markers()）
        if self._scan_sticky:                # 黏附地形：有偵測到就用偵測結果，沒有就用手動標記
            m["sticky"] = sorted(self._scan_sticky)
        if self._scan_burn:                  # 燃燒地形：有偵測到就用偵測結果，沒有就用手動標記
            m["burn"] = sorted(self._scan_burn)
        m["num"] = self._scan_num
        m["skills"] = list(self._scan_skills)
        m["barrier"] = self._scan_barrier
        m["streamer"] = self._scan_streamer
        m["hole"] = sorted(self._scan_hole)
        m["noclear"] = sorted(self._scan_noclear.items())
        m["seal"] = sorted(self._scan_seal)
        m["miasma"] = sorted(self._scan_miasma)
        m["cardzone"] = sorted(self._scan_cardzone)
        m["cards"] = list(self._scan_cards)
        m["buoys"] = sorted(self._scan_buoys)
        if self._scan_zone:                  # 拼圖盾：畫面上的框線區域（優先於手動畫的區域）
            m["zone"] = sorted(self._scan_zone)
            m["zone_auto"] = True
        s0, e0 = self._scan_startend      # 起結盾：綠光當起點、紅光當終點（優先於手動標記）
        if s0 is not None:
            m["start"] = s0
        if e0 is not None:
            m["end"] = e0
        return m

    def _scan_and_pause(self, source, p, timeout):
        """辨識 → 計算 → 停在 ready。"""
        img, board = self._wait_stable(source, timeout=timeout)
        if img is None:  # 被停止
            self.post(self._set_state, "idle")
            return
        locked = set(self._scan_locked)
        if self._qmark:
            self.post(self.log, "?號珠盤面：按「啟動轉珠」會先移動一格讓盤面顯示，再自動計算並繼續轉完")
            self.post(self._set_board, img, board, None, locked)
            self.post(self._set_state, "ready")
            return
        if self._blood:
            self.post(self.log, "全版血域地型：隨便空轉")
            result = self._pass_result(board, self._marks_with(locked), p)
            self.post(self._set_board, img, board, result, locked)
            self.post(self._set_state, "ready")
            return
        unknown = int((board == 0).sum()) - sum(1 for r, c in self._scan_noclear if board[r][c] == 0)
        result = None
        if not self.board_usable(board, p["unknown_obstacle"]):
            self.post(self.log, f"有 {unknown} 格無法辨識（灰色），請手動修正")
        else:
            result = self._solve(board, p, self._marks_with(locked))
            extra = f"（{unknown} 格無法辨識，視為障礙）" if unknown else ""
            self.post(self.log, f"辨識完成：{result['combos']} combo{extra}")
        self.post(self._set_board, img, board, result, locked)
        self.post(self._set_state, "ready")

    def job_manual_scan(self, source, p):
        self._scan_and_pause(source, p, timeout=6)

    def job_manual_qmark(self, source, p):
        self._qmark_turn(source, p, self.img)
        self.post(self._after_drag)
        self.post(self._set_state, "waiting")
        if self.stop_evt.wait(p["wait_after"]):
            self.post(self._set_state, "idle")
            return
        self._scan_and_pause(source, p, timeout=None)

    def _qmark_turn(self, source, p, img0):
        """?號珠：按住 (3,3) 往右移到 (3,4) → 盤面顯示 → 立刻辨識 → 從手指所在的格子算出剩下的路徑 → 轉完放開。
        手指全程不放開。辨識要快，建議畫面來源用 QtScrcpy 視窗（adb 截圖很慢，會吃掉轉珠時間）。"""
        first, second = (2, 2), (2, 3)
        st0 = self._scan_streamer      # 揭開前看到的流光符號（位置揭開前後一樣）
        use_st = bool(st0 and st0["full"] and p.get("streamer_card") and not p.get("card")
                      and self.start is None and self.end is None)
        if use_st:   # 流光能量滿：揭開那一步就拿起流光符石（要從流光符石開始轉才有用）
            first = tuple(st0["cell"])
            second = (first[0], first[1] + 1) if first[1] < W - 1 else (first[0], first[1] - 1)
        if p["drag"] == "mouse":
            dev, scale = mouse.Holder(), 1.0
        else:
            dev = self._ensure_touch()
            scale = dev.width / img0.shape[1]
        a, b = path_to_points([first, second], self.geo, scale)
        last = a
        t0 = time.time()
        dev.down(*a)
        try:
            time.sleep(0.08)
            for i in range(1, 4):   # 移一格（分 3 小段，讓遊戲看到連續移動）
                last = (a[0] + (b[0] - a[0]) * i / 3, a[1] + (b[1] - a[1]) * i / 3)
                dev.move(*last)
                time.sleep(p["step_ms"] / 1000 / 3)
            time.sleep(0.15)   # 等盤面顯示
            n = 2 if source == "window" else 1
            imgs = []
            for i in range(n):
                imgs.append(grab(source))
                if i < n - 1:
                    time.sleep(0.05)
            img = imgs[-1]
            board, locked_m, under, ice1, atk, elec, weather, enh, banned, shatter, burn, sticky, guard = read_board_multi(imgs, self.geo)
            if burn.any():
                self._scan_burn = {(int(r), int(c)) for r, c in zip(*np.nonzero(burn))}
            self._scan_guard = {(int(r), int(c)) for r, c in zip(*np.nonzero(guard))}
            self._scan_race = {(int(r), int(c)) for r, c in zip(*np.nonzero(find_race(img, self.geo)))}
            self._scan_streamer = find_streamer(img, self.geo)
            self._scan_hole = find_holes(img, self.geo, board)
            if sticky.any():
                self._scan_sticky = {(int(r), int(c)) for r, c in zip(*np.nonzero(sticky))}
            self._scan_banned = {(int(r), int(c)) for r, c in zip(*np.nonzero(banned))}
            self._scan_shatter = {(int(r), int(c)) for r, c in zip(*np.nonzero(shatter))}
            self._scan_locked = {(int(r), int(c)) for r, c in zip(*np.nonzero(locked_m))}
            self._scan_ice1 = {(int(r), int(c)) for r, c in zip(*np.nonzero(ice1))}
            self._scan_atk = {(int(r), int(c)) for r, c in zip(*np.nonzero(atk))}
            self._scan_elec = {(int(r), int(c)) for r, c in zip(*np.nonzero(elec))}
            self._scan_weather = {(int(r), int(c)) for r, c in zip(*np.nonzero(weather))}
            self._scan_enh = {(int(r), int(c)) for r, c in zip(*np.nonzero(enh))}
            self._scan_under = under
            marks = self._marks_with(set(self._scan_locked))
            marks["start"] = second        # 手指現在在這一格
            if use_st:
                marks["streamer"] = dict(st0, cell=second)   # 手上拿著的就是流光符石
            q = dict(p, steps=max(1, p["steps"] - 1), card=None,
                     time_limit=max(0.0, p["time_limit"] - (time.time() - t0)) if p["time_limit"] else 0)
            res = self._solve(board, q, marks)
            path = res["path"]
            if path[0] != second:          # 保險：路徑一定要從手指所在的格子開始
                path = [second] + list(path)
            self.post(self._set_board, img, board, res, set(self._scan_locked))
            self.post(self.log, f"?號珠揭開後：{res['combos']} combo，剩下 {len(path) - 1} 步"
                                f"（揭開＋辨識＋計算 {time.time() - t0:.1f} 秒）")
            pts = path_to_points(path, self.geo, scale)
            for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
                k = 1 if (xa != xb and ya != yb) else 3
                for i in range(1, k + 1):
                    last = (xa + (xb - xa) * i / k, ya + (yb - ya) * i / k)
                    dev.move(*last)
                    time.sleep(p["step_ms"] / 1000 / k)
            time.sleep(0.08)
        finally:
            dev.up(*last)   # 一定要放開

    def job_manual_go(self, source, p, path, combos):
        self._drag(path, p)
        self.post(self._after_drag)
        self.post(self.log, f"已轉珠（預估 {combos} combo），等待下一回合…")
        self.post(self._set_state, "waiting")
        if self.stop_evt.wait(p["wait_after"]):   # 等消除動畫與敵人回合，可被停止打斷
            self.post(self._set_state, "idle")
            return
        self._scan_and_pause(source, p, timeout=None)   # 背景執行緒不能讀 Tk 變數，沿用 p

    def job_auto(self, source, p):
        if p["drag"] == "adb":
            self._ensure_touch()
        turn = 0
        while not self.stop_evt.is_set():
            # 關卡 script 這回合是空轉 / 拉隊長 / 拉隊長走整版、沒有技能要放 → 不用完整辨識（只看珠子顏色），快很多
            fast = False
            if self._script_runner is not None:
                # 轉珠後的等待（_watch）已經看到換場 → 先換場，再看新的一場這回合能不能快速辨識
                self._script_new_wave(self._script_runner)
                acts_, mv_, _ = self._script_runner.plan()
                # 要放技能的回合：放完會重新辨識盤面，放之前只要確認可以操作（快速辨識就夠）
                fast = (bool(acts_) and all(c[0] in ("skill", "card", "dragon") for c in acts_)) \
                    or (not acts_ and mv_[0] in ("wait", "pass", "pass_safe", "route", "pull", "pull_all"))
            img, board = self._wait_stable(source, fast=fast)
            if img is None:
                break
            if self._qmark and not (self._script_runner is not None
                                    and self._script_runner.waits_at(self._script_runner.wave)):   # ?號珠：先移動一格揭開盤面，再算、再轉完
                turn += 1
                self._qmark_turn(source, p, img)
                self.post(self._after_drag)
                self.stop_evt.wait(p["wait_after"])
                continue
            locked = set(self._scan_locked)
            runner = self._script_runner
            move = "max"
            p_turn = p
            if runner is not None:
                self._script_new_wave(runner)
                if self._fast_board and runner.turn == 0 and not p.get("script_quick", False) \
                        and not runner.waits_at(runner.wave):
                    # 每一場第 1 回合完整辨識一次（炸彈、爆風、瘴氣…不能碰的地形快速辨識看不到），之後同一場沿用
                    # 前一張截圖也是亮的戰鬥畫面就拿來當第二張（不用再拍一張，省約 0.85 秒）
                    pp = getattr(self, "_prev_probe", None)
                    # 只用剛剛（2 秒內）拍的、亮的戰鬥畫面、盤面顏色一樣的（不會拿到上一場敵人的畫面）
                    pp = pp if (pp is not None and pp is not img and pp.shape == img.shape
                                and time.time() - getattr(self, "_prev_probe_t", 0.0) < 2.5
                                and in_battle(pp, self.geo) and not self._is_switching(pp)
                                and (self._read_hue(pp) == np.asarray(board)).all()) else None
                    img, board = self._capture(source, first=img, second=pp)
                    self._fast_board = False
                    self.post(self._show_shot, img)
                rule_ = runner.plan()[2]
                got = self._script_turn(runner, board, p, img, source)
                if got is None:
                    break
                p_turn, move = got
                if self.stop_evt.is_set():
                    break
                if move[0] == "wait":   # x：敵人會自己死亡 → 不碰畫面，等過關（使用者 2026-12-22）
                    self._wait_enemy_die(source, runner)
                    continue
                if self._x_board and move not in ("skill_only", "recheck"):
                    # 等盤面時以為是 x 的場次（沒有辨識盤面），結果不是 → 重新等盤面，不能用這張轉珠
                    self._x_board = False
                    self._need_full = True
                    continue
                if move == "skill_only":
                    # 只寫技能的行：技能會打死怪、直接換場 → 不轉珠，看著畫面等換場（最多 15 秒）；
                    # 等不到（怪沒死）就照預設（用力轉），下一圈重新等盤面、完整辨識
                    self._need_full = True
                    self._expect_board = None
                    before_ = self._wave_seen
                    # 血條少一條也算等到（使用者 2026-12-18：R8-1:2、R9-1:2、R9-3 的技能是打掉一條血，不是整場，
                    # 原本每次都等滿 15 秒）。要連續 2 張戰鬥畫面都比回合開始少（攻擊特效會一下蓋住血條）
                    bars0 = getattr(runner, "last_bars", None) or 0
                    fewer, seen_ = 0, None
                    end_ = time.time() + 15
                    while not self.stop_evt.is_set() and time.time() < end_ and self._wave_seen == before_:
                        self._watch(source, 0.5)
                        pr_ = getattr(self, "_last_probe", None)
                        if bars0 >= 2 and pr_ is not None and pr_ is not seen_:
                            seen_ = pr_
                            nb_ = battle_wave.enemy_bars(pr_) if in_battle(pr_, self.geo) and not self._is_switching(pr_) else 0
                            fewer = fewer + 1 if 0 < nb_ < bars0 else 0
                            if fewer >= 2:
                                self.post(self.log, f"script：放完技能，敵人血條 {bars0} → {nb_} 條，接著做下一條血")
                                break
                    if self._wave_seen == before_ and fewer < 2 and not self.stop_evt.is_set():
                        self.post(self.log, "script：放完技能 15 秒沒有換場（怪沒死？），這回合照預設用力轉")
                    continue
                if move == "recheck":   # 放完技能：重新等盤面穩定、重新辨識（同一回合，技能不會再放）
                    # 技能可能改變盤面（轉珠、變特殊符石…）：不能用快速辨識（只看顏色、和上次一樣一張就轉），
                    # 一律完整辨識、連續兩次一樣才轉（使用者 2026-12-16）
                    self._need_full = True
                    self._expect_board = None
                    continue
                if self._blood:
                    # 血域：script 有寫轉珠指令就照做（使用者 2026-12-12）；沒寫的回合隨便空轉。完整辨識看不懂血域，不做
                    rule_ = runner.plan()[2] or rule_
                    if rule_ is None or not any(c[0] in stage_script.MOVE_KINDS for c in rule_.commands):
                        move = ("blood",)
                    elif move[0] not in ("pass", "pass_safe"):
                        self._blood_scan(img, board)
                elif self._fast_board and move[0] not in ("pass", "pass_safe", "route", "pull", "pull_all"):
                    # 快速辨識只有顏色；這回合要求解（換場後規則變了）→ 補一次完整辨識
                    img, board = self._capture(source, first=img)
                    self.post(self._show_shot, img)
            marks = self._marks_with(locked)
            if self._blood and (runner is None or move[0] == "blood"):
                self.post(self.log, "全版血域地型：隨便空轉")
                result = self._pass_result(board, marks, p)
            elif runner is not None:
                result = self._script_move(board, p_turn, marks, move)
                if result is None:   # 「不消珠」做不到
                    self.post(self.log, "script：「不消珠」找不到不會消到珠的交換，自動模式停止，請手動處理")
                    break
            else:
                result = self._solve(board, p_turn, marks)
            self.post(self._set_board, img, board, result, locked)
            if self.stop_evt.is_set():
                break
            self._save_turn(img, board, runner)
            turn += 1
            if runner is not None:
                runner.next_turn()
            self.post(self.log, f"第 {turn} 回合：{result['combos']} combo，"
                                f"{len(result['path']) - 1} 步")
            self._expect_board = None
            if len(result["path"]) > 1:
                self._drag(result["path"], p, img)
                self.post(self._after_drag)
            if result.get("pass_move"):
                # 空轉：不用等消除動畫。等 1 秒確認那兩格有對調（遊戲有接受）；沒變 = 遊戲還不能轉珠（敵人攻擊中…），這回合不算、再轉。
                # 連續 3 次沒生效 → 之後等設定的「轉珠後等待」再確認（不要一直狂轉）
                self._watch(source, 1.0 if self._pass_ignored < 3 else p["wait_after"])
                ok_ = self._pass_took_effect(board, result["path"], source)
                if ok_ is False:
                    self._pass_ignored += 1
                    turn -= 1
                    if runner is not None:
                        runner.turn -= 1
                        runner.bar_turn -= 1
                    self.post(self.log, f"空轉沒有生效（遊戲還不能轉珠），這回合不算，等一下再轉（第 {self._pass_ignored} 次）")
                    self.stop_evt.wait(0.5)
                    continue
                if ok_ is True:
                    self._pass_ignored = 0
                    continue
            self._pass_ignored = 0
            self._watch(source, p["wait_after"])
        self.post(self.log, "自動模式已停止")
        self.post(self._set_state, "idle")

    def _wait_enemy_die(self, source, runner, secs=8.0):
        """script 的 x：敵人會自己死亡，不轉珠、不放技能，看著畫面等換場。看到換場、血條變少 / 變多、離開戰鬥 2 秒（過關結算、
        GAME OVER）或過了 secs 秒就回傳；job_auto 重新確認盤面、第幾場（漏拍的換場在 _script_turn 用血條數 / 金幣補救），
        還是這一場就再等。一直沒過關也不會轉珠，每 30 秒寫一次 log。"""
        self._expect_board = None
        before = self._wave_seen
        bars0 = getattr(runner, "last_bars", None) or 0
        if self._wait_since is None or self._wait_since[0] != runner.wave:
            self._wait_since = [runner.wave, time.time(), time.time()]
        diff, seen, out = 0, None, None
        end = time.time() + secs
        while not self.stop_evt.is_set() and time.time() < end and self._wave_seen == before:
            self._watch(source, 0.3)
            now = time.time()
            if now - self._wait_since[2] >= 30:
                self._wait_since[2] = now
                self.post(self.log, f"script：第 {runner.wave} 場寫 x，已等 {now - self._wait_since[1]:.0f} 秒還沒過關，"
                                    "繼續等（不轉珠；要自己處理請按「停止」）")
            pr = getattr(self, "_last_probe", None)
            if pr is None or pr is seen:
                continue
            seen = pr
            if not in_battle(pr, self.geo):
                out = out or now
                if now - out >= 2:
                    return
                continue
            out = None
            n = battle_wave.enemy_bars(pr) if not self._is_switching(pr) else 0
            if n > 0:
                self._enemy_armed = True
            diff = diff + 1 if bars0 and n > 0 and n != bars0 else 0
            if diff >= 2:
                return

    def job_resolve(self, board, p, marks, seq):
        result = self._solve(board, p, marks)
        if seq == self.solve_seq:   # 計算期間又改了盤面就丟棄
            self.post(self._apply_result, result)

    def _apply_result(self, result):
        self.result = result
        self.refresh()
        self._set_state(self.state)

    # ------------------------------------------------------------ 按鈕
    def on_connect(self):
        self._save_settings()
        self.lbl_conn.configure(text="● 連線中…", fg="#d35400")
        self._set_state("busy")
        self.log("連線手機…")

        def job(source, drag):
            try:
                self.job_connect(source, drag)
            except Exception:
                self.post(lambda: self.lbl_conn.configure(text="● 連線失敗", fg="#c0392b"))
                raise
        self.run_bg(job, self.v_source.get(), self.drag_method())

    # ------------------------------------------------------------ 關卡 script
    def _update_script_label(self, pos=None):
        if not hasattr(self, "lbl_script"):
            return
        if not self.v_script_on.get():
            self.lbl_script.configure(text="")
            return
        try:
            sc = stage_script.parse(self._script_text)
            text = f"script：{sc.title or '（沒有名稱）'}，{len(sc.rules)} 條規則" if sc.rules else "script 是空的（按「編輯…」）"
        except stage_script.ScriptError as e:
            text = f"script 有錯：{e}"
        if pos:
            text += f"　目前 {pos}"
        self.lbl_script.configure(text=text)

    def on_edit_script(self):
        top = tk.Toplevel(self.root)
        top.title("關卡 script")
        top.transient(self.root)
        txt = tk.Text(top, width=46, height=16, font=("Microsoft JhengHei", 11), undo=True)
        txt.grid(row=0, column=0, columnspan=3, sticky="nsew", padx=6, pady=6)
        txt.insert("1.0", self._script_text)
        help_ = ("第一行可寫關卡名稱；之後每行「場次 指令,指令」（逗號可用 , ， 、）\n"
                 "場次：R1　R2~R5（範圍）　R6-1（第 6 場第 1 條血）　R2-2~R5（第 2 場第 2 條血到第 5 場）\n"
                 "　　　R3:2（第 3 場第 2 回合）　*（其他）\n"
                 "技能：卡1~卡6（點卡）　卡1技（單一技能）　卡1技1 / 卡1技2　卡3技:光心光心（放完再依序點珠）\n"
                 "　　　開龍刻能力 / 龍刻能力\n"
                 "　　　卡6技/翼神龍（好幾個技能時選這個名字）\n"
                 "轉珠：依1.6/2.6/3.6（照路徑，列.欄；拉卡6依1.6/2.6 = 從第 6 張卡拉下來再照路徑）　空轉（消到珠也沒關係）　不消珠（空轉而且不能消到珠）　1c（首消 1 combo）　用力轉（預設）\n"
                 "　　　拉隊長（隊長往下 1 格）　拉隊長走整版　拉隊長1c　拉隊長消除（首消隊長的角色珠）\n"
                 "等待：x（敵人會自己死亡，不轉珠、等過關；要單獨寫）　場次後面空白 = 正常轉珠\n"
                 "技能類每條規則只做一次；轉珠類每回合套用。# 後面是註解")
        ttk.Label(top, text=help_, foreground="#555", justify="left").grid(row=1, column=0, columnspan=3,
                                                                          sticky="w", padx=6)
        msg = ttk.Label(top, text="", foreground="#c00")
        msg.grid(row=2, column=0, columnspan=3, sticky="w", padx=6)

        def check():
            t = txt.get("1.0", "end").rstrip()
            try:
                sc = stage_script.parse(t)
            except stage_script.ScriptError as e:
                msg.configure(text=str(e), foreground="#c00")
                return None
            lines = [f"{r.text.split()[0]}：" + "、".join(stage_script.describe(c) for c in r.commands)
                     for r in sc.rules]
            msg.configure(text="OK　" + "　".join(lines), foreground="#080")
            return t

        sdir = os.path.join(HERE, "scripts")

        def open_file():
            from tkinter import filedialog
            os.makedirs(sdir, exist_ok=True)
            fn = filedialog.askopenfilename(parent=top, initialdir=sdir, title="開啟 script",
                                            filetypes=[("script", "*.txt"), ("全部", "*.*")])
            if not fn:
                return
            try:
                t = open(fn, encoding="utf-8-sig").read()
            except UnicodeDecodeError:
                t = open(fn, encoding="cp950").read()
            txt.delete("1.0", "end")
            txt.insert("1.0", t)
            check()

        def save_file():
            from tkinter import filedialog
            t = txt.get("1.0", "end").rstrip()
            os.makedirs(sdir, exist_ok=True)
            name = (t.splitlines() or ["script"])[0].strip()
            name = name if name and not re.match(r"^(R\d|\*)", name) else "script"
            fn = filedialog.asksaveasfilename(parent=top, initialdir=sdir, initialfile=re.sub(r'[\\/:*?"<>|]', "_", name) + ".txt",
                                              defaultextension=".txt", title="另存 script",
                                              filetypes=[("script", "*.txt"), ("全部", "*.*")])
            if fn:
                open(fn, "w", encoding="utf-8").write(t + "\n")
                msg.configure(text=f"已存到 {fn}", foreground="#080")

        def save():
            t = check()
            if t is None:
                return
            self._script_text = t
            self.v_script_on.set(True)
            self._save_settings()
            self._update_script_label()
            runner = self._script_runner
            if runner is not None:   # 執行中：馬上套用（場次 / 回合不變）
                runner.script = stage_script.parse(t)
                self.log("script 已更新，執行中的這一局馬上套用（目前 " + runner.position() + "）")
            top.destroy()

        bar = ttk.Frame(top)
        bar.grid(row=3, column=0, columnspan=3, pady=6)
        for text_, cmd_ in (("開啟檔案…", open_file), ("另存檔案…", save_file), ("檢查", check),
                            ("儲存並使用", save), ("取消", top.destroy)):
            ttk.Button(bar, text=text_, command=cmd_).pack(side="left", padx=4)
        top.columnconfigure(0, weight=1)
        top.rowconfigure(0, weight=1)

    def _note_banner(self, probe):
        """換場中看一張（見 _note_banner_inner）；判斷出新的一場就馬上更新介面上的「目前」並寫 log（不用等到下一回合）。"""
        before = self._wave_seen
        self._note_banner_inner(probe)
        seen = self._wave_seen
        if seen is not None and seen != before and isinstance(seen[0], int):
            tot = seen[1] or (self._script_runner.total if self._script_runner else None)
            self.post(self.log, f"script：換場中 → 第 {seen[0]} 場" + (f"（共 {tot} 場）" if tot else "") + f"　{seen[2]}")
            self.post(self._update_script_label, f"R{seen[0]}（換場中）")

    def _note_banner_inner(self, probe):
        """換場中（盤面變暗或沒有血條）看一張：決定是第幾場（存在 self._wave_seen = (場次, 總場數, 說明)）。
        - 讀到「Battle NN/MM」/「WAVE N/M」橫幅：以橫幅為準；數字不認得 → 上一場 + 1（同一次換場已經猜過就用猜的）並學
        - 「WARNING」（Boss 場）：總場數（看過「N/M」的話），否則同上
        - 沒有橫幅：敵人血條連續 2 張都看不到（敵人不見了 = 這一場打完）→ 上一場 + 1。這一場要轉過珠、看過敵人；
          一次換場連過好幾場時，敵人連續 2 張重新出現又不見 → 再 + 1。
          （2026-12-12 實機：橫幅一閃就過、約每秒看一張常常拍不到；以前的「變暗 3.5 秒就算下一場」會把 36 combo 的長動畫當成換場）"""
        runner = self._script_runner
        seen = self._wave_seen
        last = seen[0] if seen and isinstance(seen[0], int) else (runner.wave or 0)
        guessed = bool(seen and seen[2].startswith("敵人"))
        n = battle_wave.enemy_bars(probe)
        if n == 0 and not battle_wave.bar_row_clear(probe):
            pass   # 血條那一列被攻擊特效 / 傷害數字蓋住：看不出敵人在不在，不算（2026-12-17 實機誤判換場）
        elif n == 0:
            self._zero_run, self._enemy_run = self._zero_run + 1, 0
        else:
            self._zero_run, self._enemy_run = 0, self._enemy_run + 1
            # 寫 x 的場次敵人很快就自己死掉，可能只拍到一張 → 看到一張就算
            if self._enemy_run >= (1 if runner.waits_at(last) else 2):
                self._enemy_armed = True
        bn = battle_wave.read_banner(probe)
        if bn is None and battle_wave.read_warning(probe):
            bn = ("boss", None)
        if bn is None:
            # 這一場要轉過珠或放過技能（2026-12-16：只寫技能的行，技能直接打死怪就換場，一次都沒轉珠）
            acted = runner.turn > 0 or getattr(self, "_acted_wave", None) == runner.wave \
                or runner.waits_at(runner.wave)   # x：敵人自己死亡，不用轉珠也會換場
            if self._zero_run >= 2 and self._enemy_armed and acted \
                    and not (runner.total and last >= runner.total):   # 最後一場打完（過關）不再往下數
                self._enemy_armed = False
                self._wave_seen = (last + 1, runner.total, "敵人不見了（換場），當作下一場")
            return
        cur, tot = bn
        new_banner = time.time() - self._banner_t > 3.0   # 同一個橫幅只出現約 1 秒；隔 3 秒以上又看到 = 新的一場
        enemy_was, self._banner_t = self._enemy_armed, time.time()
        self._enemy_armed = False   # 這次換場已經有橫幅：敵人要重新出現（再一次換場）才再用「敵人不見了」
        if tot:
            runner.total = tot
        if cur == "boss":
            cur = runner.total or (last if guessed else last + 1)
            if seen and seen[0] == cur and not guessed:
                return
            self._wave_seen = (cur, runner.total, "「WARNING」= 最後一場" if runner.total else "「WARNING」，上一場 + 1")
            return
        if cur is None:
            if seen and isinstance(seen[0], int) and seen[2] and seen[2].startswith("讀到") and not new_banner:
                return   # 同一個橫幅的下一張（數字還是不認得）：沿用
            # 這一場還沒轉過珠（剛開始 / 重新開始）：橫幅就是這一場（例：「WAVE 1/6」）；這次換場已經猜過：用猜的；否則上一場 + 1
            fresh = runner.turn == 0 and getattr(self, "_acted_wave", None) != runner.wave \
                and not (enemy_was and runner.waits_at(runner.wave))   # x 的場次不會轉珠：看過敵人就算打過
            cur = last if ((seen is None and fresh) or guessed) else last + 1
            n = battle_wave.learn(probe, cur, tot)
            self._wave_seen = (cur, tot, f"讀到橫幅但數字還不認得，當作第 {cur} 場（學了 {n} 個數字）")
            return
        if seen and seen[0] == cur and seen[2].startswith("讀到"):
            return
        self._wave_seen = (cur, tot, "讀到橫幅")

    def _script_restart(self):
        """自動重複刷關按了「確定」重新開始：script 從第 1 場重新來，技能重新做。"""
        runner = self._script_runner
        if runner is None:
            return
        runner.done.clear()
        runner.new_wave(1)
        self._wait_since = self._wait_logged = None
        self._wave_seen, self._dim_since = None, None
        self._zero_run = self._enemy_run = 0
        self._enemy_armed = False
        self._loot_prev = None
        self._gone_undo = self._turn_starts = None
        self._bars_seen = (None, 0)
        self.post(self.log, "script：重新開始這一關，從第 1 場開始")
        self.post(self._update_script_label, runner.position())

    def _save_turn(self, img, board, runner):
        """自動模式每回合轉珠前的畫面和讀到的盤面存到 samples/turns/（最多 150 張；使用者 2026-12-22：要能逐關檢查珠子判斷）。
        檔名：日期_時間_第幾場_盤面（5 列用 - 隔開，數字是盤面編碼）.jpg"""
        try:
            d = os.path.join(HERE, "samples", "turns")
            os.makedirs(d, exist_ok=True)
            files = sorted(f for f in os.listdir(d) if f.endswith(".jpg"))
            for f in files[:max(0, len(files) - 149)]:
                os.remove(os.path.join(d, f))
            pos = runner.position().replace(":", "t") if runner is not None else "auto"
            rows = "-".join("".join("0123456789ab"[int(v)] for v in row) for row in np.asarray(board))
            ok_, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok_:
                with open(os.path.join(d, f"{time.strftime('%m%d_%H%M%S')}_{pos}_{rows}.jpg"), "wb") as fh:
                    fh.write(buf.tobytes())
        except Exception:
            pass

    def _save_transition(self, probe):
        """script 模式換場中的畫面存到 samples/wave_live/（每秒最多 1 張、最多 400 張；換場判斷出錯時查）。"""
        now = time.time()
        if now - getattr(self, "_trans_saved", 0) < 1.0:
            return
        self._trans_saved = now
        try:
            d = os.path.join(HERE, "samples", "wave_live")
            os.makedirs(d, exist_ok=True)
            files = sorted(os.listdir(d))
            for f in files[:max(0, len(files) - 399)]:
                os.remove(os.path.join(d, f))
            small = cv2.resize(probe, (probe.shape[1] // 2, probe.shape[0] // 2), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(d, time.strftime("%m%d_%H%M%S.jpg")), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        except Exception:
            pass

    def _script_new_wave(self, runner):
        """等待中看到的換場（_note_banner 決定的場次）→ 更新目前第幾場。"""
        seen, self._wave_seen = self._wave_seen, None
        self._dim_since = None
        self._zero_run = self._enemy_run = 0
        if seen is None:
            return
        cur, tot, why = seen
        self._loot_prev = None     # 換場了：金幣比對重新開始
        if cur == 1 and runner.wave != 1:
            runner.done.clear()   # 新的一輪（重複刷關）：技能重新做
        if cur != runner.wave:
            ts = getattr(self, "_turn_starts", None)
            if why.startswith("敵人") and ts and ts[0] == runner.wave:
                # 「敵人不見了」是猜的：下一回合開始如果只是同一場少了幾隻敵人（血條還在原本的位置）→ 還原
                self._gone_undo = dict(wave=runner.wave, bar=runner.bar, turn=runner.turn, bar_turn=runner.bar_turn,
                                       bars_total=runner.bars_total, bar_known=runner.bar_known,
                                       last_bars=getattr(runner, "last_bars", None), starts=ts[2], to=cur)
            else:
                self._gone_undo = None
            runner.new_wave(cur)
        elif runner.turn > 0 and "橫幅" in why:
            # 已經在這一場轉過珠，又看到這一場的橫幅 → 之前提早換場了（例如金幣判斷誤判），這一場從頭算
            self._bars_seen = (None, 0)
            runner.new_wave(cur)
        self.post(self.log, f"script：第 {cur} 場" + (f"（共 {tot} 場）" if tot else "") + f"　{why}")
        self.post(self._update_script_label, runner.position())

    def _script_turn(self, runner, board, p, img, source):
        """依 script 決定這回合：先做技能類指令，再回傳 (p, 轉珠方式)。回傳 None = 要停止自動模式。"""
        n_bars = battle_wave.enemy_bars(img)
        want = runner.bars_in_script(runner.wave)
        if want >= 2 and runner.bars_total is None:
            # 這一場第一次數血條，比 script 寫的少：可能被特效蓋住 → 再拍最多 2 張確認（總條數錯了就不會換到 R6-2）
            self._save_transition(img)
            for _ in range(2):
                if self.stop_evt.is_set() or n_bars >= want:
                    break
                try:
                    pr = self._probe(source)
                except Exception:
                    continue
                if in_battle(pr, self.geo):
                    n_bars = max(n_bars, battle_wave.enemy_bars(pr))
            got = max(n_bars, self._bars_seen[1] if self._bars_seen[0] == runner.wave else 0)
            if got < want:
                self.post(self.log, f"script：第 {runner.wave} 場寫到第 {want} 條血，但目前只看到 {got} 條（之後看到更多條會更正）")
        if n_bars > 0:
            self._enemy_armed = True
        self._zero_run = self._enemy_run = 0
        starts = battle_wave.bar_starts(img) if n_bars > 0 else []
        undo, self._gone_undo = getattr(self, "_gone_undo", None), None
        if undo and runner.wave == undo["to"] and runner.turn == 0 and battle_wave.partial_kill(undo["starts"], starts):
            # 2026-12-17 實機第 5 場兩隻敵人只死一隻，攻擊特效蓋住剩下那隻的血條 → 被當成換場，script 從此差一場、GAME OVER
            for k in ("wave", "bar", "turn", "bar_turn", "bars_total", "bar_known", "last_bars"):
                setattr(runner, k, undo[k])
            self._wave_seen = None
            self.post(self.log, f"script：敵人只少了幾隻（血條 {len(undo['starts'])} → {len(starts)} 條、位置沒變），"
                                f"還是第 {runner.wave} 場（剛剛「敵人不見了」是誤判）")
            self.post(self._update_script_label, runner.position())
        prev_ts = getattr(self, "_turn_starts", None)
        few = bool(prev_ts and prev_ts[0] == runner.wave and battle_wave.partial_kill(prev_ts[2], starts))
        self._turn_starts = (runner.wave, runner.turn, starts)
        sb = runner.set_bars(n_bars, self._bars_seen[1] if self._bars_seen[0] == runner.wave else 0)
        if sb == "wave":
            self._wave_seen = None
            self.post(self.log, f"script：敵人血條變多（{n_bars} 條）→ 換場沒抓到，現在是第 {runner.wave} 場")
            self.post(self._update_script_label, runner.position())
        elif sb:
            self.post(self.log, f"script：第 {runner.wave} 場換到第 {runner.bar} 條血（畫面上剩 {n_bars} 條，一開始 {runner.bars_total} 條）")
        # 血條 ≥660 px = 一隻敵人滿血（滿血的長度每隻不一樣 676~692；好幾隻時每條 ≤450）：2026-12-18 實機第 6 → 7 場
        # 換場沒拍到，上一場的敵人滿血 692、新的一隻約 680，「沒有變短」差幾 px 不成立 → 停在 R6、沒有規則、GAME OVER。
        # full_bar：滿血的血條被白光擋住一段也算（2026-12-18 實機第 7 場的龍：魔法陣光柱穿過血條，最長一段只剩 224，又沒換場）
        # 換場沒抓到的補救 2：左上角金幣 / 寶箱數變了（上一回合有敵人被打倒）、場次沒變、
        # 而且敵人血條沒有比上一回合短（同一場多隻敵人只死一隻時，活著的會被打短）→ 下一場。
        # 2026-12-12 實機：第 4 → 5 場（1 條 → 1 條）換場一張都沒拍到，第 6 場 Boss 被當第 5 場、沒開龍刻 → GAME OVER。
        loot, blen = battle_wave.loot_mask(img), battle_wave.bottom_bar_len(img)
        # 金幣數字要穩定（和前一張截圖一樣）才用：換場後畫面還在變亮、金幣還在跳動時不算
        # （2026-12-12 實機：換場後馬上轉珠，第 3、4 場各誤判一次提早換場，靠橫幅改回來）
        pp = getattr(self, "_prev_probe", None)
        settled = pp is not None and pp.shape == img.shape and pp is not img \
            and not battle_wave.loot_changed(battle_wave.loot_mask(pp), loot) \
            and in_battle(pp, self.geo) and not self._is_switching(pp)
        if not settled:
            loot = None
        prev = self._loot_prev
        if loot is not None and sb != "wave" and prev is not None and prev[1] == runner.wave \
                and (prev[2] < runner.turn and runner.turn > 0 or runner.waits_at(runner.wave)) and not (runner.total and runner.wave >= runner.total) \
                and battle_wave.loot_changed(prev[0], loot) and n_bars > 0 and (blen >= prev[3] - 10 or blen >= 660 or battle_wave.full_bar(img)) \
                and not few:   # 同一場好幾隻只死幾隻（剩下的血條位置沒變）：金幣也會變，不是換場
            runner.new_wave(runner.wave + 1)
            runner.set_bars(n_bars)
            self._wave_seen = None
            self._enemy_armed = True
            self.post(self.log, f"script：金幣 / 寶箱數變了（上一回合打倒敵人）、敵人血條是滿的 → 換場沒抓到，現在是第 {runner.wave} 場")
            self.post(self._update_script_label, runner.position())
        if loot is not None and (prev is None or prev[2] != runner.turn or prev[1] != runner.wave):
            self._loot_prev = (loot, runner.wave, runner.turn, blen)
        actions, move, rule = runner.plan()
        pos = runner.position()
        self.post(self._update_script_label, pos)
        key = (runner.wave, runner.bar, runner.turn) if move[0] == "wait" else None
        if rule is not None and (key is None or key != self._wait_logged):   # x 每 8 秒重新確認一次，同一場只寫一次 log
            self.post(self.log, f"script {pos}：第 {rule.line_no} 行「{rule.text}」→ "
                                + "、".join(stage_script.describe(c) for c in actions + [move]))
        self._wait_logged = key
        for cmd in actions:
            if self.stop_evt.is_set():
                return None
            if cmd[0] == "card":
                self._tap_card(cmd[1], img, source, p)
                self.stop_evt.wait(1.0)
            elif cmd[0] == "skill":
                if not self._cast_skill(cmd[1], cmd[2], source, p, img=img if cmd is actions[0] else None,
                                        pick=cmd[4] if len(cmd) > 4 else ""):
                    return None
                if len(cmd) > 3 and cmd[3] and not self._tap_runes(cmd[3], source, p, img):
                    return None
            elif cmd[0] == "dragon":
                if not self._open_dragon(source, p):
                    return None
        runner.actions_done(rule)
        if actions:
            self._acted_wave = runner.wave
            if rule is not None and not any(c[0] in stage_script.MOVE_KINDS for c in rule.commands):
                # 只寫技能、沒寫轉珠：技能會直接打死怪、換到下一場（使用者 2026-12-16）→ 不轉珠，等換場
                return p, "skill_only"
            return p, "recheck"   # 放了技能：盤面可能變了（例如重新掉落），重新辨識再轉
        if move[0] == "first":
            p = dict(p, first_combos=move[1])
        return p, move

    def _blank_result(self, board, p, marks, path, after, t0):
        """自己決定路徑（空轉、拉隊長…）時，做一個和 _solve 一樣格式的結果（統計歸零，combo 另外算）。"""
        res = solve_full(board, steps=1, beam=50)
        for k, v in list(res.items()):
            if isinstance(v, bool):
                continue
            if isinstance(v, int):
                res[k] = 0
            elif isinstance(v, (set, dict)):
                res[k] = type(v)()
        res.update(path=list(path), after=after, valid=True, pass_move=False)
        res["secs"] = time.time() - t0
        res["max_steps"] = len(path) - 1
        res["drag_secs"] = ((len(path) - 1) * p["step_ms"] + DRAG_OVERHEAD_MS) / 1000
        res["params"] = dict(p, card=None)
        res["markers"] = marks
        return res

    _pass_ignored = 0
    _wait_since = None     # script 的 x：[第幾場, 開始等的時間, 上次寫 log 的時間]
    _wait_logged = None
    _x_board = False       # 這次的盤面是 x 的場次拿的（沒有確認穩定，不能拿來轉珠）
    _banner_t = 0.0        # 上次看到「Battle / WAVE N/M」橫幅的時間
    _loot_prev = None
    _expect_board = None

    def _watch(self, source, secs):
        """轉珠後的等待。關卡 script 模式不能閉眼睡：一直截圖，看到換場（變暗 / 沒血條）就讀橫幅、存換場畫面。
        2026-12-12 實機：空轉後確認不了有沒有轉到 → 睡 4 秒，第 3 → 4、4 → 5 場換場整個在睡覺時過去，一張都沒拍到。"""
        if self._script_runner is None or self.geo is None:
            self.stop_evt.wait(secs)
            return
        end = time.time() + secs
        while not self.stop_evt.is_set() and time.time() < end:
            try:
                probe = self._probe(source)
            except Exception:
                self.stop_evt.wait(0.3)
                continue
            self._prev_probe, self._last_probe = getattr(self, "_last_probe", None), probe
            self._prev_probe_t, self._last_probe_t = getattr(self, "_last_probe_t", 0.0), time.time()
            if not in_battle(probe, self.geo) or self._is_switching(probe):
                if self._dim_since is None:
                    self._dim_since = time.time()
                self._note_banner(probe)
                self._save_transition(probe)
            self.stop_evt.wait(0.1)

    def _pass_took_effect(self, board, path, source):
        """空轉轉完：交換的兩格（不同色）有對調 → True；兩格都還是原本的顏色 → False（遊戲沒接受）；
        看不出來（同色交換、動畫中、讀不到）→ None。"""
        if len(path) != 2:
            return None
        (a, b_), (c, d) = path
        before = np.asarray(board)
        if before[a, b_] == before[c, d]:
            return None
        try:
            img = grab(source)
            self._maybe_show(img)
            hb = self._read_hue(img)
        except Exception:
            return None
        if hb[a, b_] == before[c, d] and hb[c, d] == before[a, b_]:
            exp = before.copy()
            exp[a, b_], exp[c, d] = before[c, d], before[a, b_]
            if (hb == exp).all():
                self._expect_board = exp   # 下一回合一開始只要盤面還是這樣就直接轉
            return True
        if hb[a, b_] == before[a, b_] and hb[c, d] == before[c, d]:
            return False
        return None

    def _pass_result(self, board, marks, p, safe=False):
        """空轉：交換兩顆相鄰的珠子讓回合過去。回傳和 _solve 一樣格式的結果。
        使用者 2026-12-16：「空轉」消到珠也沒關係（還是先挑不會消的：轉完看得出有沒有轉到，比較快）；
        safe=True（「不消珠」）：一定不能消到珠，找不到回傳 None。"""
        t0 = time.time()
        blocked = self._blocked_cells(marks)
        holes = marks.get("hole", ())
        path = pass_move(board, blocked, holes, visible=True, allow_clear=not safe)
        after = np.array(board).copy()
        if path is None and safe:
            return None
        if path is None:
            self.post(self.log, "空轉：找不到不會消除的交換，改成一般的移動一格")
            res = self._blank_result(board, p, marks, [(0, 0)], after, t0)
            res = ensure_move(dict(res, combos=0), sorted(blocked), no_end=holes)
            return res
        (a, b), (c, d) = path
        after[a, b], after[c, d] = after[c, d], after[a, b]
        clears = self._first_wave_combos(after) > 0 or not (np.asarray(board)[[a, c], [b, d]] > 0).all()
        self.post(self.log, f"{'不消珠' if safe else '空轉'}：交換 ({a + 1},{b + 1}) 和 ({c + 1},{d + 1})，"
                  + ("可能會消到珠" if clears else "不消除"))
        return dict(self._blank_result(board, p, marks, path, after, t0), pass_move=True)

    @staticmethod
    def _blocked_cells(marks):
        """轉珠不能走進去的格子：爆風 / 炸彈、瘴氣珠、黏附地形、電擊。"""
        return (set(map(tuple, marks.get("wind", ()))) | set(map(tuple, marks.get("miasma", ())))
                | set(map(tuple, marks.get("sticky", ()))) | set(map(tuple, marks.get("elec", ()))))

    @staticmethod
    def _first_wave_combos(b):
        """盤面 b（轉完、還沒消除）首消幾 combo：三顆以上同色直 / 橫相連的格子，同色相鄰的連成一組。"""
        b = np.asarray(b)
        m = np.zeros(b.shape, bool)
        for r in range(H):
            for c in range(W - 2):
                if 1 <= b[r, c] <= 6 and b[r, c] == b[r, c + 1] == b[r, c + 2]:
                    m[r, c:c + 3] = True
        for r in range(H - 2):
            for c in range(W):
                if 1 <= b[r, c] <= 6 and b[r, c] == b[r + 1, c] == b[r + 2, c]:
                    m[r:r + 3, c] = True
        seen, n = set(), 0
        for r in range(H):
            for c in range(W):
                if m[r, c] and (r, c) not in seen:
                    n += 1
                    stack = [(r, c)]
                    seen.add((r, c))
                    while stack:
                        y, x = stack.pop()
                        for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                            if 0 <= yy < H and 0 <= xx < W and m[yy, xx] and (yy, xx) not in seen \
                                    and b[yy, xx] == b[y, x]:
                                seen.add((yy, xx))
                                stack.append((yy, xx))
        return n

    def _pull_result(self, board, marks, p, kind, color):
        """拉隊長：從第 1 張角色卡往下拉 1 格就放開；拉隊長走整版：拉下來之後蛇行走過整個盤面（30 格不重複）。"""
        t0 = time.time()
        path = [(-1, 0), (0, 0)]
        if kind == "pull_all":
            for r in range(H):
                cols = range(W) if r % 2 == 0 else range(W - 1, -1, -1)
                path += [(r, c) for c in cols if (r, c) != (0, 0)]
            bad = sorted(set(path[1:]) & self._blocked_cells(marks))
            if bad:
                self.post(self.log, "拉隊長走整版：路徑會經過不能走的格子 " + "、".join(f"({r + 1},{c + 1})" for r, c in bad)
                          + "，照樣轉（遊戲可能會中斷這次轉珠）")
        elif (0, 0) in self._blocked_cells(marks):
            self.post(self.log, "拉隊長：第 1 列第 1 格不能走（禁止 / 瘴氣 / 黏附…），照樣轉")
        after = np.array(board).copy()
        after[0, 0] = color or after[0, 0]
        for (a, b), (c, d) in zip(path[1:], path[2:]):
            after[a, b], after[c, d] = after[c, d], after[a, b]
        res = self._blank_result(board, p, marks, path, after, t0)
        res["combos"] = res["first_combos"] = self._first_wave_combos(after) if color else 0
        res["card_used"] = [0, color] if color else None
        self.post(self.log, ("拉隊長：從第 1 張角色卡往下拉 1 格" if kind == "pull" else
                             f"拉隊長走整版：從第 1 張角色卡拉下來，蛇行走過全部 30 格（{len(path) - 1} 步）")
                  + (f"，首消約 {res['combos']} combo" if color else "（隊長屬性讀不到，combo 不估）"))
        return res

    def _route_result(self, board, marks, p, cells):
        """script「依1.6/2.6/…轉珠」：照使用者寫的路徑轉（使用者 2026-12-16）。經過不能走的格子只寫 log、照樣轉。"""
        t0 = time.time()
        path = [tuple(x) for x in cells]
        card = path[0][1] if path[0][0] < 0 else None    # 拉卡N依…：從第 N 張角色卡拉下來（2026-12-17）
        cells_ = path[1:] if card is not None else path
        bad = sorted(set(cells_) & self._blocked_cells(marks))
        if bad:
            self.post(self.log, "script 路徑會經過不能走的格子 " + "、".join(f"({r + 1},{c + 1})" for r, c in bad)
                      + "，照樣轉（遊戲可能會中斷這次轉珠）")
        after = np.array(board).copy()
        color = 0
        if card is not None:
            cards = list(self._scan_cards or [])
            color = int(cards[card] or 0) if card < len(cards) else 0
            after[cells_[0]] = color   # 拿著的角色珠放進第一格（讀不到屬性就當未知）
        for (a, b), (c, d) in zip(cells_, cells_[1:]):
            after[a, b], after[c, d] = after[c, d], after[a, b]
        res = self._blank_result(board, p, marks, path, after, t0)
        res["combos"] = res["first_combos"] = self._first_wave_combos(after)
        if card is not None:
            res["card_used"] = [card, color] if color else None
        self.post(self.log, "script：照路徑轉珠 " + " → ".join(f"卡{c + 1}" if r < 0 else f"{r + 1}.{c + 1}" for r, c in path)
                  + f"（{len(path) - 1} 步，首消約 {res['combos']} combo）")
        return res

    def _script_move(self, board, p, marks, move):
        """script 的轉珠指令 → 結果（和 _solve 一樣的格式）。"""
        kind = move[0]
        if kind == "pass":
            return self._pass_result(board, marks, p)
        if kind == "pass_safe":
            return self._pass_result(board, marks, p, safe=True)
        if kind == "route":
            return self._route_result(board, marks, p, move[1])
        if kind in ("max", "first"):
            return self._solve(board, p, marks)
        color = int((list(self._scan_cards) or [0])[0] or 0)   # 隊長（第 1 張卡）屬性 = 拿起來的角色珠顏色
        if kind in ("pull", "pull_all"):
            return self._pull_result(board, marks, p, kind, color)
        if not color:
            self.post(self.log, "script：讀不到隊長（第 1 張卡）的屬性，這回合不從隊長起手，"
                      + ("改成首消 {} combo".format(move[1]) if kind == "pull_first" else "改成用力轉"))
            return self._solve(board, dict(p, first_combos=move[1]) if kind == "pull_first" else p, marks)
        pc = dict(p, card=[0, color])
        if kind == "pull_first":
            pc["first_combos"] = move[1]
        else:
            pc["card_clear"] = True
        res = self._solve(board, pc, marks)
        if not res["path"] or tuple(res["path"][0]) != (-1, 0):
            self.post(self.log, "script：這回合沒辦法從隊長起手（卡片下面那格不能走？），用一般起點")
        elif kind == "pull_clear":
            self.post(self.log, "拉隊長消除：隊長的角色珠" + ("首消有消掉" if res.get("must_first") else "首消沒消掉（做不到）"))
        return res

    def _tap(self, point, img, source, p):
        screens.tap((int(point[0]), int(point[1])), img, source, p["drag"],
                    self.touch if p["drag"] == "adb" else None)

    def _wait_window(self, source, want_open, timeout=3.0):
        """等技能視窗出現（want_open=True）或關掉。回傳 (截圖, 視窗資訊或 None)。"""
        t0 = time.time()
        while True:
            img = grab(source)
            win = skills.find_window(img)
            if (win is not None) == want_open or time.time() - t0 > timeout or self.stop_evt.is_set():
                return img, win
            time.sleep(0.3)

    def _cast_skill(self, col, k, source, p, img=None, pick=""):
        """點第 col（0~5）張角色卡 → 技能視窗（k = 1 / 2 選技能，0 = 只有一個技能）→ 確定。
        pick：有好幾個技能可以選時要選的技能名字（卡6技/翼神龍）。
        成功回傳 True；視窗沒出現、技能數不對、還不能放（按確定後視窗還在）回傳 False 並寫 log。"""
        name = f"卡{col + 1}技{k or ''}" + (f"/{pick}" if pick else "")
        if img is None:
            img = grab(source)   # 這回合第一個動作直接用回合開始的截圖（省一張 0.85 秒）
        if skills.find_window(img) is not None:   # 上一次沒關掉的視窗
            self._tap(skills.find_window(img)["cancel"], img, source, p)
            self.stop_evt.wait(0.8)
            img = grab(source)
        self._tap_card(col, img, source, p)
        img, win = self._wait_window(source, True)
        if win is None:
            self.post(self.log, f"script：點了第 {col + 1} 張角色卡，但沒有出現技能視窗，自動模式停止")
            return False
        # 視窗剛跳出來還在動畫中，第二個技能框可能還沒畫好（2026-12-12 實機：卡2 兩個技能被當成一個）
        # → 連續兩次看到一樣的技能數才算（最多約 3 秒）
        # 指令要第 1 / 2 個技能、而且已經看到兩個技能框 → 不用再等（第二個框畫好了就不會再變成一個）
        prev = win["two"]
        for _ in range(0 if (k and win["two"]) else 6):
            self.stop_evt.wait(0.5)
            img2, win2 = self._wait_window(source, True, 1.0)
            if win2 is None:
                continue
            img, win = img2, win2
            if win["two"] == prev:
                break
            prev = win["two"]
        if (k and not win["two"]) or (not k and win["two"]):
            try:
                d = os.path.join(HERE, "samples", "skill")
                os.makedirs(d, exist_ok=True)
                cv2.imwrite(os.path.join(d, time.strftime(f"mismatch_card{col + 1}_%m%d_%H%M%S.png")), img)
            except Exception:
                pass
        if k == 1 and not win["two"]:
            # 只有一個技能、寫了技1 → 就是那個技能（2026-12-17 使用者寫「卡6技1/翼神龍」，卡 6 只有一個技能）
            self.post(self.log, f"script：「{name}」：第 {col + 1} 張卡只有一個技能，技1 就放這個")
            k = 0
        if k and not win["two"]:
            self.post(self.log, f"script：「{name}」：第 {col + 1} 張卡只有一個技能，按取消，自動模式停止（要寫「卡{col + 1}技」）")
            self._tap(win["cancel"], img, source, p)
            return False
        if not k and win["two"]:
            self.post(self.log, f"script：「{name}」：第 {col + 1} 張卡有兩個技能，要寫「卡{col + 1}技1」或「卡{col + 1}技2」，按取消，自動模式停止")
            self._tap(win["cancel"], img, source, p)
            return False
        if k:
            for _ in range(3):
                if skills.selected(img, win) == k:
                    break
                self._tap(skills.panel_point(win, k), img, source, p)
                self.stop_evt.wait(0.6)
                img, win2 = self._wait_window(source, True, 1.5)
                win = win2 or win
            if skills.selected(img, win) != k:
                self.post(self.log, f"script：「{name}」選不到第 {k} 個技能，按取消，自動模式停止")
                self._tap(win["cancel"], img, source, p)
                return False
        self._tap(win["confirm"], img, source, p)
        img, win = self._wait_window(source, False, 2.5)
        if win is not None and pick:
            # 要選技能名字：按確定之後跳出來的選擇畫面可能也有確定 / 取消 → 不按取消，交給手動選
            win = None
        if win is not None:
            self.post(self.log, f"script：「{name}」按了確定但視窗還在（技能還不能放？），按取消，自動模式停止")
            self._tap(win["cancel"], img, source, p)
            return False
        if pick and not self._wait_manual_choice(source, pick, name, p=p):
            return False
        self.post(self.log, f"script：已放「{name}」")
        self.stop_evt.wait(1.0)   # 技能動畫（之後還會等盤面連續兩張一樣才轉，原本 2 秒）
        return True

    @staticmethod
    def _diff(a, b):
        if a is None or b is None or a.shape != b.shape:
            return 255.0
        sa = cv2.resize(a, (108, 234), interpolation=cv2.INTER_AREA).astype(np.int16)
        sb = cv2.resize(b, (108, 234), interpolation=cv2.INTER_AREA).astype(np.int16)
        return float(np.abs(sa - sb).mean())

    def _wait_manual_choice(self, source, pick, name, appear=6.0, timeout=180.0, p=None):
        """卡6技/翼神龍：按確定之後才跳出「三選一」畫面（使用者 2026-12-16），這種畫面還沒有樣本、不會自動選
        → 截圖存 samples/skill/choose_*.png，請使用者在手機上手動選，選完（回到可以轉珠的戰鬥畫面）再繼續。
        - 確定後 appear 秒內畫面一直沒有變化（和按確定後的第一張差不多、可以轉珠）→ 當作沒有選擇畫面，直接繼續
        - 看到選擇畫面（畫面和第一張差很多，或不在戰鬥中 / 變暗）之後，要等到畫面和選擇畫面差很多、在戰鬥中、沒變暗、
          沒有技能視窗，而且連續兩張一樣才算選完；逾時（timeout 秒）就停止。"""
        stamp = time.strftime("%m%d_%H%M%S")
        d = os.path.join(HERE, "samples", "skill")
        saved = 0

        def save(im):
            nonlocal saved
            try:
                os.makedirs(d, exist_ok=True)
                cv2.imwrite(os.path.join(d, f"choose_card_{stamp}_{saved}.png"), im)
                saved += 1
            except Exception:
                pass

        t0 = time.time()
        base = grab(source)
        save(base)
        choice, last, last_save, asked = None, None, time.time(), False
        tries, pressed = 0, False      # 自動選：點左 / 右頭像的次數、已經按了確定
        while not self.stop_evt.is_set():
            now = time.time()
            if now - t0 > timeout:
                self.post(self.log, f"script：「{name}」等手動選「{pick}」等了 {int(timeout)} 秒，自動模式停止")
                return False
            img = grab(source)
            self._maybe_show(img)
            normal = in_battle(img, self.geo) and not self._is_switching(img) and skills.find_window(img) is None
            if choice is None:
                if not normal or self._diff(img, base) > 20 or skills.choice_state(img) is not None:
                    choice = img
                    save(img)
                    if skills.choice_pos(img, pick):
                        self.post(self.log, f"script：「{name}」出現選擇畫面，自動選「{pick}」"
                                            f"（截圖存在 samples/skill/choose_card_{stamp}_*.png）")
                    else:
                        self.post(self.log, f"script：「{name}」出現選擇畫面，這個名字還不會自動選 → 請在手機上手動選「{pick}」，"
                                            f"選完會自動繼續（截圖存在 samples/skill/choose_card_{stamp}_*.png）")
                    asked = True
                elif now - t0 > appear:
                    self.post(self.log, f"script：「{name}」按確定後 {appear:.0f} 秒沒有出現選擇畫面，當作已經放好，繼續")
                    return True
            else:
                if saved < 8 and now - last_save > 1.5:
                    save(img)
                    last_save = now
                # 認得的名字（skills.CHOICE_POS：上 翼神龍、左 天空龍、右 巨神兵，使用者 2026-12-16）：
                # 翼神龍 → 下面的名字是「太陽神之翼神龍」就按確定，不是就點上面的頭像再看；
                # 天空龍 / 巨神兵（沒有名字模板）→ 點它的頭像，名字變得不是翼神龍了就按確定。最多點 3 次，不行就請使用者手動選
                if not pressed and p is not None and skills.choice_pos(img, pick) and tries <= 3:
                    wing, btn = skills.find_choice(img, "翼神龍")   # btn 只有確定鈕亮（選了一個）才有
                    if skills.choice_state(img) is not None:       # 一開始什麼都沒選、確定鈕是灰的 → 先點頭像
                        is_wing = skills.choice_template(pick) == "wingdragon"
                        if btn is not None and ((wing >= skills.CHOICE_NAME_MIN) if is_wing else (tries > 0 and wing < 0.5)):
                            self._tap(btn, img, source, p)
                            pressed = True
                            self.post(self.log, f"script：「{name}」選擇畫面上選好「{pick}」，按確定")
                            self.stop_evt.wait(1.0)
                            continue
                        if tries == 3:
                            self.post(self.log, f"script：「{name}」點了 3 次還是看不出選到「{pick}」，請在手機上手動選")
                        else:
                            self._tap(skills.choice_pos(img, pick), img, source, p)
                            self.stop_evt.wait(1.0)
                        tries += 1
                        continue
                if normal and self._diff(img, choice) > 20 and last is not None and self._diff(img, last) < 4:
                    self.post(self.log, f"script：「{name}」" + ("已選好「" + pick + "」" if pressed else "已手動選好") + "，繼續")
                    save(img)
                    return True
            last = img if normal else None
            self.stop_evt.wait(0.5)
        return False

    @staticmethod
    def _picker_runes(img):
        """技能的選珠畫面（例：魔法之筒，2026-12-12 實機 samples/skill/picker0~1）：盤面變暗，上面五芒星擺 6 顆亮的屬性珠
        （水上、木左、火右、心中、暗左下、光右下）。找飽和 ≥90、亮度 ≥170 的大塊（@1080 寬 ≥5000 px、長寬比 0.6~1.6、
        在畫面 70% 高度以上——下面「以下為已點選的符石」那排小珠子在 76%），用色相分顏色。
        回傳 {顏色: (x, y)}（原圖座標）；不像選珠畫面（少於 4 種顏色或盤面沒變暗）回傳 {}。"""
        from board import _hue_color
        geo = load_or_locate(img)
        if not board_dimmed(img, geo):
            return {}
        sc = 1080 / img.shape[1]
        small = cv2.resize(img, (1080, round(img.shape[0] * sc))) if abs(sc - 1) > 1e-3 else img
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        m = ((hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 170)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        k, _, st, cen = cv2.connectedComponentsWithStats(m)
        out = {}
        for i in range(1, k):
            x, y, w, h, a = st[i]
            if a < 5000 or not (0.6 < w / h < 1.6) or w > 260 or cen[i][1] > 0.70 * small.shape[0]:
                continue
            col = _hue_color(hsv[y:y + h, x:x + w])
            if col and (col not in out or a > out[col][1]):
                out[col] = ((cen[i][0] / sc, cen[i][1] / sc), a)
        return {c: v[0] for c, v in out.items()} if len(out) >= 4 else {}

    def _tap_runes(self, colors, source, p, before):
        """技能放完要點珠子（例：卡3技:光心光心光心），依序每個顏色點一次。兩種技能：
        - 技能畫面上點對應顏色的珠子（魔法之筒：盤面變暗、五芒星 6 顆珠子，位置固定，同一顆可以點好幾次）→ `_picker_runes`。
        - 在盤面上點那色的珠子：盤面沒變暗、色相讀盤面 → 點一顆那色的珠子；點過的格子還是同色（沒被消掉）就不再點。
        兩種都看不出來就最多再等 5 秒。每點一次都重新截圖；點完 job_auto 會重新等盤面穩定、重新辨識。
        截圖存 samples/skill/runes_*.png（之後確認用）。"""
        from script import COLOR_NAMES
        stamp = time.strftime("%m%d_%H%M%S")
        d = os.path.join(HERE, "samples", "skill")
        tapped = {}
        done = []
        for i, color in enumerate(colors):
            name = COLOR_NAMES[color]
            t_end = time.time() + 5
            while True:
                img = grab(source)
                self._maybe_show(img)
                picks = self._picker_runes(img)
                geo = load_or_locate(img)
                board_ok = not picks and (not board_dimmed(img, geo) or is_blood_domain(img, geo))
                if picks or board_ok or time.time() > t_end or self.stop_evt.is_set():
                    break
                self.stop_evt.wait(0.5)
            try:
                os.makedirs(d, exist_ok=True)
                cv2.imwrite(os.path.join(d, f"runes_{stamp}_{i}.png"), img)
            except Exception:
                pass
            if picks:
                if color not in picks:
                    self.post(self.log, f"script：技能選珠畫面上找不到「{name}」（看到 "
                                        + "".join(COLOR_NAMES[c] for c in sorted(picks)) + "），自動模式停止；"
                                        f"截圖存在 samples/skill/runes_{stamp}_*.png")
                    return False
                pt = picks[color]
                self._tap(pt, img, source, p)
                done.append(f"{name}(技能畫面)")
            elif board_ok:
                b = read_board_blood(img, geo) if is_blood_domain(img, geo) else read_board_hue(img, geo)
                cand = [(r, c) for r in range(H) for c in range(W)
                        if b[r, c] == color and tapped.get((r, c)) != color]
                if not cand:
                    self.post(self.log, f"script：要在盤面點第 {i + 1} 顆「{name}」，但找不到（還沒點過的），自動模式停止；"
                                        f"截圖存在 samples/skill/runes_{stamp}_*.png")
                    return False
                r, c = cand[0]
                cell = geo["cell"]
                self._tap((geo.get("left", 0) + (c + 0.5) * cell, geo["top"] + (r + 0.5) * cell), img, source, p)
                tapped[(r, c)] = color
                done.append(f"{name}(盤面 {r + 1},{c + 1})")
            else:
                self.post(self.log, f"script：放完技能等不到選珠畫面（盤面一直變暗、也沒看到技能畫面的珠子），自動模式停止；"
                                    f"截圖存在 samples/skill/runes_{stamp}_*.png")
                return False
            self.stop_evt.wait(0.8)
        try:
            cv2.imwrite(os.path.join(d, f"runes_{stamp}_end.png"), grab(source))
        except Exception:
            pass
        self.post(self.log, "script：點了 " + "、".join(done) + "（之後重新辨識盤面）")
        self.stop_evt.wait(1.5)
        return True

    def _open_dragon(self, source, p):
        """開龍刻能力：點卡 6 上方的龍刻圖示（隊伍有白色數字〔盾牌 300000〕時在白字上方）。
        圖示因隊長而不同（紅色寶珠、灰色圈、金色牌、藍色 2…），但位置都在盤面上緣往上約 2.17 格、第 6 欄中間
        （1080×2340 → (1000, 845)，36 張實機截圖看過）。點了之後如果跳出確定 / 取消視窗就按確定。
        點之前 / 之後的截圖存到 samples/skill/dragon_*.png（之後確認效果用）。"""
        img = grab(source)
        stamp = time.strftime("%m%d_%H%M%S")
        d = os.path.join(HERE, "samples", "skill")
        try:
            os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, f"dragon_{stamp}_before.png"), img)
        except Exception:
            pass
        cell = self.geo["cell"]
        pt = (self.geo.get("left", 0) + 5.55 * cell, self.geo["top"] - 2.17 * cell)
        self._tap(pt, img, source, p)
        self.stop_evt.wait(1.2)
        img2, win = self._wait_window(source, True, 1.5)
        try:
            cv2.imwrite(os.path.join(d, f"dragon_{stamp}_after.png"), img2)
        except Exception:
            pass
        if win is not None:
            self._tap(win["confirm"], img2, source, p)
            img3, win = self._wait_window(source, False, 2.5)
            if win is not None:
                self.post(self.log, "script：開龍刻能力：按了確定但視窗還在（還不能開？），按取消，自動模式停止")
                self._tap(win["cancel"], img3, source, p)
                return False
            self.post(self.log, "script：已開龍刻能力（點圖示 → 確定）")
        else:
            self.post(self.log, f"script：已點龍刻圖示（{int(pt[0])},{int(pt[1])}），沒有跳出確認視窗；"
                                f"點之前 / 之後的截圖存在 samples/skill/dragon_{stamp}_*.png")
        self.stop_evt.wait(2.0)   # 動畫
        return True

    def _tap_card(self, col, img, source, p):
        """點第 col（0~5）張角色卡：卡片中心在盤面上緣往上 0.82 格。"""
        cell = self.geo["cell"]
        x = int(self.geo.get("left", 0) + (col + 0.5) * cell)
        y = int(self.geo["top"] - 0.82 * cell)
        screens.tap((x, y), img, source, p["drag"], self.touch if p["drag"] == "adb" else None)

    def on_start(self):
        self._allow_unknown = bool(self.v_unknown_obstacle.get())
        # 自動重複刷關只在自動模式使用
        p0 = self.params()
        self._repeat_cfg = ((bool(p0["repeat"]), int(p0["repeat_max"]), self.drag_method())
                            if self.v_mode.get() == "auto" and (p0["repeat"] or p0["arena"]) else None)
        # 鬥技場重複戰鬥：最多幾次（None = 沒開）
        self._arena_max = int(p0["arena_max"]) if self.v_mode.get() == "auto" and p0["arena"] else None
        self._arena_runs = 0
        self._arena_revive = bool(p0["arena_revive"])
        self._repeat_runs = 0
        self._potion_cfg = (bool(p0["potion"]), int(p0["potion_max"]))
        self._potions_used = 0
        self._save_settings()
        self.stop_evt.clear()
        p, source = self.params(), self.v_source.get()
        self._script_runner = None
        if self.v_mode.get() == "auto" and self.v_script_on.get():
            try:
                sc = stage_script.parse(self._script_text)
            except stage_script.ScriptError as e:
                self.log(f"關卡 script 有錯，沒有開始：{e}")
                return
            runner = stage_script.Runner(sc)
            try:
                start = max(1, int(self.v_script_start.get()))
            except (tk.TclError, ValueError):
                start = 1
            runner.new_wave(start)
            self._script_runner = runner
            self._wait_since = self._wait_logged = None
            self._wave_seen, self._dim_since = None, None
            self._zero_run = self._enemy_run = 0
            self._enemy_armed = False
            self._loot_prev = None
            self._bars_seen = (None, 0)
            self.log(f"關卡 script「{sc.title}」：從第 {start} 場第 1 回合開始（看到「Battle NN/MM」橫幅會自動更新場次）")
            self._update_script_label(runner.position())
        if self.v_mode.get() == "auto":
            self._set_state("auto")
            self.log("自動模式開始")
            self.run_bg(self.job_auto, source, p)
        else:
            self._set_state("busy")
            self.run_bg(self.job_manual_scan, source, p)

    def on_go(self):
        if self._qmark and self.state == "ready":   # ?號珠：揭開後再算
            self._allow_unknown = bool(self.v_unknown_obstacle.get())
            self._save_settings()
            self.stop_evt.clear()
            self._set_state("dragging")
            self.run_bg(self.job_manual_qmark, self.v_source.get(), self.params())
            return
        if not self.result or self.board is None or not self.board_usable(
                self.board, self.v_unknown_obstacle.get()):
            self.log("盤面還有無法辨識的格子，無法轉珠")
            return
        self._allow_unknown = bool(self.v_unknown_obstacle.get())
        self._save_settings()
        self.stop_evt.clear()
        self._set_state("dragging")
        self.run_bg(self.job_manual_go, self.v_source.get(), self.params(),
                    self.result["path"], self.result["combos"])

    def on_stop(self):
        self.stop_evt.set()
        if self.state == "ready":
            self._set_state("idle")
        else:
            self.log("停止中（等目前這一步完成）…")

    def on_resolve(self):
        self._resolve_after = None
        if self.board is None or self.state not in ("ready", "idle"):
            return
        if not self.board_usable(self.board, self.v_unknown_obstacle.get()):
            self.log("還有灰色（無法辨識）的格子，請先修正")
            self.result = None
            self.refresh()
            self._set_state(self.state)
            return
        self.solve_seq += 1
        self.result = None
        self.refresh()
        self.lbl_detail.configure(text="計算中…")
        self._set_state(self.state)
        self.run_bg(self.job_resolve, self.board.copy(), self.params(), self.markers(), self.solve_seq)

    def _after_drag(self):
        if self.must_clear:
            self.must_clear.clear()
            self.log("已轉珠，清除必消珠標記")

    def on_clear_marks(self):
        self.start, self.end = None, None
        self.forbid.clear()
        self.must.clear()
        self.must_clear.clear()
        self.zone.clear()
        self.elec.clear()      # 電擊珠、風化石、攻下降石的辨識結果也一起清掉（下一次辨識會重新偵測）
        self.weather.clear()
        self.atk.clear()
        self.burn.clear()
        self.sticky.clear()
        self.guard.clear()
        self.race.clear()
        self.shatter.clear()
        self.log("已清除所有標記")
        self.refresh()
        self._set_state(self.state)
        self.on_resolve()

    def _toggle_mark(self, tool, cell):
        """套用標記工具；同一格只能有一種標記（禁止格與其他標記互斥）。"""
        name = {START_TOOL: "起點", END_TOOL: "終點", FORBID_TOOL: "禁止", MUST_TOOL: "必經",
                CLEAR_TOOL: "必消", ZONE_TOOL: "區域", LOCK_TOOL: "鎖定",
                ELEC_TOOL: "電擊", WEATHER_TOOL: "風化", ENH_TOOL: "強化", ATK_TOOL: "攻下降",
                SHATTER_TOOL: "碎裂", BURN_TOOL: "燃燒地形",
                STICKY_TOOL: "黏附地形", GUARD_TOOL: "加護石", RACE_TOOL: "種族符石"}[tool]
        pos = f"第 {cell[0] + 1} 列第 {cell[1] + 1} 欄"
        if tool in (CLEAR_TOOL, ZONE_TOOL, LOCK_TOOL, ELEC_TOOL, WEATHER_TOOL, ENH_TOOL, ATK_TOOL, SHATTER_TOOL, BURN_TOOL, STICKY_TOOL, GUARD_TOOL, RACE_TOOL):
            target = {CLEAR_TOOL: self.must_clear, ZONE_TOOL: self.zone, LOCK_TOOL: self.locked,
                      ELEC_TOOL: self.elec, WEATHER_TOOL: self.weather, ENH_TOOL: self.enh,
                      ATK_TOOL: self.atk, SHATTER_TOOL: self.shatter, BURN_TOOL: self.burn,
                      STICKY_TOOL: self.sticky, GUARD_TOOL: self.guard, RACE_TOOL: self.race}[tool]
            on = cell in target
            (target.discard if on else target.add)(cell)
            self.log(f"{name}：{pos} {'取消' if on else '設定'}")
            return
        on = {START_TOOL: self.start == cell, END_TOOL: self.end == cell,
              FORBID_TOOL: cell in self.forbid, MUST_TOOL: cell in self.must}[tool]
        # 先把這格的其他標記清掉
        if self.start == cell: self.start = None
        if self.end == cell: self.end = None
        self.forbid.discard(cell)
        self.must.discard(cell)
        if not on:
            if tool == START_TOOL: self.start = cell
            elif tool == END_TOOL: self.end = cell
            elif tool == FORBID_TOOL: self.forbid.add(cell)
            else: self.must.add(cell)
        self.log(f"{name}：{pos} {'取消' if on else '設定'}")

    def on_rescan(self):
        """重新辨識：馬上重新擷取、辨識盤面並計算，停在「等待啟動轉珠」。
        會覆蓋手動改過的盤面顏色；標記（起點、終點、禁止、區域等）和設定都保留。"""
        self._allow_unknown = bool(self.v_unknown_obstacle.get())
        self._save_settings()
        self.stop_evt.clear()
        self._num_logged = None
        self._zone_logged = None
        self.log("重新辨識…")
        self._set_state("busy")
        self.run_bg(self.job_manual_scan, self.v_source.get(), self.params())

    def on_recalibrate(self):
        def job(source):
            probe = grab(source)
            if not in_battle(probe):
                self.post(self.log, "不在戰鬥畫面（沒看到血條），不重新定位盤面")
                self.post(self._set_state, "idle")
                return
            img, board = self._capture(source, recalibrate=True, first=probe)
            self.post(self._show_shot, img)
            self.post(self._set_board, img, board, None, set(self._scan_locked))
            self.post(self._set_state, "idle")
        self._set_state("busy")
        self.run_bg(job, self.v_source.get())

    def _cell_at(self, event):
        c, r = int(event.x // CELL), int(event.y // CELL)
        return (r, c) if 0 <= r < H and 0 <= c < W else None

    def on_left_click(self, event):
        if self.board is None or self.state not in ("ready", "idle"):
            return
        cell = self._cell_at(event)
        if cell is None:
            return
        tool = self.v_paint.get()
        if tool <= 0:
            self._toggle_mark(tool, cell)
            self.refresh()
            self._set_state("ready" if self.img is not None else self.state)
            self.on_resolve()
        else:
            self._edit_cell(cell, tool)

    def on_cycle(self, event):
        if self.board is None or self.state not in ("ready", "idle"):
            return
        cell = self._cell_at(event)
        if cell is not None:
            self._edit_cell(cell, int(self.board[cell]) % 6 + 1)

    def _edit_cell(self, cell, value):
        if value == self.board[cell]:
            return
        self.board[cell] = value
        if self.img is not None:
            self._set_state("ready")
        self.on_resolve()

    def on_close(self):
        self._save_settings()
        self.stop_evt.set()
        self._stay_awake(False)   # 手機「充電時保持螢幕開啟」還原
        if self.touch:
            try:
                self.touch.close()
            except Exception:
                pass
        self.root.destroy()


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista")
    except tk.TclError:
        pass
    app = App(root)
    # 視窗大小：剛好放得下所有內容（不超過螢幕），並記到設定的 window_size
    root.update_idletasks()
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    w = min(root.winfo_reqwidth() + 40, sw - 20)
    h = min(root.winfo_reqheight() + 60, sh - 80)
    app.window_size = [w, h]
    # 預設置中偏上、整個視窗留在螢幕內（沒有 QtScrcpy 視窗時也一樣）
    root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, min(20, sh - h - 90))}")
    # 有 QtScrcpy 視窗時，把 GUI 開在它右邊，避免互相遮住（滑鼠轉珠需要看得到 QtScrcpy）
    try:
        import ctypes.wintypes as wt
        hwnd = capture.find_window()
        if hwnd:
            rc = wt.RECT()
            ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rc))
            # 放在 QtScrcpy 右邊；但整個視窗要留在螢幕內（標題列約 40px、工作列約 50px）
            x = max(0, min(rc.right + 8, sw - w - 16))
            y = max(0, min(rc.top, sh - h - 90))
            root.geometry(f"{w}x{h}+{x}+{y}")
    except Exception:
        pass
    root.mainloop()


if __name__ == "__main__":
    main()
