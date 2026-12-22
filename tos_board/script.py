"""關卡 script：依「第幾場 / 第幾條血 / 第幾回合」決定這回合要放什麼技能、怎麼轉珠。

格式（一行一條規則，選擇器和指令之間用空白或 Tab 隔開，指令用逗號〔, ， 、〕隔開）：
    二人一體的暴風之舞關卡        ← 第一行沒有選擇器 = 關卡名稱（可省略）
    R1      卡3技:光心光心光心，拉隊長
    R2-1    卡2技1，空轉
    R2-2~R5 空轉
    R6      拉隊長走整版
    R7-1    空轉
    R7-2    龍刻能力,空轉
    R8      x
    R9
    # 井號後面是註解

選擇器：
    R3      第 3 場（每一回合都套用）
    R2~R5   第 2 到 5 場（範圍一律用 ~；R3-1 是「第 3 場第 1 條血」）
    R3-2    第 3 場第 2 條血
    R2-2~R5 第 2 場第 2 條血開始，到第 5 場
    R3:2    第 3 場第 2 回合（從這一場開始算）
    R3-2:1  第 3 場第 2 條血的第 1 回合（從這條血開始算）
    *       其他沒寫到的回合（預設是「用力轉」）

指令（技能類：每條規則只做一次；轉珠類：每回合都套用，一條規則最多一個）：
  技能類
    卡1 ~ 卡6            只點角色卡（卡1 = 隊長，卡6 = 戰友）
    卡1技                點第 1 張角色卡放技能（只有一個技能）
    卡1技1 / 卡1技2      點第 1 張角色卡放技能 1 / 技能 2（有兩個技能）
    卡3技:光心光心光心    放完技能後，依序點盤面上對應顏色的珠子（水火木光暗心）
    卡6技/翼神龍         技能視窗有好幾個技能可以選時，選名字是「翼神龍」的那個
    開龍刻能力 / 龍刻能力 點第 6 張卡上面的龍刻圖示
  等待類（單獨寫，不能和其他指令一起）
    x / X                敵人會自己死亡：不轉珠、不放技能，等到過關（換場）為止
  轉珠類
    （空白）             只寫場次、後面沒有指令 = 正常轉珠（和「用力轉」一樣）
    依1.6/2.6/3.6/3.5    照指定的路徑轉珠：「列.欄」（1-based），用 / 隔開，每一步要相鄰（可以斜走）
    拉卡6依1.6/2.6/3.6   從第 6 張角色卡拉下來（接第 1 列）再照路徑走；拉隊長依… = 拉卡1依…
    空轉                 隨便交換兩顆相鄰的珠子讓回合過去，消到珠也沒關係
    不消珠               交換兩顆珠子讓回合過去，而且一定不能消到珠（做不到就停止自動模式）
    1c / 2c …            首消剛好 N combo
    用力轉               盡量多 combo（一般模式，預設）
    拉隊長               從第 1 張角色卡（隊長）往下拉 1 格就放開
    拉隊長走整版         從隊長往下拉，走過整個盤面（30 格，不重複）
    拉隊長1c / 拉隊長2c  從隊長起手，首消剛好 N combo
    拉隊長消除           從隊長起手，隊長的角色珠（顏色看角色卡左上的屬性）要在首消消掉

同一回合有好幾條規則符合時，越具體的優先（有回合 > 有血條 > 只有場次 > *），一樣具體時後面的優先。
"""
import re

ACTION_KINDS = ("skill", "card", "dragon")    # 每條規則只做一次
MOVE_KINDS = ("wait", "pass", "pass_safe", "route", "first", "max", "pull", "pull_all", "pull_first", "pull_clear")   # 每回合都套用

COLOR_CHARS = {"水": 1, "火": 2, "木": 3, "光": 4, "暗": 5, "心": 6}
COLOR_NAMES = {v: k for k, v in COLOR_CHARS.items()}

_SEL = re.compile(r"^R(\d+)(?:-(\d+))?(?:~R?(\d+))?(?::(\d+))?$", re.I)
_CARD = re.compile(r"^卡([1-6])(?:\(.*?\))?(技([123])?)?(?:[/／]([^:：]+))?(?:[:：](.*))?$")
# 拉卡6依1.6/2.6/…：從第 6 張角色卡拉下來再照路徑走（2026-12-17）；拉隊長依… = 拉卡1依…
_ROUTE = re.compile(r"^(?:拉卡([1-6])|拉隊長)?(?:依|照|路徑)?[:：]?(\d[.．]\d(?:[/／]\d[.．]\d)*)(?:轉珠|轉|路徑)?$")
_FIRST = re.compile(r"^(\d+)\s*c(?:ombo)?$", re.I)
_PULL_FIRST = re.compile(r"^拉隊長(\d+)\s*c(?:ombo)?$", re.I)


class ScriptError(ValueError):
    pass


class Rule:
    def __init__(self, line_no, text, wave, wave_to, bar, turn, commands, bar_from=None):
        self.line_no, self.text = line_no, text
        self.wave, self.wave_to, self.bar, self.turn = wave, wave_to, bar, turn
        self.bar_from = bar_from      # R2-2~R5：第 2 場要從第 2 條血開始
        self.commands = commands

    @property
    def specificity(self):
        if self.wave is None:
            return 0
        return 1 + (self.bar is not None or self.bar_from is not None) + 2 * (self.turn is not None)

    def matches(self, wave, bar, turn, bar_turn=None):
        if self.wave is None:
            return True
        if wave is None or not (self.wave <= wave <= self.wave_to):
            return False
        if self.bar is not None and bar != self.bar:
            return False
        if self.bar_from is not None and wave == self.wave and bar < self.bar_from:
            return False
        if self.turn is not None:
            t = bar_turn if (self.bar is not None and bar_turn is not None) else turn
            if t != self.turn:
                return False
        return True

    def bars_at(self, wave):
        """這條規則在第 wave 場用到的血條編號（沒有限定回傳空集合）。"""
        if self.wave is None or not (self.wave <= wave <= self.wave_to):
            return set()
        if self.bar is not None:
            return {self.bar}
        if self.bar_from is not None and wave == self.wave:
            return {self.bar_from}
        return set()

    def __repr__(self):
        return f"Rule(line {self.line_no}: {self.text!r})"


def parse_colors(s):
    s = s.strip()
    if not s:
        raise ScriptError("「:」後面要寫顏色（水火木光暗心）")
    bad = [ch for ch in s if ch not in COLOR_CHARS]
    if bad:
        raise ScriptError(f"顏色只能是水火木光暗心（「{''.join(bad)}」不認得）")
    return tuple(COLOR_CHARS[ch] for ch in s)


def parse_command(tok):
    """一個指令 → (kind, ...)。認不得就丟 ScriptError。"""
    t = tok.strip().replace(" ", "").replace("　", "")
    m = _CARD.match(t)
    if m:
        card = int(m.group(1)) - 1
        if m.group(2) is None:
            if m.group(4) is not None or m.group(5) is not None:
                raise ScriptError(f"「{tok.strip()}」：選技能 / 點珠子要接在技能後面（例：卡{card + 1}技/翼神龍、卡{card + 1}技:光心）")
            return ("card", card)
        colors = parse_colors(m.group(5)) if m.group(5) is not None else ()
        name = (m.group(4) or "").strip()
        # 0 = 唯一的技能；name = 有好幾個技能可以選時，選這個名字的（2026-12-16：卡6技/翼神龍，三選一）
        cmd = ("skill", card, int(m.group(3)) if m.group(3) else 0, colors)
        return cmd + (name,) if name else cmd
    m = _ROUTE.match(t)
    if m and (m.group(1) or t.startswith("拉隊長") or re.search(r"[/／]", m.group(2))):
        cells = []
        if m.group(1) or t.startswith("拉隊長"):
            cells.append((-1, int(m.group(1) or 1) - 1))   # 角色卡（盤面上面那一列）
        for x in re.split(r"[/／]", m.group(2)):
            r, c = (int(v) for v in re.split(r"[.．]", x))
            if not (1 <= r <= 5 and 1 <= c <= 6):
                raise ScriptError(f"「{tok.strip()}」：{x} 不在盤面上（列 1~5、欄 1~6）")
            cells.append((r - 1, c - 1))
        for (r1, c1), (r2, c2) in zip(cells, cells[1:]):
            if max(abs(r1 - r2), abs(c1 - c2)) != 1:
                a = f"卡{c1 + 1}" if r1 < 0 else f"{r1 + 1}.{c1 + 1}"
                raise ScriptError(f"「{tok.strip()}」：{a} → {r2 + 1}.{c2 + 1} 不相鄰（每一步只能走到旁邊或斜對角的格子；從角色卡拉下來要接第 1 列）")
        return ("route", tuple(cells))
    if t in ("開龍刻能力", "龍刻能力", "龍刻", "開龍刻"):
        return ("dragon",)
    if t in ("x", "X", "ｘ", "Ｘ"):     # 敵人會自己死亡，等過關（使用者 2026-12-22）
        return ("wait",)
    if t == "空轉":
        return ("pass",)
    if t in ("不消珠", "不消除"):
        return ("pass_safe",)
    if t in ("用力轉", "最大combo", "最大Combo"):
        return ("max",)
    if t == "拉隊長":
        return ("pull",)
    if t in ("拉隊長走整版", "拉隊長整版"):
        return ("pull_all",)
    if t in ("拉隊長消除", "拉隊長首消"):
        return ("pull_clear",)
    m = _PULL_FIRST.match(t)
    if m and int(m.group(1)) >= 1:
        return ("pull_first", int(m.group(1)))
    m = _FIRST.match(t)
    if m and int(m.group(1)) >= 1:
        return ("first", int(m.group(1)))
    raise ScriptError(f"不認得的指令「{tok.strip()}」")


def parse_selector(sel):
    """回傳 (場, 到第幾場, 血條, 回合, 從第幾條血開始)。"""
    s = sel.strip()
    if s in ("*", "其他", "預設"):
        return None, None, None, None, None
    m = _SEL.match(s)
    if not m:
        raise ScriptError(f"不認得的場次「{sel}」（例：R1、R2~R5、R6-1、R2-2~R5、R3:2）")
    a = int(m.group(1))
    b = int(m.group(3)) if m.group(3) else a
    if b < a or a < 1:
        raise ScriptError(f"場次範圍不對「{sel}」")
    bar = int(m.group(2)) if m.group(2) else None
    turn = int(m.group(4)) if m.group(4) else None
    if bar is not None and b > a:     # R2-2~R5
        return a, b, None, turn, bar
    if bar is not None and bar < 1:
        raise ScriptError(f"血條從 1 開始「{sel}」")
    return a, b, bar, turn, None


class Script:
    def __init__(self, title, rules):
        self.title, self.rules = title, rules

    def lookup(self, wave, bar, turn, bar_turn=None):
        """這回合套用的規則（沒有就回傳 None）。"""
        best = None
        for r in self.rules:
            if r.matches(wave, bar, turn, bar_turn) and (best is None or r.specificity >= best.specificity):
                best = r
        return best

    def max_wave(self):
        return max((r.wave_to for r in self.rules if r.wave is not None), default=0)


def parse(text):
    title, rules = "", []
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = re.split(r"[\s　]+", line, maxsplit=1)
        head = parts[0]
        if not (re.match(r"^R\d", head, re.I) or head in ("*", "其他", "預設")):
            if rules or title:
                raise ScriptError(f"第 {no} 行：開頭要是場次（例：R1、R2~R5、R6-1）")
            title = line
            continue
        try:
            wave, wave_to, bar, turn, bar_from = parse_selector(head)
            body = parts[1] if len(parts) > 1 else ""
            toks = [t for t in re.split(r"[,，、]", body) if t.strip()]
            if not toks and body.strip():
                raise ScriptError("沒有指令")
            # 只寫場次、後面空白 = 正常轉珠（使用者 2026-12-22）
            cmds = [parse_command(t) for t in toks] or [("max",)]
            if ("wait",) in cmds and len(cmds) > 1:
                raise ScriptError("x（等敵人自己死亡）要單獨寫，不能和其他指令一起")
        except ScriptError as e:
            raise ScriptError(f"第 {no} 行：{e}") from None
        moves = [c for c in cmds if c[0] in MOVE_KINDS]
        if len(moves) > 1:
            raise ScriptError(f"第 {no} 行：轉珠指令只能有一個（{'、'.join(t.strip() for t in toks)}）")
        rules.append(Rule(no, line, wave, wave_to, bar, turn, cmds, bar_from))
    return Script(title, rules)


def describe(cmd):
    k = cmd[0]
    if k == "skill":
        colors = "".join(COLOR_NAMES[c] for c in cmd[3]) if len(cmd) > 3 and cmd[3] else ""
        name = cmd[4] if len(cmd) > 4 and cmd[4] else ""
        return f"卡{cmd[1] + 1}技{cmd[2] or ''}" + (f"/{name}" if name else "") + (f":{colors}" if colors else "")
    if k == "card":
        return f"卡{cmd[1] + 1}"
    if k == "dragon":
        return "開龍刻能力"
    if k == "wait":
        return "等敵人自己死亡（不轉珠）"
    if k == "pass":
        return "空轉"
    if k == "pass_safe":
        return "不消珠"
    if k == "route":
        cells = cmd[1]
        head = f"拉卡{cells[0][1] + 1}" if cells[0][0] < 0 else ""
        return head + "依" + "/".join(f"{r + 1}.{c + 1}" for r, c in cells if r >= 0) + "轉珠"
    if k == "first":
        return f"{cmd[1]}c"
    if k == "pull":
        return "拉隊長"
    if k == "pull_all":
        return "拉隊長走整版"
    if k == "pull_first":
        return f"拉隊長{cmd[1]}c"
    if k == "pull_clear":
        return "拉隊長消除"
    return "用力轉"


def fmt_pos(wave, bar, turn):
    if wave is None:
        return "R?"
    bar = bar if bar and bar > 1 else None
    return f"R{wave}" + (f"-{bar}" if bar else "") + f":{turn}"


class Runner:
    """記錄目前第幾場 / 第幾條血 / 第幾回合，並決定這回合要做什麼。
    plan() 回傳 (actions, move, rule)：actions = 這回合要先做的技能類指令（每條規則只做一次），
    move = ("pass",) / ("first", n) / ("max",) / ("pull",) …"""

    def __init__(self, script):
        self.script = script
        self.wave, self.bar, self.turn, self.bar_turn = None, 1, 0, 0
        self.total = None      # 總場數（橫幅「N/M」的 M）
        self.bars_total = None  # 這一場一開始有幾條血（畫面上疊幾條）
        self.bar_known = False  # 這一場有讀到血條數
        self.done = set()      # (規則行號, 場次, 血條)：已經做過技能類指令

    def new_wave(self, wave=None):
        self.wave = wave if wave is not None else (self.wave or 0) + 1
        self.bar, self.turn, self.bar_turn = 1, 0, 0
        self.bars_total, self.bar_known = None, False
        self.last_bars = None   # 這一場上一次讀到的血條數

    def new_bar(self, bar=None):
        self.bar = bar if bar is not None else self.bar + 1
        self.bar_turn = 0

    def bars_in_script(self, wave):
        """script 裡第 wave 場寫到第幾條血（R6-2 → 2；沒寫血條 → 0）。"""
        return max(set().union(*[r.bars_at(wave or 0) for r in self.script.rules]) or {0})

    def set_bars(self, n, seen=0):
        """畫面上還有 n 條血（battle_wave.enemy_bars）。這一場第一次讀到的數目 = 總條數；
        第幾條 = 總條數 − 剩下的 + 1。n = 0（看不到）就不改。
        seen = 這一場其他截圖看過最多幾條（第一次讀的那張可能被特效蓋住，少讀一條）。回傳 True = 換到下一條血、"wave" = 血條變多 → 換到下一場。"""
        if n <= 0:
            return False
        if self.last_bars is not None and n > self.last_bars:
            # 血條變多 = 換了新的一場（敵人不會自己長出血條；2026-12-12 實機：第 6 場 1 回合就打完，
            # Boss 只有「WARNING」沒拍到，下一回合血條從 1 條變 2 條）
            self.new_wave((self.wave or 0) + 1)
            self.bars_total, self.bar_known, self.last_bars = n, True, n
            return "wave"
        self.last_bars = n
        self.bars_total = max(self.bars_total or 0, n, seen)
        self.bar_known = True
        bar = self.bars_total - n + 1
        if bar != self.bar:
            self.new_bar(bar)
            return True
        return False

    def _guess_bar(self):
        """血條數讀不到時：這一場有「R6-1 / R6-2」這種規則，第 1 條血的技能做完之前用第 1 條，
        做完之後用下一條；那條血沒有技能類指令就一直停在那條（看不出什麼時候打完，寧可不提早放下一條的技能）。"""
        w = self.wave or 0
        bars = sorted(set().union(*[r.bars_at(w) for r in self.script.rules]) or set())
        if not bars:
            return self.bar
        for b in bars:
            with_actions = [r for r in self.script.rules if b in r.bars_at(w)
                            and any(c[0] in ACTION_KINDS for c in r.commands)]
            if not with_actions:
                return b      # 這條血沒有技能可以當「做完了」的依據：停在這條（不會提早放下一條血的技能）
            if any((r.line_no, self.wave, b) not in self.done for r in with_actions):
                return b
        return bars[-1]

    def _key(self, rule):
        has_bar = rule.bar is not None or (rule.bar_from is not None and self.wave == rule.wave)
        return (rule.line_no, self.wave, self.bar if has_bar else None)

    def plan(self):
        """這回合（turn + 1）要做什麼；不會改變狀態，轉完珠呼叫 next_turn()。"""
        if not self.bar_known:
            self.bar = self._guess_bar()
        rule = self.script.lookup(self.wave, self.bar, self.turn + 1, self.bar_turn + 1)
        if rule is None:
            return [], ("max",), None
        actions = [c for c in rule.commands if c[0] in ACTION_KINDS] if self._key(rule) not in self.done else []
        moves = [c for c in rule.commands if c[0] in MOVE_KINDS]
        return actions, (moves[0] if moves else ("max",)), rule

    def waits_at(self, wave):
        """第 wave 場現在是不是寫 x（等敵人自己死亡）。不是目前這一場時看它的第 1 回合。"""
        if wave == self.wave:
            return self.plan()[1][0] == "wait"
        rule = self.script.lookup(wave, 1, 1, 1)
        return rule is not None and ("wait",) in rule.commands

    def actions_done(self, rule):
        if rule is not None:
            self.done.add(self._key(rule))

    def next_turn(self):
        self.turn += 1
        self.bar_turn += 1

    def position(self):
        # 有第幾條血時回合數用那條血裡的回合（和 script 的 R2-2:1 寫法一樣；2026-12-17 舊版顯示整場的回合 R2-2:2，看起來像亂了）
        bar = self.bar if (self.bar_known or self.bar > 1) else None
        return fmt_pos(self.wave, bar, (self.bar_turn if bar is not None else self.turn) + 1)
