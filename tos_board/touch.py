"""透過 adb 啟動 scrcpy-server（QtScrcpy 附帶的那一份），用它的控制通道注入觸控事件。

為什麼不用 adb shell input：
  - `input swipe` 只能畫直線，轉珠需要連續折線拖曳。
  - 每次執行 `input` 都要啟動一個 Java 程序（實測約 420ms），一條 20 步的路徑要 8 秒以上。
  - 直接寫 /dev/input/eventX（sendevent）被 SELinux 擋住。
scrcpy-server 在手機上呼叫 InputManager.injectInputEvent，延遲只有幾毫秒，而且是一筆連續的手指按住拖曳。
這個連線和 QtScrcpy 自己的連線各自獨立（不同 scid），兩者可以同時運作。
"""
import os
import random
import socket
import struct
import subprocess
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
QTSCRCPY_DIR = os.path.join(os.path.dirname(HERE), "QtScrcpy-win-x64-v4.1.1")
ADB = os.path.join(QTSCRCPY_DIR, "adb.exe")
SERVER_LOCAL = os.path.join(QTSCRCPY_DIR, "scrcpy-server")
SERVER_REMOTE = "/data/local/tmp/tos-scrcpy-server.jar"
SERVER_VERSION = "4.1"   # 必須和 scrcpy-server 檔案內建的版本字串一致

TYPE_INJECT_TOUCH = 2
ACTION_DOWN, ACTION_UP, ACTION_MOVE = 0, 1, 2
POINTER_ID = 0xFFFFFFFFFFFFFFFE   # scrcpy 用來代表「一般手指」的 pointer id


class Touch:
    def __init__(self, serial=None, port=27199):
        self.adb = [ADB] + (["-s", serial] if serial else [])
        self.port = port
        self.scid = random.randint(0, 0x7FFFFFFF)
        self.proc = None
        self.video = None
        self.control = None
        self.width = self.height = None

    def _adb(self, *args, **kw):
        return subprocess.run(self.adb + list(args), capture_output=True, text=True, **kw)

    def start(self):
        self._adb("push", SERVER_LOCAL, SERVER_REMOTE, check=True)
        sock_name = f"localabstract:scrcpy_{self.scid:08x}"
        self._adb("forward", f"tcp:{self.port}", sock_name, check=True)
        # 影像串流必須開著：scrcpy 用影像尺寸換算觸控座標。設成低幀率、低位元率以減少負擔，收到後直接丟棄。
        cmd = self.adb + [
            "shell", f"CLASSPATH={SERVER_REMOTE}", "app_process", "/", "com.genymobile.scrcpy.Server",
            SERVER_VERSION, f"scid={self.scid:08x}", "log_level=warn", "tunnel_forward=true",
            "video=true", "audio=false", "control=true", "max_size=0", "max_fps=2",
            "video_bit_rate=500000", "send_device_meta=false", "send_dummy_byte=false",
            "send_frame_meta=false", "cleanup=true", "power_off_on_close=false",
            "stay_awake=false", "clipboard_autosync=false",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.video = self._connect()
        self.control = self._connect()
        # 影像串流開頭：codec id(4)，接著 session 標頭 [0x80000000 旗標(4), 寬(4), 高(4)]
        hdr = self._recv_exact(self.video, 8)
        codec, first = struct.unpack(">II", hdr)
        if first & 0x80000000:   # 新版（含 session 封包）
            w, h = struct.unpack(">II", self._recv_exact(self.video, 8))
        else:                    # 舊版：codec, width, height
            w, h = first, struct.unpack(">I", self._recv_exact(self.video, 4))[0]
        self.width, self.height = w, h
        threading.Thread(target=self._drain, args=(self.video,), daemon=True).start()
        threading.Thread(target=self._drain, args=(self.control,), daemon=True).start()
        return self

    def _connect(self, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("scrcpy-server 啟動失敗：\n" + self.proc.stdout.read())
            s = socket.create_connection(("127.0.0.1", self.port))
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            # adb forward 在伺服器還沒 listen 時也會接受連線，但會立刻被關閉；用 peek 確認連線有效
            s.settimeout(0.2)
            try:
                if s.recv(1, socket.MSG_PEEK) == b"":
                    s.close(); time.sleep(0.1); continue
            except socket.timeout:
                pass  # 沒資料但連線還在（控制通道就是這樣）
            s.settimeout(None)
            return s
        raise RuntimeError("連不上 scrcpy-server")

    @staticmethod
    def _recv_exact(s, n):
        buf = b""
        while len(buf) < n:
            chunk = s.recv(n - len(buf))
            if not chunk:
                raise RuntimeError("scrcpy-server 連線中斷")
            buf += chunk
        return buf

    @staticmethod
    def _drain(s):
        try:
            while s.recv(65536):
                pass
        except OSError:
            pass

    def _touch(self, action, x, y, pressure=1.0):
        msg = struct.pack(
            ">BBQiiHHHII", TYPE_INJECT_TOUCH, action, POINTER_ID,
            int(x), int(y), self.width, self.height,
            0xFFFF if pressure >= 1 else int(pressure * 0x10000), 0, 0,
        )
        self.control.sendall(msg)

    def down(self, x, y):
        self._touch(ACTION_DOWN, x, y)

    def move(self, x, y):
        self._touch(ACTION_MOVE, x, y)

    def up(self, x, y):
        self._touch(ACTION_UP, x, y, pressure=0)

    def drag(self, points, step_ms=60, substeps=3, hold_ms=80):
        """按住 points[0]，依序經過每個點，最後放開。
        直線段插入 substeps 個中間點讓移動連續；斜線段直接跳到目標點，
        避免手指經過格子角落時誤觸旁邊的格子。step_ms 是每走一格花的時間。"""
        x0, y0 = points[0]
        self.down(x0, y0)
        time.sleep(hold_ms / 1000)
        for (xa, ya), (xb, yb) in zip(points, points[1:]):
            n = 1 if (xa != xb and ya != yb) else substeps
            for i in range(1, n + 1):
                t = i / n
                self.move(xa + (xb - xa) * t, ya + (yb - ya) * t)
                time.sleep(step_ms / 1000 / n)
        xe, ye = points[-1]
        time.sleep(hold_ms / 1000)
        self.up(xe, ye)

    def close(self):
        # 先等伺服器把最後的事件（尤其是放開手指）注入完，再關閉連線；
        # 太早結束會讓遊戲以為手指一直按著。
        time.sleep(0.5)
        for s in (self.control, self.video):
            try:
                s.close()
            except Exception:
                pass
        if self.proc:
            self.proc.terminate()
        self._adb("forward", "--remove", f"tcp:{self.port}")

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()
