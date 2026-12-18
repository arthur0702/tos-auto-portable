"""讓這個程式啟動的外部程式（adb.exe、solver.exe）不要跳出黑色命令視窗。

GUI 用 pythonw（start.bat）執行時沒有命令視窗，Windows 會替每個命令列程式各開一個新視窗：
連線、截圖、點擊時 QtScrcpy 資料夾裡的 adb.exe 一直跳出又關掉。
import 這個模組後，所有 subprocess（run / Popen）預設加上 CREATE_NO_WINDOW。
輸出照樣用管線讀得到（capture_output / PIPE 不受影響）。
"""
import subprocess
import sys

if sys.platform == "win32" and not getattr(subprocess.Popen, "_tos_no_window", False):
    _orig_init = subprocess.Popen.__init__

    def _init(self, *args, **kwargs):
        kwargs["creationflags"] = kwargs.get("creationflags", 0) | subprocess.CREATE_NO_WINDOW
        _orig_init(self, *args, **kwargs)

    subprocess.Popen.__init__ = _init
    subprocess.Popen._tos_no_window = True
