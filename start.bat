@echo off
rem 神魔之塔 自動轉珠工具（可攜版）：開啟 GUI，只用這個資料夾裡的 Python
cd /d "%~dp0tos_board"
start "" "%~dp0python\pythonw.exe" -E -s gui.py
