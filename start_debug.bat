@echo off
rem 開啟 GUI 並保留命令視窗：程式出錯時可以看到錯誤訊息
cd /d "%~dp0tos_board"
"%~dp0python\python.exe" -E -s gui.py
if errorlevel 1 (
  echo.
  echo GUI 異常結束（錯誤碼 %errorlevel%），錯誤訊息在上面
  pause
)
