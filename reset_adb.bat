@echo off
rem GUI 被強制關掉後（手機以為手指一直按著、或下次連不上）：移除 adb 轉接埠 tcp:27199
"%~dp0QtScrcpy-win-x64-v4.1.1\adb.exe" forward --remove tcp:27199
if errorlevel 1 (echo 沒有需要移除的轉接埠，或找不到手機) else (echo 已移除 adb 轉接埠 tcp:27199)
pause
