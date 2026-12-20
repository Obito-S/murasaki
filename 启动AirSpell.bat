@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [AirSpell] 正在启动本地服务 http://127.0.0.1:8792 ...
start "" "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --app=http://127.0.0.1:8792/ --window-size=1360,840
python -u server.py
pause
