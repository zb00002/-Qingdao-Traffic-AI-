@echo off
chcp 65001 >nul 2>&1
title 交通小助手 — 前端服务

echo.
echo  ===============================================
echo   交通小助手 — 前端服务
echo  ===============================================
echo.
echo  正在启动服务...
echo  浏览器访问: http://localhost:8088
echo  按 Ctrl+C 停止
echo.

python "%~dp0app_frontend.py"
pause
