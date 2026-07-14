@echo off
chcp 65001 >nul 2>&1
title 交通小助手 — 全部启动

echo.
echo  ===============================================
echo   交通小助手 — 一键启动
echo  ===============================================
echo.

set "PROJECT_DIR=%~dp0"

:: ── 1. 检查 API Key ──────────────────────
echo  [1/3] 检查配置 ...
if not exist "%PROJECT_DIR%.env" (
    echo  [!] 未找到 .env 文件
    echo  请先运行: copy .env.example .env
    echo  然后编辑 .env 填入你的高德 API Key
    pause
    exit /b 1
)
echo  [OK] .env 文件已找到

:: ── 2. 启动 8120 API 服务 ────────────────
echo.
echo  [2/3] 启动 8120 API 服务 ...
start "交通API-8120" python "%PROJECT_DIR%dify_adapter_8120.py"
echo  [OK] 8120 API 服务启动中... (新窗口)

:: ── 3. 等待 8120 就绪，启动前端 ──────────
echo.
echo  [3/3] 等待 8120 就绪后启动前端 ...
echo.
echo  ===============================================
echo   全部就绪！浏览器即将打开
echo   http://localhost:8088           - 主页面
echo   http://localhost:8120/docs      - API 文档
echo  ===============================================
echo  按 Ctrl+C 停止服务
echo.

timeout /t 5 /nobreak >nul
start http://localhost:8088
python "%PROJECT_DIR%app_frontend.py"
pause
