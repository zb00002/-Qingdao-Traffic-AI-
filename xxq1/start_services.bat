@echo off
chcp 65001 >nul
title 交通分析服务

echo ============================================================
echo   交通分析服务启动
echo ============================================================
echo.

echo [1/2] 启动 8120 API 服务...
start "Traffic-API-8120" cmd /k "python dify_adapter_8120.py"
echo   8120 服务已在新窗口启动

echo.
echo [2/2] 启动 8001 MCP 服务 (可选)...
timeout /t 3 /nobreak >nul
start "Traffic-MCP-8001" cmd /k "python traffic_mcp_server.py"
echo   8001 MCP 服务已在新窗口启动

echo.
echo ============================================================
echo   服务状态:
echo   - 8120 API:  http://127.0.0.1:8120
echo   - 8001 MCP:  http://127.0.0.1:8001/sse (可选)
echo ============================================================
echo.
echo 按任意键关闭此窗口 (服务会在各自窗口继续运行)
pause >nul
