@echo off
chcp 65001 > nul
cd /d "%~dp0"

echo ========================================================
echo   図面形状検索システムを起動しています...
echo   起動完了までしばらくお待ちください。
echo   自動的にブラウザが開きます。
echo ========================================================

:: Check if streamlit is installed
call streamlit --version >nul 2>&1
if %errorlevel% neq 0 (
    echo.
    echo [Error] Streamlitが見つかりません。
    echo 初回セットアップとして、以下のコマンドを実行してください：
    echo pip install -r requirements.txt
    echo.
    pause
    exit /b
)

:: Run the app
streamlit run app.py

pause
