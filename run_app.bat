@echo off
chcp 65001 > nul
title DDI Predictor - Nhom 01 (ICTU)
echo =====================================================================
echo    DDI PREDICTOR - DU DOAN TUONG TAC THUOC (CASE 2: STRICT COLD-START)
echo =====================================================================
echo.
echo Dang khoi dong ung dung Streamlit...

where streamlit >nul 2>nul
if %errorlevel%==0 (
    streamlit run app.py
) else if exist "C:\Users\Admin\anaconda3\Scripts\streamlit.exe" (
    "C:\Users\Admin\anaconda3\Scripts\streamlit.exe" run app.py
) else (
    echo Khong tim thay lenh streamlit. Vui long kich hoat Anaconda/Python roi chay:
    echo     streamlit run app.py
)
pause
