@echo off
REM Starts the QuantDesk dashboard and opens it in your browser. Close this window to stop the app.
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" "%USERPROFILE%\anaconda3"
start "" cmd /c "timeout /t 6 >nul & start http://localhost:8501"
python -m streamlit run app.py
pause
