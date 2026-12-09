@echo off
REM One-time setup: installs the Python packages QuantDesk needs.
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" "%USERPROFILE%\anaconda3"
python -m pip install -r requirements.txt
echo.
echo Setup finished. You can close this window and double-click Start_QuantDesk.bat
pause
