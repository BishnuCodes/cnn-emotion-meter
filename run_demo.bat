@echo off
REM Webcam demo for Windows. Uses the Anaconda env "emotion" (opencv-python<5 + numpy).
cd /d %~dp0
call "%USERPROFILE%\anaconda3\Scripts\activate.bat"
call conda activate emotion
python app\emotion_app.py --camera 0
pause
