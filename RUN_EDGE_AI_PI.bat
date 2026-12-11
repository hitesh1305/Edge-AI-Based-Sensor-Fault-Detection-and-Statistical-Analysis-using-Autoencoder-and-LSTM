@echo off
title Edge AI - Raspberry Pi Inference

echo Running Edge AI inference on Raspberry Pi...

ssh iot@hitesh-pi "cd /home/iot/edge_intelligence && source .venv/bin/activate && python src/run_inference.py && python make_pi_figures.py"

if errorlevel 1 (
    echo ERROR: Inference or figure generation failed.
    pause
    exit /b 1
)

echo.
echo Preparing Desktop results folder...

set "DEST=%USERPROFILE%\Desktop\EdgeAI_Pi_Results"

if not exist "%DEST%" mkdir "%DEST%"
if not exist "%DEST%\figures" mkdir "%DEST%\figures"

echo Downloading CSV...
scp iot@hitesh-pi:/home/iot/edge_intelligence/results/edge_inference_results.csv "%DEST%\edge_inference_results.csv"

if errorlevel 1 goto DOWNLOAD_ERROR

echo Downloading figures...
scp -r iot@hitesh-pi:/home/iot/edge_intelligence/results/figures/. "%DEST%\figures\"

if errorlevel 1 goto DOWNLOAD_ERROR

echo.
echo ==========================================
echo SUCCESS! RESULTS DOWNLOADED.
echo ==========================================

explorer "%DEST%"
pause
exit /b 0

:DOWNLOAD_ERROR
echo.
echo DOWNLOAD FAILED. Check the destination path and SSH connection.
pause
exit /b 1
