@echo off
title Siamese Face ReID
call D:\DecentSoft\Anaconda3\Scripts\activate.bat fall-detection
cd /d F:\door_project\reid_project

echo ================================================
echo   Siamese Face ReID
echo   Model: Siamese + Triplet Loss (Ye Feng 2020)
echo   Data:  LFW 5749 persons  112x112 face images
echo ================================================
echo.
echo Select action:
echo   1 - Download LFW dataset
echo   2 - Prepare training data
echo   3 - Train model
echo   4 - Run realtime demo
echo   5 - Diagnose model
echo   6 - Static demo test
echo.
set /p choice=Enter option (1-6): 

if %choice%==1 python download_lfw.py
if %choice%==2 python prepare_lfw.py
if %choice%==3 python train.py
if %choice%==4 python realtime.py
if %choice%==5 python diagnose.py
if %choice%==6 python demo.py

pause
