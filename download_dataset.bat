@echo off
setlocal
cd /d "%~dp0"
if not exist "data" mkdir "data"
echo Downloading the loan approval dataset...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/SrivastavaKhushboo/Loan-Eligibilty-Prediction/main/dataset.csv' -OutFile 'data\loan_approval_dataset.csv'"
if errorlevel 1 (
    echo.
    echo Dataset download failed.
    echo Please download the CSV manually from:
    echo https://raw.githubusercontent.com/SrivastavaKhushboo/Loan-Eligibilty-Prediction/main/dataset.csv
    echo Save it as data\loan_approval_dataset.csv
    pause
    exit /b 1
)
echo.
echo Dataset downloaded to data\loan_approval_dataset.csv
pause
