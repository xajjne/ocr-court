@echo off
setlocal
set "PYTHONUTF8=1"
pushd "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m court_ocr %*
) else if exist "..\OCR\.venv\Scripts\python.exe" (
    "..\OCR\.venv\Scripts\python.exe" -m court_ocr %*
) else if exist "..\.venv\Scripts\python.exe" (
    "..\.venv\Scripts\python.exe" -m court_ocr %*
) else (
    python -m court_ocr %*
)
set "OCR_COURT_EXIT=%errorlevel%"
popd
exit /b %OCR_COURT_EXIT%
