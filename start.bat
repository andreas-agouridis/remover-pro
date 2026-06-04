@echo off
echo Starting Background Remover Pro...
echo.
echo Installing dependencies (first run only)...
pip install -r requirements.txt
pip install onnxruntime
echo.
echo Starting server at http://127.0.0.1:8000
echo Press CTRL+C to stop
echo.
python -m uvicorn main:app --host 127.0.0.1 --port 8000
pause
