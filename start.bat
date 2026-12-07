@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  where uv >nul 2>nul
  if errorlevel 1 (
    echo Instala uv o Python 3.12 y ejecuta: py -3.12 -m venv .venv
    pause
    exit /b 1
  )
  uv venv --python 3.12 .venv
  if errorlevel 1 goto :failure
)
if not exist ".venv\.damm-installed" (
  where uv >nul 2>nul
  if errorlevel 1 (
    .venv\Scripts\python.exe -m pip install -r backend\requirements-lock.txt
  ) else (
    uv pip install --python .venv\Scripts\python.exe -r backend\requirements-lock.txt
  )
  if errorlevel 1 goto :failure
  type nul > .venv\.damm-installed
)
if not exist "frontend\dist\index.html" (
  pushd frontend
  call npm ci
  if errorlevel 1 goto :failure
  call npm run build
  if errorlevel 1 goto :failure
  popd
)
echo.
echo DAMM - http://127.0.0.1:8001
echo Abre esa direccion en tu navegador. Ctrl+C para detener.
.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8001
exit /b %errorlevel%
:failure
echo No se pudo preparar la aplicacion. Revisa el error anterior.
pause
exit /b 1
