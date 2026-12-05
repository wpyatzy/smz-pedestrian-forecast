@echo off
setlocal
cd /d "%~dp0"
if not "%PROCESSOR_ARCHITECTURE%"=="AMD64" if not "%PROCESSOR_ARCHITEW6432%"=="AMD64" (
  echo Use Windows x64.
  exit /b 1
)
set "RUNTIME=.offline_env\runtime-windows-x64"
if not exist "%RUNTIME%\python\python.exe" (
  if not exist "runtime\windows-x64.tar.gz" (
    echo Missing runtime. Extract SMZ_offline.zip.
    exit /b 1
  )
  if not exist "%RUNTIME%" mkdir "%RUNTIME%"
  tar.exe -xzf "runtime\windows-x64.tar.gz" -C "%RUNTIME%"
  if errorlevel 1 exit /b 1
)
"%RUNTIME%\python\python.exe" run_offline.py %*
exit /b %errorlevel%
