@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 2
set "rc=1"
if not exist "JMSBench1.exe" goto done
if not exist "cufft64_11.dll" goto done
set "dest=cpu_%RANDOM%_%RANDOM%"
mkdir "%dest%" || goto done
copy /y "mini.cel" "%dest%\mini.cel" >nul || goto done
copy /y "cpu.txt" "%dest%\cpu.txt" >nul || goto done
cd "%dest%" || goto done
"..\JMSBench1.exe" -c cpu.txt >cpu.log 2>&1
set "rc=%errorlevel%"
type cpu.log
if not "%rc%"=="0" goto done
if not exist mini_HAADF.bin set "rc=3"
if exist mini_HAADF.bin for %%F in (mini_HAADF.bin) do if not "%%~zF"=="192" set "rc=4"
:done
echo.
if "%rc%"=="0" (echo Output in %dest%\mini_HAADF.bin, 8 x 6 float32.) else (echo Test failed. Code %rc%. Check extracted files and cpu.log.)
popd
if /i not "%~1"=="--ci" pause
exit /b %rc%
