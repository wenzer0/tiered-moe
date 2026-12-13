@echo off
REM ============================================================
REM  Qwen4-35B-A3B MoE automatic-tier quantization wrapper
REM  Usage: .\tools\quant_graded.bat [imatrix.gguf] [model.gguf] [out.gguf]
REM ============================================================
setlocal enabledelayedexpansion

set RULES=%~dp0graded_rules.txt
set QT=D:\Tools\llama-b12189\llama-quantize.exe

REM defaults - override on command line
set IMX=%~1
set SRC=%~2
set OUT=%~3
if "%IMX%"=="" set IMX=qwen4_main.imatrix.gguf
if "%SRC%"=="" set SRC=model.gguf
if "%OUT%"=="" set OUT=out-typed.gguf

echo [start] %date% %time% > work\quant_graded.log
"%QT%" --pure --allow-requantize --imatrix "%IMX%" ^
      --tensor-type-file "%RULES%" "%SRC%" "%OUT%" Q4_K >> work\quant_graded.log 2>&1
echo exit=!ERRORLEVEL! >> work\quant_graded.log
echo [done] %date% %time% >> work\quant_graded.log
endlocal
