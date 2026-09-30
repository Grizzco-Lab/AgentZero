@echo off
rem The environment of an AgentZero job on the win11 VM, called at the top
rem of every job script agentzero-win11 writes (runs\win11\jobs\<id>.cmd):
rem the checkout's venv, uv and ffmpeg on PATH, UTF-8 output, uv told not to
rem touch the venv, and the checkout as the working directory (its Linux
rem paths resolve through the C:\home\cjr junctions).
set "AGENTZERO=%USERPROFILE%\AgentZero"
set "PATH=%AGENTZERO%\.venv\Scripts;%USERPROFILE%\.local\bin;%USERPROFILE%\.local\ffmpeg\ffmpeg-n8.1-latest-win64-lgpl-shared-8.1\bin;%PATH%"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
set UV_NO_SYNC=1
set UV_FROZEN=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /d "%AGENTZERO%"
echo == start %date% %time% in %CD%
