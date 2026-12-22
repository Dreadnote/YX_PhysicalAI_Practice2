@echo off
setlocal
cd /d "%~dp0"

echo ==============================================
echo PandaPickCube - local NVIDIA GPU experiments
echo ==============================================

where docker >nul 2>nul
if errorlevel 1 (
  echo ERROR: Docker is not installed or is not in PATH.
  echo Install Docker Desktop and enable its WSL 2 engine.
  goto :failed
)

docker info >nul 2>nul
if errorlevel 1 (
  echo ERROR: Docker Desktop is not running. Start it and try again.
  goto :failed
)

echo [1/3] Building the GPU environment. First run downloads several GB and may take a while...
docker build -t panda-pickcube-local -f environment\Dockerfile .
if errorlevel 1 (
  echo ERROR: Docker image build failed. Check the messages above and your internet connection.
  goto :failed
)

echo [2/3] Checking NVIDIA GPU access from Docker...
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all panda-pickcube-local python3 -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT FOUND'); assert torch.cuda.is_available(), 'CUDA GPU is not visible inside Docker'"
if errorlevel 1 (
  echo ERROR: Docker cannot access the NVIDIA GPU. Update the NVIDIA driver, enable WSL 2 in Docker Desktop, then restart Windows and Docker.
  goto :failed
)

echo [3/3] Training and evaluation are starting. Results will be saved in results_local.
echo Keep this window open until the run finishes.
docker run --rm --gpus all --ipc=host -e NVIDIA_DRIVER_CAPABILITIES=all -v "%CD%:/workspace" -w /workspace panda-pickcube-local python3 run_local_experiments.py %*
if errorlevel 1 (
  echo ERROR: Training or evaluation failed. See the output above and results_local logs.
  goto :failed
)

echo.
echo Finished. Open results_local\summary.md for the experiment summary.
echo Videos and checkpoints are in results_local.
pause
exit /b 0

:failed
echo.
pause
exit /b 1