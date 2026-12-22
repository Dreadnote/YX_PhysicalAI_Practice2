@echo off
setlocal
cd /d "%~dp0practice_2" || goto fail
echo Checking Docker...
docker info >nul 2>&1
if errorlevel 1 goto dockerfail
docker image inspect pandapickcube-gpu >nul 2>&1
if errorlevel 1 (
  echo Building GPU image. First build may take a long time.
  docker build -t pandapickcube-gpu -f environment/Dockerfile .
  if errorlevel 1 goto fail
)
if /i "%~1"=="test" goto test
if /i "%~1"=="eval" goto eval
if /i "%~1"=="train" goto train
echo.
echo 1 - Check ready model
echo 2 - Run pytest
echo 3 - Train new model
echo 0 - Exit
choice /c 1230 /n /m "Select: "
if errorlevel 4 exit /b 0
if errorlevel 3 goto train
if errorlevel 2 goto test
goto eval
:test
docker run --rm --gpus all --ipc=host -v "%CD%:/workspace" -w /workspace -e MUJOCO_GL=egl pandapickcube-gpu python3 -m pytest tests -v
goto done
:eval
docker run --rm --gpus all --ipc=host -v "%CD%:/workspace" -w /workspace -e MUJOCO_GL=egl pandapickcube-gpu python3 inference.py --checkpoint results/box_target_4/model_1000.pt --episodes 10 --record /workspace/evaluation.mp4
goto done
:train
docker run --rm --gpus all --ipc=host -v "%CD%:/workspace" -w /workspace -e MUJOCO_GL=egl pandapickcube-gpu python3 train.py --box_target 4 --num_envs 4096 --max_iters 1001
goto done
:dockerfail
echo Start Docker Desktop and try again.
goto fail
:done
set "rc=%errorlevel%"
echo Exit code: %rc%
pause
exit /b %rc%
:fail
echo Operation failed. See the error above.
pause
exit /b 1