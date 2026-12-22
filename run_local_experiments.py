"""Локальный запуск пяти PPO-экспериментов PandaPickCube на NVIDIA GPU.

Скопируйте файл рядом с train.py и inference.py. Из WSL в папке practice_2:
    bash scripts/run_container.sh --gpu
Затем в открывшемся контейнере:
    python3 run_local_experiments.py --envs 4096 --max-iters 1001
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import jax
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

from config import ENV_NAME, build_runner_cfg
from device_utils import apply_mjx_overrides_to_playground_cfg

jax.config.update("jax_default_matmul_precision", "highest")

EXPERIMENTS = [
    ("baseline", None, {}),
    ("num_envs_256", 256, {}),
    ("box_target_strong", None, {"box_target": 40.0}),
    ("qpos_strong", None, {"robot_target_qpos": 30.0}),
    ("box_target_4", None, {"box_target": 4.0}),
]


def train_one(name: str, default_envs: int, max_iters: int, reward_changes: dict) -> Path:
    device = "cuda:0"
    num_envs = default_envs if name != "num_envs_256" else 256
    log_dir = Path("results_local") / name
    log_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)
    for key, value in reward_changes.items():
        setattr(env_cfg.reward_config.scales, key, value)

    raw_env = registry.load(ENV_NAME, config=env_cfg)
    brax_env = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=num_envs,
        seed=1,
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=0,
    )
    brax_env.device = torch.device(device)
    brax_env.cfg = {}

    cfg = build_runner_cfg(raw_env.observation_size)
    cfg["seed"] = 1
    cfg["max_iterations"] = max_iters
    cfg["save_interval"] = 50
    (log_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")

    runner = OnPolicyRunner(brax_env, cfg, str(log_dir), device=device)
    started = time.time()
    runner.learn(num_learning_iterations=max_iters, init_at_random_ep_len=False)
    print(f"{name}: training finished in {(time.time() - started) / 60:.1f} min")

    checkpoints = list(log_dir.glob("model_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No model_*.pt checkpoint found in {log_dir}")
    return max(checkpoints, key=lambda p: int(p.stem.split("_")[-1]))


def evaluate_one(name: str, checkpoint: Path, episodes: int) -> str:
    folder = checkpoint.parent
    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    result = subprocess.run(
        [
            sys.executable,
            "inference.py",
            "--checkpoint", str(checkpoint),
            "--episodes", str(episodes),
            "--seed", "42",
            "--device", "cpu",
            "--record", str(folder / "inference.mp4"),
        ],
        cwd=Path(__file__).resolve().parent,
        env=env,
        capture_output=True,
        text=True,
    )
    output = result.stdout + ("\n" + result.stderr if result.stderr else "")
    (folder / "inference_results.txt").write_text(output, encoding="utf-8")
    print("\n".join(output.splitlines()[-12:]))
    if result.returncode:
        raise RuntimeError(f"Evaluation failed for {name}; see {folder / 'inference_results.txt'}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate PandaPickCube locally on NVIDIA GPU")
    parser.add_argument("--envs", type=int, default=4096, help="Parallel environments for most runs")
    parser.add_argument("--max-iters", type=int, default=1001)
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not visible. Start the project container with scripts/run_container.sh --gpu")
    print("GPU:", torch.cuda.get_device_name(0))
    print("JAX devices:", jax.devices())

    summary = []
    for name, _, reward_changes in EXPERIMENTS:
        print(f"\n=== {name} ===")
        checkpoint = train_one(name, args.envs, args.max_iters, reward_changes)
        output = evaluate_one(name, checkpoint, args.episodes)
        match = re.search(r"success rate\s*=\s*(\d+)\s*/\s*(\d+)", output, re.I)
        success = f"{match.group(1)}/{match.group(2)}" if match else "not found"
        summary.append((name, success, str(checkpoint)))

    report = [
        "# Отчёт: обучение PandaPickCube",
        "",
        "## Цель и методика",
        "",
        "Исследовано обучение робота Franka Panda захвату куба в симуляторе PandaPickCube "
        "методом PPO. Для каждого варианта выполнено обучение с одинаковым seed=1 и "
        f"{args.max_iters} итерациями; качество проверено на {args.episodes} эпизодах с seed=42.",
        "",
        f"Число параллельных сред: {args.envs} (для варианта num_envs_256 используется 256).",
        "",
        "## Результаты",
        "",
        "| Эксперимент | Успешные эпизоды | Checkpoint |",
        "|---|---:|---|",
    ]
    report.extend(f"| {name} | {success} | `{checkpoint}` |" for name, success, checkpoint in summary)
    parsed = []
    for name, success, _ in summary:
        match = re.fullmatch(r"(\d+)/(\d+)", success)
        if match:
            parsed.append((int(match.group(1)) / max(1, int(match.group(2))), name, success))
    if parsed:
        best = max(parsed)
        report.extend([
            "",
            "## Вывод",
            "",
            f"В этом запуске лучший результат показал вариант **{best[1]}**: "
            f"{best[2]} успешных эпизодов. Результаты относятся к фактическим параметрам "
            "этого запуска; при изменении числа сред, GPU или числа итераций сравнение следует трактовать с учётом этих условий.",
        ])
    report.extend(["", "Параметры оценки: " + str(args.episodes) + " эпизодов, seed=42."])
    report_path = Path("results_local") / "summary.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    (Path("results_local") / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\nSummary:", report_path)


if __name__ == "__main__":
    main()
