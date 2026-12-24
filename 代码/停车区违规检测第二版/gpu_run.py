"""PyCharm 用项目解释器启动此入口，实际任务运行在独立 CUDA 环境。"""
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    python = Path(os.environ.get("AIC_PARKING_PYTHON", "D:/AiC-parking-v2-runtime/.venv/Scripts/python.exe"))
    if not python.is_file():
        raise SystemExit(f"找不到第二版解释器 {python}，请在运行配置中设置 AIC_PARKING_PYTHON")
    args = sys.argv[1:]
    if args == ["--self-test"]:
        command = ["-m", "unittest", "discover", "-v"]
    elif args == ["--benchmark"]:
        command = ["benchmark_async.py", "--device", "torch"]
    else:
        command = ["live_patrol.py", *args]
    # 不把项目解释器的 site-packages、激活脚本或 IDE 导入路径混到 CUDA 环境。
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV")}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    print(f"第二版运行环境 {python}", flush=True)
    return subprocess.run([str(python), "-B", *command], cwd=root, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
