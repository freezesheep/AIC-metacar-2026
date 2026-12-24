"""从随包提供的 Windows wheel 加载依赖，保持系统与用户环境不变。"""

import hashlib
import importlib.util
import json
import sys
import sysconfig
import tempfile
import time
import zipfile
from pathlib import Path


def runtime_path():
    root = Path(__file__).resolve().parent
    py = f"cp{sys.version_info.major}{sys.version_info.minor}"
    supported = (
        sys.implementation.name == "cpython"
        and sysconfig.get_platform() == "win-amd64"
        and not sysconfig.get_config_var("Py_GIL_DISABLED")
        and py in {"cp312", "cp313", "cp314"}
    )
    if not supported:
        modules = ("metacar_multiagent", "metacar", "numpy", "pydantic", "cv2", "shapely")
        if all(importlib.util.find_spec(name) for name in modules):
            return str(root)
        raise SystemExit(
            "请使用 Windows x64 标准版 Python 3.12、3.13 或 3.14，或在当前环境安装 requirements.txt 中的依赖。"
        )

    vendor = root / "vendor"
    try:
        lock = (vendor / "wheels.json").read_bytes()
        tag = hashlib.sha256(lock).hexdigest()[:12]
        target = root / ".runtime" / f"{py}-{tag}"
        if target.is_dir():
            return str(target)

        print(
            f"首次运行，正在离线准备 Python {sys.version_info.major}.{sys.version_info.minor} 依赖…",
            flush=True,
        )
        target.parent.mkdir(exist_ok=True)
        # 随包的 wheel 均可直接作为库展开，无安装脚本和 .data 重定位项。
        suffixes = ("-py3-none-any.whl", "-cp37-abi3-win_amd64.whl", f"-{py}-{py}-win_amd64.whl")
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            stage = Path(temp) / "packages"
            stage.mkdir()
            for name, expected in json.loads(lock).items():
                if not name.endswith(suffixes):
                    continue
                wheel = vendor / name
                with wheel.open("rb") as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                        raise SystemExit(f"依赖文件 {name} 校验失败，请重新完整解压压缩包。")
                    source.seek(0)
                    with zipfile.ZipFile(source) as archive:
                        archive.extractall(stage)
            # 只有全部校验且展开成功才启用。并发启动时复用先完成的目录。
            # Windows 刚写入的 DLL 可能短时被占用，仅重试当前目录的提交。
            for attempt in range(7):
                try:
                    stage.rename(target)
                    break
                except (FileExistsError, PermissionError):
                    if target.is_dir():
                        break
                    if attempt == 6:
                        raise
                    time.sleep(0.06 * 2**attempt)
        return str(target)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise SystemExit(
            f"离线依赖准备失败。请将完整压缩包解压到可写目录，保留 code\\vendor。\n{exc}"
        ) from exc
