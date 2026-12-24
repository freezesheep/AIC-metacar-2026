"""在训练环境用文本导航域数据微调 YOLO11n-seg（parking.onnx 对应网络），并导出候选 ONNX。

需用带 CUDA PyTorch 与 Ultralytics 的训练解释器运行（例如 D:/AiC-parking-v2-training/.venv）：

    & D:/AiC-parking-v2-training/.venv/Scripts/python.exe -B vision_training/train_parking.py ^
        --workdir D:/AiC-textnav-training --epochs 8 --batch 16

输出：
    <workdir>/runs/<name>/weights/best.pt  last.pt  results.csv
    <workdir>/candidate/parking_textnav.onnx  与 model.json（含 sha256）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARKING_V2 = ROOT.parent / "停车区违规检测第二版"
SIZE = 448
SEED = 4341


def apply_system_proxy():
    """未显式设置代理环境变量时，读取 Windows 系统代理（如 Clash Verge 127.0.0.1:7897）。"""
    if any(os.environ.get(name) for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")):
        return
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Internet Settings") as key:
            enabled = winreg.QueryValueEx(key, "ProxyEnable")[0]
            server = winreg.QueryValueEx(key, "ProxyServer")[0]
        if enabled and server:
            url = server if "://" in server else "http://" + server
            for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
                os.environ[name] = url
            print(f"使用系统代理 {url}", flush=True)
    except OSError:
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description="文本导航域 YOLO11n-seg 微调")
    parser.add_argument("--workdir", type=Path, default=Path("D:/AiC-textnav-training"))
    parser.add_argument("--start", type=Path, default=None,
                        help="起始权重，默认停车区第二版 weights/parking.pt（域适配第一阶段最佳）")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr0", type=float, default=0.0006)
    parser.add_argument("--name", default="textnav_refine")
    parser.add_argument("--export-only", action="store_true", help="只导出已有 best.pt")
    args = parser.parse_args(argv)
    workdir = args.workdir.resolve()
    config_dir = workdir / ".config"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("COMET_MODE", "DISABLED")
    apply_system_proxy()

    import torch
    from ultralytics import YOLO, settings

    settings.update({"sync": False, "wandb": False, "comet": False, "mlflow": False, "clearml": False})
    out = workdir / "runs" / args.name
    if not args.export_only:
        start = args.start or (DEFAULT_PARKING_V2 / "weights" / "parking.pt")
        if not start.is_file():
            raise FileNotFoundError(f"起始权重不存在：{start}")
        if not torch.cuda.is_available():
            raise RuntimeError("训练需要 CUDA 显卡与 CUDA 版 PyTorch")
        # Ultralytics 的 AMP 检查会在当前目录查找/下载 yolo11n.pt；网络受限时先复制本地已有的权重，
        # 避免训练前卡在 GitHub 下载。
        amp_probe = Path.cwd() / "yolo11n.pt"
        if not amp_probe.is_file() or amp_probe.stat().st_size < 5_000_000:
            for candidate in (DEFAULT_PARKING_V2 / "weights" / "yolo11n.pt",
                              Path("D:/AiC-parking-v2-training/weights/yolo11n.pt")):
                if candidate.is_file() and candidate.stat().st_size >= 5_000_000:
                    shutil.copyfile(candidate, amp_probe)
                    break
        print(f"GPU: {torch.cuda.get_device_name(0)}  起始权重: {start}", flush=True)
        model = YOLO(str(start))
        torch.set_num_threads(3)
        model.train(
            data=str(workdir / "data.yaml"), project=str(workdir / "runs"), name=args.name,
            exist_ok=True, epochs=args.epochs, imgsz=SIZE, batch=args.batch, device=0, workers=0,
            cache=False, seed=SEED, deterministic=True, optimizer="AdamW", lr0=args.lr0, lrf=0.10,
            cos_lr=True, warmup_epochs=1.0, amp=True, plots=False, verbose=True, save=True,
            patience=8, mosaic=0.0, close_mosaic=0, translate=0.04, scale=0.15,
            hsv_h=0.01, hsv_s=0.20, hsv_v=0.20, fliplr=0.5, flipud=0.0, mask_ratio=2,
            overlap_mask=True, freeze=0,
        )
        out = Path(model.trainer.save_dir)
    best = out / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"未找到训练产物 {best}")

    import onnx

    exported = YOLO(str(best)).export(
        format="onnx", imgsz=(SIZE // 2, SIZE), opset=17, device="cpu", dynamic=True,
        batch=1, simplify=False, half=False, nms=False,
    )
    onnx.checker.check_model(str(exported))
    candidate = workdir / "candidate"
    candidate.mkdir(parents=True, exist_ok=True)
    dest = candidate / "parking_textnav.onnx"
    shutil.copyfile(exported, dest)
    shutil.copyfile(best, candidate / "parking_textnav.pt")
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    names = YOLO(str(best)).names
    (candidate / "model.json").write_text(json.dumps({
        "model": "YOLO11n-seg", "classes": names, "input_rgb": [SIZE // 2, SIZE],
        "top_crop_fraction": 1 / 3, "sha256": sha, "source": f"{args.name}/best.pt",
        "start": str(args.start or (DEFAULT_PARKING_V2 / "weights" / "parking.pt")),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"候选 ONNX: {dest}\nsha256: {sha}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
