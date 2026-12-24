# 厂仓物流协同运输 · V2-R2

[代码目录](../README.md) · [入口](main.py) · [调度策略](config/strategy.json) · [车辆参数](config/vehicle.json) · [原版说明与历史复盘](第二版说明.md)

## 在 PyCharm 启动

1. 打开 AiC 项目，选择 **厂仓物流协同运输**，点击运行。默认 `--mode 2+2`，对应 V2 的两辆信号车和两辆运输车。
2. 控制台显示“等待元动力厂仓物流训练场景连接”后，在训练端启动对应的 V2 新局。默认监听 `127.0.0.1:9100`，等待期间会一直保持运行。
3. 在本目录的 `runs/时间戳/` 查看 `run.log`、`trace.jsonl` 和 `复盘.md`。要结束等待，可在控制台按 Ctrl+C。

运行配置使用 AiC 的 `.venv\Scripts\python.exe`，工作目录为 `代码/厂仓物流协同运输`。入口会校验 [vendor](vendor/) 里的离线包，并在本目录的 `.runtime/` 展开适配当前解释器的依赖。Windows x64 标准版 CPython 3.12、3.13、3.14 均有对应依赖，首次启动需要目录可写。`.runtime/` 已在清理时删除，下次启动会自动重建；`vendor/` 与 `.runtime/` 都不随 Git 提交，克隆后需另行准备离线包。

## 离线检查与其他模式

在 `代码/厂仓物流协同运输` 打开 PowerShell。以下检查加载两种调度器，打印“离线检查通过”后退出，不连接平台。

```powershell
$python = '..\..\.venv\Scripts\python.exe'
& $python -X utf8 -B -u .\main.py --mode 2+2 --check
```

如需运行 V1 的一辆信号车和一辆运输车，在同一终端执行 `& $python -X utf8 -B -u .\main.py --mode 1+1`，随后在训练端选择 V1。两种模式共用默认端口，一次只运行一局。

[verify_r2.py](verify_r2.py) 专用于历史批次 `20261220_095337_387127`，需要该轮完整数据。原版说明中的这条回放命令使用作者机器上的路径，当前导入包中未包含该批次。
