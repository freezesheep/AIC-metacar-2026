# AiC 智能驾驶仿真项目

用 PyCharm 打开含 `pyproject.toml` 的 **AiC** 文件夹，解释器选择 `.venv\Scripts\python.exe`。日常开发在 [代码](代码/README.md) 中进行。Git 仓库位于 **AiC 根目录**，只跟踪代码和文档；运行日志、截图、模型权重与素材由根目录 `.gitignore` 排除。

## 先选任务

| 要做的事 | PyCharm 运行配置 | 入口与说明 |
| --- | --- | --- |
| 运行单项或连续驾驶场景 | 算法库 | [main.py](代码/算法库/main.py) · [27 项任务索引](代码/算法库/README.md#任务索引) |
| 离线检查驾驶控制 | 算法库（离线演示） | [演示与测试](代码/算法库/README.md#快速开始) |
| 巡检停车区并提交违规车辆编号 | 停车区违规检测 | [main.py](代码/停车区违规检测/main.py) · [运行说明](代码/停车区违规检测/README.md) |
| 读取规则牌、巡检功能区并提交判定 | 功能区合规检测 | [main.py](代码/功能区合规检测/main.py) · [运行说明](代码/功能区合规检测/README.md) |
| 按文字指令导航和停车 | VLA 文本导航与门口停车 | [main.py](代码/文本导航与规范停车/main.py) · [运行说明](代码/文本导航与规范停车/README.md) |
| 采集园区路线与标牌 | VLA 低速动态采集 | [测绘说明](代码/文本导航与规范停车/README.md#低速动态测绘) |
| 协同调度两辆信号车和两辆运输车 | 厂仓物流协同运输 | [main.py](代码/厂仓物流协同运输/main.py) · [V2 启动与离线检查](代码/厂仓物流协同运输/README.md) |

## 首次使用

以下命令在 **AiC 根目录**的 PowerShell 中执行。已有可用的虚拟环境时直接复用。根目录的 `pyproject.toml` 只声明 Python 版本，五个工程各自维护 `requirements.txt`。厂仓物流自带离线依赖，选择对应配置即可启动。

```powershell
if (-not (Test-Path -LiteralPath '.\.venv\Scripts\python.exe')) {
    uv venv --python 3.12 .venv
}
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $python --version
uv pip install --python $python -r '.\代码\算法库\requirements.txt'
& $python -B '.\代码\算法库\main.py' list
& $python -B '.\代码\算法库\main.py' demo --speed 20
```

最后两条命令分别列出 27 项任务、运行不连接训练端的三段驾驶演示。当前 PyCharm 离线配置使用 `--speed 30`，该速度下有已知终点误差，详见[离线验证记录](代码/算法库/README.md#日志与验证)。安装感知或导航依赖时，将上面安装命令中的 `算法库` 换成对应任务目录。

## 文件放在哪里

- [代码](代码/README.md) 保存五个可运行工程、测试和[开发文档](代码/文档/算法修改与验收指南.md)。
- [测试代码](测试代码/) 保存独立实验与跨场景回归。[连续场景](测试代码/连续场景/README.md) 的历史回放取自 [fixtures](测试代码/连续场景/fixtures/)，地图测试还需要本机训练端资源。
- [任务独立代码](任务独立代码/) 是只读对照版本。维护时遵循[项目目录约定](代码/代码编写要求.md#项目目录约定)。
- [竞赛规则](附件：AIC·智能驾驶感知与决策仿真专项赛竞赛规则.md) · [任务清单](任务清单.md) · [VLA 评分规则](<VLA 场景任务说明与评分规则.pdf>) · [平台资料](参考资料_metacar-race_平台规则与易错点/)
- 当前源码以 [代码/算法库](代码/算法库/) 为准；历史压缩包和旧 Git 历史已移除。

## 仓库与运行产物

Git 仓库只提交代码和文档，`.gitignore` 排除以下内容，克隆后需按需生成或另行准备：

- 运行日志与输出：各工程的 `logs/`、`runs/`、`captures/`、`submissions/`、`output/`、`artifacts/`，以及 `*.log`、`*.jsonl`
- 虚拟环境与依赖：`.venv/`、`vendor/`、`.runtime/`
- 模型权重与数据：`models/`、`weights/`、`*.pt`、`*.onnx`、`*.whl`、`*.npz`
- 素材与运行截图：`视觉训练素材/`、`停车区违规检测_离线素材/` 及图片文件（`aic-figures/` 文档插图除外）

运行时算法库、停车区、功能区和文本导航将日志写入各自的 `logs/`。停车区和文本导航的正式运行记录在 `runs/`，功能区的判定与提交记录在 `submissions/`。厂仓物流将日志、轨迹和复盘统一写入 `runs/时间戳/`，首次启动会从 `vendor/` 的离线包展开 `.runtime/` 依赖。

历史运行日志和截图已经清理，旧批次多数只保留 JSON/HTML 报告与索引；`tests/`、`fixtures/`、`examples/`、`models/`、`surveys/` 测绘资料和文档插图仍然保留。依赖已删原图的回归用例已同步移除或改为跳过。`停车区违规检测第二版/dataset/` 已删除，复训前需按[训练说明](代码/停车区违规检测第二版/训练说明.md)重新生成数据集。运行所需的模型权重（各工程 `weights/`、`models/`）和离线素材仍保存在本机，不在 Git 中。
