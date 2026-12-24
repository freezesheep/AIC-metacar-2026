# AIC 场景算法库

`aic_algo` 为 AIC 智能驾驶仿真竞赛提供 27 个任务的控制器和统一运行入口。单项与连续场景共用 MetaCar 主循环，运行时按平台下发的子场景名选择算法。

[代码目录](../README.md) · [环境配置](#环境配置) · [快速开始](#快速开始) · [运行参数](#运行参数) · [任务索引](#任务索引) · [调参与回归](docs/调参与回归.md) · [Python 调用](#python-调用) · [日志与验证](#日志与验证)

[依赖版本清单](依赖版本清单.md) · [模型清单](模型清单.md) · [第三方资源与学生原创贡献说明](第三方资源与学生原创贡献说明.md)

## 环境配置

以下步骤适用于 Windows PowerShell。用终端进入 `AiC` 项目根目录，也就是包含 `pyproject.toml` 和 `代码` 文件夹的目录。

### 创建 Python 虚拟环境

1. 先运行 `uv --version` 检查 uv。若提示找不到命令，用 WinGet 安装 uv，安装完成后重新打开 PowerShell。[uv 安装文档](https://docs.astral.sh/uv/getting-started/installation/#winget)

   ```powershell
   winget install --id=astral-sh.uv -e
   ```

2. 项目要求 Python 3.12 或更高版本，推荐使用本项目已验证的 Python 3.12。以下命令在项目根目录创建 `.venv`，本机缺少 Python 3.12 时 uv 会下载。已有可用的项目 `.venv` 时可跳过创建，直接检查解释器版本。[uv 的 Python 管理文档](https://docs.astral.sh/uv/guides/install-python/)

   ```powershell
   if (-not (Test-Path -LiteralPath '.\.venv\Scripts\python.exe')) {
       uv venv --python 3.12 .venv
   }
   $python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
   & $python --version
   ```

完成后即可运行[离线演示](#快速开始)。后续命令直接调用项目解释器，无需激活虚拟环境。

### 安装 MetaCar SDK 和训练端

连接平台前，在 `AiC` 根目录安装算法库的依赖并检查 SDK。最后一行应输出 `0.4.0`。[依赖清单](requirements.txt)

```powershell
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
uv pip install --python $python -r '.\代码\算法库\requirements.txt'
& $python -c "from importlib.metadata import version; from metacar import SceneAPI; print(version('metacar'))"
```

首次使用训练端时，从元动力训练入口下载并安装启动器，再选择所需的**算法控制**场景，按平台提示下载场景资源。[元动力智能网联训练入口](https://www.i-mylab.com/icv/)

### 配置 PyCharm

1. 用 PyCharm 打开整个 `AiC` 目录。进入 Python Interpreter 设置，通过 **Add Interpreter → Add Local Interpreter** 选择已有解释器，指向项目根目录下的 `.venv\Scripts\python.exe`。[PyCharm 虚拟环境文档](https://www.jetbrains.com/help/pycharm/creating-virtual-environment.html)
2. 连接训练端选择 **算法库**（`metacar`）。现有 **算法库（离线演示）** 传入 `demo --speed 30`，可复现[终点误差](#日志与验证)。首次检查建议在终端使用 `demo --speed 20`。如果手动创建配置，将脚本设为 `代码/算法库/main.py`，工作目录设为 `代码/算法库`，解释器使用上一步选择的项目解释器。

## 快速开始

以下 PowerShell 命令从 `AiC` 项目根目录执行。

```powershell
Set-Location '.\代码\算法库'
$python = '..\..\.venv\Scripts\python.exe'

& $python main.py list
& $python main.py demo --speed 20
& $python -B -m unittest discover -s tests -t .
```

`list` 列出任务、别名和控制器。`demo` 在本地依次运行车辆直行、直角转弯和车辆变道，无需启动训练端。最后一条命令收集 [tests](tests/) 中的全部单元测试。单测某个模块时使用包名，例如 `& $python -B -m unittest tests.test_parallel_recovery`。

### 连接 MetaCar

打开本机 MetaCar 训练端并选好场景。在 `代码/算法库` 目录使用上面的 `$python` 运行对应命令，再在训练端启动仿真。

```powershell
# 连续场景，统一巡航目标设为 30 km/h
& $python main.py metacar --continuous --speed 30

# 单项场景，在训练端选择「平行车道泊车」，使用任务默认巡航速度
& $python main.py metacar --task '平行车道泊车' --speed 0
```

`--task` 用于校验并提示所填名称，实际算法由平台回传的 `scene_status.sub_scene_name` 决定。

## 运行参数

| 参数 | 行为 |
| --- | --- |
| `--speed <km/h>` | `demo` 和 `metacar` 的统一巡航目标。缺省读取 `CRUISE_SPEED_KMH`，当前为 `55`。传 `0` 沿用各任务默认值，其余取至少 `6` 的有限数值。 |
| `--continuous` | 显式使用连续场景入口。`metacar` 默认按连续场景运行。与 `--task` 同时传入时，程序仍校验任务名，随后按连续场景连接。 |
| `--log-interval <秒>` | 平台状态日志间隔，接受非负有限数值。默认 `0`，逐帧记录。 |
| `CURVE_LATERAL_ACCEL_MPS2` | `main.py` 中的统一道路弯速横向加速度限值，当前为 `3.5 m/s²`。设为 `0` 可停用该固定限值。 |
| `HILL_START` | [main.py](main.py) 顶部的 D 挡上坡起步参数。连续场景坡后接管、上下坡驻车的坡中恢复和斜坡泊车共用。 |

实际目标车速仍受限速牌、路线曲率、前车、信号灯和停车要求约束。连续场景中，02、04、16、21–24 按各自任务要求停车或泊车，其余任务以通过检查点为目标，并按下一元素的入口条件预留减速距离。平台负责场景计时与超时重开。[启动参数](main.py) · [速度与终点适配](aic_algo/core/adapters.py) · [连续场景调度](aic_algo/core/dispatcher.py)

### 常用调参入口

[main.py](main.py) 开头可直接调整巡航速度、弯速限制、日志间隔和坡道起步。连续场景从上坡驻车放行后，确认 D 挡即给油，正常起步制动为零。`HILL_START.launch_throttle=0.0172` 只设置首脚开度，随后根据实际提速、踏板回显和近期加速度峰值调油。缓坡、后溜、跟车与停车要求会影响实际输出，详见[调参与回归](docs/调参与回归.md)。

分场景查看参数、日志关键词和复测命令。

[车辆变道低速恢复](docs/调参与回归.md#车辆变道低速恢复) · [坡道起步调参](docs/调参与回归.md#坡道起步调参) · [辅路驶入、驶出起步](docs/调参与回归.md#辅路驶入驶出起步) · [平行泊车进场与滑停重启](docs/调参与回归.md#平行泊车进场与滑停重启) · [绕障后垂直泊车](docs/调参与回归.md#绕障后垂直泊车)

## 任务索引

点击任务名查看 `controller.py`。模块名位于 `aic_algo.tasks` 下，任务名和别名以注册表为准。[任务注册表](aic_algo/core/registry.py)

| 编号 | 任务 | 模块 | 适配类型 |
| --- | --- | --- | --- |
| 01 | [车辆直行](aic_algo/tasks/straight_drive/controller.py) | `straight_drive` | `start_end` |
| 02 | [车辆停止](aic_algo/tasks/stop_control/controller.py) | `stop_control` | `start_end` |
| 03 | [车辆跟随](aic_algo/tasks/follow_control/controller.py) | `follow_control` | `start_end` |
| 04 | [车辆紧急停止](aic_algo/tasks/emergency_stop/controller.py) | `emergency_stop` | `start_end` |
| 05 | [直角转弯](aic_algo/tasks/right_turn/controller.py) | `right_turn` | `path` |
| 06 | [U型弯](aic_algo/tasks/u_turn/controller.py) | `u_turn` | `path` |
| 07 | [连续转弯](aic_algo/tasks/continuous_turn/controller.py) | `continuous_turn` | `path` |
| 08 | [环形转弯](aic_algo/tasks/ring_turn/controller.py) | `ring_turn` | `path` |
| 09 | [限速行驶](aic_algo/tasks/speed_limit/controller.py) | `speed_limit` | `path` |
| 10 | [匝道行驶](aic_algo/tasks/ramp_drive/controller.py) | `ramp_drive` | `path` |
| 11 | [车辆变道](aic_algo/tasks/lane_change/controller.py) | `lane_change` | `path` |
| 12 | [辅路驶入驶出](aic_algo/tasks/side_road/controller.py) | `side_road` | `path` |
| 13 | [环岛驶入驶出](aic_algo/tasks/roundabout/controller.py) | `roundabout` | `path` |
| 14 | [左侧车道超车](aic_algo/tasks/overtake/controller.py) | `overtake` | `path` |
| 15 | [复杂路况超车](aic_algo/tasks/complex_overtake/controller.py) | `complex_overtake` | `path` |
| 16 | [上下坡驻车](aic_algo/tasks/hill_parking/controller.py) | `hill_parking` | `hill` |
| 17 | [丁字路口通行](aic_algo/tasks/junction/controller.py) | `junction` | `path` |
| 18 | [十字路口通行](aic_algo/tasks/crossroad/controller.py) | `crossroad` | `intersection` |
| 19 | [无保护左转](aic_algo/tasks/unprotected_left_turn/controller.py) | `unprotected_left_turn` | `intersection` |
| 20 | [有行人右转](aic_algo/tasks/pedestrian_right_turn/controller.py) | `pedestrian_right_turn` | `intersection` |
| 21 | [垂直车道泊车](aic_algo/tasks/perpendicular_parking/controller.py) | `perpendicular_parking` | `parking` |
| 22 | [平行车道泊车](aic_algo/tasks/parallel_parking/controller.py) | `parallel_parking` | `parking` |
| 23 | [异形车道泊车](aic_algo/tasks/angled_parking/controller.py) | `angled_parking` | `parking` |
| 24 | [斜坡泊车](aic_algo/tasks/slope_parking/controller.py) | `slope_parking` | `slope` |
| 25 | [绿灯禁行](aic_algo/tasks/green_no_entry/controller.py) | `green_no_entry` | `green` |
| 26 | [车辆汇入](aic_algo/tasks/merge/controller.py) | `merge` | `merge` |
| 27 | [车辆切出](aic_algo/tasks/cut_out/controller.py) | `cut_out` | `path` |

## Python 调用

在算法库目录运行以下示例，构造直角转弯控制器并更新一帧。坐标、速度、航向和时间分别使用 m、m/s、rad 和 s。

```python
from aic_algo import create_controller, make_settings
from aic_algo.tasks.right_turn.controller import PolylinePath, VehicleState

path = PolylinePath([(0.0, 0.0), (60.0, 0.0), (60.0, -30.0)])
settings = make_settings("直角转弯", cruise_speed_kmh=22.0)
controller = create_controller("直角转弯", path=path, settings=settings)
state = VehicleState(x=0.0, y=0.0, yaw_rad=0.0, speed_mps=0.0)
control = controller.update(state, elapsed_s=0.0, step_s=1 / 30)
print(control.phase, control.throttle, control.brake, control.steering)
```

`get_task(name)` 可查询任务描述，`TASKS` 可遍历注册表。直接调用时，构造参数和 `update` 签名以任务控制器为准。接入平台数据时，可用 `build_adapter(spec, context)` 创建适配器，由 `adapter.update(state, elapsed_s, step_s, message)` 返回统一的 `Command`。[公开 API](aic_algo/__init__.py) · [状态与指令模型](aic_algo/core/model.py)

## 公共模块

| 位置 | 职责 |
| --- | --- |
| [`runner.py`](aic_algo/core/runner.py) | 连接 MetaCar、读取平台帧、下发控制和写入日志。 |
| [`dispatcher.py`](aic_algo/core/dispatcher.py) | 识别子场景切换和重开，管理元素计时、带速接管与下一元素入口限速。 |
| [`adapters.py`](aic_algo/core/adapters.py) | 将路线、障碍物、信号灯及车位信息转成任务输入。常规适配失败时尝试任务 27 的路线跟随，参考线也无法建立时制动保持。泊车和斜坡泊车适配构建失败时直接制动保持。 |
| [`geometry.py`](aic_algo/core/geometry.py)、[`lane_reference.py`](aic_algo/core/lane_reference.py)、[`curve_planning.py`](aic_algo/core/curve_planning.py) | 路线投影、车道参考线和曲率速度规划。 |
| [`longitudinal.py`](aic_algo/core/longitudinal.py)、[`launch.py`](aic_algo/core/launch.py)、[`speed_cap.py`](aic_algo/core/speed_cap.py) | 公共踏板控制、静止起步及已启用任务的临界车速处理。 |
| [`demo.py`](aic_algo/core/demo.py)、[`tests/test_library.py`](tests/test_library.py) | 离线连续场景模型和算法库回归测试。 |

## 日志与验证

平台日志写入 `logs/algorithm_*.log`。排查时先定位元素和阶段，再对照目标车速、实测车速、剩余距离、横偏，以及油门、刹车、转向和挡位的指令与回显。

日志保留「速率变化」字段名，数值为有向纵向加速度 `(v当前 − v上一帧) / Δt`，车头方向为正。纵向速度优先取平台主车速度原值，缺失时取 GNSS 的 `vel_x`。仅使用同一元素内 `0 < Δt ≤ 0.20 s` 的连续帧，首帧及中断显示「—」。区间与全程峰值取每帧差分结果的绝对值。在完整项目根目录运行 `& .\.venv\Scripts\python.exe -B .\测试代码\连续场景\坡道起步回归.py --shifts` 可检查最新实跑日志的换挡峰值、首次给油和首次油门回显时刻。旧日志用 GNSS 和记录时刻估算，评分与告警以训练端为准。

2026-12-20 使用 Python 3.12.13 在本机离线复测。`demo` 的结果来自简化动力模型，不能代替训练端评分。

| 检查 | 结果 | 用时 | 终点误差 | 加速度绝对值峰值 |
| --- | --- | ---: | ---: | ---: |
| `main.py demo --speed 20` | 通过 | 36.10 s | 0.02 m | 2.47 m/s² |
| `main.py demo --speed 30` | 未通过，终点误差过大 | 34.40 s | 6.44 m | 4.91 m/s² |
| `main.py demo`（默认 55 km/h） | 未通过，超时 | 200.00 s | 77.12 m | 4.90 m/s² |

`main.py list` 列出了 27 个任务，`python -B -m unittest discover -s tests -t .` 共 410 项通过。另用数值样本和本机地图验证了平行泊车的 270 组起步和 8 组完整入位。坡道压力测试的部分模拟工况仍有后溜，需结合新日志复核。

排查与验收步骤见[算法修改与验收指南](../文档/算法修改与验收指南.md)。历次起步、超车、泊车及场景交接的参数变化见[修改记录](docs/修改记录.md)。其中的历史文件名和行号用于辨认批次。已清理的日志无法直接打开。
