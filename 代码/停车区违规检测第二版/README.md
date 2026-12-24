# 停车区违规检测第二版 · 单轮巡检与编号上报

单轮巡检沿途积累车位与贴纸证据。全部静止车辆的编号一一确定后立即结束巡检，允许唯一缺号通过排除法确定。车辆先驶离来车通道，安全停稳并收到 P 挡回显后只提交一次违规名单。编号尚未齐全时优先顺路读号，连续没有新发现会重估前方路线。详见[提前结束条件和离线对照](violations/README.md#提前结束条件)和[车辆编号复核页](output/violations/index.html)。

已接入[银色小车环线预测](planning/README.md#银色小车的重复路线)。[双环路线和第 598 帧的预测对比](artifacts/traffic/route_check.png)展示了同一辆车在弯道前的两种预测。该模型仅使用历史相机记录拟合。场景或观测不匹配时继续使用通用实时预测。

历史照片经多帧校准后可继续预测暂时看不见的银车。没有可靠运动证据时不创建额外车身占用。近车突然丢失或主车被推挤时会复核前方路面和 GNSS 位移，详见[近车保护和离线测试](patrol/README.md#近车丢失和推挤保护)。

## PyCharm 实时运行

PyCharm 只保留一个配置 **停车区违规检测第二版**。当前参数为 `--live --device torch --submit`。该配置连接单场、控制车辆、存图并启用一次提交。看到 GPU 型号、“启用一次提交”及“等待 MetaCar”后再开始仿真。

巡检、编号复核和安全驻车完成后最多提交一次。若只需预览，可在同一配置的脚本参数中移除 `--submit`。离线自检和延迟测试可在第二版目录运行 `python -B gpu_run.py --self-test` 或 `python -B gpu_run.py --benchmark`。

[专用启动入口](gpu_run.py)通过运行配置里的 `AIC_PARKING_PYTHON` 调用独立 Python 3.12 环境，项目默认解释器保持原样。车辆、路障主网络使用 PyTorch CUDA，路面、微小路锥复核、编号 OCR 和规划使用 CPU。显式指定 `--device torch` 后，GPU 初始化失败会在连接前报错。手工使用 `--device auto` 会优先选择可用的 PyTorch CUDA，否则选择 CPU。详见[异步运行和时延指标](patrol/README.md)。

在第二版目录也可直接运行以下命令。

```powershell
$py = "D:/AiC-parking-v2-runtime/.venv/Scripts/python.exe"
& $py -B benchmark_async.py --device torch
& $py -B live_patrol.py --live --device torch
& $py -B live_patrol.py --live --device torch --submit
```

第一条 Python 命令用于历史回放。第二、三条会控制仿真车辆，请只运行需要的模式。日志位于 `output/live`。合成任务闭环用 `& $py -B -m violations.evaluate`。

## 查看实跑画面与识别结果

训练和正式提交时均默认保存四路原图。正常结束后打开 [output/live](output/live) 下本次时间戳文件夹中的 `index.html`。输入日志中的 `plan_seq` 查看对应规划的源画面，输入 `vision_seq` 查看当时最新感知。可隐藏检测框、点击查看原始 PNG，并核对目标速度和轨迹状态。跳过的帧会定位到就近记录，注意核对页上实际帧号。

- `frames/` 按相机和采集帧号保存无标注 PNG。重复画面引用同一个文件。相机 0、1、2、3 依次是前、右、左、后。
- `samples/` 保存每组图像的文件名、实际采集时间、相机标定、车身状态及同帧检测和预测。感知帧号与日志行号可能不同。也能用 `main.py --run 采集目录 --perception-only` 重新推理。
- 规划延迟达到软时限的 85% 或 125% 时，普通画面分别按至少 0.2 秒或 0.4 秒间隔存档。负载下降后延迟半秒再恢复。首尾画面、新出现的移动目标和危险警告优先保存。存图降频不改变感知输入。
- `<时间戳>.submission.json` 的 `capture` 记录目录、存图数、跳过组数和错误信息。`dropped_samples` 包含主动限流的 `throttled_samples`。队列满时跳过当组存档，空间低于 2 GiB 或写盘出错时停用本轮存图，保留已有文件。手动强停进程可能没有生成索引，已保存的照片和样本仍可读取。
- 可用 `--capture-root D:/AiC-parking-photos` 更换保存位置，或用 `--no-images` 关闭本次存图。历史场次不会被自动删除。

历史批次的 `output/` 原图和预览图已清理，只保留 HTML 报告、JSON/JSONL 数据和本文中的预览图；重新运行会在新的时间戳目录生成原图。

打开[巡检闭环回放](output/patrol/index.html)查看完整路线、实时引导、车辆速度和加速度。可以跳转到改道时刻和峰值，最后一个场景演示挂 P 后发现来车、重新挂 D 脱离并再次驻车。详见[巡检使用说明与离线验证](patrol/README.md)。

打开 [后车追近时转移停车位置](output/sim_park_rear/index.html) 看合成闭环演示，或从 [20:21 第 113 帧](output/20261223_202145_411948/planning/index.html#113) 查看历史迎面车风险。页面支持逐帧切换和未来时间推演。详见[时空规划说明及测试报告](planning/README.md)。

直接打开 [碰撞片段回放](output/demo/index.html) 即可用方向键逐帧查看前、右、左、后相机和俯视图。另有 [12 月 23 日 19:44 全程回放](output/20261223_194411_439493_0_end_step25/index.html) 和 [20:21 全程回放](output/20261223_202145_411948_0_end_step2/index.html)。两轮全程每组均推理，网页分别每 25 组、每 2 组展示一张预览。逐帧数据均保存在相应的 `frames.jsonl`。

默认入口 `main.py` 继续做离线感知和局部规划。单场巡检使用 `live_patrol.py`，运行时不依赖原版代码。旧项目仅在准备数据、校验车模和回放指定历史轮次时提供原始输入。

![第 117 帧的迎面银车与俯视图](output/demo/preview/00117.jpg)

## 启动

在第二版目录直接运行 [main.py](main.py)，默认使用自带的 23 组照片，输出到 [output/demo](output/demo)。本机建议用已有训练解释器运行 GPU 版。项目原有解释器走 CPU 路径，两者使用相同的预处理、检测解码和时序融合。运行时无需联网。

模型权重（`weights/`、`models/`）、自带示例照片（`demo/`）、测试集（`audit/`）和训练资料（`artifacts/`、`surface/`）保存在本机，不随 Git 提交。训练数据集 `dataset/` 已清理，复训前按[训练说明](训练说明.md)重建；正常推理和运行无需该目录。

```powershell
$gpu = "D:/AiC-parking-v2-training/.venv/Scripts/python.exe"
$cpu = "../../.venv/Scripts/python.exe"
& $gpu -B main.py
& $gpu -B main.py --run 20261223_202145_411948
& $gpu -B main.py --run 20261223_202145_411948 --every 2
& $gpu -B main.py --run 20261223_194411_439493 --every 25
& $cpu -B main.py --device cpu
```

`--run` 也可传入带 `samples/` 与 `frames/` 的采集目录绝对路径。可用 `--start 105 --stop 128` 选择区间，结束帧不计入。`--every 0` 只写逐帧数据和耗时。默认 `--device auto`，当前解释器具备 PyTorch CUDA 和 Ultralytics 时选择 `torch`，否则使用 `cpu`。可显式选择设备。原来的 `cuda` 选项使用 ONNX Runtime GPU，在本机出现卷积回退，测试采用 `torch`。CPU 的每个主网络默认四线程，`--threads 1` 切换为串行。同样参数再次运行会更新同名输出。

命令行默认启动规划，输出在每轮回放下的 `planning` 子目录。可用 `--goal X Y` 指定世界坐标引导点，或 `--park-from 110` 从第 110 帧起请求就近停靠。`--perception-only` 单独回放感知。程序调用方式见 [Planner 接口](planning/README.md)。

## 模型与接口

| 模块 | 输入与输出 |
| --- | --- |
| [实例分割](detector.py) | 对 640×480 相机画面裁去上部三分之一，按 512×256 送入 [YOLO11n-seg ONNX](weights/parking.onnx)。返回 vehicle、cone、barrier 的置信度、像素框和可见轮廓。[车辆去重](vehicle_filter.md) 综合掩码、底边、高度和截断情况，保护远处相邻车辆。 |
| [专项路障检测](obstacles.py) | 使用 [专项模型](weights/obstacles.onnx) 识别锥桶、水马、钢护栏、围栏和警示板。[小目标复核](tiny_cones.py) 用 [局部模型](weights/tiny_cones.onnx) 补检微小锥桶。隔离设施的具体类型见检测框的 `subtype`，分类不确定时为 `unspecified`。 |
| [地面分类](surface/README.md) | 使用 [地面权重](surface/surface.npz) 输出未知、可见地面、黄线、白线。优先遮蔽目标框。黄色像素表示标线证据，不能单独代表整片禁停区。 |
| [跨相机跟踪](fusion/README.md) | 结合相机标定、主车定位及时间，把框底投影到近似地平面。合并跨镜头观测，按相机跳过重复画面，估计世界位置、动静、速度和不确定度。输出 0.5、1、2 秒的直行、变速或转弯预测和每格 0.2 米的局部占用图。 |
| [离线接口](pipeline.py) | 对一轮样本复用同一个 Perception 实例，按时间调用 `process(sample, frames)`。照片使用字符串相机 ID 映射到原始 uint8 BGR 数组。 |

```python
from pipeline import Perception

vision = Perception(device="auto")
# 在帧循环内使用同一个 vision，sample 为当前采集 JSON，frames 为相机图像字典
result = vision.process(sample, frames)
targets = result["detections"]
tracks = result["tracks"]
occupancy = vision.fusion.grid.copy()
preview = vision.render(frames, result)
# 整轮结束后调用一次
vision.close()
```

银色只是评估用的外观属性。车身颜色不能推断动静，读取速度前应判断 `motion`、`partial`、`missed_s` 和 `sigma_m`。轨迹编号是单次回放的临时 ID，与车身编号无关。不同起始帧会产生不同 ID。车轮接地点和车身尺寸采用近似值，没有真实位置及速度标注，不能将预测解释为可安全通过的结论。

## 时空规划离线验证

96 个常规模拟场景均完成通行或安全停靠，另 8 个无解窄道场景全部告警，紧急制动后仍遭碰撞。历史采集的 828 组里，766 组生成候选，62 组未找到满足约束的路线，不能把无解当作停车许可。以下推理和识别对照保留自先前的感知专项测试，规划耗时另见[本次报告](planning/README.md)。

## 推理速度和多帧融合

[多帧关联与预测报告](fusion/README.md)包含算法、模拟测试和实采投影对比。跟踪器在同一时刻联合分配多个目标，根据完整观测、置信度和测量精度累计确认。对移动目标，分别验证转弯、加速和制动趋势，间歇丢帧时只外推缺失的时间段。高帧率下保留较长历史，避免只用最近半秒判断运动。

- 96 轮多目标模拟中，轨迹身份切换从 102 次降到 19 次，遮挡后同编号恢复从 184/198 提高到 195/198，静止误判运动从 12/3474 减至 5/3474。已确认轨迹的匹配覆盖从 8828/8841 变为 8826/8841。
- 108 条模拟轨迹的 2 秒位置误差从 0.9462 降至 0.8829 米。加速和转弯改善较大，制动和直行略有退步。两轮实采大位移子集的未来投影偏差从 1.4544、1.2196 降至 1.3783、1.2023 米。实采缺少真实位置和身份标注，无法确认实际避让效果。
- 20:21 回放中迎面车在第 108–124 组保持轨迹 35，第 119 组为重复画面，第 125 组因车身截断而转为未知。短演示中对应轨迹为 4。回放页显示每组的推理设备和耗时、完整观测次数、当前框是否截断、是否为外推。

### 本机四路感知用时

| 采集时段 | 全部组数 | 四路均更新，去首帧 | 之前 CPU | 本次 CPU | 本次 RTX 4060 Laptop |
| --- | ---: | ---: | ---: | ---: | ---: |
| 19:44 | 698 | 340 | 117.55 / 139.53 | 82.47 / 96.27 | 42.11 / 47.18 |
| 20:21 | 130 | 82 | 112.35 / 135.43 | 80.64 / 93.61 | 42.09 / 48.66 |

表内为 P50 / P95，单位毫秒。两轮共 828 组，均无感知警告。计时覆盖图像摘要、检测、地面、融合与跟踪，不含读取、绘制和平台通信。首次启动 GPU 模型及预热约 3.43 秒，实际使用应在开始接收连续画面前初始化。不同负载下耗时有波动。地面分类和检测并行，因此逐帧的 `surface_ms` 只含等待剩余地面任务和遮罩处理的时间。

[CPU 复核](artifacts/temporal_cpu/checks.json)和 [GPU 复核](artifacts/temporal_torch/checks.json)按相机、时刻、类别和子类，对每个新画面以 IoU ≥ 0.5 一对一匹配。2193 张新画面的 6668 个基准框均可配对，无额外框。该指标用于核对加速前后一致性。另用下文 126 张标注图检查，车辆 351/363、银灰车 107/113、常规锥桶 38/39、微小锥桶 5/8，两种设备均保持原命中数。处理过程中没有主动跳过新画面。

### 部署和复测

- [推理实现](inference.py)在 CPU 上并行处理整图、局部锥桶、路障和地面。微小路锥先检查正向图块，只有可能通过双向门限的窗口才再做镜像复核。不会用旧帧替代本次的新画面。
- GPU 使用校验过的 [车辆权重](weights/parking.pt) 和 [路障权重](weights/obstacles.pt)。卷积采用 FP32，关闭图捕获期间的 TF32，避免门限附近的检测结果改变。CUDA 图复用常见的整图和局部输入尺寸，缺相机时只解码有效行。其他尺寸按实际批次执行。小目标模型和地面分类仍由 CPU 处理。
- CPU 环境见 [requirements.txt](requirements.txt)。GPU 使用 [训练环境](requirements-train.txt) 中的 PyTorch 2.8.0+cu126 与 Ultralytics 8.3.234。换电脑需修改上述解释器路径。重训主网络时需要同步导出 ONNX 并更新 `inference.py` 里的 PyTorch 权重摘要。
- [离线对照工具](evaluate_realtime.py)从 `artifacts/temporal_baseline` 读取修改前的第二版结果。下面的复测命令会在 `artifacts/temporal_cpu` 和 `artifacts/temporal_torch` 中生成回放记录，不影响上方的可视化页面。

```powershell
& $gpu -B -m unittest discover -v
& $cpu -B -m fusion.evaluate_association
& $cpu -B -m fusion.evaluate_motion
& $cpu -B evaluate_realtime.py --device cpu --replay
& $gpu -B evaluate_realtime.py --device torch --replay
```

## 检测模型的历史对照

训练、数据来源、复现步骤和模型限制见[基础训练说明](训练说明.md)、[路障训练与回归](路障训练与回归.md)和[轨迹预测评测](fusion/README.md)。本节保留上次增加路障和去重模块前后的结果。本次时序和速度改动以表中“改动后”为基准，原版代码未参与推理。

### 实采图回归

12 月 23 日两轮采集共抽取 126 张图。按同类框 IoU ≥ 0.5 一对一匹配，车辆宽至少 20 像素，常规路锥和隔离设施宽至少 10 像素。6–9 像素的路锥只在新增 66 张中补标，单独匹配。宽度是表观尺寸，不能直接换算为距离。同一辆车在不同图中可以多次计数。

| 目标 | 改动前命中 | 改动后命中 | 未匹配预测变化 |
| --- | ---: | ---: | ---: |
| 车辆 | 351/363 | 351/363 | 56 → 29 |
| 其中银灰车 | 107/113 | 107/113 | 仅标注外观，模型不输出颜色 |
| 常规路锥 | 34/39 | 38/39 | 0 → 2 |
| 微小路锥 | 3/8 | 5/8 | 未独立统计 |
| 隔离设施 | 无正例 | 无正例 | 1 → 3 |

车辆精确率从 86.24% 提高至 92.37%，召回率保持 96.69%。仍有遮挡、车身碎片和相邻远车粘连。复核样本分为[原 36 张](artifacts/audit_summary.json)、[补充 24 张](artifacts/blind_summary.json)、[新增 40 张](artifacts/new_comparison.json)及[新增 26 张](artifacts/final_comparison.json)。四组都已用于排查问题，最终数字仅代表同地图回归。

- [40 张首次检查](artifacts/first_review/new_comparison.json)发现 5 个隔离物误报，复测剩 2 个。[最后 26 张首次盲测](artifacts/frozen_review/final_comparison.json)中，银灰车由改动前 18/18 降至 17/18，常规锥桶由 10/10 降至 9/10，微小锥桶仍为 0/3。保护相邻远车并补充局部模型后复测为 18/18、9/10 和 1/3，该组未匹配车框由首次的 6 个回升至 7 个。
- [另 160 张弱标注图](artifacts/val_resolution.json)按默认 512_zoom 设置与[旧结果](artifacts/baseline_v2/val_resolution.json)对照。车辆从 360/386 降到 352/386，路锥从 21/25 降到 20/25，未匹配锥桶由 7 增至 13。伪标签中存在碎片和漏标，需用新轮次的人工标注复核。
- [64 张合成图](artifacts/synthetic_summary.json)中隔离设施命中从 15/49 提高到 44/49。部分前景视角参与过训练。[205 张跨视角检查](artifacts/objects_check.json)中围栏仍容易断裂或错分。实采图缺少隔离设施正例，尚无法估算实采召回率。
- [地面评测](surface/test.json)沿用此前 19 张图的局部标注，地面、黄线、白线 IoU 分别为 94.13%、99.73%、84.00%。新相机和坡道需要重新核验标定和地平面假设。
