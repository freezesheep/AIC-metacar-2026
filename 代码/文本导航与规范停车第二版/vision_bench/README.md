# 文本导航视觉评测集与回归脚本

用于衡量和回归 `文本导航与规范停车第二版` 的多视角视觉链路（`perception/multiview.py` 的检测阶段：
YOLO11n 实例分割 + 专项路障 + 极小锥桶 → 地面投影 → 几何门控 → 建筑遮挡过滤）。
只读历史运行图片，不修改原工程。

## 快速使用

```powershell
# 在第二版目录运行。原工程 runs 默认取 ../文本导航与规范停车/runs（只读）
& ../../.venv/Scripts/python.exe -B -m vision_bench.evaluate
# 只跑某个套件
& ../../.venv/Scripts/python.exe -B -m vision_bench.evaluate --suite clean_street

# 用候选 ONNX 对比（不替换 models/parking.onnx）
& ../../.venv/Scripts/python.exe -B -m vision_bench.evaluate --seg-model D:/AiC-textnav-training/candidate/parking_textnav.onnx
# 诊断：停用贴楼体/裁剪上沿/最小尺寸几何门控，衡量模型自身的域适应程度
& ../../.venv/Scripts/python.exe -B -m vision_bench.evaluate --seg-model <候选.onnx> --relax-gates --suite clean_street

# 从历史运行重建 dataset.json（需要原工程 runs 与第二版 runs/ 的本地一轮；约 30 秒）
& ../../.venv/Scripts/python.exe -B -m vision_bench.build_dataset
```

每次评测把完整指标写入 `logs/vision_bench/report.json`，按 `thresholds.json` 判定，
任一门限不满足时返回非零退出码。

## 评测集（`dataset.json`，共 248 帧 + 12 组合成横障）

| 套件 | 帧数 | 内容 | 标注来源与性质 |
|---|---:|---|---|
| `dec20_silver` | 70 | 12/20 碰撞轮 14 轮的银色横停车/路边车帧（每轮抽 5 帧，前视） | 旧 YOLOX 链路的车辆框（弱标注，含碎片框与漏标），共 213 框；指标以帧级"任一标注车辆被命中（IoU≥0.3）"为准，框级 IoU≥0.5 的匹配/额外数仅作参考 |
| `clean_street` | 178 | 12/24 16:34、14:19、12/22 满分轮（前/右/左视，原工程）与 12/24 17:04 一轮（第二版本地，前/右/左视）：已知无车、无路障的行驶帧 | 车辆与路障标注为空；真实锥桶框由现有颜色/几何检测器标注（弱标注），用于粗测锥桶召回与误报 |
| `synthetic` | 12 组 | `examples/probe_obstacles.artificial` 现场生成的 4 类横障 × 4/8/14 m | 标注为合成 ROI 与期望类别 `barrier`；当前可检出：银色波形护栏 4 m、银灰横栏 4 m、纯橙挡板 4/8 m、红白挡板 4/8 m（14 m 外仍检不出，是后续重训要改善的已知缺口） |

图片不复制进本目录：`dataset.json` 用 `root: "original" | "local"` 区分原工程 `runs/` 与第二版 `runs/`，
`--original-runs` / `--local-runs` 可改路径；缺图的条目自动跳过。

## 指标与当前基线（2026-12-24）

```
[dec20_silver] 帧 70  车辆帧命中 70/70 (要求 ≥100%)  参考：车辆框匹配 156/213 @IoU0.5，额外车辆预测 47，路障预测 0
[clean_street] 帧 178（前视 107 / 侧视 71） 车辆误报 0，路障误报 0，
               锥桶预测 19，与颜色标注匹配 9/23（下限 8），额外 10
[synthetic]    银色波形护栏 4m: guardrail/0.88   8m: -   14m: -
               银灰横栏     4m: guardrail/0.76   8m: -   14m: -
               纯橙挡板     4m: water_barrier/0.94  8m: water_barrier/0.64  14m: -
               红白挡板     4m: water_barrier/0.66  8m: water_barrier/0.39  14m: -
回归通过：全部门限满足
```

以上为 2026-12-24 接入文本导航域微调权重（`parking.onnx` sha256 `8ea5b477…`，见 `vision_training/README.md`）后的结果；
域适配前的原模型为 70/70、153/213、额外 65、锥桶 8/23。`--relax-gates --suite clean_street` 诊断下，车辆误报
原模型 26 → 微调后 0，路障误报 68 → 33（剩余主要来自尚未重训的专项 `obstacles.onnx`）。

`clean_street` 的 0 车辆/0 路障误报是上一轮 12/24 17:04 运行误检问题（楼体立面/店面当车、店面栏杆当围栏）
修复后的硬门槛；`dec20_silver` 的 70/70 防止收紧门控时误杀真实横停车；`synthetic` 的必需命中列表
记录当前已验证可检出的合成横障，防止重训/调参回退。

## 门限文件 `thresholds.json`

```json
{
  "dec20_silver": {"min_frame_recall": 1.0, "max_barrier_fp": 0},
  "clean_street": {"max_vehicle_fp": 0, "max_barrier_fp": 0, "min_cone_hits": 8},
  "synthetic": {"required_hits": [["银色波形护栏", 4], ["银灰横栏", 4], ["纯橙挡板", 4], ["纯橙挡板", 8], ["红白挡板", 4], ["红白挡板", 8]]}
}
```

- 更新模型或门控后，先看 `logs/vision_bench/report.json` 的逐项指标与误报明细，确认改善再调整 `required_hits` / `min_cone_hits` 等基线值。
- 已知局限：颜色检测器锥桶标注不完美（颜色漏检的锥桶会被算作"额外预测"）；旧 YOLOX 车辆框是弱标注
  （如贴边只露车头的碎片框），所以 `dec20_silver` 的框级召回只作参考，不作为门限。
- 后续第 2 步（文本导航域数据重训）应在此基础上把干净轮的锥桶召回、合成横障 8–14 m 检出
  加入更严格的门限，并补充人工标注帧（可在 `build_dataset.py` 中扩展 `CLEAN_RUNS` 与标签来源）。
