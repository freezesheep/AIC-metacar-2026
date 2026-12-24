# 文本导航域视觉模型训练（第 2 步）

目标：在 `停车区违规检测第二版` 预训练的 YOLO11n-seg（`parking.onnx`）基础上，用**文本导航场景**
数据微调，减轻"楼体玻璃立面、店面橱窗、楼梯扶手被当成车辆/路障"的域差异误检，同时保留停车区旧域
与锥桶/路障能力，并用 `vision_bench` 回归验证。

## 数据构建（CPU 环境，第二版目录）

```powershell
& ../../.venv/Scripts/python.exe -B -m vision_training.build_textnav_dataset
```

- 默认输出到 `D:/AiC-textnav-training`（避免占用 C 盘；`--workdir` 可改）。
- 图片来源：原工程 `runs/`（除评测运行外）、`surveys/20261220_193932_667101` 四路前视帧，按 SHA256 去重。
  评测集用到的运行（12/20 晚全部运行、12/24 16:34/14:19、12/22 满分轮、第二版 17:04 一轮）整轮排除；
  2026-12-17/18 的旧版园区/办公楼场景（教师模型会把灌木、玻璃幕墙当车辆）也暂不纳入。
- 伪标签（教师 = 当前多视角链路 `perception/multiview.py` + 与实时相同的投影和几何门控）：
  车辆置信度 ≥0.45、框宽 1.0–7.5 m、框高 0.9–2.5 m；锥桶 ≥0.45（另补颜色检测器 ≥0.75 的框）；
  路障 ≥0.65；同类别高重叠去重。分割标签为教师掩码多边形（缺失时用框四角）。
- 合成训练列表：停车区第二版 `dataset/train.txt`（1194 张）+ 文本导航帧，验证列表同理，
  类别顺序保持 `[vehicle, cone, barrier]`，`data.yaml`、`train.txt`、`val.txt`、`manifest.json` 写入 workdir。

当前一次构建（2026-12-24）：文本导航 598 帧（训练 515 / 验证 83），其中空背景街景 383 帧、
车辆框 195、锥桶 95、路障 2；合并后训练 1709 张、验证 307 张。

## 微调与导出（训练环境，GPU）

```powershell
& D:/AiC-parking-v2-training/.venv/Scripts/python.exe -B vision_training/train_parking.py `
    --workdir D:/AiC-textnav-training --epochs 8 --batch 16
```

- 起始权重：停车区第二版 `weights/parking.pt`（域适配第一阶段最佳）。
- 训练参数：imgsz 448，batch 16，AdamW lr0 6e-4 余弦，warmup 1，AMP，mosaic 关闭（保留街景上下文），
  轻量平移/缩放/HSV，水平翻转，mask_ratio 2。
- 导出：`<workdir>/candidate/parking_textnav.onnx`（动态 ONNX，224×448 导出、部署仍用 256×512）与 `model.json`（含 SHA256）。

## 回归验证（不替换正式权重前先测候选）

```powershell
& ../../.venv/Scripts/python.exe -B -m vision_bench.evaluate --seg-model D:/AiC-textnav-training/candidate/parking_textnav.onnx
# 诊断：关闭贴楼体/裁剪上沿/最小尺寸门控，比较新旧模型自身的域适应能力
& ../../.venv/Scripts/python.exe -B -m vision_bench.evaluate --seg-model D:/AiC-textnav-training/candidate/parking_textnav.onnx --relax-gates --suite clean_street
```

通过全部门限且优于基线后，再复制到 `models/parking.onnx` 并更新 `config.SEG_SHA256` 与 `models/parking.json`。

## 本次训练结果（2026-12-24，已接入正式权重）

- 第 1 阶段 `textnav_refine`：从停车区第二版 `weights/parking.pt` 微调 8 epochs（448、batch 16、lr0 6e-4），
  训练集 1709 张。首次启动曾卡在 Ultralytics AMP 检查下载 `yolo11n.pt`（网络受限），已改为自动复制本地权重并读取
  Windows 系统代理（127.0.0.1:7897）；训练约 40 s/epoch，8 轮约 6 分钟。
- 近距增广 `augment_closeups.py`：对 108 张含车辆标签的训练帧各生成 4 个 1.5–2.4 倍放大、底边/左缘裁切的
  “贴脸车辆”样本（392 张，标签同步变换裁剪），解决第 1 阶段对撞车前最后一帧近距车辆置信度下降的问题。
- 第 2 阶段 `textnav_refine2`：从第 1 阶段 best.pt 继续 5 epochs（lr0 3e-4，训练集 2101 张），导出候选并接入
  `models/parking.onnx`（sha256 `8ea5b4774967d4d2bf646750f364653d06097d44c62b56003abf5017b693b90c`，`models/parking.json` 已同步）。

### 回归对比（`vision_bench`）

| 模型 | dec20 车辆帧命中 | 车辆框匹配 / 额外预测 | 干净街道 车辆/路障误报 | 干净街道锥桶匹配 | `--relax-gates` 干净街道 车辆/路障误报 |
|---|---:|---|---|---|---|
| 原 `parking.onnx`（停车区第二版） | 70/70 | 153/213，65 | 0 / 0 | 8/23 | **26 / 68** |
| 第 1 阶段 `textnav_refine` | 68/70（漏 2 帧近距裁切） | 148/213，57 | 0 / 0 | 9/23 | 0 / 33 |
| 第 2 阶段 `textnav_refine2`（已接入） | **70/70** | **156/213，47** | 0 / 0 | 9/23 | **0 / 33** |

- 关闭贴楼体/裁剪上沿/最小尺寸几何门控后，新模型在 178 帧干净街道上车辆误报从 26 降到 0，说明它学会了把楼体玻璃立面、
  店面橱窗当作背景，而不是只靠门控兜底；路障误报 68→33（剩余主要来自专项 `obstacles.onnx`，下一轮可对其做同样的域适配）。
- 合成横障 6 项必需命中保持不变（`obstacles.onnx`、`tiny_cones.onnx` 本轮未重训）。
- 产物：`D:/AiC-textnav-training/runs/textnav_refine{,2}/`、`candidate/parking_textnav.{onnx,pt}`、
  `candidate_stage1.onnx`（第 1 阶段备份）、`train_log.txt` / `train_log2.txt`。
