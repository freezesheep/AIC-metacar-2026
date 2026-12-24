# AIC 车辆直行

对应竞赛规则附件一 2.1 的车辆直行单项。车辆从起点直行到终点，100 秒超时，压线扣分。控制器通过横向偏差和航向偏差修正方向盘；纵向用与 03/05/11/27 相同的自适应 `PedalTracker`，按目标车速和实测加速度在线估计平台踏板增益。接近终点时降速并保持前进，由平台判定过线。

| 文件 | 用途 |
| --- | --- |
| `main.py` | 入口和常用参数 |
| `straight_drive/controller.py` | 直行方向、速度包络和终点接近控制 |
| `straight_drive/drive.py` | 纵向踏板跟踪器（起步探测、增益自适应、加速度闭环） |
| `straight_drive/metacar_runner.py` | 读取赛道起终点和车辆状态，向 MetaCar 发送控制 |
| `straight_drive/demo.py` | 平台踏板量级的二维离线演示 |
| `requirements.txt` | 平台模式使用的 SDK 版本 |

## 在 PyCharm 运行

1. 打开 `main.py`，把 `MODE` 改成 `"demo"` 后右键运行。离线演示只用 Python 标准库，控制台会显示过线用时、横向偏差和峰值加速度。
2. 当前 `AiC` 项目的 Python 3.12 环境已安装依赖。换电脑或重建环境时，使用 Python 3.10 或以上，在本目录运行 `uv pip install --python <解释器路径> -r requirements.txt`，也可在带 pip 的环境中运行 `python -m pip install -r requirements.txt`。
3. 把 `main.py` 顶部的 `MODE` 改成 `"metacar"`，运行后启动本机「车辆直行」的算法控制场景。显示等待连接时，请确认训练端已启动相应关卡。
4. 查看平台评分和控制台的剩余距离、横向偏差与速度。`TARGET_SPEED_KMH` 可在入口调整，默认 28.8 km/h。

## 固定油门测速实验

`fixed_throttle_test.py` 用于判断训练端是否存在持续车速上限，不影响正式算法入口。默认先以 0.02 油门跑 3 s 作为基线，再以 0.60 油门跑 12 s；程序逐帧记录车速和平台回显油门，结束后给出对比结论。运行方式：

1. 在 PyCharm 运行配置中选择「实验 固定油门 任务1」，或直接运行 `fixed_throttle_test.py`。
2. 启动本机「车辆直行」的算法控制场景。
3. 控制台会打印各阶段最高/结束车速和判断；完整记录写入 `logs/throttle_*.log`。

只想把油门固定在一个值，修改文件顶部的 `THROTTLE_STAGES`，例如 `((0.60, 15.0),)`。高油门阶段可能产生远大于 5 m/s² 的加速度，仅用于测速，不要用于正式提交；车速达到 60 km/h 时程序会提前制动退出，避免冲出赛道。

## 接口和验证范围

平台模式使用 MetaCar 0.4.0 的公开接口，假设单项赛道的公开起点和终点定义了直线行驶参考线。缺少公开起点时，使用首帧车辆位置。正式赛字段权限和 SDK 版本以赛题包为准。

离线演示采用与任务 27 相同量级的踏板增益（油门 300 m/s²、刹车 20 m/s²），用于验证未知高增益下的起步探测和加速度闭环：120 m 直道 **18.95 s** 过线，最大横偏 **0.519 m**，峰值 |a| **2.85 m/s²**。是否压线、是否拿到加速度加分和正式得分，请用实际平台运行验证。

> 固定油门日志显示训练端在 0.02 油门下即可加速到约 17.2 km/h，且 0.60 油门仍停在该车速附近；因此默认目标 28.8 km/h 在训练端不可达，控制器会保持较高油门直到平台限速。正式比赛若解除该限速，可继续使用 28.8 km/h；若需要更平顺，可把 `TARGET_SPEED_KMH` 调到 17 左右。

[MetaCar 安装指南](https://autodrive-api-python.readthedocs.io/zh-cn/latest/installation.html) · [场景 API](https://autodrive-api-python.readthedocs.io/zh-cn/latest/api/scene.html) · [数据模型](https://autodrive-api-python.readthedocs.io/zh-cn/latest/api/models.html)
