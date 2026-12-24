"""算法库统一入口。

用法::

    python main.py list                        # 列出 27 个任务
    python main.py demo [--speed 30]           # 离线连续场景
    python main.py metacar [--task 直角转弯] [--speed 30]
    python main.py metacar --continuous        # 平台连续场景（默认）

平台模式只启动一个 ``SceneAPI.main_loop``；算法仍按平台返回的
``scene_status.sub_scene_name`` 自动选择。``--task`` 用于单元素场景，会在
连接前校验任务名。
"""

from __future__ import annotations

import argparse
import logging
import math
import sys

from aic_algo import TASKS, get_spec
from aic_algo.tasks.slope_parking.longitudinal import HillStartSettings

#: 连续场景统一巡航目标（km/h）。None 表示沿用各任务默认的 12~20 km/h；
#: 填大于等于 6 的有限数值时写入任务巡航目标，并按任务减速度扩大终点降速区。
#: 连续转弯元素实测 1023.1 m、平台时限 200 s，至少需要 18.42 km/h 的
#: 平均速度，建议 22~25。控制器在目标明显高于车速、且车速被低挡限速
#: 钉住时，会发 0.10 s 满油门脉冲触发换挡；弯道曲率仍由任务自动降速。
CRUISE_SPEED_KMH = 59 #55
#: 全库道路弯速使用的固定横向加速度上限，单位 m/s²。0 表示停用固定限值。
CURVE_LATERAL_ACCEL_MPS2 = 4.0 #3.5
LOG_INTERVAL_S = 0.0

# 坡道起步调参区。踏板取值 0~1，变化率按仿真时间计算，速度单位为 m/s。
# 每次只改一项。先看松刹后的第一波加速度，再看是否后溜和提速是否连续。
HILL_START = HillStartSettings(
    direct_after_shift=True,    # 坡后确认 D 挡且允许通行时，同帧松开刹车并给油
    launch_throttle=0.0172,     # 约 18% 坡的首脚标定，缓坡减小，陡坡增大，受强动力限幅
    launch_accel_mps2=1.50,     # 车身前移后的提速目标，接近前车或目标速度时自动降低
    launch_rise_per_s=0.010,    # 正常爬坡每秒最大补油量，回显慢或近期加速过快时进一步限制
    surge_accel_mps2=3.0,       # 控制止退后的牵引恢复，减速转为提速前另有提前收油保护
    surge_throttle_max=0.014,   # 前两轮补油上限，随后按实测动力、车速和提速稳定性调整
    recovery_throttle=0.023,    # 实退补油上限及防溜重启参考，正常首帧不直接给到这里
    recovery_hold=0.018,        # 防溜重启后低速抗坡油门，缓坡或动力响应强时自动减小
    direct_accel_mps2=0.75,     # 直接起步时，在抵消坡阻后预留的加速度（m/s²）
    traction_delay_s=0.14,      # 轮端响应观察时间（秒），定位和纵速确认后退时可提前补油
    retry_throttle_step=0.0015, # 防溜重试第一阶段的油门增量，仍受首脚限幅
    restart_quiet_s=0.20,       # 临时停车后确认低速、定位稳定及油门已卸载的时长（秒）
    gear_settle_s=0.24,         # 带刹换挡起步时等待 D 挡稳定的时长（秒）
    preload_per_s=0.080,        # 带刹建立牵引力时，油门的每秒增量
    initial_throttle_max=0.018,  # 陡坡首脚上限，仍受动力增益和踏板精度约束
    reserve_brake=0.018,        # 确认车身前移前保留的制动
    release_per_s=0.14,         # 每秒松刹量，调小会延长松刹时间
    trim_per_s=0.027,           # 确认前移后，松刹期间每秒收油量
    free_trim_per_s=0.034,      # 松刹后收油、接近目标速度时平滑退油的每秒减量
    hold_ratio=0.68,            # 强牵引恢复时的保守油门比例，普通提速按速度反馈
    stall_window_s=0.75,        # 提速趋势窗口（秒），动态补油不等待整个窗口
    stall_step=0.0010,          # 确认停滞后每个观察窗增加的油门
    ramp_speed_mps=1.50,        # 备用带刹模式的匀增起点
    ramp_per_s=0.0012,          # 备用模式提速段每秒增加的油门
    feedback_speed_mps=2.50,    # 切回原速度反馈的门槛（2.50 m/s = 9 km/h）
    stable_s=0.20,              # 满足接管速度所需的连续时长（秒）
)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            pass


def _list_tasks() -> int:
    print(f"共注册 {len(TASKS)} 个任务：")
    for index, spec in enumerate(TASKS, start=1):
        aliases = "、".join(spec.names)
        print(f"{index:2d}. {aliases:20s} [{spec.kind}] {spec.controller}")
    return 0


def main(argv=None) -> int:
    _configure_stdio()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser(description="AIC 智能驾驶场景算法库")
    parser.add_argument("mode", nargs="?", default="list",
                        choices=("list", "demo", "metacar"),
                        help="list 列表；demo 离线；metacar 连接平台")
    parser.add_argument("--task", default=None,
                        help="单项任务的平台名称，例如 直角转弯")
    parser.add_argument("--continuous", action="store_true",
                        help="平台连续场景（metacar 默认行为）")
    parser.add_argument("--speed", type=float, default=CRUISE_SPEED_KMH,
                        help="统一巡航目标 km/h；0 表示沿用任务默认")
    parser.add_argument("--log-interval", type=float, default=LOG_INTERVAL_S,
                        help="平台状态日志间隔秒；0 表示每帧记录")
    args = parser.parse_args(argv)

    if args.mode == "list":
        return _list_tasks()

    speed = None if args.speed == 0.0 or args.speed is None else float(args.speed)
    if speed is not None and not (math.isfinite(speed) and speed >= 6.0):
        parser.error("--speed 应为至少 6 km/h 的有限数值，或填 0 使用任务默认值")
    lateral_accel = CURVE_LATERAL_ACCEL_MPS2
    if not isinstance(lateral_accel, (int, float)) or not math.isfinite(lateral_accel) or lateral_accel < 0.0:
        parser.error("CURVE_LATERAL_ACCEL_MPS2 应为非负有限数值，0 表示停用固定限值")

    if args.mode == "demo":
        from aic_algo import run_demo
        return run_demo(speed, curve_lateral_accel_mps2=lateral_accel, hill_start=HILL_START)

    if args.task is not None:
        spec = get_spec(args.task)
        if spec is None:
            parser.error(f"未注册的任务：{args.task}")
        print(f"单项任务：{spec.names[0]}（{spec.kind}）")

    from aic_algo import run_metacar
    return run_metacar(None, args.log_interval, speed,
                       task_name=None if args.continuous else args.task,
                       curve_lateral_accel_mps2=lateral_accel, hill_start=HILL_START)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
