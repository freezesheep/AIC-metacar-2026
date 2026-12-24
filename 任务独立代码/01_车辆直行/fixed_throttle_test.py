"""固定油门测速实验：判断训练端是否存在持续车速上限。

用法：
1. 打开本文件，按需修改下面的 ``THROTTLE_STAGES``；
2. 直接运行，随后启动本机「车辆直行」的算法控制场景；
3. 程序会按阶段固定油门，记录车速、平台回显油门和位置；
4. 结束后在控制台和 ``logs/throttle_*.log`` 中给出对比结论。

默认先用 0.02 油门跑 3 s 作为低油门基线，再用 0.60 油门跑 12 s。
如果高油门阶段的车速没有明显高于低油门阶段，说明平台存在持续限速；
如果车速明显继续上升，说明之前的 17.2 km/h 更像控制器平衡点。
车速达到 60 km/h 时会提前制动退出，避免实验车冲出赛道。
"""

import logging
import math
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path

# 每个元组为 (油门, 持续秒数)。只想固定一个油门时改成，例如：
# THROTTLE_STAGES = ((0.60, 15.0),)
THROTTLE_STAGES = (
    (0.02, 3.0),    # 低油门基线
    (0.60, 12.0),   # 大油门，观察车速是否继续上升
)
LOG_INTERVAL_S = 0.2
STEERING = 0.0        # 任务 1 是直道，保持方向盘回正
STOP_BRAKE = 0.50     # 实验结束后短暂制动，避免车辆继续滑行
MAX_TEST_SPEED_KMH = 60.0  # 安全上限：达到规则默认限速就停止实验

logger = logging.getLogger("fixed_throttle_test")


def _stage_summary(index: int, throttle: float, duration: float,
                   max_speed: float, last_speed: float) -> str:
    return (
        f"阶段 {index + 1}: 油门 {throttle:.3f}, 时长 {duration:.1f} s, "
        f"阶段最高 {max_speed:.1f} km/h, 结束车速 {last_speed:.1f} km/h"
    )


def main() -> int:
    if not THROTTLE_STAGES:
        raise ValueError("THROTTLE_STAGES 不能为空。")
    for throttle, duration in THROTTLE_STAGES:
        if not 0.0 <= throttle <= 1.0:
            raise ValueError("油门应在 0~1 之间。")
        if not math.isfinite(duration) or duration <= 0.0:
            raise ValueError("每个阶段的持续时间应为正数。")

    try:
        from metacar import GearMode, SceneAPI, VehicleControl
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先安装 metacar==0.4.0。") from exc

    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"throttle_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    with closing(logging.FileHandler(log_path, mode="x", encoding="utf-8")) as handler:
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        try:
            logger.info("状态日志 %s", log_path)
            logger.info("固定油门实验：%s", THROTTLE_STAGES)
            logger.info(
                "注意：高油门阶段可能产生远大于 5 m/s² 的加速度，仅用于测速，"
                "不要用于正式提交。"
            )
            return _run(api_cls=SceneAPI, control_cls=VehicleControl,
                        gear_cls=GearMode, log_path=log_path)
        finally:
            logger.removeHandler(handler)


def _run(api_cls, control_cls, gear_cls, log_path: Path) -> int:
    logger.info("等待本机仿真端连接，请启动单项「车辆直行」的算法控制场景。")
    api = api_cls()
    api.connect()
    static_data = api.get_scene_static_data()
    logger.info("子场景：%s", [scene.name for scene in static_data.sub_scenes])

    scene_name: str | None = None
    platform_limit: float | None = None
    previous_time: float | None = None
    next_log = 0.0
    stage_index = 0
    stage_elapsed = 0.0
    stage_max = [0.0] * len(THROTTLE_STAGES)
    stage_last = [0.0] * len(THROTTLE_STAGES)
    stage_done = [False] * len(THROTTLE_STAGES)
    global_max = 0.0
    frames_seen = 0

    with closing(api.main_loop()) as frames:
        for message, _ in frames:
            status = message.scene_status
            pose = message.pose_gnss
            ego = message.main_vehicle
            elapsed = status.used_time
            if not math.isfinite(elapsed) or elapsed < 0.0:
                api.set_vehicle_control(control_cls(
                    gear=gear_cls.DRIVE, brake=0.45
                ))
                raise ValueError("仿真端返回了无效的场景计时。")

            if scene_name is None:
                scene_name = status.sub_scene_name
                platform_limit = status.time_limit
                logger.info(
                    "当前场景 %s，平台时限 %.1f s，开始固定油门实验。",
                    scene_name, platform_limit,
                )
            elif status.sub_scene_name != scene_name:
                logger.info("子场景已切换，结束实验。")
                break

            # 场景重开时 used_time 会回退，重置阶段计时，避免把两轮混在一起。
            if previous_time is not None and elapsed < previous_time:
                logger.info("场景计时回退（可能已重开），重新开始阶段计时。")
                stage_index = 0
                stage_elapsed = 0.0
                stage_max = [0.0] * len(THROTTLE_STAGES)
                stage_last = [0.0] * len(THROTTLE_STAGES)
                stage_done = [False] * len(THROTTLE_STAGES)
                global_max = 0.0
                next_log = elapsed

            step = 0.0 if previous_time is None else max(0.0, elapsed - previous_time)
            previous_time = elapsed
            stage_elapsed += step
            frames_seen += 1
            speed_kmh = abs(ego.speed) * 3.6
            global_max = max(global_max, speed_kmh)
            if speed_kmh >= MAX_TEST_SPEED_KMH:
                api.set_vehicle_control(control_cls(
                    gear=gear_cls.DRIVE, throttle=0.0,
                    brake=STOP_BRAKE, steering=0.0,
                ))
                logger.info(
                    "车速 %.1f km/h 达到测试安全上限 %.1f km/h，结束实验。",
                    speed_kmh, MAX_TEST_SPEED_KMH,
                )
                break
            if stage_index < len(THROTTLE_STAGES):
                stage_max[stage_index] = max(stage_max[stage_index], speed_kmh)
                stage_last[stage_index] = speed_kmh

            # 到达阶段时长后切换下一档；全部阶段完成后制动退出。
            while stage_index < len(THROTTLE_STAGES) \
                    and stage_elapsed >= THROTTLE_STAGES[stage_index][1]:
                if not stage_done[stage_index]:
                    stage_done[stage_index] = True
                    throttle_now, duration_now = THROTTLE_STAGES[stage_index]
                    logger.info(_stage_summary(
                        stage_index, throttle_now, duration_now,
                        stage_max[stage_index], stage_last[stage_index],
                    ))
                stage_elapsed -= THROTTLE_STAGES[stage_index][1]
                stage_index += 1

            if stage_index >= len(THROTTLE_STAGES):
                api.set_vehicle_control(control_cls(
                    gear=gear_cls.DRIVE,
                    throttle=0.0,
                    brake=STOP_BRAKE,
                    steering=0.0,
                ))
                logger.info("全部阶段完成，下发制动 %.2f 并结束。", STOP_BRAKE)
                break

            if platform_limit is not None and 0.0 < platform_limit <= elapsed:
                logger.info("到达平台时限 %.1f s，结束实验。", platform_limit)
                break

            throttle = THROTTLE_STAGES[stage_index][0]
            api.set_vehicle_control(control_cls(
                gear=gear_cls.DRIVE,
                throttle=throttle,
                brake=0.0,
                steering=STEERING,
            ))

            if elapsed >= next_log:
                gear_name = getattr(ego.gear, "name", str(ego.gear))
                logger.info(
                    "t=%6.2f s | 阶段 %d/%d | 固定油门 %.3f | 车速 %5.1f km/h | "
                    "平台回显油门 %.3f | 位置 (%8.2f, %8.2f) | 档位 %s",
                    elapsed, stage_index + 1, len(THROTTLE_STAGES),
                    throttle, speed_kmh, ego.throttle,
                    pose.pos_x, pose.pos_y, gear_name,
                )
                next_log = elapsed + max(LOG_INTERVAL_S, 0.05)

    if frames_seen == 0:
        logger.error("没有收到任何仿真帧，请确认已启动「车辆直行」算法控制场景。")
        return 1

    # 如果循环提前结束，补记最后一个未完成阶段。
    if stage_index < len(THROTTLE_STAGES) and not stage_done[stage_index]:
        throttle_now, duration_now = THROTTLE_STAGES[stage_index]
        logger.info(_stage_summary(
            stage_index, throttle_now, duration_now,
            stage_max[stage_index], stage_last[stage_index],
        ))

    logger.info("实验结束，全程最高车速 %.1f km/h。", global_max)

    print("\n===== 固定油门测速结果 =====")
    for index, ((throttle, duration), top, last, done) in enumerate(zip(
            THROTTLE_STAGES, stage_max, stage_last, stage_done)):
        flag = "" if done else "（未跑满，场景提前结束）"
        print(
            f"阶段 {index + 1}: 油门 {throttle:.3f}, 记录时长上限 {duration:.1f} s, "
            f"最高 {top:.1f} km/h, 结束 {last:.1f} km/h{flag}"
        )
    print(f"全程最高车速: {global_max:.1f} km/h")

    if len(THROTTLE_STAGES) >= 2:
        first_top = stage_max[0]
        last_top = max(stage_max[1:])
        delta = last_top - first_top
        print(
            f"高油门阶段最高 {last_top:.1f} km/h，低油门基线 {first_top:.1f} km/h，"
            f"相差 {delta:+.1f} km/h。"
        )
        if delta < 0.5:
            print(
                "判断：油门大幅提高后车速基本不变，平台存在持续限速，"
                f"约 {last_top:.1f} km/h。"
            )
        elif delta > 2.0:
            print(
                "判断：油门提高后车速明显上升，之前的 17.2 km/h 更像控制器"
                "平衡点，不是平台硬限速。"
            )
        else:
            print(
                "判断：车速只是略有上升，可能已经接近平台上限；建议再测更高"
                "油门或更长时长。"
            )
    print("完整逐帧记录见:", log_path)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        logging.info("已停止运行。")
        sys.exit(130)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        logging.error("%s", exc)
        sys.exit(1)
