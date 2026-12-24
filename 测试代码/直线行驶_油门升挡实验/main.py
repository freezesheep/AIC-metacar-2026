"""启动单项「车辆直行」的升速试验，记录平台油门和车速回显。"""

import argparse
import csv
import math
from contextlib import closing
from datetime import datetime
from pathlib import Path

from experiment import Sample, Settings, StraightProbe


BASELINE_SPEED_KMH = 17.2         # 待核对的低速平台
TARGET_SPEED_KMH = 20.0           # 试验的稳态验收目标
SPEED_CEILING_KMH = 22.0          # 超过这个车速停止加油
FULL_THROTTLE_S = 0.10            # 默认满油门脉冲时长，30 Hz 约三帧
THROTTLE_STEP = 0.001             # 每阶增加 0.1 个百分点
THROTTLE_CAP = 0.012              # 第一轮默认最多 1.2% 油门
DWELL_S = 0.40                    # 等平台确认该档油门后至少观察的时间
ACCEL_CUTOFF_MPS2 = 4.0           # 日志速率变化达到此值就提前收油


def report(probe, log_path):
    if probe is None:
        print("没有收到可用的车辆直行数据。", flush=True)
    elif not probe.probe_started:
        print(f"结果 {probe.result or '平台结束前未进入加油试验'}。本轮未测到升速阶段。", flush=True)
    else:
        result = probe.result or "训练端结束，本轮采样未完成"
        print(f"结果 {result} | 升速阶段最高车速 {probe.peak_speed_mps * 3.6:.2f} km/h | "
              f"最高试验油门 {probe.peak_throttle:.5f} | 逐帧 |a| 峰值 {probe.peak_accel_mps2:.2f} m/s²",
              flush=True)
        if probe.pulse_start_s is not None:
            echo = "确认" if probe.full_echo_seen else "未确认"
            duration = ("未收到结束帧" if probe.pulse_end_s is None
                        else f"{probe.pulse_end_s - probe.pulse_start_s:.3f} s")
            post_peak = ("观测不足" if probe.post_pulse_peak_mps is None
                         else f"{probe.post_pulse_peak_mps * 3.6:.2f} km/h")
            print(f"满油门回显 {echo} | 脉冲 {duration} | 收油原因 {probe.pulse_stop_reason or '无记录'} | "
                  f"收油后最高车速 {post_peak}", flush=True)
    print(f"逐帧日志 {log_path}", flush=True)


def run(settings):
    from metacar import GearMode, SceneAPI, VehicleControl
    from metacar.models import ObstacleType

    vehicles_and_obstacles = {
        ObstacleType.CAR, ObstacleType.TRUCK, ObstacleType.BUS, ObstacleType.SPECIAL_VEHICLE,
        ObstacleType.MOTORCYCLE, ObstacleType.PEDESTRIAN, ObstacleType.BICYCLE, ObstacleType.RIDER,
        ObstacleType.STATIC, ObstacleType.BICYCLE_STATIC, ObstacleType.ROAD_OBSTACLE, ObstacleType.DYNAMIC,
    }
    print("等待 MetaCar 连接，请从起点启动单项「车辆直行」。", flush=True)
    api = SceneAPI()
    api.connect()
    static = api.get_scene_static_data()
    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"throttle_probe_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    if settings.full_throttle_s is None:
        mode = "阶梯"
        trial = f"油门每阶 +{settings.throttle_step:.5f}，本轮上限 {settings.throttle_cap:.5f}"
    else:
        mode = "满油门脉冲"
        trial = f"油门 1.000，计划脉冲 {settings.full_throttle_s:.2f} s"
    print(f"基线 {settings.baseline_kmh:g} km/h，试验目标 {settings.target_kmh:g} km/h，{trial}", flush=True)
    probe = None
    previous_phase = None
    next_report = 0.0
    try:
        with log_path.open("x", newline="", encoding="utf-8-sig") as stream, closing(api.main_loop()) as frames:
            writer = csv.writer(stream)
            writer.writerow([
                "wall_time", "sim_time_s", "dt_s", "phase", "result", "gear_cmd", "gear_echo",
                "speed_mps", "speed_kmh", "gnss_along_speed_mps", "speed_rate_mps2", "filtered_accel_mps2",
                "throttle_cmd", "throttle_echo", "brake_cmd", "brake_echo", "steering_cmd",
                "along_m", "cross_m", "remaining_m", "probe_level", "x", "y",
                "probe_mode", "pulse_start_s", "pulse_end_s", "pulse_stop_reason", "full_echo_seen",
                "post_pulse_peak_kmh",
            ])
            for message, _ in frames:
                status, pose, ego = message.scene_status, message.pose_gnss, message.main_vehicle
                name = "".join(status.sub_scene_name.split())
                if name not in ("车辆直行", "直线行驶") or len(static.sub_scenes or ()) > 1:
                    raise ValueError("试验仅适用于单项车辆直行，请核对训练场景。")
                sample = Sample(status.used_time, pose.pos_x, pose.pos_y, -math.radians(pose.ori_z),
                                abs(ego.speed), ego.gear.name, ego.throttle, ego.brake, ego.length, ego.width)
                try:
                    if probe is None:
                        info = next(iter(static.sub_scenes or ()), None)
                        start_point = getattr(info, "start_point", None)
                        end_point = status.end_point or getattr(info, "end_point", None)
                        if end_point is None:
                            raise ValueError("平台没有提供直行的终点坐标。")
                        if sample.speed_mps > 0.25:
                            raise ValueError("试验首帧车辆仍在运动，请从静止起点启动单项任务。")
                        start = ((sample.x, sample.y) if start_point is None else (start_point.x, start_point.y))
                        probe = StraightProbe(start, (end_point.x, end_point.y), settings)
                        print(f"赛道长度 {probe.length_m:.1f} m | 逐帧日志 {log_path}", flush=True)

                    along, cross = probe.coordinates(sample.x, sample.y)
                    blocked = False
                    for obj in message.obstacles or ():
                        if obj.id == ego.id or obj.type not in vehicles_and_obstacles:
                            continue
                        forward, lateral = probe.coordinates(obj.pos_x, obj.pos_y)
                        radius = max(0.40, math.hypot(obj.length, obj.width) / 2.0)
                        gap = forward - along
                        along_reach = probe.stopping_distance(sample.speed_mps) + sample.length_m / 2.0 + radius
                        if 0.0 <= gap <= along_reach and abs(lateral - cross) <= sample.width_m / 2.0 + radius + 0.25:
                            blocked = True
                            break
                    command = probe.update(sample, blocked)
                except ValueError:
                    brake = 0.0 if ego.gear == GearMode.PARKING else (0.06 if abs(ego.speed) <= 0.1 else 0.14)
                    api.set_vehicle_control(VehicleControl(gear=ego.gear, brake=brake))
                    raise

                api.set_vehicle_control(VehicleControl(gear=GearMode[command.gear], throttle=command.throttle,
                                                       brake=command.brake, steering=command.steering))
                writer.writerow([
                    datetime.now().isoformat(timespec="milliseconds"), sample.time_s, probe.dt_s,
                    probe.phase, probe.result, command.gear, sample.gear,
                    sample.speed_mps, sample.speed_mps * 3.6, probe.position_speed_mps,
                    probe.raw_accel_mps2, probe.filtered_accel_mps2,
                    command.throttle, sample.throttle_echo, command.brake, sample.brake_echo, command.steering,
                    probe.along_m, probe.cross_m, probe.remaining_m, probe.level, sample.x, sample.y,
                    mode, probe.pulse_start_s, probe.pulse_end_s, probe.pulse_stop_reason, int(probe.full_echo_seen),
                    None if probe.post_pulse_peak_mps is None else probe.post_pulse_peak_mps * 3.6,
                ])
                if sample.time_s >= next_report or probe.phase != previous_phase:
                    print(f"{sample.time_s:6.2f} s | {probe.phase} | {sample.speed_mps * 3.6:5.2f} km/h | "
                          f"油门 {command.throttle:.5f} / {sample.throttle_echo:.5f} | 剩余 {probe.remaining_m:.2f} m",
                          flush=True)
                    stream.flush()
                    next_report = sample.time_s + 0.35
                    previous_phase = probe.phase
                if probe.phase == "保护制动" and sample.gear == "PARKING" and sample.speed_mps <= 0.05:
                    break
    finally:
        report(probe, log_path)
    return 0 if probe is not None else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pulse-time", type=float, default=FULL_THROTTLE_S, help="满油门脉冲计划时长，单位秒")
    parser.add_argument("--staircase", action="store_true", help="使用原来的阶梯加油试验")
    parser.add_argument("--throttle-cap", type=float, default=THROTTLE_CAP, help="阶梯试验的最高油门")
    parser.add_argument("--throttle-step", type=float, default=THROTTLE_STEP, help="阶梯试验每阶增加的油门")
    parser.add_argument("--dwell", type=float, default=DWELL_S, help="阶梯试验确认每级油门回显后的最少观察秒数")
    args = parser.parse_args()
    try:
        return run(Settings(baseline_kmh=BASELINE_SPEED_KMH, target_kmh=TARGET_SPEED_KMH,
                            speed_ceiling_kmh=SPEED_CEILING_KMH, throttle_step=args.throttle_step,
                            throttle_cap=args.throttle_cap, dwell_s=args.dwell,
                            accel_cutoff_mps2=ACCEL_CUTOFF_MPS2, full_throttle_s=None if args.staircase else args.pulse_time))
    except KeyboardInterrupt:
        print("已停止试验。", flush=True)
        return 130
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
