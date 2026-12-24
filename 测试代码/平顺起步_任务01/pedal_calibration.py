"""在任务 1 从静止记录一次固定油门响应。"""

import argparse
from contextlib import closing
import csv
from datetime import datetime
import math
from pathlib import Path


TEST_THROTTLE = 0.0094  # 一次运行只测一个油门。设为 0 可测零油门蠕行。
HOLD_S = 6.0
END_SPEED_MPS = 3.0
SETTLE_S = 0.30
STOP_BRAKE = 0.09


def calibrate(throttle: float) -> None:
    if not 0.0 <= throttle <= 0.0105:
        raise ValueError("请输入 0 到 0.0105 之间的标定油门。")
    from metacar import GearMode, SceneAPI, VehicleControl

    print(f"等待训练端连接。请重新启动单项「车辆直行」，本轮固定油门 {throttle:.5f}。", flush=True)
    api = SceneAPI()
    api.connect()
    stop = VehicleControl(gear=GearMode.DRIVE, brake=STOP_BRAKE)
    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = log_dir / f"calibration_{throttle:.5f}_{stamp}.csv"
    print(f"逐帧日志 {log_path}", flush=True)

    first_time = pedal_time = ready_time = stop_time = first_move = None
    previous_time = None
    peak_speed = speed_drop = peak_abs_accel = 0.0
    stopped = False
    with (log_path.open("x", newline="", encoding="utf-8-sig") as stream,
          closing(api.main_loop()) as frames):
        rows = csv.writer(stream)
        rows.writerow([
            "time_s", "pedal_elapsed_s", "phase", "gear_echo", "speed_mps", "pos_speed_mps",
            "frame_accel_mps2", "throttle_cmd", "throttle_echo", "brake_cmd", "brake_echo",
            "forward_m", "lateral_m",
        ])
        for message, _ in frames:
            status, pose, ego = message.scene_status, message.pose_gnss, message.main_vehicle
            if "车辆直行" not in status.sub_scene_name:
                raise ValueError(f"当前场景为「{status.sub_scene_name}」，请选择单项「车辆直行」。")
            now, speed = status.used_time, abs(ego.speed)
            if now < 0.0 or not all(map(math.isfinite, (now, speed, pose.pos_x, pose.pos_y, pose.ori_z))):
                api.set_vehicle_control(stop)
                raise ValueError("平台返回无效位姿、车速或计时。")
            if first_time is None:
                start_x, start_y = pose.pos_x, pose.pos_y
                heading = -math.radians(pose.ori_z)
                cos_yaw, sin_yaw = math.cos(heading), math.sin(heading)
                first_time = now
                if speed > 0.05:
                    api.set_vehicle_control(stop)
                    raise ValueError("首次收到的车速大于 0.05 m/s，请从任务起点重开。")
            elif now == previous_time:
                api.set_vehicle_control(command)
                continue
            elif now < previous_time:
                api.set_vehicle_control(stop)
                raise ValueError("训练端已重置场景，请重新开始本轮。")

            dx, dy = pose.pos_x - start_x, pose.pos_y - start_y
            forward = dx * cos_yaw + dy * sin_yaw
            lateral = -dx * sin_yaw + dy * cos_yaw
            dt = now - previous_time if previous_time is not None else 0.0
            frame_a = (speed - previous_speed) / dt if 0.0 < dt <= 0.25 else None
            pos_speed = (forward - previous_forward) / dt if 0.0 < dt <= 0.25 else None
            previous_time, previous_speed, previous_forward = now, speed, forward

            if first_move is None and speed >= 0.015 and forward >= 0.0008:
                first_move = now
            if stop_time is None and pedal_time is not None:
                peak_speed = max(peak_speed, speed)
                speed_drop = max(speed_drop, peak_speed - speed)
                if frame_a is not None:
                    peak_abs_accel = max(peak_abs_accel, abs(frame_a))
                if now - pedal_time >= HOLD_S or speed >= END_SPEED_MPS or abs(lateral) > 0.35:
                    stop_time = now

            phase = "等待松刹车"
            command = VehicleControl(gear=GearMode.DRIVE)
            if stop_time is not None:
                phase, command = "试验结束制动", stop
                stopped = now - stop_time >= SETTLE_S and speed <= 0.035
            elif pedal_time is None:
                if ego.gear == GearMode.DRIVE and 0.0 <= ego.brake <= 0.01:
                    ready_time = now if ready_time is None else ready_time
                    if now - ready_time >= SETTLE_S:
                        pedal_time = now
                else:
                    ready_time = None
                if pedal_time is None and now - first_time > 2.0:
                    api.set_vehicle_control(stop)
                    raise ValueError("等待平台确认 D 挡和松刹车超时。")

            if pedal_time is not None and stop_time is None:
                if ego.gear != GearMode.DRIVE or not 0.0 <= ego.brake <= 0.01:
                    api.set_vehicle_control(stop)
                    raise ValueError("采样中挡位或刹车发生变化，请重开场景后复测。")
                phase = "固定油门"
                command = VehicleControl(gear=GearMode.DRIVE, throttle=throttle)
            api.set_vehicle_control(command)
            rows.writerow([
                now, now - pedal_time if pedal_time is not None else None, phase, ego.gear.name,
                speed, pos_speed, frame_a, command.throttle, ego.throttle, command.brake, ego.brake,
                forward, lateral,
            ])
            if phase != "固定油门":
                stream.flush()
            if stop_time is not None and (stopped or now - stop_time >= 4.0):
                break

    if pedal_time is None:
        raise RuntimeError("未进入固定油门阶段。")
    move_message = "未确认前移" if first_move is None else f"{first_move - first_time:.3f} s 确认前移"
    sampling_s = (stop_time if stop_time is not None else previous_time) - pedal_time
    print(f"采样 {sampling_s:.2f} s | {move_message} | 峰值车速 {peak_speed:.3f} m/s | "
          f"最大掉速 {speed_drop:.3f} m/s | 逐帧 |a| 峰值 {peak_abs_accel:.2f} m/s²")
    if stop_time is None:
        raise RuntimeError("平台在完整采样结束前断开，CSV 已保留。")
    if not stopped:
        raise RuntimeError("采样已完成，训练端未回显停稳。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="任务 1 低速固定油门标定")
    parser.add_argument("--throttle", type=float, default=TEST_THROTTLE, help="本轮的固定油门")
    try:
        calibrate(parser.parse_args().throttle)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
