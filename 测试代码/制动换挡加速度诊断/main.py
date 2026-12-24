"""MetaCar 本地训练诊断。始终零油门，逐帧记录静止制动和换挡回显。"""

import argparse
import csv
import logging
import math
from collections import deque
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


SCENE_NAME = "斜坡泊车"       # 可用 --scene 改为车辆直行，做独立场景对照
LIGHT_BRAKE = 0.02
FIRM_BRAKE = 0.10
SHIFT_BRAKE = 0.10          # 换挡前后用同一个刹车指令，隔离换挡影响
BRAKE_WINDOW_S = 2.5
SHIFT_WINDOW_S = 1.8
STILL_WINDOW_S = 0.25
STILL_SPEED_MPS = 0.16
STILL_DRIFT_M = 0.015
MAX_SPEED_MPS = 0.60
MAX_DRIFT_M = 0.25
WAIT_LIMIT_S = 2.0
ACCEL_THRESHOLD_MPS2 = 5.0
LOG_DIR = Path(__file__).resolve().parent / "logs"


@dataclass(frozen=True)
class Stage:
    name: str
    gear: str
    brake: float
    duration: float


def make_stages(shift_brake: float, test: str = "all") -> tuple[Stage, ...]:
    brake_stages = (
        Stage("D_松刹基线", "DRIVE", 0.0, BRAKE_WINDOW_S),
        Stage("D_轻刹", "DRIVE", LIGHT_BRAKE, BRAKE_WINDOW_S),
        Stage("D_松刹复测", "DRIVE", 0.0, BRAKE_WINDOW_S),
        Stage("D_较高制动", "DRIVE", FIRM_BRAKE, BRAKE_WINDOW_S),
        Stage("D_松刹再测", "DRIVE", 0.0, BRAKE_WINDOW_S),
    )
    shift_stages = (
        Stage("D_换挡前同制动基线", "DRIVE", shift_brake, SHIFT_WINDOW_S),
        Stage("D到R_首次", "REVERSE", shift_brake, SHIFT_WINDOW_S),
        Stage("R到D_首次", "DRIVE", shift_brake, SHIFT_WINDOW_S),
        Stage("D到R_复测", "REVERSE", shift_brake, SHIFT_WINDOW_S),
        Stage("R到P", "PARKING", shift_brake, SHIFT_WINDOW_S),
    )
    if test == "brake":
        return brake_stages
    if test == "shift":
        return shift_stages
    return brake_stages + shift_stages


def delta_rate(value, previous, dt):
    if dt is None or not 0.0 < dt <= 0.2 or previous is None:
        return None
    return (value - previous) / dt if math.isfinite(value) and math.isfinite(previous) else None


def speed_rates(speed, previous, dt):
    """先保留主车速度回显的正负号做差分，同时保留速率差分供对照。"""
    raw_rate = delta_rate(speed, previous, dt)
    magnitude_rate = delta_rate(abs(speed), abs(previous), dt) if raw_rate is not None else None
    return raw_rate, magnitude_rate


def summary_header(rows):
    return [
        "加速度按主车带符号速度回显的相邻帧差分估算。平台告警与扣分请在训练界面核对。",
        "全程  " + describe_window(rows),
    ]


def describe_window(rows: list[dict]) -> str:
    if not rows:
        return "无样本"
    rates = [row["speed_rate_mps2"] for row in rows if row["speed_rate_mps2"] is not None]
    steps = [row["dt_s"] for row in rows if row["raw_speed_rate_mps2"] is not None]
    raw_rates = [row["raw_speed_rate_mps2"] for row in rows
                 if row["raw_speed_rate_mps2"] is not None]
    gnss_rates = [row["gnss_norm_rate_mps2"] for row in rows
                  if row["gnss_norm_rate_mps2"] is not None]
    origin = tuple(rows[0][axis] for axis in ("x_m", "y_m", "z_m"))
    drift = max(math.dist(origin, tuple(row[axis] for axis in ("x_m", "y_m", "z_m")))
                for row in rows)
    echoes = [row["brake_echo"] for row in rows]
    speed = max(abs(row["speed_raw_mps"]) for row in rows)
    raw_text = (f"{min(raw_rates):+.2f} 至 {max(raw_rates):+.2f} m/s²，"
                f"|a| 峰值 {max(map(abs, raw_rates)):.2f} m/s²，"
                f"|a|>{ACCEL_THRESHOLD_MPS2:g} m/s² 的帧 "
                f"{sum(abs(v) > ACCEL_THRESHOLD_MPS2 for v in raw_rates)}/{len(raw_rates)}"
                if raw_rates else "无有效差分")
    rate_text = f"{min(rates):+.2f} 至 {max(rates):+.2f} m/s²" if rates else "—"
    gnss_text = f"{min(gnss_rates):+.2f} 至 {max(gnss_rates):+.2f} m/s²" if gnss_rates else "—"
    step_text = f"{min(steps) * 1000:.0f}–{max(steps) * 1000:.0f} ms" if steps else "—"
    return (f"{len(rows)} 帧，最大位置变化 {drift:.4f} m，最高车速回显 {speed:.3f} m/s，"
            f"刹车回显 {min(echoes):.3f}–{max(echoes):.3f}，"
            f"采样间隔 {step_text}，车速原值差分 {raw_text}，"
            f"车速幅值差分（对照）{rate_text}，GNSS 速度幅值差分（对照）{gnss_text}")


def summarize(stages: tuple[Stage, ...], rows: list[dict]) -> list[str]:
    lines = summary_header(rows)
    for index, stage in enumerate(stages):
        samples = [row for row in rows if row["active_stage"] == stage.name]
        if not samples:
            continue
        confirmed = next((row for row in samples if row["gear_echo"] == stage.gear), None)
        is_shift = index > 0 and stages[index - 1].gear != stage.gear
        confirmation = ""
        if is_shift:
            confirmation = (f"，挡位回显延迟 {confirmed['since_command_s']:.3f} s"
                            if confirmed else "，未收到目标挡位回显")
        lines.append(f"\n{stage.name}，指令刹车 {stage.brake:.3f}{confirmation}")
        lines.append("  指令后首 0.50 s：" + describe_window(
            [row for row in samples if row["since_command_s"] <= 0.50]))
        lines.append("  1 s 后，挡位已确认：" + describe_window(
            [row for row in samples if row["since_command_s"] >= 1.0 and row["gear_echo"] == stage.gear]))
        if is_shift and confirmed:
            echo_t = confirmed["time_s"]
            lines.append("  挡位回显前后各 0.20 s：" + describe_window(
                [row for row in rows if abs(row["time_s"] - echo_t) <= 0.20]))
        first = samples[0]["time_s"] - samples[0]["since_command_s"]
        if first > 0.0:
            baseline = [row for row in rows if first - 0.50 < row["time_s"] <= first]
            if baseline:
                lines.append("  指令前 0.50 s：" + describe_window(baseline))
    return lines


def run_protocol(api, gear_mode, vehicle_control, expected_scene: str,
                 stages: tuple[Stage, ...], save_row) -> str:
    """逐帧执行；当前回显归属于上一帧发出的指令。"""
    stage_index = -1
    issued_at = None
    previous_t = previous_speed = previous_gnss = None
    start_position = None
    stationary = deque()
    with closing(api.main_loop()) as frames:
        for message, _ in frames:
            ego, pose, status = message.main_vehicle, message.pose_gnss, message.scene_status
            now = status.used_time
            xyz = (pose.pos_x, pose.pos_y, pose.pos_z)
            gnss = (pose.vel_x, pose.vel_y, pose.vel_z)
            speed = abs(ego.speed)
            if (not all(map(math.isfinite, (now, ego.speed, ego.brake, *xyz, *gnss)))
                    or now < 0.0 or (previous_t is not None and now < previous_t)):
                api.set_vehicle_control(vehicle_control(gear=ego.gear, brake=0.35))
                return "中止：帧数据无效或场景计时重置。"
            if status.sub_scene_name != expected_scene:
                return f"中止：收到场景 {status.sub_scene_name!r}，预期为 {expected_scene!r}。"
            if start_position is None:
                start_position = xyz
                if ego.gear is not gear_mode.DRIVE or speed > STILL_SPEED_MPS:
                    api.set_vehicle_control(vehicle_control(gear=ego.gear, brake=0.35))
                    return "中止：实验需要从近静止的 D 挡启动。"
            if previous_t == now:
                continue

            stationary.append((now, xyz, speed))
            while len(stationary) > 1 and now - stationary[1][0] >= STILL_WINDOW_S:
                stationary.popleft()
            still = (now - stationary[0][0] >= STILL_WINDOW_S
                     and all(v <= STILL_SPEED_MPS and math.dist(pos, xyz) <= STILL_DRIFT_M
                             for _, pos, v in stationary))
            dt = None if previous_t is None else now - previous_t
            raw_rate, magnitude_rate = speed_rates(ego.speed, previous_speed, dt)
            gnss_speed = math.hypot(*gnss)
            active = stages[stage_index] if stage_index >= 0 else None
            age = now - issued_at if issued_at is not None else None
            row = {
                "time_s": now, "dt_s": dt, "active_stage": active.name if active else "连接首帧",
                "since_command_s": age, "active_gear_cmd": active.gear if active else "",
                "active_brake_cmd": active.brake if active else None,
                "gear_echo": ego.gear.name, "brake_echo": ego.brake, "speed_raw_mps": ego.speed,
                "raw_speed_rate_mps2": raw_rate,
                "speed_rate_mps2": magnitude_rate,
                "gnss_norm_rate_mps2": delta_rate(gnss_speed, previous_gnss, dt),
                "x_m": xyz[0], "y_m": xyz[1], "z_m": xyz[2],
                "gnss_vx_mps": gnss[0], "gnss_vy_mps": gnss[1], "gnss_vz_mps": gnss[2],
                "drift_m": math.dist(start_position, xyz), "stationary_gate": int(still),
            }

            result = None
            next_stage = active
            if speed > MAX_SPEED_MPS or row["drift_m"] > MAX_DRIFT_M:
                result = "中止：车辆已超过静止实验允许的车速或位移。"
            elif active is None:
                stage_index = 0
                next_stage = stages[0]
            elif ego.gear.name != active.gear and age >= WAIT_LIMIT_S:
                result = f"中止：{active.name} 等待挡位回显超时。"
            elif age >= active.duration:
                if stage_index + 1 == len(stages):
                    result = "完成：全部对照阶段已采样。"
                else:
                    candidate = stages[stage_index + 1]
                    if candidate.gear == active.gear or (still and ego.gear.name == active.gear):
                        stage_index += 1
                        next_stage = candidate
                    elif age >= active.duration + WAIT_LIMIT_S:
                        result = f"中止：进入 {candidate.name} 前未确认车辆停稳。"

            if result:
                row.update(next_stage="停止", next_gear_cmd=ego.gear.name, next_brake_cmd=0.35)
            else:
                row.update(next_stage=next_stage.name, next_gear_cmd=next_stage.gear,
                           next_brake_cmd=next_stage.brake)
            save_row(row)
            api.set_vehicle_control(vehicle_control(
                gear=gear_mode[row["next_gear_cmd"]], brake=row["next_brake_cmd"],
                throttle=0.0, steering=0.0))
            if result:
                return result
            if next_stage is not active:
                issued_at = now
                print(f"t={now:6.2f} s  {next_stage.name}  刹车 {next_stage.brake:.3f}", flush=True)
            previous_t, previous_speed, previous_gnss = now, ego.speed, gnss_speed
    return "中止：场景提前结束或连接中断，已保留收集到的数据。"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default=SCENE_NAME, choices=("斜坡泊车", "车辆直行"))
    parser.add_argument("--test", choices=("all", "brake", "shift"), default="all",
                        help="选择全部、只测制动或只测换挡")
    parser.add_argument("--shift-brake", type=float, default=SHIFT_BRAKE,
                        help="换挡阶段保持的刹车，范围 0.02–0.20，默认 0.10")
    args = parser.parse_args()
    if not 0.02 <= args.shift_brake <= 0.20:
        parser.error("--shift-brake 必须在 0.02–0.20 之间。")

    from metacar import GearMode, SceneAPI, VehicleControl

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    LOG_DIR.mkdir(exist_ok=True)
    prefix = LOG_DIR / f"probe_{datetime.now():%Y%m%d_%H%M%S_%f}"
    stages = make_stages(args.shift_brake, args.test)
    rows = []
    outcome = "中止：实验未进入场景。"
    try:
        with prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = None

            def save_row(row):
                nonlocal writer
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                rows.append(row)

            print(f"等待本机『{args.scene}』训练场景连接。逐帧数据写入 {prefix.with_suffix('.csv')}",
                  flush=True)
            api = SceneAPI()
            api.connect()
            outcome = run_protocol(api, GearMode, VehicleControl, args.scene, stages, save_row)
    except KeyboardInterrupt:
        outcome = "中止：收到停止命令。"
    except Exception as exc:
        outcome = f"中止：{type(exc).__name__}: {exc}"
        raise
    finally:
        report = "\n".join([f"场景 {args.scene}，项目 {args.test}，换挡刹车 {args.shift_brake:.3f}", outcome,
                            *summarize(stages, rows)])
        summary_path = prefix.with_name(prefix.name + "_summary.txt")
        summary_path.write_text(report + "\n", encoding="utf-8")
        print(report)
        print(f"阶段摘要：{summary_path}")
    return 0 if outcome.startswith("完成") else 1


if __name__ == "__main__":
    raise SystemExit(main())
