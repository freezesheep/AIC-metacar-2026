"""验证 MetaCar 静止制动和极低速 P 挡停车。仅供本机训练诊断。"""

import argparse
import csv
import logging
import math
from collections import deque
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime

from main import LOG_DIR, SCENE_NAME, delta_rate, describe_window, speed_rates, summary_header


BRAKE_LIMIT = 0.10
LIGHT_BRAKE = 0.02
CREEP_MIN_MPS = 0.025           # 约 0.09 km/h，排除静止时的速度回显噪声
PARK_MAX_MPS = 0.08             # 约 0.29 km/h，主车和 GNSS 均须满足
STOPPED_MPS = 0.020
POSITION_WINDOW_S = 0.25
STATIONARY_DRIFT_M = 0.004
MAX_TEST_SPEED_MPS = 0.35
MAX_TEST_DRIFT_M = 0.35
CREEP_MAX_THROTTLE = 0.010
OBSERVE_S = 3.0
BRAKE_STEPS = (0.0, LIGHT_BRAKE, 0.0, BRAKE_LIMIT, 0.0)


@dataclass(frozen=True)
class Command:
    phase: str
    gear: str = "DRIVE"
    throttle: float = 0.0
    brake: float = 0.0


@dataclass(frozen=True)
class Frame:
    time: float
    position: tuple[float, float, float]
    raw_speed: float
    velocity: tuple[float, float, float]
    gear: str
    throttle: float
    brake: float

    @property
    def speed(self) -> float:
        return max(abs(self.raw_speed), math.hypot(*self.velocity))


class RuleProbe:
    def __init__(self, mode: str):
        self.mode = mode
        self.command = Command("连接首帧")
        self.phase_started = 0.0
        self.origin = None
        self.previous = None
        self.positions = deque()
        self.brake_step = 0
        self.stop_requested = None
        self.stop_confirmed = None
        self.still_since = None

    def update(self, frame: Frame) -> tuple[Command, str | None]:
        if self.origin is None:
            self.origin = frame.position
            if frame.gear != "DRIVE" or frame.speed > STOPPED_MPS:
                return self.abort(frame, "从静止 D 挡启动实验")
            self.phase_started = frame.time
            self.command = (self.stationary_command() if self.mode == "stationary"
                            else Command("起步前 D 挡基线"))
        self.positions.append(frame)
        while len(self.positions) > 1 and frame.time - self.positions[1].time >= POSITION_WINDOW_S:
            self.positions.popleft()
        window_ready = frame.time - self.positions[0].time >= POSITION_WINDOW_S
        recent_drift = max(math.dist(old.position, frame.position) for old in self.positions)
        position_speed = (math.dist(self.positions[0].position, frame.position)
                          / (frame.time - self.positions[0].time) if window_ready else 0.0)
        still = window_ready and frame.speed <= STOPPED_MPS and recent_drift <= STATIONARY_DRIFT_M
        drift = math.dist(self.origin, frame.position)
        if frame.speed > MAX_TEST_SPEED_MPS or drift > MAX_TEST_DRIFT_M:
            return self.abort(frame, "超过诊断车速或位移上限")
        if self.mode == "stationary" and (frame.speed > 0.16 or drift > 0.03):
            return self.abort(frame, "车辆已离开静止试验范围")

        age = frame.time - self.phase_started
        if self.stop_requested is not None:
            return self.observe_stop(frame, age, still)
        if frame.gear != "DRIVE":
            return self.abort(frame, "试验前半段挡位回显应为 D")
        if self.mode == "stationary":
            if age < OBSERVE_S:
                return self.command, None
            if self.brake_step + 1 < len(BRAKE_STEPS):
                self.brake_step += 1
                return self.transition(frame, self.stationary_command())
            if still:
                return self.request_stop(frame, "静止切 P", "PARKING", 0.0)
            if age >= OBSERVE_S + 2.0:
                return self.abort(frame, "静止试验结束时未能确认停稳")
            return self.command, None

        if self.command.phase == "起步前 D 挡基线":
            if age >= 1.0 and still:
                return self.transition(frame, Command("缓慢起步"))
            if age >= 3.0:
                return self.abort(frame, "起步前未确认车辆静止")
        elif self.command.phase == "缓慢起步":
            if frame.speed >= CREEP_MIN_MPS or drift >= STATIONARY_DRIFT_M:
                return self.transition(frame, Command("收油等待可比车速"))
            if age >= 10.0:
                return self.abort(frame, "限定油门下没有形成爬行速度")
            return Command("缓慢起步", throttle=min(0.003 + 0.0012 * age, CREEP_MAX_THROTTLE)), None
        elif self.command.phase == "收油等待可比车速":
            moving = min(abs(frame.raw_speed), math.hypot(*frame.velocity)) >= CREEP_MIN_MPS
            if (moving and frame.speed <= PARK_MAX_MPS and frame.throttle <= 0.001
                    and window_ready and 0.012 <= position_speed <= PARK_MAX_MPS):
                if self.mode == "park-stop":
                    return self.request_stop(frame, "爬行切 P", "PARKING", 0.0)
                return self.request_stop(frame, "爬行 D 挡轻刹", "DRIVE", LIGHT_BRAKE)
            if age >= 3.0:
                return self.abort(frame, "没有采到符合条件的爬行速度，未发出试验停车指令")
        return self.command, None

    def stationary_command(self) -> Command:
        brake = BRAKE_STEPS[self.brake_step]
        return Command(f"静止 D 挡 {self.brake_step + 1}（刹车 {brake:.2f}）", brake=brake)

    def transition(self, frame: Frame, command: Command) -> tuple[Command, None]:
        self.phase_started = frame.time
        self.command = command
        return command, None

    def request_stop(self, frame: Frame, phase: str, gear: str, brake: float) -> tuple[Command, None]:
        self.stop_requested = frame
        return self.transition(frame, Command(phase, gear=gear, brake=brake))

    def observe_stop(self, frame: Frame, age: float, still: bool) -> tuple[Command, str | None]:
        if frame.gear != self.command.gear:
            self.still_since = None
            if age >= 1.5:
                return self.abort(frame, "停车挡位回显超时或丢失")
            return self.command, None
        if self.stop_confirmed is None:
            self.stop_confirmed = frame
        if still:
            if self.still_since is None:
                self.still_since = frame.time
        else:
            self.still_since = None
        if age >= OBSERVE_S:
            if self.still_since is not None and frame.time - self.still_since >= 0.60:
                return self.command, "完成：收到目标挡位回显，车辆已持续停稳。"
            if age >= OBSERVE_S + 2.0:
                return self.abort(frame, "观察时间内未能确认持续停稳")
        return self.command, None

    @staticmethod
    def abort(frame: Frame, reason: str) -> tuple[Command, str]:
        return (Command("中止制动", gear=frame.gear,
                        brake=0.0 if frame.gear == "PARKING" else BRAKE_LIMIT),
                f"中止：{reason}。")


def make_row(probe: RuleProbe, frame: Frame, next_command: Command, active: Command) -> dict:
    previous = probe.previous
    dt = frame.time - previous.time if previous else None
    raw_rate, magnitude_rate = speed_rates(frame.raw_speed, previous.raw_speed if previous else None, dt)
    return {
        "time_s": frame.time, "dt_s": dt, "active_stage": active.phase,
        "gear_echo": frame.gear, "brake_echo": frame.brake, "throttle_echo": frame.throttle,
        "active_gear_cmd": active.gear, "active_brake_cmd": active.brake,
        "active_throttle_cmd": active.throttle, "speed_raw_mps": frame.raw_speed,
        "speed_rate_mps2": magnitude_rate,
        "raw_speed_rate_mps2": raw_rate,
        "gnss_norm_rate_mps2": delta_rate(math.hypot(*frame.velocity), math.hypot(*previous.velocity), dt)
        if previous else None,
        "x_m": frame.position[0], "y_m": frame.position[1], "z_m": frame.position[2],
        "gnss_vx_mps": frame.velocity[0], "gnss_vy_mps": frame.velocity[1], "gnss_vz_mps": frame.velocity[2],
        "next_stage": next_command.phase, "next_gear_cmd": next_command.gear,
        "next_brake_cmd": next_command.brake, "next_throttle_cmd": next_command.throttle,
    }


def run(api, gear_mode, control_type, scene, probe: RuleProbe, rows: list[dict]) -> str:
    active = probe.command
    with closing(api.main_loop()) as frames:
        for message, _ in frames:
            ego, pose, status = message.main_vehicle, message.pose_gnss, message.scene_status
            frame = Frame(status.used_time, (pose.pos_x, pose.pos_y, pose.pos_z), ego.speed,
                          (pose.vel_x, pose.vel_y, pose.vel_z), ego.gear.name, ego.throttle, ego.brake)
            previous = probe.previous
            if status.sub_scene_name != scene:
                return f"中止：连到 {status.sub_scene_name!r}，预期为 {scene!r}。"
            if (not all(map(math.isfinite, (frame.time, *frame.position, *frame.velocity,
                                           frame.raw_speed, frame.throttle, frame.brake)))
                    or frame.time < 0.0 or (previous and frame.time < previous.time)):
                command, outcome = probe.abort(frame, "收到坏数据或场景计时重置")
            elif previous and frame.time == previous.time:
                continue
            else:
                command, outcome = probe.update(frame)
            rows.append(make_row(probe, frame, command, active))
            api.set_vehicle_control(control_type(
                gear=gear_mode[command.gear], throttle=command.throttle, brake=command.brake, steering=0.0))
            if command.phase != active.phase:
                print(f"t={frame.time:5.2f} s  {command.phase}，车速 {frame.speed:.3f} m/s，"
                      f"刹车指令 {command.brake:.2f}、回显 {frame.brake:.3f}", flush=True)
            if outcome:
                return outcome
            active, probe.previous = command, frame
    return "中止：平台提前结束或连接断开。"


def make_summary(probe: RuleProbe, rows: list[dict], outcome: str) -> str:
    lines = [outcome, *summary_header(rows)]
    if probe.stop_requested:
        request = probe.stop_requested
        lines.append(f"停车指令发出于 {request.time:.3f} s，发出时车速 {request.speed:.3f} m/s。")
        if outcome.startswith("完成"):
            lines.append(f"从发出停车指令到进入最终稳定停稳状态用时 "
                         f"{probe.still_since - request.time:.3f} s。")
        if probe.stop_confirmed:
            echo = probe.stop_confirmed
            lines.append(f"首次确认 {echo.gear} 回显于 {echo.time:.3f} s，"
                         f"此时车速 {echo.speed:.3f} m/s，刹车回显 {echo.brake:.3f}。")
            if echo.gear == "PARKING":
                window = [row for row in rows if abs(row["time_s"] - echo.time) <= 0.25]
                lines.append("  P 挡回显前后各 0.25 s  " + describe_window(window))
        else:
            lines.append("未收到目标挡位回显。")
    for phase in dict.fromkeys(row["active_stage"] for row in rows):
        if phase == "连接首帧":
            continue
        first = next(row["time_s"] for row in rows if row["next_stage"] == phase)
        samples = [row for row in rows if row["active_stage"] == phase]
        early = [row for row in samples if row["time_s"] - first <= 0.5]
        steady = [row for row in samples if row["time_s"] - first >= 1.0
                  and row["gear_echo"] == row["active_gear_cmd"]]
        lines.extend((f"\n{phase}", "  指令后首 0.50 s  " + describe_window(early),
                      "  指令 1 s 后  " + describe_window(steady)))
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default=SCENE_NAME, choices=("斜坡泊车", "车辆直行"))
    parser.add_argument("--mode", default="stationary", choices=("stationary", "drive-stop", "park-stop"))
    args = parser.parse_args()

    from metacar import GearMode, SceneAPI, VehicleControl

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    LOG_DIR.mkdir(exist_ok=True)
    prefix = LOG_DIR / f"rules_{args.mode}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    probe, rows = RuleProbe(args.mode), []
    outcome = "中止：未获得平台结果。"
    try:
        print(f"等待本机『{args.scene}』。本轮 {args.mode}，记录文件前缀 {prefix}", flush=True)
        api = SceneAPI()
        api.connect()
        outcome = run(api, GearMode, VehicleControl, args.scene, probe, rows)
    except KeyboardInterrupt:
        outcome = "中止：收到停止命令。"
    finally:
        if rows:
            with prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        report = make_summary(probe, rows, outcome)
        prefix.with_name(prefix.name + "_summary.txt").write_text(report, encoding="utf-8")
        print(report, end="")
    return 0 if outcome.startswith("完成") else 1


if __name__ == "__main__":
    raise SystemExit(main())
