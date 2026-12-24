"""低速仿真测绘入口。每次连接最多起步一次，重开后保持驻车。"""

from __future__ import annotations

import csv
import logging
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing

import config
from capture import Recording
from platform_api import Standstill
from survey_drive import SurveyDrive

log = logging.getLogger(__name__)


def _logs(folder, stack):
    def writer(filename, fields):
        f = stack.enter_context(
            (folder / filename).open("w", encoding="utf-8-sig", newline="", buffering=1)
        )
        table = csv.writer(f)
        table.writerow(fields.split())
        return table

    return (
        writer(
            "telemetry.csv",
            "t_s phase progress_m offset_m x_m y_m yaw_deg speed_mps accel_mps2 target_mps gear throttle brake steering ground_fraction obstacle_gap_m nearest reason",
        ),
        writer("objects.csv", "t_s id kind x_m y_m z_m ori_z_deg length_m width_m vx_mps vy_mps"),
    )


def _report(folder):
    from survey_report import analyze

    analyze(folder)


def run_survey(api, output, speed=config.SURVEY_SPEED_MPS, interval=None, *, limits=None):
    interval = config.survey_interval(speed, interval)
    static = api.get_scene_static_data()
    drive = rec = None
    hold = Standstill()
    failure = None
    last_t = None
    next_log = 0.0
    phase = None
    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="survey") as pool,
        ExitStack() as stack,
    ):
        frames = stack.enter_context(closing(api.main_loop()))
        try:
            for msg, images in frames:
                t = msg.scene_status.used_time
                if rec is None:
                    try:
                        drive = SurveyDrive(static, msg, speed, limits=limits)
                        output.mkdir(parents=True, exist_ok=True)
                        if shutil.disk_usage(output).free < 1_500_000_000:
                            raise ValueError("磁盘可用空间不足 1.5 GB")
                        rec = Recording(
                            output,
                            static,
                            msg.scene_status,
                            config.SURVEY_TIMEOUT_S,
                            interval,
                            pool,
                            survey=drive,
                        )
                        telemetry, objects = _logs(rec.folder, stack)
                        log.info(
                            "中央通道 %.2f m，目标 %.2f m/s，左右相机 %s、%s",
                            drive.limit,
                            speed,
                            drive.cams["left"],
                            drive.cams["right"],
                        )
                    except Exception:
                        api.set_vehicle_control(hold.update(msg))
                        raise
                if rec.finished:
                    api.set_vehicle_control(hold.update(msg))
                    continue
                if last_t is not None and (
                    t < last_t - 1e-6 or msg.scene_status.sub_scene_name != rec.name
                ):
                    drive.halt("场景重开，结束本次采集")
                    api.set_vehicle_control(hold.update(msg))
                    rec.finish(drive.reason)
                    continue
                rec.check()
                if rec.failed:
                    drive.halt("后台写入失败")
                if (rec.folder / "STOP").exists():
                    drive.halt("人工停止")
                try:
                    command = drive.update(msg, images)
                except Exception as exc:
                    log.exception("控制数据异常，停车")
                    failure = exc
                    drive.halt("控制异常")
                    command = drive.stopped_command(msg)
                api.set_vehicle_control(command)
                if math.isfinite(t):
                    last_t = t
                else:
                    continue
                p, car = msg.pose_gnss, msg.main_vehicle
                if phase != drive.stage or t >= next_log:
                    log.info(
                        "t=%.2f  %s  前移 %.2f/%.2f m  横偏 %+.2f m  速度 %+.2f m/s  %s",
                        t,
                        drive.stage,
                        drive.station,
                        drive.limit,
                        drive.cross,
                        car.speed,
                        drive.reason or "",
                    )
                    phase = drive.stage
                    next_log = t + 2
                try:
                    telemetry.writerow(
                        [
                            t,
                            drive.stage,
                            drive.station,
                            drive.cross,
                            p.pos_x,
                            p.pos_y,
                            p.ori_z,
                            car.speed,
                            drive.accel,
                            drive.ref,
                            car.gear.name,
                            command.throttle,
                            command.brake,
                            command.steering,
                            drive.ground,
                            drive.nearest,
                            drive.object_id,
                            drive.reason,
                        ]
                    )
                    for o in msg.obstacles:
                        objects.writerow(
                            [
                                t,
                                o.id,
                                o.type.name,
                                o.pos_x,
                                o.pos_y,
                                o.pos_z,
                                o.ori_z,
                                o.length,
                                o.width,
                                o.vel_x,
                                o.vel_y,
                            ]
                        )
                except OSError as exc:
                    failure = exc
                    drive.halt("日志写入失败")
                rec.push(msg, images, command, final_reason=drive.reason if drive.parked else None)
                if rec.finished:
                    log.info("本轮已确认 P 挡，可以停止训练。输出 %s", rec.folder)
                    rec.jobs.append(pool.submit(_report, rec.folder))
        finally:
            if rec:
                if not rec.finished:
                    rec.finish(drive.reason or "训练结束或连接中断")
                    rec.jobs.append(pool.submit(_report, rec.folder))
                rec.check(wait=True)
    if rec is None:
        raise RuntimeError("未收到动态采样数据")
    if rec.failed or failure:
        raise RuntimeError("测绘存在错误，请查看本次日志") from failure
    return rec.folder


if __name__ == "__main__":
    from main import main

    raise SystemExit(main(["survey"]))
