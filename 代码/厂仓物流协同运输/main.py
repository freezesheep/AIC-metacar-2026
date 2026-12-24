"""厂仓物流协同运输。选择 1+1 或 2+2 后接入一局训练。"""

import argparse
import sys
import time
import traceback

from local_runtime import runtime_path

sys.path.insert(0, runtime_path())

from metacar_multiagent import ScenarioCommandError, ScenarioConnectionError

from control.tracking import control, requires_stop
from core.connection import SUCCESS, TERMINAL, Log, connect, open_listener
from core.cycle import Cycle
from core.mission import Signals
from core.modes import PROFILES, build_dispatcher, choose_mode
from core.safety import actors, safe_speed
from core.transport import Transport
from core.world import CFG, Car, dist, pos, pretty
from planning.coordination import reservations
from planning.speed import SpeedMap
from planning.topology import Map
from tools.report import review, speed_map


def run(port=9100, listen=True, mode="2+2"):
    log = Log()
    log.mode = log.requested_mode = mode
    listener = api = ts = sig = speeds = transport = None
    cars = {}
    result = "未接入"
    rc = 1
    try:
        if mode == "1+1":
            from core.solo import SoloCycle, SoloSignals, SoloTransport, solo_speed

            signal_type, transport_type, speed_policy, cycle_type = (
                SoloSignals,
                SoloTransport,
                solo_speed,
                SoloCycle,
            )
            roles = "。双车分区搜索，运输车可协助确认 B，信号车负责剩余记录点、O 和 F。"
        else:
            signal_type, transport_type, speed_policy, cycle_type = Signals, Transport, safe_speed, Cycle
            roles = "。信号车确认 ABC、通过 O、扫描 F。运输车候场、过环岛并交付。"
        log.say("所选模式 " + mode + "，请启动厂仓物流协同运输 " + PROFILES[mode][0] + roles)
        if listen:
            listener = open_listener(port)
        api, task, ts = connect(port, listener, mode, log)
        log.say(
            "已接入", mode, "场景", task.scenario_id, "阶段", ts.phase, f"等待 {log.wait_seconds:.2f} 秒"
        )
        cars = {v.vehicle_id: Car(v) for v in task.vehicles}
        log.save("task.json", task)
        api.stop_vehicles(cars)
        scene = api.get_scene_static_data()
        log.save("scene.json", scene)
        m = Map(scene, task)
        speeds = SpeedMap(m)
        log.save("speed_zones.json", speeds.catalog())
        log.say(
            len(cars),
            "车",
            len(m.roads),
            "段道路",
            len(speeds.static),
            "段限速道路",
            CFG["preview_m"],
            "米预减速",
        )
        sig = signal_type(task, log)
        dispatch = build_dispatcher(mode, m, cars, log)
        transport = transport_type(task, dispatch)
        last_event = last_sample = last_report = -10.0
        first = True
        braking = None
        refreshed = False
        cycle = cycle_type(time.monotonic)
        log.t0 = time.monotonic()
        while True:
            tick = time.monotonic()
            now = tick - log.t0
            cycle.begin(tick)
            if now >= CFG["task_seconds"]:
                result = "达到本地运行时限"
                break
            if now - last_event >= (0.5 if sig.scanned and not sig.check_car else 1.2):
                cycle.timed("events", log.read_events, api)
                last_event = now
            obs, ts = cycle.read(api, cars, ts, sig)
            if ts.phase in TERMINAL:
                result = "平台结算 " + ts.phase
                break
            states = cycle.states(api, cars)
            dt = cycle.dt
            now = time.monotonic() - log.t0
            decision = time.monotonic()
            if first:
                log.save("start.json", states)
                first = False
            sig.observe(ts, obs, cars)
            if sig.submit(api, obs, cars, now):
                ts = api.get_task_state()
                sig.observe(ts, obs, cars)
                log.save("actions.json", log.actions)
                if sig.scanned:
                    log.save("after_scan.json", ts)
            sig.update_closures(ts, m)
            if not sig.remaining and not refreshed:
                log.save("after_signals.json", ts)
                log.say("三信号均已确认，检查路障扫描权限", sig.active)
                refreshed = True
            if transport.complete and dispatch.ready_to_stop(sig):
                if braking is None:
                    braking = now
                    log.say("全部交付和信号车回执已齐，停车并读取平台结果。")
                    for c in cars.values():
                        c.goal = "阶段结束停车"
                elif all(abs(c.v) < 0.12 for c in cars.values()) and now - braking >= 2.0:
                    result = "已完成停车，尚未收到平台结算"
                    rc = 2
                    break
            lamps = {l.road_id: l for ob in obs for l in ob.traffic_signals}
            for o in obs:
                for sign in speeds.observe(o.obstacles):
                    log.say("限速牌", cars[o.vehicle_id].name, sign)
                for obj in o.visible_objects:
                    if (
                        cars[o.vehicle_id].cargo
                        and obj.object_type.lower() == "signal"
                        and (mode != "1+1" or obj.object_id != sig.ids["B"])
                    ):
                        continue
                    key = (obj.object_id, obj.object_type, obj.state)
                    if key not in log.objs:
                        log.objs.add(key)
                        log.say(
                            "观测",
                            cars[o.vehicle_id].name,
                            key,
                            pretty(pos(obj.position)) if obj.position else None,
                            round(obj.distance_m, 1),
                            "m",
                            round(obj.observed_at_seconds, 2),
                            "s",
                        )
            if braking is None:
                traffic = actors(m, obs, cars)
                dispatch.avoid_traffic(traffic, now)
                dispatch.dispatch(sig, now, traffic, lamps)
                before = len(log.actions)
                transport.advance(api, ts, sig, now)
                if len(log.actions) != before:
                    log.save("actions.json", log.actions)
                    if transport.complete:
                        ts = api.get_task_state()
                        if ts.phase in TERMINAL:
                            result = "平台结算 " + ts.phase
                            break
            cycle.timings["planning"] = round(time.monotonic() - decision, 5)
            if time.monotonic() - decision > 0.15:
                cycle.states(api, cars, refresh=True)
            perception = cycle.perception(cars)
            log.rechecks = dispatch.rescues
            fleet = list(cars.values())
            targets = dict(sig.known, F=sig.marker, O=m.checkpoint, moving=sig.moving)
            log.distances = {
                c.id: {
                    k: round(dist(c.p, q), 2)
                    for k, q in targets.items()
                    if q is not None and (not c.cargo or k == "moving" or (mode == "1+1" and k == "B"))
                }
                for c in fleet
            }
            wait = reservations(fleet, lamps)
            blockers = actors(m, perception, cars, cycle.age)
            controls = {}
            for c in fleet:
                speeds.update(c)
                if mode == "2+2":
                    wait[c.id] = min(wait[c.id], dispatch.bike_gap(c, blockers))
                goal = speed_policy(c, lamps, blockers, m, wait[c.id])
                hazard = requires_stop(c, goal)
                if braking is not None:
                    goal = c.speed = 0.0
                    c.why = "阶段结束"
                controls[c.id] = control(c, goal, dt, emergency=hazard)
            latency = time.monotonic() - tick
            log.overruns += int(latency > 0.48 or dt > 0.7)
            log.stale_holds += sum(
                c.id in cycle.seen and c.why in ("感知过期", "状态过期") for c in fleet
            )
            log.cargo_nontransport_frames += sum(
                c.cargo and (not c.mission or c.mission[0] != "haul") for c in fleet
            )
            log.unobserved += sum(c.id not in cycle.seen for c in fleet)
            log.command_conflicts += int(
                all(controls[c.id].brake > 0.04 for c in fleet)
                and any(c.speed > abs(c.v) + 1.0 and c.why == "巡航" for c in fleet)
            )
            cycle.timings["fresh"] = [o.vehicle_id for o in obs]
            try:
                applied = cycle.timed("write", api.set_vehicle_controls, controls)
                cycle.applied()
                log.timing = cycle.timings
            except ScenarioCommandError as exc:
                if "mission has ended" not in str(exc).lower():
                    raise
                result = "平台已结束并锁定控制"
                break
            if set(applied) != set(cars):
                raise RuntimeError("批量控制未覆盖全部车辆")
            for c in fleet:
                c.throttle = controls[c.id].throttle
            log.monitor(fleet)
            log.measure_stops(fleet, controls, now)
            if now - last_sample >= CFG["telemetry_s"]:
                log.sample(now, ts, fleet, controls, lamps, blockers, latency, sig)
                last_sample = now
            if now - last_report >= 2.5:
                log.say(
                    ts.phase,
                    "确认",
                    sig.confirmed,
                    "/3",
                    "F",
                    sig.scanned,
                    "O",
                    bool(sig.check_car),
                    "已释放",
                    sum(c.passed for c in transport.trucks),
                    "已交付",
                    sum(c.delivered for c in transport.trucks),
                    "周期",
                    round(cycle.period, 3),
                    "秒",
                    "新观测",
                    len(obs),
                    "搜索采样覆盖",
                    dispatch.front.coverage(),
                    "%",
                )
                for c in fleet:
                    log.say(
                        c.name,
                        pretty(c.p),
                        f"{c.v * 3.6:.1f} km/h",
                        c.goal,
                        c.why,
                        (
                            "距"
                            + sig.remaining[0]
                            + " "
                            + str(log.distances[c.id][sig.remaining[0]])
                            + " m"
                        )
                        if not c.cargo and sig.remaining and sig.remaining[0] in sig.known
                        else "",
                        f"剩余 {c.remaining:.1f} m",
                    )
                last_report = now
            time.sleep(max(0.0, CFG["period"] - (time.monotonic() - tick)))
    except ScenarioConnectionError as exc:
        result = (
            "启动监听失败，请检查端口是否已被其他程序占用"
            if api is None
            else "训练连接已断开，已保留断开前记录"
        )
        log.say(result, str(exc))
        rc = 2
    except KeyboardInterrupt:
        result = "用户停止"
        rc = 130
    except Exception as exc:  # noqa: BLE001 - 入口边界保存完整故障栈，最后使车辆停车。
        result = "运行异常 " + str(exc)
        log.say(traceback.format_exc())
    finally:
        if listener is not None:
            listener.close()
        if api is not None:
            try:
                if api.peer_address is None:
                    raise ConnectionError("训练连接已断开，等待平台停车超时保护")
                if cars and (not ts or ts.phase not in TERMINAL):
                    try:
                        api.stop_vehicles(cars)
                    except (RuntimeError, OSError) as exc:
                        log.say("停车指令未接收", str(exc))
                log.read_events(api)
                log.final_events_read = True
                ts = api.get_task_state()
                log.save("last_state.json", ts)
                if sig is not None:
                    sig.observe(ts, [], cars)
                    sig.update_closures(ts, m)
                if sig is not None and not sig.remaining:
                    log.save("next_task.json", api.get_task())
            except (RuntimeError, OSError, ValueError, TypeError) as exc:
                log.say("结束时无法取得平台回执", str(exc))
            finally:
                api.close()
        if ts and ts.phase in TERMINAL and transport is not None:
            rc = 0 if ts.phase in SUCCESS and sig.complete and transport.complete else 1
            result = (
                "平台结算 "
                + ts.phase
                + ("，各项回执完整" if sig.complete and transport.complete else "，回执不全")
            )
        if transport and transport.complete and sig.complete and (not ts or ts.phase not in TERMINAL):
            result = "各项回执完整，平台结算状态待核对。" + result
        log.finish(result, ts, sig, speeds)
        try:
            review(log.dir)
            if speeds is not None:
                speed_map(m, speeds, log.dir / "限速地图.svg")
        except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
            print("生成复盘失败，原始运行记录已保存。", error)
    return rc


if __name__ == "__main__":
    args = argparse.ArgumentParser(description="厂仓物流协同运输 V2-R2")
    args.add_argument("--mode", choices=PROFILES, help="跳过交互选择，直接指定车队")
    args.add_argument("--check", action="store_true", help="离线检查安装和模式，不建立平台连接")
    args.add_argument("--port", type=int, default=9100)
    args.add_argument("--connect", action="store_true", help="仅供旧式场景使用，默认由算法监听")
    opts = args.parse_args()
    if opts.check:
        import metacar_multiagent
        import shapely

        from core.scheduler import Scheduler
        from core.solo import SoloScheduler

        print(
            f"Python {sys.version.split()[0]}  MetaCar Multiagent {metacar_multiagent.__version__}  Shapely {shapely.__version__}"
        )
        print(
            CFG["version"],
            "离线检查通过",
            "1+1",
            SoloScheduler.__name__,
            "2+2",
            Scheduler.__name__,
            "未连接平台。",
        )
        raise SystemExit(0)
    selection = opts.mode or choose_mode()
    raise SystemExit(run(opts.port, not opts.connect, selection) if selection else 0)
