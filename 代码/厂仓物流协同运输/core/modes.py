"""厂仓物流 v1、v2 工单与启动界面。模式选择从不改变平台实际车辆数量。"""

from collections import Counter

from core.world import CFG

PROFILES = {"1+1": ("v1", 1), "2+2": ("v2", 2)}


def choose_mode():
    print("\n  厂仓物流协同运输  | ", CFG["version"])
    print("  1+1   一辆运输车、一辆信号车    v1")
    print("  2+2   两辆运输车、两辆信号车    v2\n")
    while True:
        try:
            raw = input("请选择 1+1 或 2+2（输入 1 或 2 也可以）> ")
        except (EOFError, KeyboardInterrupt):
            print("\n退出，未连接平台。")
            return None
        value = "".join(raw.strip().split()).translate(str.maketrans("１２＋", "12+"))
        mode = {"1": "1+1", "2": "2+2"}.get(value, value)
        if mode in PROFILES:
            return mode
        print("输入无效。请选择 1+1 或 2+2。")


def identify(task):
    fleet = list(task.vehicles)
    if not fleet or len({v.vehicle_id for v in fleet if v.vehicle_id}) != len(fleet):
        raise ValueError("工单车辆编号为空或重复")
    roles = Counter(v.role for v in fleet)
    for mode, (version, count) in PROFILES.items():
        if task.scenario_id.lower() == version and roles == {"Cargo": count, "Patrol": count}:
            return mode
    raise ValueError(f"工单 {task.scenario_id} 与支持的车队不一致，实际角色 {dict(roles)}")


def build_dispatcher(mode, road_map, cars, log):
    if mode == "1+1":
        from core.solo import SoloScheduler

        return SoloScheduler(road_map, cars, log)
    if mode == "2+2":
        from core.scheduler import Scheduler

        return Scheduler(road_map, cars, log)
    raise ValueError("未选择受支持的模式")
