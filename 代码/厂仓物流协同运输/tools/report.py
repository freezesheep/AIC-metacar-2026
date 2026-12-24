"""离线绘制当局公开路网和限速段，复核逐车速度、信号回执与平台事件。"""

import json
from collections import Counter
from html import escape

import numpy as np

from core.world import CFG


def speed_map(m, speeds, output):
    base = m.xy.max(axis=0)
    span = base - m.xy.min(axis=0)
    scale = min(1050 / span[1], 685 / span[0])

    def screen(p):
        x, y = (base - p) * scale
        return 115 + y, 170 + x

    def points(lane):
        return " ".join("{:.1f},{:.1f}".format(*screen(p)) for p in lane)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 990" width="1280" height="990">',
        "<title>V3 厂仓物流限速区示意图</title>",
        '<rect width="1280" height="990" fill="#f4f7fa"/>',
        '<g font-family="Microsoft YaHei UI, Microsoft YaHei, sans-serif" fill="#102c46">',
    ]

    def label(x, y, t, size=16, color="#16344e", weight=500, anchor="start"):
        svg.append(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(t))}</text>'
        )

    label(65, 60, "V3   /   厂仓物流限速区", 32, weight=700)
    label(66, 99, "按本局静态路网标记 · 地图上方为北，右侧为东 · 数字为双向道路 ID", 17)
    svg.append('<rect x="796" y="34" rx="12" width="423" height="78" fill="#e4edf4"/>')
    label(823, 67, "15 km/h", 23, "#bf351f", 700)
    label(823, 94, "题面区间限速", 15)
    label(980, 67, str(CFG["zone_target_kmh"]) + " km/h", 23, "#106850", 700)
    label(980, 94, "控制目标", 15)
    label(1125, 67, f"≥ {CFG['preview_m']} m", 21, weight=700)
    label(1125, 94, "预减速", 15)
    svg.append('<rect x="60" y="130" width="1160" height="767" rx="18" fill="white" stroke="#dbe4eb"/>')
    for rid, ll in m.lanes.items():
        for lane in ll:
            svg.append(
                f'<polyline points="{points(lane)}" stroke="#bacbd6" stroke-linecap="round" stroke-width="6.5" fill="none"/>'
            )
    for rid in sorted(m.avoid):
        for lane in m.lanes[rid]:
            svg.append(
                f'<polyline points="{points(lane)}" stroke="#506378" stroke-dasharray="5 6" stroke-width="4" fill="none"/>'
            )
    seen = set()
    for rid in sorted(speeds.static):
        r = m.lanes[rid][0]
        svg.append(
            f'<polyline points="{points(r)}" stroke="#d7492a" stroke-linecap="round" stroke-width="6" fill="none"/>'
        )
    for rid in sorted(speeds.static):
        if rid in seen:
            continue
        pair = sorted({rid} | speeds.pairs[rid], key=lambda v: int(v) if v.isdigit() else 0)
        seen.update(pair)
        lane = m.lanes[rid][0]
        mid = np.mean([np.mean(m.lanes[o][0], axis=0) for o in pair], axis=0)
        x, y = screen(mid)
        if abs(lane[0, 0] - lane[-1, 0]) > abs(lane[0, 1] - lane[-1, 1]):
            x += 58.0
        else:
            y += 26.0
        svg.append(
            f'<rect x="{x - 44:.1f}" y="{y - 15:.1f}" rx="7" width="88" height="30" fill="#fff0e9" stroke="#e2ae97"/>'
        )
        label(x, y + 5, " / ".join(pair), 14, "#9f2d14", 700, "middle")
    x, y = screen(m.center)
    label(x, y + 5, "环岛", 14, weight=700, anchor="middle")
    for z in m.fences:
        x, y = screen(z)
        label(x, y - 18, "围挡", 14, weight=700, anchor="middle")
    for x, stroke, desc in [
        (74, "#bacbd6", "普通道路"),
        (255, "#d7492a", "限速道路"),
        (436, "#506378", "规划避让路段"),
    ]:
        svg.append(f'<rect x="{x}" y="925" width="30" height="7" rx="3" fill="{stroke}"/>')
        label(x + 42, 934, desc, 16)
    label(1200, 934, "区间按道路几何投影，控制另计车身与制动余量。", 16, anchor="end")
    svg.extend(["</g>", "</svg>"])
    output.write_text("\n".join(svg), encoding="utf-8")


def clean_delivery(data):
    """只核验平台结算和逐车回执，离线结果没有平台结算字段。"""
    if (
        data.get("platform_phase") not in ("Complete", "Completed")
        or not data.get("final_events_read")
        or not data.get("receipts_complete")
        or data.get("cargo_nontransport_frames", 0) != 0
        or data.get("verified") != 3
        or not data.get("scan_vehicle")
        or not data.get("checkpoint_vehicle")
    ):
        return False
    if any(
        any(
            x in e["event_type"].lower()
            for x in (
                "violation",
                "collision",
                "penalty",
                "unauthorized",
                "crash",
                "excessive_acceleration",
            )
        )
        for e in data["events"]
    ):
        return False
    actions = [e for e in data["actions"] if e["granted"]]
    if [e["target"] for e in actions[:4]] != list("ABCF"):
        return False
    fleet = data.get("transport", {})
    if any(e.get("car") in fleet for e in actions[:4]):
        return False
    required = 1 if data.get("mode") == "1+1" else 2
    if len(fleet) != required or len({st["berth"] for st in fleet.values()}) != required:
        return False
    if len({st["vehicle_id"] for st in fleet.values()}) != required:
        return False
    if any(
        data[key] in {t.get("vehicle_id") for t in fleet.values()}
        for key in ("scan_vehicle", "checkpoint_vehicle")
    ):
        return False
    owner = None
    for e in actions[4:]:
        if e["action"] == "request_entry":
            if owner is not None or e.get("owner_before") != "":
                return False
            owner = e["car"]
        elif e["action"] == "release":
            if e["car"] != owner:
                return False
            owner = None
    for name, st in fleet.items():
        records = [e for e in actions[4:] if e["car"] == name]
        if [e["action"] for e in records] != ["request_entry", "release", "deliver"]:
            return False
        if (
            not st["inside"]
            or not st["released"]
            or not st["delivered"]
            or records[1].get("owner_before") != st["vehicle_id"]
            or records[-1]["target"] != st["berth"]
        ):
            return False
    return owner is None


def streak(folder, code, mode="2+2"):
    # 仅核对最近同版本、已开始的连续训练。中断、缺报告或变更代码均中止计数。
    sessions = sorted(
        (f.parent for f in folder.parent.glob("*/start.json") if f.parent.name <= folder.name),
        reverse=True,
    )
    n = 0
    for run in sessions:
        try:
            data = json.loads((run / "summary.json").read_text("utf8"))
            if data.get("mode", "2+2") != mode:
                continue
            if not code or data.get("sha256") != code or not clean_delivery(data):
                break
        except (OSError, ValueError, TypeError, KeyError):
            break
        n += 1
        if n >= 3:
            break
    return n


def review(folder):
    data = json.loads((folder / "summary.json").read_text("utf8"))
    summary = [
        "# V3 训练记录 " + folder.name,
        "",
        f"模式 {data.get('mode', '2+2')}   ·   程序版本 {data['version']}   ·   {data['sha256'][:12]}",
        "",
        f"结果为 {data['result']}，平台已确认 {data['verified']} 个信号。",
        "",
        f"平台限速区超速事件共 {data['speed_zone_events']} 次。区内测速包含控制缓冲区。",
        "",
        "|车辆|全程峰值 km/h|区内峰值 km/h|区内超过 15.5 km/h 的采样数|",
        "|---|---:|---:|---:|",
    ]
    for name, v in data["peaks"].items():
        summary.append(f"|{name}|{v['max_kmh']:.2f}|{v['marked_max_kmh']:.2f}|{v['over_15_5_samples']}|")
    if "scan_vehicle" in data:
        task_file = folder / "task.json"
        names = (
            {
                v["vehicle_id"]: v.get("display_name") or v["vehicle_id"]
                for v in json.loads(task_file.read_text("utf8"))["vehicles"]
            }
            if task_file.exists()
            else {}
        )
        summary.extend(
            [
                "",
                "## 信号车分工",
                "",
                f"- F 扫描回执来自 {names.get(data['scan_vehicle'], '尚未确认的车辆')}"
                if data["scan_vehicle"]
                else "- F 尚无信号车扫描成功回执",
                f"- O 通过事件来自 {names.get(data['checkpoint_vehicle'], '尚未确认的车辆')}"
                if data["checkpoint_vehicle"]
                else "- O 尚无信号车通过事件",
                f"- 收到的固定黄标坐标为 {data['roadblock_xy']}"
                if data["roadblock_xy"]
                else "- 未收到固定黄标坐标",
            ]
        )
    if "scan_granted" in data:
        summary += [
            "",
            "路障扫描"
            + ("已确认" if data["scan_granted"] else "未确认")
            + "，封路列表 "
            + (", ".join(data["closed_roads"]) or "未返回"),
            "",
        ]
        for name, v in data["peaks"].items():
            summary.append(
                f"- {name} 目标峰值 {v['max_target_kmh']:.2f} km/h，实速达到 49.5 km/h 的控制帧共 {v['at_50_samples']} 次。"
            )
        for back in data.get("reverse_entries", []):
            summary.append(
                f"- {back['car']} 顶路倒入。起始 {back.get('start_s')} 秒，记录 A {back.get('accepted_s')} 秒，结束 {back.get('end_s')} 秒。{back['result']}，倒车峰值 {back['peak_kmh']} km/h，最大横偏 {back['max_error_m']} 米。"
            )
        for stop in data.get("key_stops", []):
            summary.append(
                f"- {stop['car']} 通过 {stop['key']} 后，初速 {stop['start_mps']:.2f} m/s，行驶中最大制动 {stop['moving_peak_brake']:.1%}，强制动 {stop['emergency_frames']} 帧，最小剩余距离 {stop['min_remaining_m']:.2f} 米。"
            )
        for w in data.get("scan_windows", []):
            extra = (
                f"，可用 {w['available_s']} 秒，预计需要 {w['need_s']} 秒" if "available_s" in w else ""
            )
            summary.append(f"- {w['car']} 在 {w['t']} 秒进入扫码通道，{w['phase']}{extra}。")
        for turn in data.get("uturns", []):
            summary.append(
                f"- {turn['car']} 在 {turn['gate']} 号进口掉头。车心进入时间 {turn['entry_s']} 秒，灯色 {turn['color']}，剩余 {turn['green_remaining_s']} 秒，回正时间 {turn.get('exit_s') or '未记录'}，最大横向偏差 {turn['max_error_m']} 米。"
            )
        if data.get("transport"):
            if "cargo_nontransport_frames" in data:
                summary.append(
                    f"\n运输车执行非运输任务的车帧数为 {data['cargo_nontransport_frames']}，期望为 0。"
                )
            summary.extend(
                [
                    "",
                    "## 环岛与交付",
                    "",
                    f"同一代码连续验收进度为 **{streak(folder, data['sha256'], data.get('mode', '2+2'))}/3**。仅统计平台确认完成、回执完整、所有运输车整车入位且未收到违规或碰撞事件的训练局。",
                    "",
                    f"平台阶段为 {data.get('platform_phase')}。环岛已释放 {data['released_count']} 辆，泊位已交付 {data['delivered_count']} 个。",
                    "",
                    "|车辆|进出方向|阶段|已释放|泊位|已交付|整车在框内|纵向、横向误差 m 与航向误差 °|",
                    "|---|---|---|---|---|---|---|---|",
                ]
            )
            for name, st in data["transport"].items():
                err = st.get("error_m_m_deg")
                label = ", ".join(f"{x:.3f}" for x in err) if err else "未分配"
                summary.append(
                    f"|{name}|{st['arm'] or '待定'} → {st['exit'] or '待定'}|{st['stage']}|{'是' if st['released'] else '否'}|{st['berth'] or '待定'}|{'是' if st['delivered'] else '否'}|{'是' if st['inside'] else '否'}|{label}|"
                )
            summary.append("")
            for name, st in data["transport"].items():
                t = st.get("times_s", {})
                moments = [
                    f"{title} {t[step]:.2f} 秒"
                    for step, title in [
                        ("stage", "出发"),
                        ("wait", "停稳"),
                        ("grant", "获准"),
                        ("cross", "归属确认"),
                        ("depart", "释放"),
                        ("done", "交付"),
                    ]
                    if step in t
                ]
                if moments:
                    summary.append(f"- {name} " + " · ".join(moments))
            for name, v in data["peaks"].items():
                summary.append(f"- {name} 倒车实速峰值 {v['reverse_max_kmh']:.2f} km/h")
        for decision in data.get("haul_decisions", []):
            plans = decision["plans"]
            summary.extend(
                [
                    "",
                    "## 环岛候选方案",
                    "",
                    f"{decision['t']:.2f} 秒完成规划。按综合代价从低到高排列，预计交付时间为当局相对秒数。",
                    "",
                    "|首车|分配|预计最后交付|综合代价|",
                    "|---|---|---|---|",
                ]
            )
            for row in plans:
                jobs = "、".join(v["car"] + " " + v["arm"] + "→" + v["bay"] for v in row["legs"])
                summary.append(f"|{row['first']}|{jobs}|{row['finish_s']:.2f}|{row['rank']:.2f}|")
        summary.extend(["", "## 违规统计", ""])
        grouped = Counter(e["event_type"] for e in data["events"])
        for key in (
            "road_boundary_violation",
            "red_light_violation",
            "collision",
            "speed_zone_violation",
            "excessive_acceleration",
        ):
            summary.append(f"- {key} 共 {grouped[key]} 次")
    summary += ["", "## 交互记录", ""]
    for rec in data["actions"]:
        summary.append(
            f"- {rec['t']:.2f} 秒 · {rec['car']} · {rec.get('action', '')} {rec['target']} · {rec['distance']:.2f} 米 · "
            + ("成功" if rec["granted"] else "拒绝")
            + " "
            + rec["message"]
        )
        if rec.get("patrol_distance") is not None:
            summary.append(f"  - 提交时距移动巡逻车 {rec['patrol_distance']:.2f} 米")
    if not data["actions"]:
        summary.append("没有提交记录。")
    summary += ["", "## 平台事件", ""]
    for e in data["events"]:
        summary.append(
            f"- {e['elapsed_seconds']:.2f} 秒 · {e['event_type']} · {e['message']} · {e['object_id']}"
        )
    if not data["events"]:
        summary.append("未读取到事件。")
    count = Counter()
    timings = []
    closest = {}
    for line in (folder / "trace.jsonl").read_text("utf-8").splitlines():
        row = json.loads(line)
        if row.get("timing"):
            timings.append(row["timing"])
        for car in row["cars"]:
            distances = car.get("signal_distances_m", {})
            for key in ("F", "O", "moving"):
                if key in distances:
                    best = closest.setdefault(car["name"], {})
                    best[key] = min(best.get(key, float("inf")), distances[key])
            if abs(car["v"]) < 0.2:
                count[(car["name"], car["reason"])] += 1
    if timings:
        summary.extend(
            [
                "",
                "## 控制周期和停车原因",
                "",
                f"超过旧版耗时阈值共 {data['control_stalls']} 轮，仅计数。全车制动且至少一车巡航目标高于实际速度 1 m/s 以上共 {data.get('all_braking_while_below_cruise', 0)} 轮。",
                f"初始等待观测 {data.get('initial_unsampled_vehicle_frames', 0)} 车次，数据过期保护 {data.get('stale_vehicle_holds', 0)} 车次。每辆车每个控制周期单独计数。",
                f"限速区及车身缓冲段高于当前牌面速度的原始读数共 {sum(p.get('over_limit_samples', 0) for p in data['peaks'].values())} 车次。正式扣分看平台事件。",
                "",
                "|采样项目|中位数 ms|P95 ms|最大值 ms|",
                "|---|---:|---:|---:|",
            ]
        )
        for k, title in [
            ("dt", "全车状态更新间隔"),
            ("observations", "局部观测合计"),
            ("fleet", "全车位姿"),
            ("task", "共享任务补读"),
            ("events", "事件读取"),
            ("planning", "调度及交互"),
            ("write", "批量写入"),
            ("pose_age", "控制前状态年龄"),
        ]:
            values = [v[k] * 1000 for v in timings if k in v]
            if values:
                summary.append(
                    f"|{title}|{np.median(values):.1f}|{np.percentile(values, 95):.1f}|{max(values):.1f}|"
                )
    if closest:
        summary.extend(
            [
                "",
                "## 轨迹采样中的最小中心距离（米）",
                "",
                "|车辆|F 黄标|O 必经点|已观测的巡逻车|",
                "|---|---:|---:|---:|",
            ]
        )
        for name, row in closest.items():
            summary.append(
                "|"
                + name
                + "|"
                + "|".join(f"{row[k]:.2f}" if k in row else "无采样" for k in ("F", "O", "moving"))
                + "|"
            )
    summary += ["", "## 低速等待采样", ""]
    for (name, why), n in count.most_common(12):
        summary.append(f"- {name} · {why} · {n} 帧")
    (folder / "复盘.md").write_text("\n".join(summary) + "\n", encoding="utf8")
