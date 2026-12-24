"""信号阶段的目标共享与交互。仅观测车自己能使用当帧的铭牌。"""

import json
import re

from metacar_multiagent import ScenarioCommandError

from core.world import CFG, dist, pos, pretty

LABEL = r"(?:signal[_ -]?key|key|code|验证码|验证密钥|密钥|口令|密码|校验码|秘钥)"


def key_field(hint, label):
    """仅提取当前观测提供的字段，原样保留大小写、前导零和分隔符。"""
    raw = hint.strip().lstrip("\ufeff").strip()
    if not raw:
        return "", "空白"
    if raw.startswith(("{", '"')):
        try:
            obj = json.loads(raw)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            for k, v in obj.items():
                if re.fullmatch(LABEL, k, re.IGNORECASE) and isinstance(v, (int, str)):
                    return str(v).strip(), "JSON字段"
        if isinstance(obj, str):
            return obj.strip(), "引号"
    match = re.search(
        rf"""(?i)(?<![a-z]){LABEL}["'”]?(?:\s*(?:[:=：|#]|为|是|is\b)\s*|\s+)["'“‘《【<\[]?([^\s'",，;；|”’》】>\]。{{}}]+)""",
        raw,
    )
    if match:
        return match[1], "标签字段"
    match = re.fullmatch(rf"(?i)(?:signal\s*|信号\s*)?{label}\s*[:=：|]\s*(\S+)", raw)
    if match:
        return match[1], "信号标签"
    return raw, "直接值"


def hint_shape(raw):
    # 只保留签名结构、字符类别和长度，不记录码值。
    def mask(match):
        s = match[0]
        kind = "数字" if s.isdigit() else ("字母" if s.isascii() and s.isalpha() else "字符")
        return f"<{kind}{len(s)}>"

    return re.sub(r"\w+", mask, raw[:90])


class Signals:
    def __init__(self, task, log):
        self.log = log
        self.valid = "submit_key" in task.allowed_actions
        sigs = [o for o in task.shared_task_objects if o.object_type == "signal"]
        if len(sigs) != 3 or not self.valid:
            raise ValueError("该工单缺少三处现场信号或 submit_key")
        by_name = {o.display_name.strip().upper()[-1:]: o.object_id for o in sigs}
        if not all(label in by_name for label in "ABC"):
            by_name = {label: o.object_id for label, o in zip("ABC", sigs)}
        self.ids = {k: by_name[k] for k in "ABC"}
        self.names = {v: k for k, v in self.ids.items()}
        self.known = {}
        self.confirmed = 0
        self.retry = {}
        self.last = {}
        self.pending = None
        self.rejected = {}
        self.failures = {}
        self.scan_allowed = "scan" in task.allowed_actions
        self.active = self.scanned = False
        self.block = self.block_xy = None
        self.block_state = None
        self.patrol_ids = {v.vehicle_id for v in task.vehicles if v.role == "Patrol"}
        self.marker = None
        self.moving = None
        self.motion = None
        self.radius = CFG["scan_m"]
        self.scan_car = None
        self.check_car = None
        self.checkpoint = next(
            (o.object_id for o in task.shared_task_objects if o.object_type == "checkpoint"), None
        )
        self.event_cursor = 0
        self.scan_phase = False
        self.closed = set()
        self.scan_retry = 0.0
        self.seen_shapes = set()
        for o in sigs:
            if o.position is not None:
                self.remember(o.object_id, pos(o.position), "工单")

    @property
    def remaining(self):
        return list("ABC"[self.confirmed :])

    @property
    def scan_radius(self):
        # 到点、减速和交互用同一半径，不能以路障巡逻车的感知距离代替黄标距离。
        return min(self.radius, 2.7)

    @property
    def complete(self):
        return (
            not self.remaining
            and self.scanned
            and self.scan_car in self.patrol_ids
            and self.check_car in self.patrol_ids
        )

    def checkpoint_events(self, cars):
        records = getattr(self.log, "events", [])
        for ev in records[self.event_cursor :]:
            if ev.get("event_type") == "roadblock_scanned" and ev.get("vehicle_id") in self.patrol_ids:
                # 指令回执延迟或丢失时，仍以平台记录的实际扫码车为准。
                self.scanned = True
                self.scan_car = ev["vehicle_id"]
            if ev.get("event_type") != "checkpoint_reached":
                continue
            vid = ev.get("vehicle_id")
            if self.checkpoint and ev.get("object_id") != self.checkpoint:
                continue
            if vid in self.patrol_ids and vid in cars:
                self.check_car = vid
                self.log.say("平台已确认信号车经过O", cars[vid].name)
            else:
                self.log.say("必经点事件非信号车触发，未计入本轮验收", vid)
        self.event_cursor = len(records)

    def remember(self, oid, q, source):
        label = self.names[oid]
        if label not in self.known or dist(self.known[label], q) > 0.25:
            self.log.say("发现信号", label, pretty(q), source)
            self.known[label] = q

    def observe(self, ts, obs, cars):
        if ts.total_signal_count != 3 or not 0 <= ts.verified_signal_count <= 3:
            raise ValueError("工单信号计数异常")
        if self.confirmed != ts.verified_signal_count:
            self.log.say("平台已确认", ts.verified_signal_count, "/ 3")
            self.confirmed = ts.verified_signal_count
            self.pending = None
        self.checkpoint_events(cars)
        self.moving = self.motion = None
        self.scan_phase = str(getattr(ts, "phase", "")).lower() == "scan"
        self.active = bool(getattr(ts, "roadblock_active", False))
        for obj in ts.shared_task_objects:
            if obj.object_type.lower() == "roadblock":
                self.watch_block(obj)
                if self.scan_phase and str(obj.state).lower() == "active":
                    self.active = True
            if obj.object_id in self.names and obj.position is not None:
                self.remember(obj.object_id, pos(obj.position), "共享状态")
        for o in obs:
            for x in o.visible_objects:
                if getattr(x, "object_type", "").lower() == "roadblock":
                    self.watch_block(x, o)
                if x.object_id not in self.names or o.vehicle_id not in cars:
                    continue
                # V2 运输车只贡献位置；提交仍要求信号车本帧可见的密钥。
                if o.vehicle_id not in self.patrol_ids and len(self.patrol_ids) != 2:
                    continue
                c = cars[o.vehicle_id]
                k = (c.id, x.object_id)
                if self.last.get(k) != x.state:
                    self.log.say(
                        "铭牌",
                        c.name,
                        self.names[x.object_id],
                        x.state,
                        round(x.distance_m, 2),
                        "米",
                        "可读取" if x.hint else "无验证码",
                    )
                    self.last[k] = x.state
                if x.position is not None:
                    self.remember(x.object_id, pos(x.position), c.name)
                elif x.relative_position is not None:
                    self.remember(x.object_id, pos(o.position) + pos(x.relative_position), c.name)

    def watch_block(self, x, ob=None):
        q = None
        if getattr(x, "position", None) is not None:
            q = pos(x.position)
        elif ob is not None and getattr(x, "relative_position", None) is not None:
            q = pos(ob.position) + pos(x.relative_position)
        if ob is not None and self.marker is not None and x.object_id != self.block:
            return
        if ob is None or self.marker is None:
            if x.object_id != self.block or x.state != self.block_state:
                self.log.say(
                    "扫码黄标" if ob is None else "移动路障",
                    x.object_id,
                    x.state,
                    pretty(q) if q is not None else "待定位",
                )
            self.block, self.block_state = x.object_id, x.state
        if ob is None:
            if q is not None:
                self.marker = q
                self.block_xy = q
            radius = getattr(getattr(x, "uncertainty_region", None), "radius_m", 0.0)
            if radius and radius > 0:
                self.radius = min(CFG["scan_m"], radius)
        elif q is not None:
            # 同一 ID 的共享任务位置是扫码黄标，局部观测位置是巡逻车。
            self.moving = q
            self.motion = pos(x.velocity) if getattr(x, "velocity", None) is not None else None
            if self.marker is None:
                self.block_xy = q

    def update_closures(self, ts, m):
        for obj in ts.shared_task_objects:
            kind = obj.object_type.lower()
            if kind == "checkpoint" and obj.position is not None and not self.check_car:
                q = pos(obj.position)
                if m.checkpoint is None or dist(m.checkpoint, q) > 0.25:
                    m.set_checkpoint(q)
                    self.checkpoint = obj.object_id
                    self.log.say("更新必经点", pretty(q))
            if kind not in ("roadblock", "closed_road"):
                continue
            fresh = set()
            if obj.road_ids or obj.lane_ids:
                fresh.update(m.close(obj))
            region = getattr(obj, "uncertainty_region", None)
            if kind == "closed_road" and region and region.shape.lower() == "rectangle":
                # 个别工单只返回封路矩形。使用车道内部采样，排除仅接触端点的相邻路段。
                lo, hi = pos(region.minimum), pos(region.maximum)
                key = (*lo, *hi)
                if getattr(self, "closed_region", None) != key:
                    self.closed_region = key
                    for rid, ll in m.lanes.items():
                        if any(
                            (((lane > lo + 0.1) & (lane < hi - 0.1)).all(axis=1)).any() for lane in ll
                        ):
                            fresh.add(rid)
                    m.closed.update(fresh)
                    m.avoid.update(fresh)
            fresh -= self.closed
            if fresh:
                self.log.say("扫描封路更新", sorted(fresh), "车道", list(obj.lane_ids))
                self.closed.update(fresh)

    def scan(self, api, obs, cars, now):
        if (
            self.remaining
            or not self.active
            or not self.scan_allowed
            or (len(self.patrol_ids) == 2 and self.marker is None)
            or self.scanned
            or now < self.scan_retry
        ):
            return False
        seen = []
        for o in obs:
            vid = o.vehicle_id
            if vid not in self.patrol_ids or vid not in cars or cars[vid].cargo:
                continue
            c = cars[vid]
            if len(self.patrol_ids) == 2 and abs(c.v) >= 0.12:
                # 先让控制循环完成到点停车，再提交可能阻塞的交互请求。
                continue
            for x in o.visible_objects:
                kind = getattr(x, "object_type", "").lower()
                yellow = (
                    kind == "beacon"
                    and self.marker is not None
                    and getattr(x, "position", None) is not None
                    and dist(pos(x.position), self.marker) < 1.0
                )
                if not yellow and (kind != "roadblock" or (self.block and x.object_id != self.block)):
                    continue
                if self.marker is not None:
                    d = dist(c.p, self.marker)
                    # 避免在巡逻轨迹边缘刚进半径就停车。靠近黄标再提交。
                    if d > self.scan_radius:
                        continue
                else:
                    d = x.distance_m
                if 0 <= d <= self.radius:
                    seen.append((d, vid, self.block or x.object_id))
        if not seen:
            return False
        d, vid, oid = min(seen)
        try:
            ack = api.interact(vid, oid, "scan")
            self.scanned = bool(ack.granted)
            if self.scanned:
                self.scan_car = vid
            info = ack.message
        except ScenarioCommandError as e:
            info = str(e)
        rec = {
            "t": round(now, 3),
            "action": "scan",
            "target": "F",
            "car": cars[vid].name,
            "object_id": oid,
            "distance": round(d, 2),
            "patrol_distance": round(dist(self.moving, cars[vid].p), 2)
            if self.moving is not None
            else None,
            "granted": self.scanned,
            "message": info,
        }
        self.log.actions.append(rec)
        self.log.say("扫描", rec)
        self.scan_retry = now + 1.5
        return True

    def submit(self, api, obs, cars, now):
        if not self.remaining:
            return self.scan(api, obs, cars, now)
        label = self.remaining[0]
        oid = self.ids[label]
        if self.pending is not None:
            return False
        for o in obs:
            if (
                o.vehicle_id not in self.patrol_ids
                or o.vehicle_id not in cars
                or cars[o.vehicle_id].cargo
            ):
                continue
            if now < self.retry.get(oid, 0.0):
                continue
            for x in o.visible_objects:
                if x.object_id != oid or x.state.lower() != "key_visible" or not (x.hint or "").strip():
                    continue
                if not 0 <= x.distance_m <= CFG["key_m"]:
                    continue
                c = cars[o.vehicle_id]
                key, fmt = key_field(x.hint, label)
                if not key:
                    continue
                shape = hint_shape(x.hint)
                if (oid, shape) not in self.seen_shapes:
                    self.log.say("铭牌结构", label, fmt, shape)
                    self.seen_shapes.add((oid, shape))
                failed = self.rejected.setdefault(oid, set())
                # SDK 字典会转为直接值。明确拒绝后只补试同一现场值的 JSON 字符串封装。
                encoded = json.dumps({"key": key}, ensure_ascii=False, separators=(",", ":"))
                if key not in failed:
                    payload = {"key": key}
                    sent = key
                elif encoded not in failed and abs(c.v) < 0.4:
                    payload = sent = encoded
                    fmt += "/JSON封装"
                else:
                    continue
                if len(failed) >= 4 or self.failures.get(oid, 0) >= 6:
                    continue
                try:
                    ack = api.interact(c.id, oid, "submit_key", payload)
                    granted = bool(ack.granted)
                    info = ack.message
                    if not granted and re.search(
                        "reject|invalid|incorrect|wrong|错误|无效", info, re.IGNORECASE
                    ):
                        failed.add(sent)
                except ScenarioCommandError as e:
                    granted = False
                    info = str(e)
                for secret in (x.hint, encoded, key):
                    info = info.replace(secret, "[已隐藏]")
                record = {
                    "t": round(now, 3),
                    "car": c.name,
                    "action": "submit_key",
                    "target": label,
                    "format": fmt,
                    "hint_shape": shape,
                    "granted": granted,
                    "distance": round(x.distance_m, 2),
                    "message": info,
                }
                self.log.actions.append(record)
                self.log.say("交互", record)
                if not granted:
                    self.failures[oid] = self.failures.get(oid, 0) + 1
                    if encoded in failed:
                        self.log.say(
                            "同一现场值两种格式均未通过，已停止重复提交", label, "保留车辆等待新观测"
                        )
                self.retry[oid] = now + 1.0
                if granted:
                    self.pending = now
                # 成功后马上回读进度，不能仅凭本地距离或请求次数跳级。
                return True
        return False
