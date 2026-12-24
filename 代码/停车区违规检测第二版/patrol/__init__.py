"""第二版巡检闭环。仅计算控制指令，连接仿真器由 live_patrol 的显式入口负责。"""
from dataclasses import replace
import math
from time import perf_counter

import numpy as np

from planning import Frame, Planner, Tuning
from planning.traffic_routes import TrafficRoutes
from .route import Inspector, Options
from .control import Controller
from .near_guard import with_front_surface


class Patrol:
    def __init__(self, regions, device="cpu", *, options=None, vision=None, mission_factory=None,
                 brake_delay_s=.30, timing=None):
        self.regions=list(regions)
        self.options=options or Options()
        self.device=device
        self.vision=vision
        self._owns_vision=vision is None
        self.mission_factory=mission_factory
        self.brake_delay_s=brake_delay_s
        self.timing=timing
        self.mission=None
        self._reset()

    def _reset(self):
        if self.mission is not None:
            self.mission.close()
            self.mission=None
        self.inspector=Inspector(self.regions,self.options)
        self.traffic_routes=TrafficRoutes(self.regions)
        self.local=Planner(Tuning(cruise_mps=self.options.cruise_mps,max_speed_mps=3.9,
                                  axle_offset_m=1.45,brake_delay_s=self.brake_delay_s,
                                  realtime=self.timing is not None))
        self.control=Controller()
        self.prev=self.scene=self.last=None

    def step(self,sample,frames):
        """四路 BGR 图和同一时刻的 SDK 遥测。"""
        if self.vision is None:
            from pipeline import Perception
            self.vision=Perception(device=self.device)
            self._owns_vision=True
        observation=with_front_surface(self.vision,self.vision.process(sample,frames))
        result=self.drive(sample,observation,self.vision.fusion.grid,frames=frames)
        result["track_count"]=len(observation["tracks"])
        result["fresh_count"]=len(observation["fresh_cameras"])
        return result

    def drive(self,sample,perception,grid,*,frames=None):
        """同步回放也使用相同的规划与任务快照。"""
        prepared=self.prepare(sample,perception,grid,frames=frames)
        result=self.control.update(sample,prepared["plan"],observation=perception)
        if result["phase"]=="near_guard":
            prepared=dict(prepared,plan=dict(prepared["plan"],park_allowed=False))
        return with_control(prepared,result)

    def prepare(self,sample,perception,grid,*,frames=None):
        """单个规划线程独占巡检、局部搜索和 OCR。这里不推进控制器或授权发送。"""
        start=perf_counter()
        f=Frame(sample)
        if (not np.isfinite([perception["time_s"],*perception["ego_xy_m"]]).all() or
                abs(float(perception["time_s"])-f.now)>.001 or
                math.dist(perception["ego_xy_m"],f.origin)>.05):
            raise ValueError("感知与巡检时刻或位姿不符")
        scene=(sample["scene_status"].get("sub_scene_name"),sample["main_vehicle"].get("id"))
        if self.prev is not None:
            dt=f.now-self.prev.now
            if (scene!=self.scene or dt<0. or math.dist(self.prev.origin,f.origin)>1.+10.*dt
                    or abs(math.remainder(f.yaw-self.prev.yaw,math.tau))>.35+2.*dt):
                self._reset()
            elif dt>1.65:
                # 同场慢帧只重建短时状态。保留已覆盖的巡检点、车档和独立读数。
                self.local=Planner(self.local.config)
                self.traffic_routes.clear_motion()
                self.control=Controller()
                self.inspector.path=None
                self.inspector.index=0
                self.inspector.blocked_since=None
            elif dt==0.:
                return self.last
        if (frames is not None or self.mission_factory) and self.mission is None:
            from violations.mission import Mission
            self.mission=(self.mission_factory or Mission)(self.regions)
        if self.mission is not None:
            self.mission.observe(sample,perception,grid,frames or {})
        # 同一时刻只匹配一次。预测分支不写入视觉线程、违规判定或编号识别。
        matches=self.traffic_routes.update(scene[0],f.now,perception)
        perception=dict(perception,traffic_matches=matches)
        route=self.inspector.update(f,perception,grid,mission=self.mission)
        route["planning_ms"]=round((perf_counter()-start)*1000,3)
        line=route["path_xy"]
        park=route["complete"]
        limit=route["speed_limit_mps"]
        delay=self.timing.brake_delay(f.speed) if self.timing else self.brake_delay_s
        self.local.config=replace(self.local.config,cruise_mps=limit,brake_delay_s=delay)
        plan=self.local.plan(sample,perception,grid,goal_xy=None if park else line[min(24,len(line)-1)],
                             park=park,route_xy=line or None,
                             parking_loops=tuple(self.traffic_routes.parking_loops.values()) if park else ())
        plan["speed_limit_mps"]=limit
        plan["brake_delay_s"]=delay
        self.inspector.feedback(f.now,plan)
        result=self.mission.decision(route,{"parked":False,"park_allowed":plan["park_allowed"]}) if self.mission is not None else {}
        self.prev,self.scene=f,scene
        self.last=dict(**result,route=route,plan=plan,total_ms=round((perf_counter()-start)*1000,3))
        return self.last

    def close(self):
        if self.mission is not None:
            self.mission.close()
            self.mission=None
        if self.vision is not None and self._owns_vision:
            self.vision.close()
        self.vision=None


def with_control(prepared, control, *, send_allowed=True):
    """沿用源帧识别结果，仅由当前控制周期决定能否提交，不能回写已发布的快照。"""
    out = {**prepared, **control}
    if "inspection" in prepared:
        state = prepared["inspection"]
        safe = send_allowed and control["parked"] and state["final"] and prepared["report"]["ready"]
        out["inspection"] = dict(state, safe_to_send=bool(safe))
    return out
