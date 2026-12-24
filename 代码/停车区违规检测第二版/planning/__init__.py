"""停车区时空规划，仅输出建议轨迹，不发送挡位或控制指令。"""
import math
from time import perf_counter

import numpy as np

from .field import Frame, SpaceTime, Traffic, parking_visible, pending_approach
from .ground import RoadMemory
from .search import Tuning, search


class Planner:
    def __init__(self, config=None):
        self.config = config or Tuning()
        self.road = RoadMemory()
        self.traffic = Traffic()
        self.prev = self.scene = self.field = None
        self.curvature = 0.
        self.park_yaw = None
        self.clear_since = None
        self.fresh = {}

    def plan(self, sample, perception, grid, goal_xy=None, park=False, *, route_xy=None,parking_loops=()):
        """goal_xy 是下一个局部引导点（世界米）。park 为就近找安全停靠点的请求。"""
        start=perf_counter()
        f=Frame(sample)
        now=f.now
        if (not np.isfinite([perception["time_s"],*perception["ego_xy_m"]]).all() or
                abs(float(perception["time_s"])-now)>.001 or
                math.dist(perception["ego_xy_m"],f.origin)>.05):
            raise ValueError("感知与规划输入时刻或位姿不符")
        scene=(sample["scene_status"].get("sub_scene_name"),sample["main_vehicle"].get("id"))
        if self.prev is not None:
            dt=now-self.prev.now
            if dt>.65:
                self.clear_since=None
            if (scene!=self.scene or dt<0 or dt>1.65 or math.dist(f.origin,self.prev.origin)>1.+10*dt
                    or abs(math.remainder(f.yaw-self.prev.yaw,2*math.pi))>.35+2*dt):
                self.__init__(self.config)
        if goal_xy is None:
            endpoint=sample["scene_status"].get("end_point")
            if isinstance(endpoint,dict) and "pos_x" in endpoint and "pos_y" in endpoint:
                goal_xy = [endpoint["pos_x"],endpoint["pos_y"]]
        goal=f.local(goal_xy) if goal_xy is not None else np.array([14.,0.])
        if goal.shape!=(2,) or not np.isfinite(goal).all():
            raise ValueError("需要有效的二维世界坐标引导点")
        reference=None
        if route_xy is not None and not park:
            line=f.local(route_xy)
            if line.ndim!=2 or line.shape[1]!=2 or len(line)<2 or not np.isfinite(line).all():
                raise ValueError("巡检引导线需要至少两个有效世界坐标点")
            lengths=np.linalg.norm(np.diff(line,axis=0),axis=1)
            if np.any(lengths<1e-6):
                raise ValueError("巡检引导线不能含连续重合点")
            reference=np.column_stack((np.r_[0.,np.cumsum(lengths)],line))
        matches=perception.get("traffic_matches",())
        corridors=tuple(parking_loops) if park else ()
        key=(scene,now,*f.origin,f.yaw,f.speed,tuple(goal),bool(park),self.config,matches,corridors,
             None if reference is None else reference.tobytes(),
             tuple(perception.get("warnings",())),tuple(perception.get("fresh_cameras",())),
             repr(perception["tracks"]),hash(grid.tobytes()))
        if self.prev is not None and self.key==key:
            return self.last_plan
        previous=None
        if self.prev is not None and self.last_plan["path"]:
            old=self.last_plan["path"]
            dt=now-self.prev.now
            t=np.array([p["t_s"] for p in old])
            v=[p["speed_mps"] for p in old]
            k=[p["curvature"] for p in old]
            self.curvature=float(np.interp(dt,t,k))
            previous=(np.interp(t+dt,t,v),np.interp(t[1:]+dt,t,k))
        if self.prev is not None:
            # 轨迹没有被执行、执行滞后或真实转向与建议显著不符时，不能假定主车已经回正。
            dist=math.dist(self.prev.origin,f.origin)
            if .04<=now-self.prev.now<=.7 and dist>.15:
                observed=math.remainder(f.yaw-self.prev.yaw,2*math.pi)/dist
                if abs(observed-self.curvature)>.055:
                    limit=1./self.config.radius_m
                    self.curvature=float(np.clip(observed,-limit,limit))
        if park:
            if self.park_yaw is None:
                self.park_yaw=f.yaw
            goal=np.array([math.cos(self.park_yaw-f.yaw),math.sin(self.park_yaw-f.yaw)])
        else:
            self.park_yaw=None
        self.prev,self.scene,self.key=f,scene,key
        road=self.road.update(sample,grid)
        static,moving=self.traffic.split(perception["tracks"],now)
        self.field=SpaceTime(f,road,static,moving,grid,self.traffic.passages,matches,parking_loops=corridors)
        # 异步规划可能跳过某相机唯一的新帧。只传递其真实采集时刻，
        # 不把随后重复的图像重新计为 OCR 票数或巡检覆盖。
        for cam, stamp in perception.get("camera_time_s", {}).items():
            if math.isfinite(stamp) and stamp<=now:
                self.fresh[str(cam)] = max(stamp,self.fresh.get(str(cam),-math.inf))
        for cam in perception.get("fresh_cameras",()):
            self.fresh[str(cam)] = now
        cameras_ok=all(now-self.fresh.get(cam,-math.inf)<=.65 for cam in "0123")
        path,debug=search(self.field,self.config,self.curvature,goal,park,previous,reference)
        if corridors:
            debug["parking_loops"]=",".join(loop.name for loop in corridors)
        debug["route_matches"]=[dict(id=m.track_id,loop=m.loop.name,age_s=round(now-m.stamp,3),
                                     source=m.source,encounter=m.encounter,weight=round(m.confidence(now),3),
                                     speed_mps=round(m.speed,3),offset_m=round(math.hypot(*m.error),3),
                                     xy_3s=f.world(xy[15]).round(2).tolist())
                                for m,xy in zip(matches,self.field.route_paths)]
        rear_clear=cameras_ok and parking_visible(grid,f) if park else False
        debug["parking_observed"]=rear_clear
        if perception.get("warnings") or ("fresh_cameras" in perception and
                                           now-self.fresh.get("0",-math.inf)>.65):
            path=None
            debug["sensor_gap"]=True
        if path is None:
            status="blocked"
            reason=("相机或定位数据不完整，暂停发布轨迹" if debug.get("sensor_gap")
                    else "没有同时满足车身净空、地面和来车约束的可行解，停车安全未确认")
            self.curvature=0.
        else:
            self.curvature=path[1]["curvature"]
            if max(p["speed_mps"] for p in path)<.08:
                status="hold"
                reason="本车已停稳，继续观察四周来车"
            elif park:
                if debug["stop_exposed"] or max(p["speed_mps"] for p in path)>f.speed+.1:
                    status="reposition"
                    reason="当前位置存在来车或净空风险，先驶向安全停靠候选点"
                else:
                    status="yield"
                    reason="减速靠停，停稳后继续复核来车"
            elif path[2]["speed_mps"]<.1 or (path[2]["speed_mps"]<f.speed-.3 and
                                               abs(self.curvature)<.035):
                status="yield"
                reason="在来车走廊外减速让行，下一帧重新检查"
            elif debug["turn_conflict"]:
                status="avoid"
                reason="继续当前转弯将进入来车误差带，提前调整转向"
            elif debug.get("following_route"):
                status="drive"
                reason="沿当前巡检路线行驶"
            elif debug["nominal_conflict"] or debug["stop_exposed"] or abs(self.curvature)>.045:
                status="avoid"
                reason="调整方向和速度，避开预测占用或静态障碍"
            else:
                status="drive"
                reason="沿可通行区域向引导点推进"
        if path and debug["reduced_margin"]:
            reason="余量受限，不允许驻车。"+reason
        if park and status=="hold" and not rear_clear:
            reason="四周视野不足，不能批准驻车"
        approaching=park and status=="hold" and pending_approach(f,perception["tracks"])
        if approaching:
            debug["pending_approach"]=True
            reason="有车辆可能正在接近，等待确认运动方向"
        if (park and status=="hold" and rear_clear and not approaching and not debug["stop_exposed"]
                and not debug["reduced_margin"] and not debug["uncertain_at_rest"]):
            if self.clear_since is None:
                self.clear_since=now
        else:
            self.clear_since=None
        allowed=self.clear_since is not None and now-self.clear_since>=self.config.park_confirm_s
        if allowed:
            reason="本车已停稳，四向视野和来车走廊复核通过，仍需持续监测"
        result=dict(status=status,reason=reason,path=path or [],park_allowed=allowed,
                    reference=[f.origin.tolist(),f.world(goal).round(3).tolist()],
                    hazards=self.field.hazards,debug=debug,
                    planning_ms=round((perf_counter()-start)*1000,3))
        self.last_plan=result
        return result
