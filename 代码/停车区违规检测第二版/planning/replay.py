"""规划记录独立于原始感知结果。全量帧计算，只按导出间隔保存可视化。"""
from collections import Counter
import json

import numpy as np

from corpus import dump, save_img
from . import Planner
from .viewer import write_viewer


class PlanLog:
    def __init__(self, folder, goal=None, park_from=None):
        self.folder=folder/"planning"
        self.folder.mkdir(parents=True,exist_ok=True)
        self.goal=goal
        self.park_from=park_from
        self.planner=Planner()
        self.entries=[]
        self.status=Counter()
        self.latency=[]
        self.total=[]
        self.exposed=self.reduced=self.permissions=0
        self.log=(self.folder/"plans.jsonl").open("w",encoding="utf8")

    def record(self, sample, result, grid, preview):
        number=result["frame"]
        park=self.park_from is not None and number>=self.park_from
        plan=self.planner.plan(sample,result,grid,goal_xy=self.goal,park=park)
        self.status[plan["status"]]+=1
        self.exposed+=int(plan["debug"]["stop_exposed"])
        self.permissions+=int(plan["park_allowed"])
        self.reduced+=int(plan["debug"]["reduced_margin"] and bool(plan["path"]))
        self.latency.append(plan["planning_ms"])
        self.total.append(plan["planning_ms"]+result["timing"]["total_ms"])
        row=dict(frame=number,time_s=result["time_s"],park_requested=park,**plan)
        self.log.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
        if preview:
            field=self.planner.field
            f=field.frame
            overlay=f"field/{number:05}.png"
            save_img(self.folder/overlay,field.overlay())
            self.entries.append(dict(frame=number,time_s=f.now,ego_xy_m=f.origin.tolist(),
                                     yaw_rad=f.yaw,length_m=f.length,width_m=f.width,
                                     tracks=result["tracks"],plan=plan,overlay=overlay,
                                     preview=f"../preview/{number:05}.jpg"))

    def close(self):
        self.log.close()
        if not self.latency:
            return
        def stats(times):
            return dict(zip(("p50_ms","p95_ms"),np.percentile(times,[50,95]).round(2).tolist()))
        summary=dict(frames=len(self.latency),actions=dict(self.status),
                     exposed_here=self.exposed,reduced_margin=self.reduced,
                     park_allowed=self.permissions,planning=stats(self.latency),
                     perception_and_plan=stats(self.total),goal_xy=self.goal,park_from=self.park_from)
        dump(self.folder/"summary.json",summary)
        if self.entries:
            write_viewer(self.folder,self.entries)
        print("离线规划",self.folder,summary)
