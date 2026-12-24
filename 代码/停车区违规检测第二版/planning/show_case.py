"""用闭环评分器的合成场景输出交互演示。真值只在规划结束后用于绘制。"""
import numpy as np

from corpus import ROOT, save_img
from . import Planner
from .evaluate_scenarios import World, SEED, scenes
from .field import TIMES
from .viewer import write_viewer


def demo(case,seed):
    folder=ROOT/"output"/("sim_"+case.name)
    world=World(case,seed)
    planner=Planner()
    records=[]
    dt=.4
    goal=world.xy(0. if case.park else 32.,0.)
    for i in range(round(case.duration/dt)):
        t=round(i*dt,3)
        sample,obs,grid=world.inputs(t)
        plan=planner.plan(sample,obs,grid,goal_xy=goal,park=case.park)
        frame=planner.field.frame
        overlay=f"field/{i:05}.png"
        save_img(folder/overlay,planner.field.overlay())
        truth=[]
        for actor in case.objects:
            if actor.vx or actor.vy:
                path=[]
                for seconds in TIMES:
                    x,y,a,_=actor.state(t+seconds)
                    path.append(dict(t_s=round(float(seconds),3),xy_m=world.xy(x,y),
                                     yaw_rad=a+world.angle,speed_mps=float(np.hypot(actor.vx,actor.vy))))
                truth.append(path)
        records.append(dict(frame=i,time_s=t,simulated=True,ego_xy_m=frame.origin.tolist(),
                            yaw_rad=frame.yaw,length_m=frame.length,width_m=frame.width,
                            tracks=obs["tracks"],plan=plan,overlay=overlay,truth=truth))
        world.execute(plan,dt)
    write_viewer(folder,records)
    print(case.name,plan["status"],plan["park_allowed"])


if __name__=="__main__":
    for i,case in enumerate(scenes(1)):
        if case.name in ("park_rear","oncoming","parallel_traffic","no_escape"):
            demo(case,SEED+i)
