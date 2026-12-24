"""将短时跟踪 ID 汇总为整场静止车辆。编号始终绑定稳定标记。"""
from collections import defaultdict, deque
import math

import numpy as np


class Fleet:
    def __init__(self):
        self.cars = {}
        self.links = {}
        self.history = defaultdict(lambda: deque(maxlen=32))
        self.samples = {}
        self.motion = {}
        self.counter = 0

    def _mark(self, key, xy, taken, sigma):
        existing = self.links.get(key)
        if existing in self.cars:
            # 同一条连续轨迹在远景可漂移数米，不因漂移再造一辆车。
            if math.dist(xy,self.cars[existing]["center"]) > 2. or existing in taken:
                return None
            return existing
        # 轨迹重建后重新关联，不能把相邻车位或同帧的两辆车合并。
        close = sorted((math.dist(xy,c["center"]),m) for m,c in self.cars.items())
        if close and close[0][0] < min(2.12,1.48+1.55*sigma):
            mark = close[0][1]
            if mark in taken or (len(close)>1 and close[1][0]-close[0][0]<.35):
                return None
        else:
            self.counter += 1
            mark = f"V{self.counter:03d}"
            self.samples[mark] = deque(maxlen=96)
            self.cars[mark] = dict(mark=mark,center=list(xy),report_id=None,votes={},violation=None)
        self.links[key] = mark
        return mark

    def _moving(self, now, obj):
        key = obj["id"]
        self.history.pop(key,None)
        start,first,last = self.motion.get(key,(now,obj["xy_m"],now))
        if now-last>.85:
            start,first=now,obj["xy_m"]
        self.motion[key] = (start,first,now)
        mark = self.links.get(key)
        if mark not in self.cars:
            return
        # 一帧速度尖峰不撤销已有记录。持续驶离后移除该车及其编号证据。
        if (now-start >= .45 and math.dist(first,obj["xy_m"])>1.4
                and math.dist(self.cars[mark]["center"],obj["xy_m"])>2.1):
            self.cars.pop(mark)
            self.samples.pop(mark)
            self.links = {k:v for k,v in self.links.items() if v!=mark}

    def update(self, now, observation):
        fresh=set(map(str,observation.get("fresh_cameras",())))
        if observation.get("warnings") or not fresh:
            return []
        taken=set()
        for o in sorted(observation["tracks"],key=lambda o:o.get("sigma_m",1.)):
            if (o["label"]!="vehicle" or not o.get("confirmed") or o.get("partial")
                    or o.get("missed_s",0.)>.001 or o.get("last_full_age_s",0.)>.001
                    or (o.get("cameras") and not fresh.intersection(map(str,o["cameras"])))):
                continue
            key=o["id"]
            if o.get("motion")=="moving":
                self._moving(now,o)
                continue
            sigma=max(.15,float(o.get("sigma_m",.6)))
            if sigma>1.15 or not np.isfinite([*o["xy_m"],sigma]).all():
                continue
            h=self.history[key]
            if h and now<=h[-1][0]:
                continue
            if h and now-h[-1][0]>.9:
                h.clear()
            while h and now-h[0][0]>2.8:
                h.popleft()
            h.append((now,*o["xy_m"],sigma,o.get("motion")=="stationary"))
            if len(h)<4 or now-h[0][0]<.45 or not h[-1][-1]:
                continue
            # 刚刚移动的银车短暂停下时仍是交通参与者。
            if key in self.motion and now-self.motion[key][2]<4.:
                continue
            support=np.array([p for p in h if p[-1]])
            if len(support)<3:
                continue
            xy=np.median(support[:,1:3],axis=0)
            if (np.linalg.norm(support[-1,1:3]-xy)>1.25
                    or np.median(np.linalg.norm(support[:,1:3]-xy,axis=1))>.7):
                continue
            if key not in self.links:
                # 远景单向投影偏差常沿视线放大。先保留短轨迹，等到近景再建档。
                if (len(support)<5 or support[-1,0]-support[0,0]<.60
                        or np.min(support[:,3])>.56 or np.median(support[:,3])>.66):
                    continue
            mark=self._mark(key,xy,taken,sigma)
            if mark is None:
                continue
            taken.add(mark)
            data=self.samples[mark]
            if not data:
                data.extend(support[:,:4])
            else:
                data.append(support[-1,:4])
            pts=np.array(data)
            near=pts[pts[:,3]<=np.min(pts[:,3])+.32]
            center=np.median(near[:,1:3],axis=0)
            car=self.cars[mark]
            car.setdefault("first_s",float(pts[0,0]))
            car.update(track_id=key,center=center.round(4).tolist(),last_s=now,
                       static_hits=len(data),sigma_m=round(float(np.median(near[:,3])),3))
        for k in list(self.history):
            if self.history[k] and now-self.history[k][-1][0]>4.:
                del self.history[k]
        self.motion={k:v for k,v in self.motion.items() if now-v[2]<8.}
        return [self.cars[m] for m in sorted(taken)]
