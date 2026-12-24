"""将车顶和车门文字的世界射线与静止车辆关联，跨时间融合独立读数。"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math

import cv2
import numpy as np

from fusion.geometry import Camera, rotation
from .ocr.patches import find_doors, find_roofs, straighten
from .ocr.recognition import Recognizer
from .report import DEFAULT_IDS


@dataclass(eq=False)
class View:
    time: float
    camera: str
    source: str
    box: tuple
    origin: tuple
    ray: tuple
    clipped: bool
    quality: float
    patches: tuple
    reads: list | None = None


def _extract(image,camera,t):
    for kind, locate in (("door",find_doors),("roof",find_roofs)):
        for obj in locate(image,camera)[:4]:
            x,y,w,h = obj["box"]
            if w<20 or h<5:
                continue
            clipped = x==0 or x+w==camera.w or y==0 or y+h==camera.h
            ray = camera.axes @ [1.,(camera.cx-x-(w-1)/2.)/camera.fx,
                                  (camera.cy-y-(h-1)/2.)/camera.fy]
            if kind == "door":
                row = straighten(image,obj["box"])
                if row is None:
                    continue
                raw = image[max(0,y-2):y+h+2,max(0,x-3):x+w+3]
                orig = cv2.resize(raw,(160,48),interpolation=cv2.INTER_CUBIC)
                patches = (255-row,orig,row)
            else:
                raw = image[y:y+h,x:x+w]
                if w>=36 and h>=10:
                    raw = raw[1:-1,1:-1]
                orig = cv2.resize(raw,(160,48),interpolation=cv2.INTER_CUBIC)
                patches = (orig,cv2.flip(orig,1))
            quality = min(2.2,w/40)*min(1.,h/10) * (.5 if clipped else 1.)
            yield View(t,camera.id,kind,tuple(obj["box"]),tuple(map(float,camera.origin)),
                       tuple(map(float,ray)),clipped,quality,patches)


def associate(view,cars):
    """投影的是车门或车顶，不将高于路面的贴纸当作接地点。拒绝模糊归属。"""
    x,y,z = view.origin
    a,b,c = view.ray
    width = math.hypot(a,b)
    if width<1.e-6:
        return None
    options=[]
    roof = view.source=="roof"
    for car in cars:
        u,v = car["center"]
        dx,dy = u-x,v-y
        along = (dx*a+dy*b)/(width*width)
        side = abs(dx*b-dy*a)/width
        height = z+along*c
        if along<=0. or along*width>26.:
            continue
        if roof:
            if side>1.8 or not 1.2<height<2.25:
                continue
            cost = side/1.2+abs(height-1.65)/.35
        else:
            if side>2.1 or not .18<height<1.34:
                continue
            cost = side/1.6+abs(height-.73)/.40
        options.append((cost,car["mark"]))
    options.sort()
    if not options or (len(options)>1 and options[1][0]-options[0][0]<.18):
        return None
    return options[0][1]


def _locate(pose,calibration,frames,time):
    found=[]
    xy=[pose["pos_x"],pose["pos_y"]]
    attitude=rotation(pose)
    for info in calibration:
        key=str(info["id"])
        if key in frames:
            image=frames[key]
            camera=Camera(info,xy,attitude,dict(width=image.shape[1],height=image.shape[0]))
            found.extend(_extract(image,camera,time))
    return found


def _supports_early_id(views,code,stamp):
    """完整高分读数只可由另外两个时刻、两个机位的清晰尾号共同佐证。"""
    full=False
    support=defaultdict(list)
    strong=[]
    for v in views:
        if v.clipped or v.box[2]<24 or v.box[3]<8 or v.quality<.50:
            continue
        for text,score in v.reads or ():
            if v.time==stamp and text==code and .97<=score<=1.:
                full=True
            # 限完整长度且仅字母被误读成数字的情况。缺字和截断不能确认编号。
            elif (.80<=score<=1. and len(text)==len(code) and text[0].isdigit()
                  and text[1:]==code[1:] and abs(v.time-stamp)>=.2):
                support[v.camera].append(v.time)
                if score>=.90:
                    strong.append((v.camera,v.time))
    # 每个机位只需检查首末时刻，避免在长时间可见时重复比较所有图像对。
    spans={cam:(min(times),max(times)) for cam,times in support.items()}
    return full and any(cam!=other and max(t-start,end-t)>=.2
                        for cam,t in strong for other,(start,end) in spans.items())


def resolve(views,codes):
    # 原图、镜像、反色、车门/车顶和重叠相机在同一时间至多产生一个独立票。
    by_time=defaultdict(dict)
    weak=defaultdict(dict)
    complete=defaultdict(list)
    support=set()
    records=[]
    for v in views:
        if not v.reads:
            continue
        for text,score in v.reads:
            if not 0.<=score<=1.:
                continue
            if text in codes and not v.clipped and score>=.68:
                complete[text].append((score,v.camera,v.time))
            if text in codes and score>=.72 and not v.clipped:
                votes=by_time[v.time]
                votes[text]=max(score,votes.get(text,0.))
                support.add(text)
            elif score>=.60 and len(text)>=3:
                # 仅把合法的完整末段作为弱证据，不将缺前缀、截断或易混字符认作直读。
                matches=[item for item in codes if text[-3:]==item[-3:]]
                if len(matches)==1:
                    weak[v.time][matches[0]]=max(score,weak[v.time].get(matches[0],0.))
                    if not v.clipped and score>=.80 and len(text)==len(matches[0]) and text[0].isdigit():
                        support.add(matches[0])
        records.append(dict(time_s=v.time,camera=v.camera,source=v.source,box=list(v.box),
                            clipped=v.clipped,reads=v.reads))
    full=Counter()
    evidence=Counter()
    for t,options in by_time.items():
        rank=sorted(options,key=options.get,reverse=True)
        if len(rank)==1 or options[rank[0]]-options[rank[1]]>.05:
            full[rank[0]]+=1
            evidence[rank[0]]+=options[rank[0]]
    for t,options in weak.items():
        if t not in by_time and len(options)==1:
            code,score=next(iter(options.items()))
            evidence[code]+=.24*score
    ranked=full.most_common()
    direct=None
    corroborated=False
    suffix_confirmed=False
    if ranked:
        code,n=ranked[0]
        other=ranked[1][1] if len(ranked)>1 else 0
        if n>=max(2,2*other):
            direct=code
        elif len(complete)==1 and n==1:
            # 完整的高分读数可由另一时刻、另一相机的同一完整编号复核。
            score,cam,stamp=max(complete[code])
            if score>=.90 and any(t!=stamp and c!=cam for _,c,t in complete[code]):
                direct=code
                corroborated=True
            elif (score>=.97 and sum(k[1:]==code[1:] for k in codes)==1
                  and all(set(options)<={code} for options in weak.values())
                  and _supports_early_id(views,code,stamp)):
                # 不给弱证据增加完整票，后续出现冲突时重新计算并撤销早确认。
                direct=code
                suffix_confirmed=True
    return dict(report_id=direct,votes={k:round(v,4) for k,v in evidence.items()},
                counts=dict(full),conflict=len(ranked)>1 and not direct,
                observations=records[-16:],views=len(views),corroborated=corroborated,
                suffix_confirmed=suffix_confirmed,exclusion_support=sorted(support))


class NumberReader:
    """按仿真时钟统计读数，实时只并发一个 OCR 请求。同步模式用于离线可复现回放。"""
    def __init__(self,codes=DEFAULT_IDS,*,synchronous=False,recognizer=None):
        self.codes=tuple(codes)
        self.model=recognizer or Recognizer()
        self.pool=None if synchronous else ThreadPoolExecutor(max_workers=1)
        self.locator=None if synchronous else ThreadPoolExecutor(max_workers=1)
        self.batch=None
        self.job=None
        self.views=[]
        self.last=None

    def _collect(self,wait=False):
        if self.batch is not None and (wait or self.batch.done()):
            task,self.batch=self.batch,None
            self.views.extend(task.result())
        if self.job is not None:
            view,job=self.job
            if wait or job.done():
                self.job=None
                view.reads=job.result()

    def _trim(self):
        # 留下有效证据以及最近靠近车辆时采集的文字，给沿途后续视角留出空间。
        if len(self.views)>320:
            suffixes={code[1:] for code in self.codes}
            def key(v):
                reads=v.reads or ()
                valid=any(text in self.codes and score>=.68 for text,score in reads)
                weak=any(text[-3:] in suffixes and score>=.60 for text,score in reads)
                return valid,weak,v.quality,v.time
            recent=sorted(self.views,key=lambda v:v.time)
            self.views=sorted(recent[:-90],key=key)[-230:]+recent[-90:]

    def _candidates(self,cars):
        groups=defaultdict(list)
        for view in self.views:
            mark=associate(view,cars)
            if mark is not None:
                groups[mark].append(view)
        return groups

    def _result(self,groups,cars):
        results={car["mark"]:resolve(groups[car["mark"]],self.codes) for car in cars}
        ids=Counter(v["report_id"] for v in results.values() if v["report_id"])
        for item in results.values():
            if item["report_id"] and ids[item["report_id"]]>1:
                item.update(report_id=None,conflict=True,suffix_confirmed=False)
        return results

    def _next(self,cars,groups,results):
        options=[]
        for car in cars:
            mark=car["mark"]
            views=groups[mark]
            item=results[mark]
            data=[v for v in views if v.reads is not None]
            early=item["suffix_confirmed"]
            if item["report_id"] and not early and len(data)>=5:
                continue
            # 新机位、清晰度和缺号优先。每部车都可在新机位进入时复读。
            seen_times={v.time for v in data}
            cameras={v.camera for v in data}
            for v in views:
                if v.reads is None:
                    # 已有尾号佐证的车辆只用清晰的新帧复核，优先让未确认车使用 OCR。
                    if early and (v.time in seen_times or v.clipped or v.quality<.50):
                        continue
                    priority=v.quality+.28*(v.time not in seen_times)+.15*(v.camera not in cameras)
                    priority+=.45*(car.get("violation") is True)+.6*(not item["report_id"])
                    options.append((not early,priority,v))
        return max(options,key=lambda item:item[:2])[2] if options else None

    def update(self,sample,frames,cars,fresh):
        now=float(sample["scene_status"]["used_time"])
        self._collect()
        if self.last is not None and now<self.last:
            # 倒时后不能让旧场次正在处理的图像回流。
            self.job=self.batch=None
            self.views.clear()
        if now!=self.last:
            self.last=now
            pose=sample["pose_gnss"]
            ids=set(map(str,fresh))
            calibration=sample.get("sensor",{}).get("ego_rgb_cams",())
            if ids and self.batch is None:
                current={str(k):v for k,v in frames.items() if str(k) in ids}
                if self.locator is None:
                    self.views.extend(_locate(pose,calibration,current,now))
                else:
                    # SDK 可能在下一轮复用缓冲区。只保留一批独立快照，不等待旧图排队。
                    copied={k:v.copy() for k,v in current.items()}
                    self.batch=self.locator.submit(_locate,dict(pose),calibration,copied,now)
        self._trim()
        groups=self._candidates(cars)
        results=self._result(groups,cars)
        if self.job is None:
            view=self._next(cars,groups,results)
            if view is not None:
                if self.pool is None:
                    view.reads=self.model(view.patches)
                    results=self._result(groups,cars)
                else:
                    self.job=(view,self.pool.submit(self.model,view.patches))
        return results

    def finish(self,cars):
        self._collect(wait=True)
        self._trim()
        groups=self._candidates(cars)
        results=self._result(groups,cars)
        # 终读按车辆轮转，避免一台车的反光碎片耗尽复核机会。
        visited=set()
        for _ in range(max(6,len(cars))):
            pending=[c for c in cars if not results[c["mark"]]["report_id"]
                     or results[c["mark"]]["suffix_confirmed"]]
            first=[c for c in pending if c["mark"] not in visited]
            view=self._next(first,groups,results)
            if view is None and visited:
                visited.clear()
                view=self._next(pending,groups,results)
            if view is None:
                break
            visited.add(associate(view,cars))
            view.reads=self.model(view.patches)
            results=self._result(groups,cars)
        return results

    def close(self):
        if self.locator is not None:
            self.locator.shutdown(wait=True)
        if self.pool is not None:
            self.pool.shutdown(wait=True)
