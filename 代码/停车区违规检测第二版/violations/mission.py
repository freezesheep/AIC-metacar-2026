"""单轮巡检途中积累车档、车位和贴纸证据，结束时用已有观测完成终读。"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import math

from .fleet import Fleet
from .completion import Completion
from .report import DEFAULT_IDS, build_report
from .rules import Rules


class Mission:
    def __init__(self,regions,*,reader=None,pool=DEFAULT_IDS,synchronous=False):
        self.pool=tuple(pool)
        self.completion=Completion(self.pool)
        if reader is None:
            from .reader import NumberReader
            reader=NumberReader(codes=self.pool,synchronous=synchronous)
        self.reader=reader
        self.rules=Rules(regions)
        self.fleet=Fleet()
        self.worker=None if synchronous else ThreadPoolExecutor(max_workers=1)
        self.job=None
        self.final_marks=None
        self.stop_review=False
        self.remaining=math.inf
        self.cars=[]
        self.evidence={}
        self.ended=False
        self.last_update=None
        self.last_classified=-math.inf
        self.warnings=[]

    def _apply(self,readings):
        for car in self.cars:
            key=car["mark"]
            if key not in readings:
                continue
            raw=readings[key]
            self.evidence[key]=raw
            car.update(report_id=raw.get("report_id"),votes=raw.get("votes",{}),
                       suffix_confirmed=bool(raw.get("suffix_confirmed")),
                       exclusion_support=raw.get("exclusion_support",[]),
                       conflict=bool(raw.get("conflict")),views=raw.get("views",0))

    def _collect(self,wait=False):
        if self.job is not None and (wait or self.job.done()):
            self._apply(self.job.result())
            self.job=None

    def observe(self,sample,perception,grid,frames):
        status=sample["scene_status"]
        now=float(status["used_time"])
        limit=float(status.get("time_limit") or 0.)
        self.remaining=limit-now if math.isfinite(limit) and limit>0 else math.inf
        self.warnings=list(perception.get("warnings",()))
        self.last_update=now
        self.rules.update(sample,perception,grid)
        self.fleet.update(now,perception)
        self.cars=list(self.fleet.cars.values())
        marks=tuple(c["mark"] for c in self.cars)
        if self.final_marks is not None and marks!=self.final_marks:
            self.final_marks=None
        self._collect()
        # 车位地图更新后也重新核对先前车辆。拟合轮廓仅是输出，不能反向当作独立观测。
        if now-self.last_classified>=.28 or any("reason" not in c for c in self.cars):
            for car in self.cars:
                result=self.rules.classify(car)
                car.update(violation=result["violation"],reason=result["reason"],geometry=result)
            self.last_classified=now
        # 提前靠停时仍接受新画面，避免在减速途中锁死一次误读。
        if not self.warnings and self.job is None and (self.final_marks is None or
                (self.completion.stopping and not self.stop_review)):
            self._apply(self.reader.update(sample,frames,self.cars,perception.get("fresh_cameras",())))

    def _finish(self):
        if self.final_marks is not None or self.job is not None:
            return
        self.final_marks=tuple(c["mark"] for c in self.cars)
        if self.worker is None:
            self._apply(self.reader.finish(self.cars))
        else:
            # 控制线程在末段继续制动及处理来车，不等待 OCR。
            self.job=self.worker.submit(self.reader.finish,deepcopy(self.cars))

    def guide(self,inspector,frame,perception,solids,movers):
        self.completion.review(frame,perception,self.cars)
        if self.completion.stopping:
            # 这是找安全停靠点的请求，不代表已经停车。若证据改变则从新位置重新选路。
            inspector.path=None
            inspector.index=0
            return inspector._result("identified",None)
        if self.remaining<=8. and not inspector.seen.all():
            return inspector._result("time_reserve",None)
        return None

    def decision(self,route,control):
        self.ended=bool(route["complete"])
        # 提前结束后车辆尚在移动。首次通过安全驻车检查时收齐减速途中新增的异步读数。
        at_stop=(route.get("reason")=="identified" and
                 bool(control.get("park_allowed") or control["parked"]))
        if at_stop and not self.stop_review:
            self.final_marks=None
        self.stop_review=at_stop
        if self.ended and not self.warnings:
            self._finish()
            self._collect()
        elif not self.ended:
            self.final_marks=None
        final=self.ended and self.final_marks is not None and self.job is None and not self.warnings
        identified=bool(final and route.get("reason")=="identified")
        report=build_report(self.cars,pool=self.pool,allow_empty=bool(final and route["coverage"]==1.),
                            identified=identified)
        if identified:
            final=bool(self.completion.validate(self.cars,report))
        if not final:
            report.update(ready=False,reason="等待巡检及编号复核完成")
        undecided=[c["mark"] for c in self.cars if c["violation"] is None]
        pending=set(undecided).union(report["pending_marks"])
        pending.update(c["mark"] for c in self.cars if c.get("report_id") in report["duplicate_ids"])
        # 继续兼容历史回放。待判目标不会产生专门的读号补巡。
        return dict(report=report,inspection=dict(cars=deepcopy(self.cars),
                    pending=sorted(pending),undecided_marks=undecided,attempts={},
                    completion=dict(self.completion.status),
                    final=bool(final),safe_to_send=bool(final and report["ready"] and control["parked"]),
                    last_event=None))

    def snapshot(self):
        self._collect(wait=True)
        return dict(cars=self.cars,observations=self.evidence,events=[],
                    completion=dict(self.completion.status),
                    undecided_marks=[c["mark"] for c in self.cars if c["violation"] is None],
                    preview=build_report(self.cars,pool=self.pool))

    def close(self):
        if self.worker is not None:
            self.worker.shutdown(wait=True)
        self.reader.close()
