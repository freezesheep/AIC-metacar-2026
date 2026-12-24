"""停车区视觉感知入口。此模块不连接仿真平台，不生成控制命令。"""
import hashlib
from time import perf_counter

import cv2
import numpy as np

from detector import Detector
from fusion import Fusion
from surface import SurfaceModel

CAMERAS = {"0":"FRONT", "1":"RIGHT", "2":"LEFT", "3":"REAR"}
COLORS = {"vehicle":(92,238,120), "cone":(10,161,255), "barrier":(251,129,224)}


class Perception:
    def __init__(self, **detector_options):
        self.detector = Detector(**detector_options)
        self.surface = SurfaceModel()
        self.fusion = Fusion()
        self._cache = {}
        self.surfaces = {}

    def _ground(self, fresh):
        return {k: self.surface.predict(im, camera_id=k) for k, im in fresh.items()}

    def close(self):
        self.detector.close()

    def process(self, sample, frames):
        """sample 使用仿真平台保存的相机标定、定位及时间。frames 为当前相机 BGR 字典。"""
        start=perf_counter()
        info = {str(r["id"]):dict(r) for r in sample.get("images",[])}
        current={}
        fresh={}
        for key,im in frames.items():
            key=str(key)
            if im is None or im.ndim!=3 or im.dtype!=np.uint8 or im.shape[2]!=3:
                raise ValueError(f"相机 {key} 图像无效")
            record=info.get(key,{"id":key})
            h,w=im.shape[:2]
            if record.get("height",h)!=h or record.get("width",w)!=w:
                raise ValueError(f"相机 {key} 分辨率与日志不符")
            # 直接对像素计算快速摘要，调用方复用样本元数据时也能识别真正的新画面。
            digest=hashlib.sha256(memoryview(np.ascontiguousarray(im))).hexdigest()
            current[key]={**record,"width":w,"height":h,"sha256":digest}
            if self._cache.get(key,(None,))[0] != digest:
                fresh[key]=im
        t0=perf_counter()
        pool = self.detector.pool
        task = pool.submit(self._ground, fresh) if pool and fresh else None
        found=self.detector.predict(fresh)
        t1=perf_counter()
        ground_maps = task.result() if task else self._ground(fresh)
        for key,im in fresh.items():
            ground=ground_maps[key]
            for obj in found[key]:
                x,y,r,b=np.rint(obj["xyxy"]).astype(int)
                ground[y:b,x:r]=0
            self._cache[key]=(current[key]["sha256"],found[key],ground)
        detections={k:self._cache[k][1] for k in current}
        self.surfaces={k:self._cache[k][2] for k in current}
        t2=perf_counter()
        meta={**sample,"images":list(current.values())}
        # 缺失相机不产生负观测，也不沿用旧照片清空占用。
        cams=sample.get("sensor",{}).get("ego_rgb_cams",[])
        meta["sensor"]={"ego_rgb_cams":[c for c in cams if str(c["id"]) in current]}
        fused=self.fusion.update(meta,detections,self.surfaces)
        end=perf_counter()
        warnings=list(fused["warnings"])+[f"missing_camera_{k}" for k in CAMERAS if k not in current]
        timings=dict(network_ms=round((t1-t0)*1000,2),surface_ms=round((t2-t1)*1000,2),
                     fusion_ms=round((end-t2)*1000,2),total_ms=round((end-start)*1000,2))
        return {**fused, "warnings":warnings, "detections":detections,
                "fresh_cameras":list(fresh), "timing":timings}

    def render(self, frames, result):
        """四个相机与俯视栅格。镜头只显示含地平线和地面的图像区。"""
        canvas=np.full((760,1632,3),(29,22,16),np.uint8)
        def label(text, point, size=.55, ink=(230,230,230)):
            cv2.putText(canvas,text,point,cv2.FONT_HERSHEY_SIMPLEX,size,ink,1,cv2.LINE_AA)
        label("PARKING   /   PERCEPTION  02",(24,39),.76,(193,249,202))
        label(f"TIME  {result['time_s']:.2f} s",(415,39),.63)
        label("EGO VIEW     /     40 m x 40 m",(1010,39),.63)
        for idx,key in enumerate(("0","1","2","3")):
            x0=20+(idx%2)*488
            y0=99+(idx//2)*308
            if key not in frames:
                label(CAMERAS[key]+"    NO FRAME",(x0,y0-12))
                continue
            im=frames[key].copy()
            det=result["detections"][key]
            for obj in det:
                color=COLORS[obj["label"]]
                poly=np.asarray(obj["polygon"],np.int32)
                if len(poly):
                    cv2.polylines(im,[poly],True,color,2,cv2.LINE_AA)
                x,y,r,b=np.rint(obj["xyxy"]).astype(int)
                cv2.rectangle(im,(x,y),(r-1,b-1),color,1)
                if r-x>=38 or obj["label"]!="vehicle":
                    abbr={"water_barrier":"WB","guardrail":"RAIL","fence":"FENCE","warning_board":"SIGN"}
                    tag=abbr.get(obj.get("subtype"),obj['label'][0].upper())
                    text=f"{tag} {obj['confidence']:.2f}"
                    pt=(max(1,min(im.shape[1]-60,x)),max(y-6,170))
                    for weight,ink in ((3,(14,16,18)),(1,color)):
                        cv2.putText(im,text,pt,0,.46,ink,weight,cv2.LINE_AA)
            state="   REPEATED FRAME" if key not in result["fresh_cameras"] else ""
            label(f"{CAMERAS[key]}   /   {len(det)} objects{state}",(x0,y0-12),.52)
            canvas[y0:y0+240,x0:x0+480]=cv2.resize(im[im.shape[0]//3:],(480,240),interpolation=cv2.INTER_AREA)
        canvas[65:665,1010:1610]=self.fusion.render()
        for i,(key,color) in enumerate(COLORS.items()):
            x=23+i*158
            cv2.circle(canvas,(x+6,700),6,color,-1)
            label(key.upper(),(x+22,706),.53)
        label("Vehicle masks + obstacle boxes    |    Forecast along each track at 0.5, 1 and 2 s",(22,740),.48)
        label("Red: tracked core     Rose: uncertain area     ?: tentative",(1010,704),.51)
        label("Grey: ground    Yellow / white: markings    Dark: unknown",(1010,737),.5)
        return canvas
