"""YOLO11 分割 ONNX 推理，批量处理不同相机。输入原始 BGR，输出原图坐标。"""
import hashlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from inference import network, select_device

from corpus import NAMES, WEIGHTS, read
from obstacles import ObstacleDetector, consolidate
from vehicle_filter import filter_vehicles
from tiny_cones import TinyCones, supplement

# 类别顺序与 data.yaml 一致。分数是模型置信度，不是碰撞概率。
CONFIDENCE = (.25, .25, .30)
NMS_IOU = .52
INFERENCE_HW = (256, 512)  # 动态 ONNX，依据验证轮的三档分辨率对比选择


class Detector:
    def __init__(self, *, threads=4, device="cpu", thresholds=CONFIDENCE, size=None, zoom=True,
                 specialist=True, deduplicate=True):
        path = WEIGHTS/"parking.onnx"
        meta = read(WEIGHTS/"model.json")
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError("ONNX 权重与模型说明不匹配")
        if tuple(meta["classes"][str(i)] for i in range(len(NAMES))) != NAMES:
            raise ValueError("模型类别与解码器不一致")
        self.height, self.width = size or INFERENCE_HW
        if self.height%32 or self.width%32:
            raise ValueError("网络尺寸应为 32 的倍数")
        self.crop = meta["top_crop_fraction"]
        self.zoom = zoom
        self.thresholds = np.asarray(thresholds, np.float32)
        device = select_device(device)
        self.infer = network(path, threads, device, NAMES)
        self.deduplicate=deduplicate
        self.specialist=ObstacleDetector(threads=threads,device=device) if specialist else None
        self.tiny=TinyCones() if specialist and zoom else None
        # CPU 的两路整图和一次局部推理可同时执行，GPU 则顺序提交到同一设备。
        # 小图块和地面分类共用有限的后台工作线程，不积压下一帧任务。
        self.device = device
        self.pool = (ThreadPoolExecutor(max_workers=min(6, threads+1), thread_name_prefix="perception")
                     if threads > 1 else None)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = None

    def predict(self, frames):
        """frames 形如 {'0':bgr, '1':bgr}。没有目标的相机返回空列表。"""
        if not frames:
            return {}
        for bgr in frames.values():
            if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8 or not bgr.size:
                raise ValueError("需要非空的 uint8 BGR 图像")
        parallel = self.pool is not None and self.device == "cpu"
        hazards = self.pool.submit(self.specialist.predict, frames) if parallel and self.specialist else None
        zoom = self.pool.submit(self._small_cones, frames) if parallel and self.zoom else None
        tiny = ({k:self.pool.submit(self.tiny.propose, im) for k,im in frames.items()}
                if self.pool and self.tiny else {})
        batch, geometry = [], []
        for bgr in frames.values():
            h,w = bgr.shape[:2]
            top = round(self.crop*h)
            crop = cv2.resize(bgr[top:],(self.width,self.height),interpolation=cv2.INTER_LINEAR)
            batch.append(crop)
            geometry.append((w,h,top))
        x = cv2.dnn.blobFromImages(batch, scalefactor=1/255., swapRB=True)
        raw, proto = self.infer(x)
        output = {cam:self._decode(raw[i].T,proto[i],*geometry[i]) for i,cam in enumerate(frames)}
        if self.zoom:
            extras = zoom.result() if zoom else self._small_cones(frames)
            for key,p in extras:
                l,t,r,b=p["xyxy"]
                cx,cy=(l+r)/2,(t+b)/2
                if not any(o["label"]=="cone" and o["xyxy"][0]<=cx<=o["xyxy"][2]
                           and o["xyxy"][1]<=cy<=o["xyxy"][3] for o in output[key]):
                    output[key].append(p)
        if self.deduplicate:
            output={key:filter_vehicles(frames[key],objects) for key,objects in output.items()}
        if self.specialist is not None:
            special=hazards.result() if hazards else self.specialist.predict(frames)
            output={key:consolidate(objects,special[key],frames[key]) for key,objects in output.items()}
        if self.tiny is not None:
            for key,objects in output.items():
                proposals = tiny[key].result() if key in tiny else self.tiny.propose(frames[key])
                output[key] = supplement(objects, proposals)
        return output

    def _small_cones(self,frames):
        # 暖色像素只决定需要高清复查的位置，是否为锥桶仍由网络判断。
        crops,locations=[],[]
        for key,im in frames.items():
            h,w=im.shape[:2]
            if min(h,w)<32:
                continue
            top=int(h*.5)
            hsv=cv2.cvtColor(im[top:int(h*.72)],cv2.COLOR_BGR2HSV)
            seeds=cv2.inRange(hsv,(4,95,100),(17,255,255))
            _,_,stats,_=cv2.connectedComponentsWithStats(seeds)
            bw,bh=round(w*.15),round(h*2/15)
            used=[]
            for x,y,a,b,area in sorted(stats[1:],key=lambda t:-int(t[4])):
                if area<3 or area>.035*bw*bh or a>bw*.35 or b>bh*.35:
                    continue
                cx,cy=int(x+a/2),int(top+y+b/2)
                # 远处小锥桶在地平线附近常只占几行。按表观尺寸改变局部放大比例。
                scale=.65 if self.specialist and y<.055*h and a<=.014*w and b<=.013*h else 1.
                rw,rh=round(bw*scale),round(bh*scale)
                if any(abs(cx-u)<rw*.34 and abs(cy-v)<rh*.34 for u,v in used):
                    continue
                u,v=max(0,min(w-rw,cx-rw//2)),max(0,min(h-rh,cy-rh//2))
                crops.append(cv2.resize(im[v:v+rh,u:u+rw],(192,128)))
                locations.append((key,u,v,rw,rh))
                used.append((cx,cy))
                if len(used)>=3:
                    break
        if not crops:
            return []
        result = []
        x=cv2.dnn.blobFromImages(crops,scalefactor=1/255.,swapRB=True)
        raw,proto=self.infer(x)
        for j,(key,u,v,rw,rh) in enumerate(locations):
            for p in self._decode(raw[j].T,proto[j],rw,rh,0,network=(128,192)):
                if p["label"]!="cone":
                    continue
                l,t,r,b=p["xyxy"]
                if max(r-l,b-t)>rh*.55 or t<2 or b>rh-2:
                    continue
                if (l<2 and u>0) or (r>rw-2 and u+rw<frames[key].shape[1]):
                    continue
                p["xyxy"]=[round(e+d,2) for e,d in zip(p["xyxy"],(u,v,u,v))]
                p["polygon"]=[[x+u,y+v] for x,y in p["polygon"]]
                p["zoom"]=True
                result.append((key,p))
        return result

    def _decode(self, rows, proto, w, h, top, network=None):
        scores = rows[:,4:4+len(NAMES)]
        labels = scores.argmax(axis=1)
        prob = scores.max(axis=1)
        valid = np.flatnonzero(prob >= self.thresholds[labels])
        if not len(valid):
            return []
        boxes = rows[valid,:4].copy()
        boxes[:,:2] -= boxes[:,2:]*.5
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), prob[valid].tolist(), 0., NMS_IOU)
        chosen = np.asarray(keep,dtype=int).reshape(-1)[:60]
        indices = valid[chosen]
        channels,ph,pw = proto.shape
        logits = (rows[indices,-channels:] @ proto.reshape(channels,-1)).reshape(-1,ph,pw)
        nh,nw=network or (self.height,self.width)
        sx,sy = w/nw,(h-top)/nh
        result=[]
        for j,i in enumerate(indices):
            x,y,bw,bh = boxes[chosen[j]]
            xyxy = np.array([x*sx,top+y*sy,(x+bw)*sx,top+(y+bh)*sy],dtype=float)
            xyxy = np.clip(xyxy,[0,top,0,top],[w,h,w,h])
            left,up,right,down = np.rint(xyxy).astype(int)
            if right-left < 3 or down-up < 3:
                continue
            # 均匀采样对应的原图框，对小目标只插值局部，避免逐物体放大整幅掩码。
            ax,ay = pw/w, ph/(h-top)
            transform = np.array([[ax,0,(left+.5)*ax-.5],[0,ay,(up-top+.5)*ay-.5]])
            mask = cv2.warpAffine(logits[j],transform,(right-left,down-up),
                                  flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)
            polys,_ = cv2.findContours((mask>0).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            outline = []
            if polys:
                p=cv2.approxPolyDP(max(polys,key=cv2.contourArea),.8,True).reshape(-1,2)
                if len(p)>=3:
                    outline=(p+[left,up]).tolist()
            result.append(dict(label=NAMES[labels[i]],confidence=round(float(prob[i]),5),
                               xyxy=xyxy.round(2).tolist(),polygon=outline))
        return result
