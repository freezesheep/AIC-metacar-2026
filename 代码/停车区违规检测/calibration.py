"""对比 SDK 标称 K 与现有相机模型。离线查看候选投影，不写原图或内参。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from perception.camera import Camera


def _regions(meta):
    rows = []
    for r in meta["vla_extension"]["regions"]:
        try:
            if r["type"] not in (0, 1) or min(r["length"], r["width"]) <= 0:
                continue
            yaw = -math.radians(r["ori_z"])
            c, s = math.cos(yaw), math.sin(yaw)
            points = np.array([
                [r["pos_x"] + (i*r["length"]*c - j*r["width"]*s)/2,
                 r["pos_y"] + (i*r["length"]*s + j*r["width"]*c)/2]
                for i, j in ((-1, -1), (-1, 1), (1, 1), (1, -1))
            ])
            if np.isfinite(points).all():
                rows.append(dict(label=("停车区" if r["type"] == 0 else "禁停区") + " " + str(r["id"]),
                                 points=points.round(5).tolist()))
        except (KeyError, TypeError, ValueError):
            continue
    return rows


def _camera_row(pose, cam, image):
    """返回两个地面单应矩阵。G 将世界 (X,Y,1) 投影为 (u*d, v*d, d)。"""
    h, w = int(image["height"]), int(image["width"])
    model = Camera(cam, pose, (h, w))
    k = np.array(cam["intrinsic_matrix"], dtype=float).reshape(3, 3)
    nw, nh = cam["image_width"], cam["image_height"]
    if min(w, h, nw, nh, k[0, 0], k[1, 1]) <= 0 or not np.isfinite(k).all():
        raise ValueError("SDK 内参或尺寸无效")
    nominal = np.diag([w / nw, h / nh, 1]) @ k
    prior = np.array([[model.fx, 0, model.cx], [0, model.fy, model.cy], [0, 0, 1]])
    sdk = nominal @ np.linalg.solve(prior, model.matrix)
    if not np.isfinite([sdk, model.matrix]).all():
        raise ValueError("无效投影")
    return dict(file=image["file"], id=str(cam["id"]), w=w, h=h,
                yaw=model.yaw, source=model.source,
                sdk=sdk.tolist(), prior=model.matrix.tolist(),
                focal=[[m[0, 0], m[1, 1]] for m in (nominal, prior)])


def build_calibration(folder: Path, meta: dict, samples: list[dict]) -> dict:
    regions = _regions(meta)
    if not regions:
        return {}
    rows, cameras = [], {}
    for sample in samples:
        cams = {str(c["id"]): c for c in sample["sensor"]["ego_rgb_cams"]}
        images = []
        for image in sample["images"]:
            name = image.get("file")
            if not name or not name.startswith("frames/") or not name.endswith(".png"):
                continue
            path = folder / name
            if not path.resolve().is_relative_to((folder / "frames").resolve()) or not path.is_file():
                continue
            try:
                row = _camera_row(sample["pose_gnss"], cams[str(image["id"])], image)
            except (ValueError, KeyError, TypeError, OverflowError, np.linalg.LinAlgError):
                continue
            images.append(row)
            cameras[row["id"]] = row["yaw"]
        if images:
            rows.append(dict(time=sample["scene_status"]["used_time"], images=images))
    if not rows:
        return {}
    order = sorted(cameras, key=lambda i: (abs(cameras[i]), cameras[i]))
    payload = dict(regions=regions, rows=rows, cameras=[[i, cameras[i]] for i in order])
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = folder / "calibration.html"
    page.write_text(_PAGE.replace("/*DATA*/", data.replace("<", r"\u003c")), encoding="utf8")
    return dict(page=page.name, frames=len(rows), images=sum(len(r["images"]) for r in rows),
                cameras=order)


_PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>地面边界投影复核</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1240px;padding:18px;font:15px/1.6 "Microsoft YaHei",sans-serif;background:#101c28;color:#edf6fa}
h1{margin:0;font-size:23px}p{color:#b6c8d4;margin:8px 0 14px}a{float:right;color:#94e0ff}
nav,section{display:flex;flex-wrap:wrap;gap:12px;align-items:center;padding:10px;background:#203444;border-radius:6px}
input,button,select{font:inherit;accent-color:#64d9de;cursor:pointer}
select,button{padding:3px 7px;color:inherit;background:#132431;border:1px solid #4e677a;border-radius:4px}
#time{flex:1;min-width:115px}#stage{background:#091219;margin:8px 0;overflow:auto;max-height:66vh}
#canvas{display:block;width:100%;height:auto;cursor:crosshair;margin:auto}
label{white-space:nowrap}#hint{font-size:14px;color:#ccdae5}output{font-variant-numeric:tabular-nums}
</style>
<a href="index.html">返回多相机回放</a><h1>地面边界投影复核</h1>
<p>按区域中心、顺时针航向和平整地面推算外边界。两组投影均为候选，未验证相机精度。遮挡或不可见的角点请跳过。</p>
<nav><select id="cam" aria-label="镜头"></select><button id="prev">上一帧</button>
<input id="time" type="range" min="0" value="0" aria-label="采样时刻"><button id="next">下一帧</button>
<output id="stamp"></output></nav>
<section><label style="color:#69f4ff"><input id="sdk" type="checkbox" checked> 标称 K · 实线</label>
<label style="color:#ff8dc2"><input id="prior" type="checkbox" checked> 先验 · 虚线</label>
<label>显示 <select id="zoom"><option value="1">适应宽度</option><option value="2">2 倍</option><option value="4">4 倍</option></select></label>
<output id="hint"></output></section>
<div id="stage"><canvas id="canvas"></canvas></div>
<section><select id="corner" aria-label="目标角点"></select><output id="measure"></output></section>
<p>先选择已知边界角点，再点击原图中对应位置，比较两组候选到该点的距离。单位为原图像素。点击记录仅在当前页面内保留，切换帧或角点时清除。</p>
<script>
const data=/*DATA*/, $=id=>document.getElementById(id), canvas=$('canvas'), ctx=canvas.getContext('2d');
let state=null, point=null, photo=null;
for(const [id,yaw] of data.cameras){
 const direction=Math.abs(yaw)<20?'前视':Math.abs(yaw)>160?'后视':yaw<0?'左视':'右视';
 $('cam').add(new Option(direction+' '+id+' · '+yaw.toFixed(1)+'°',id));
}
const points=[];
for(const r of data.regions)r.points.forEach((p,i)=>{
 const name=r.label+' · '+'ABCD'[i]+' ('+p.map(v=>v.toFixed(2)).join(', ')+') m';
 $('corner').add(new Option(name,points.length));points.push(p);
});
$('time').max=data.rows.length-1;
function pixel(p,m){
 const v=m.map(r=>r[0]*p[0]+r[1]*p[1]+r[2]);
 return v[2]>.05?[v[0]/v[2],v[1]/v[2]]:null;
}
function draw(){
 if(!state||!photo)return;
 const {w,h}=state;
 const scale=2;
 canvas.width=w*scale;canvas.height=h*scale;canvas.style.width=(100*Number($('zoom').value))+'%';
 ctx.scale(scale,scale);ctx.drawImage(photo,0,0,w,h);
 const result=[];
 for(const kind of ['sdk','prior']){
  const m=state[kind],target=pixel(points[+$('corner').value],m);
  const distance=point&&target?Math.hypot(point[0]-target[0],point[1]-target[1]).toFixed(2)+' px':'—';
  result.push((kind==='sdk'?'标称 ':'先验 ')+distance);
  if(!$(kind).checked)continue;
  ctx.strokeStyle=kind==='sdk'?'#1becff':'#ff3996';ctx.lineWidth=1;
  ctx.setLineDash(kind==='sdk'?[]:[4,2]);
  for(const region of data.regions){
   const pts=region.points;
   ctx.beginPath();
   pts.forEach((p,i)=>{
    const q=pts[(i+1)%4],depth=t=>m[2][0]*t[0]+m[2][1]*t[1]+m[2][2];
    if(Math.max(depth(p),depth(q))<=.051)return;
    // 在近裁剪面截断，不能把相机背后的角点连回图像。
    const clip=(a,b)=>depth(a)>.051?a:a.map((v,j)=>v+(b[j]-v)*(.051-depth(a))/(depth(b)-depth(a)));
    const a=pixel(clip(p,q),m),b=pixel(clip(q,p),m);
    if(a&&b){ctx.moveTo(...a);ctx.lineTo(...b)}
   });ctx.stroke();
  }
  ctx.setLineDash([]);
  if(target){ctx.beginPath();ctx.arc(...target,kind==='sdk'?4:2.5,0,2*Math.PI);ctx.stroke()}
 }
 if(point){
  ctx.strokeStyle='#fff';ctx.beginPath();ctx.arc(...point,2,0,2*Math.PI);ctx.stroke();
  $('measure').textContent='点选 ('+point.map(n=>n.toFixed(1)).join(', ')+') · '+result.join(' · ');
 }else $('measure').textContent='圆圈标记所选角点。点击对应位置测量。';
}
function load(){
 const i=+$('time').value,row=data.rows[i];
 state=row.images.find(v=>v.id===$('cam').value);photo=null;point=null;
 $('stamp').textContent=(i+1)+' / '+data.rows.length+' · '+row.time.toFixed(3)+' s';
 canvas.height=0;$('measure').textContent='';
 if(!state){$('hint').textContent='该时刻缺少此镜头或内参';return}
 $('hint').textContent='焦距 fx / fy (px)　'+state.focal.map(p=>p.map(v=>v.toFixed(1)).join(' / ')).join('　→　')+' · '+state.source;
 const img=new Image(), s=state;
 img.onload=()=>{if(s===state){photo=img;draw()}};
 img.onerror=()=>{if(s===state)$('hint').textContent='原图读取失败'};
 img.src=state.file;
}
$('prev').onclick=()=>{$('time').stepDown();load()};
$('next').onclick=()=>{$('time').stepUp();load()};
$('time').oninput=$('cam').onchange=load;
$('corner').onchange=()=>{point=null;draw()};
for(const id of ['sdk','prior','zoom'])$(id).onchange=draw;
canvas.onclick=e=>{
 if(!photo)return;const b=canvas.getBoundingClientRect();
 point=[(e.clientX-b.left)*state.w/b.width,(e.clientY-b.top)*state.h/b.height];draw();
};
load();
</script></html>"""
