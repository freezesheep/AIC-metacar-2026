"""本地交互地图。定位点和短时预测分开显示，切换轨迹段后逐点查看同步原图。"""
from __future__ import annotations

import json
import re
from pathlib import Path

from zone_report import _STYLE, _href


def write_page(source: Path, output: Path, result: dict) -> None:
    source, output = source.resolve(), output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    links = {}
    for track in result["tracks"]:
        for point in track["points"]:
            for name in point.get("files", []):
                if re.fullmatch(r"(?:survey/)?frames/[0-9]+_[0-9]+\.png", name):
                    image = (source / name).resolve()
                    if image.is_relative_to(source) and image.is_file():
                        links[name] = _href(image, output)
    data = {key: result[key] for key in ("source", "scene", "fixed", "ego", "tracks")}
    data["predictions"] = result.get("predictions", [])
    payload = json.dumps(dict(data, links=links), ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).replace("<", "\\u003c")
    page = _PAGE.replace("/*STYLE*/", _STYLE).replace("/*DATA*/", payload)
    (output / "tracks.html").write_text(page, encoding="utf-8")


_PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>障碍物定位与银车轨迹</title><style>/*STYLE*/
.grid{grid-template-columns:1.3fr 1fr}svg{background:#f6fafb;border-radius:9px}
svg text{fill:#526975;font:12px sans-serif;paint-order:stroke;stroke:#f6fafb;stroke-width:3px}
button{font:inherit;color:inherit;background:#fff;cursor:pointer;border:1px solid #cbdadd;border-radius:7px;padding:4px 10px}
button[aria-pressed=true]{background:#e4f5ef;border-color:#137d71}
#list{max-height:32vh;overflow:auto}
#list button{display:block;text-align:left;width:100%;margin-top:8px;border-left-width:5px}
input{width:100%;accent-color:#14786e}#images{display:flex;gap:8px;flex-wrap:wrap}
#images a{flex:1;min-width:120px}#images img{display:block;width:100%;height:auto}#time{font-variant-numeric:tabular-nums}
@media(max-width:900px){.grid{grid-template-columns:1fr}}
</style><main><header><h1>障碍物定位与银车轨迹</h1>
<nav><a href="obstacles.html">障碍物核对</a><a href="tracks.json">轨迹数据</a></nav></header>
<small id="scene"></small>
<div class="grid"><aside>
<header><h2 id="time">全程概览</h2><button id="reset">查看全程</button></header>
<p><small>右为 +X，上为 +Y，单位为米。蓝色虚线为主车，橙色为固定障碍。</small></p>
<svg id="map" viewBox="0 0 600 490" role="img" aria-label="地面位置与行驶轨迹"></svg>
<input type="range" id="slider" aria-label="选择观测时刻" min="0" step="1">
<small>拖动查看轨迹。灰色虚线和空心点为短时预测。选中银车段后，可逐点查看对应画面。</small>
</aside><div><article><h2>银色车轨迹段</h2>
<small>长时间遮挡或离开视野会分段，不能以段数推算车辆数。坐标与速度均为视觉估计。</small>
<div id="list"></div><p id="detail"></p><div id="images"></div></article>
<article><h2>固定障碍物</h2><div id="fixed"></div></article></div></div></main>
<script type="application/json" id="data">/*DATA*/</script><script>
const el=id=>document.getElementById(id);
const {scene, source, fixed, ego, tracks, links, predictions}=JSON.parse(el('data').textContent);
const map=el('map'), slider=el('slider'), colors=['#007568','#9b4381','#7749bb','#26639f','#995522'];
const color=i=>colors[i%colors.length], fmt=n=>Number(n).toFixed(2);
const state={moving:'移动',stationary:'静止',uncertain:'待核'};
const pos=p=>'('+p.xy.map(fmt).join(', ')+') m';
const points=tracks.flatMap(t=>t.points);
const times=[...new Set([...ego,...points].map(p=>p.time_s))].sort((a,b)=>a-b);
const all=[...ego,...fixed,...points,...predictions].map(p=>p.xy), xs=all.map(p=>p[0]), ys=all.map(p=>p[1]);
const xmin=Math.min(-5,...xs), xmax=Math.max(5,...xs), ymin=Math.min(-5,...ys), ymax=Math.max(5,...ys);
const k=Math.min(498/(xmax-xmin),400/(ymax-ymin));
const X=x=>300+(x-(xmin+xmax)/2)*k, Y=y=>245-(y-(ymin+ymax)/2)*k;
function svg(tag, attrs, text=''){
  const node=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const key in attrs)node.setAttribute(key,attrs[key]);
  node.textContent=text;map.append(node);
}
function dot(p,fill,r,label=''){
  const cx=X(p.xy[0]),cy=Y(p.xy[1]);
  svg('circle',{cx,cy,fill,r,stroke:'white','stroke-width':1});
  if(label)svg('text',{x:cx,y:cy-10},label);
}
function path(rows,stroke,dash=''){
  if(rows.length)svg('polyline',{points:rows.map(p=>X(p.xy[0])+','+Y(p.xy[1])).join(' '),
    fill:'none',stroke,'stroke-width':2.5,'stroke-dasharray':dash||'none'});
}
el('scene').textContent=scene+' · '+source;
let chosen=-1, axis=times;
const buttons=tracks.map((tr,i)=>{
  const b=document.createElement('button');
  b.style.borderLeftColor=color(i);
  b.textContent=tr.id+' · '+(state[tr.state]||'待核')+'　'+fmt(tr.first_s)+' – '+fmt(tr.last_s)+' 秒 · '+tr.points.length+' 点';
  if(tr.first_moving_s!=null)b.textContent+=' · '+fmt(tr.first_moving_s)+' 秒确认移动';
  b.disabled=!tr.points.length;b.onclick=()=>select(i);el('list').append(b);return b;
});
if(!buttons.length)el('list').textContent='本轮没有可显示的银车轨迹。';
for(const obj of fixed){
  const p=document.createElement('p');
  p.textContent=obj.id+' · '+obj.kind+'　'+pos(obj)+' · '+obj.votes+' 次有效观测';
  el('fixed').append(p);
}
if(!fixed.length)el('fixed').textContent='本轮没有确认的固定障碍物。';
function draw(overview=false){
  const t=overview?Infinity:axis[+slider.value];
  el('time').textContent=overview?'全程概览':fmt(t)+' 秒';
  map.replaceChildren();
  const step=5*Math.max(1,Math.ceil(45/(5*k)));
  for(let j=Math.floor(xmin/step);j<=Math.ceil(xmax/step);j++){
    const x=X(j*step);if(x<15||x>585)continue;
    svg('line',{x1:x,x2:x,y1:15,y2:457,stroke:j?'#dce6e8':'#a7bdc3'});svg('text',{x,y:478},j*step);
  }
  for(let j=Math.floor(ymin/step);j<=Math.ceil(ymax/step);j++){
    const y=Y(j*step);if(y<16||y>453)continue;
    svg('line',{x1:32,x2:585,y1:y,y2:y,stroke:j?'#dce6e8':'#a7bdc3'});svg('text',{x:16,y:y+4},j*step);
  }
  const car=ego.filter(p=>p.time_s<=t);
  path(car,'#507ead','6 4');
  for(const obj of fixed)if((obj.first_s??0)<=t)dot(obj,'#d47713',6,obj.id);
  tracks.forEach((tr,i)=>{
    if(chosen>=0 && chosen!==i)return;
    const rows=tr.points.filter(p=>p.time_s<=t);
    if(!rows.length)return;
    path(rows,color(i));rows.forEach(p=>dot(p,color(i),3));
    const end=rows.at(-1);
    const held=predictions.find(p=>p.id===tr.id&&p.time_s===t);
    if(held){
      path([end,held],'#566878','4 3');
      svg('circle',{cx:X(held.xy[0]),cy:Y(held.xy[1]),r:6,stroke:'#566878','stroke-width':2,fill:'white'});
      svg('text',{x:X(held.xy[0]),y:Y(held.xy[1])-10},tr.id+' 预测 '+fmt(held.age_s)+' 秒');
    }else if(overview||end.time_s===t)dot(end,color(i),overview?4:7,tr.id);
  });
  if(car.length)dot(car.at(-1),'#346396',6,'主车');
  const detail=el('detail'), images=el('images');
  images.replaceChildren();detail.textContent=chosen<0?'选择轨迹段查看速度、位置和原图。':'';
  if(chosen<0)return;
  const p=tracks[chosen].points[+slider.value], v=p.velocity;
  detail.textContent=pos(p)+' · '+(state[p.state]||'待核')+' · '+
    (p.speed_mps==null?'速度待核':fmt(p.speed_mps)+' m/s')+(v?'　速度分量 ('+v.map(fmt).join(', ')+') m/s':'');
  for(const name of p.files||[]){
    if(!Object.hasOwn(links,name))continue;
    const a=document.createElement('a'), img=document.createElement('img');
    img.src=a.href=links[name];img.alt=name;a.append(img,name.split('/').pop());images.append(a);
  }
}
function select(i){
  chosen=i;axis=i<0?times:tracks[i].points.map(p=>p.time_s);
  buttons.forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
  slider.disabled=axis.length<2;slider.value=slider.max=String(Math.max(0,axis.length-1));draw(i<0);
}
slider.oninput=()=>draw();el('reset').onclick=()=>select(-1);select(-1);
</script></html>"""
