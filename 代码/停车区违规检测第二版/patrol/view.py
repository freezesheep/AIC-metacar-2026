"""从闭环测试记录生成离线回放。运行 python -B -m patrol.view 。"""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/patrol/scenarios.json"
OUTPUT = ROOT / "output/patrol/index.html"


def render(data):
    cases = data["cases"]
    if not cases or any(not c["frames"] for c in cases):
        raise ValueError("闭环测试未生成有效帧")
    # 作为数据嵌入，避免盘符路径、file:// 跨域及场景名中的标签破坏页面。
    raw = json.dumps(cases, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return PAGE.replace("/*CASES*/", raw.replace("<", r"\u003c"))


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>停车区巡检 · 离线回放</title>
<style>
*{box-sizing:border-box} body{margin:0;background:#f2f5f8;color:#192f48;font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1400px;margin:auto;padding:24px 3%}header,.bar,.row,.legend,nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.row{justify-content:space-between}header{margin-bottom:18px}h1,h2{margin:0;font-size:22px;letter-spacing:.03em}h2{font-size:15px}
small,footer,.legend{font-size:12px;color:#5c7189}small{display:block}footer{margin-top:15px}
button,select{color:inherit;font:inherit;background:white;border:1px solid #c8d4e0;border-radius:8px;padding:6px 11px;cursor:pointer}
button:hover,select:hover{border-color:#2864c8}button:disabled{opacity:.45;cursor:default}
select{max-width:100%} #play{color:white;background:#175ad1;border-color:#175ad1;min-width:74px}
section{background:white;border:1px solid #dbe4eb;border-radius:15px;overflow:hidden}
.dashboard{display:grid;grid-template-columns:minmax(0,1.62fr) minmax(335px,1fr);gap:15px}
.map{display:flex;flex-direction:column}.pad{padding:16px 18px}canvas{display:block;width:100%}
.field{position:relative;flex:1;min-height:365px;background:#f8fafc;border-block:1px solid #e3eaf1}
#map{position:absolute;width:100%;height:100%}.legend{gap:10px 14px;padding-top:10px}
.legend span{display:inline-flex;align-items:center;gap:5px}.legend i{display:inline-block;width:11px;height:11px;background:var(--ink);border-radius:3px}
.legend .line{height:0;width:21px;background:none;border-top:3px solid var(--ink);border-radius:0}
.legend .dash{border-top-style:dashed}.legend .point{border-radius:50%;border:2px solid #7b8da6;background:#fff}
nav{gap:8px}nav input{width:100%;accent-color:#175ad1;cursor:pointer;margin:0 0 6px}#clock{margin-left:auto}
.stats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px 4px;padding-block:15px;border-bottom:1px solid #e0e8ef}
.stats strong{font-size:18px}b{font-size:17px}.plot{height:137px;cursor:crosshair;touch-action:none}
.chart{margin-top:14px}.action{gap:8px;margin-top:8px}.action button{font-size:13px}
#phase{background:#e7f1ff;color:#164da1;padding:3px 9px;border-radius:7px}
#speed{color:#007e75}#accel{color:#99500a}.bad{color:#be273a!important}
@media(max-width:850px){.dashboard{grid-template-columns:1fr}.field{min-height:clamp(280px,70vw,460px)}main{padding:14px 3%}.pad{padding:13px}h1{font-size:20px}}
@media(max-width:480px){#clock{width:100%;text-align:center}header .bar{width:100%}.stats strong{font-size:16px}}
</style></head><body>
<main>
<header><div><h1>停车区巡检回放</h1><small>第二版 · 合成场景闭环测试</small></div>
<div class="bar"><label for="scene">测试场景</label><select id="scene"></select></div></header>
<div class="dashboard">
<section class="map">
<div class="pad"><div class="row"><h2 id="route"></h2><span id="phase"></span></div>
<div class="legend">
<span><i class="line" style="--ink:#175ad1"></i>已行驶</span><span><i class="line" style="--ink:#b9c8d8"></i>完整轨迹</span>
<span><i class="line dash" style="--ink:#8956be"></i>全局引导</span><span><i class="point"></i>巡检点</span>
<span><i style="--ink:#67788a"></i>静止车</span><span><i style="--ink:#bc4268"></i>行驶车</span><span><i style="--ink:#e87b20"></i>路障</span>
</div></div>
<div class="field"><canvas id="map" role="img" aria-label="巡检路线及障碍位置，左下角显示比例尺"></canvas></div>
<nav class="pad"><input type="range" id="time" min="0" step="1" value="0" aria-label="回放进度">
<button id="play">播放</button><button id="back">上一帧</button><button id="next">下一帧</button>
<select id="rate" aria-label="回放速度"><option value=".5">0.5×</option><option value="1">1×</option>
<option value="2" selected>2×</option><option value="4">4×</option><option value="8">8×</option></select>
<output id="clock"></output></nav>
</section>
<section class="pad">
<div class="row"><h2>全程结果</h2><small id="result"></small></div>
<div class="stats">
<div><small>总里程 · m</small><strong id="distance"></strong></div>
<div><small>行驶均速 · m/s</small><strong id="mean"></strong></div>
<div><small>最小间距 · m</small><strong id="gap"></strong></div>
<div><small>子步峰值 · m/s²</small><strong id="peak"></strong></div>
<div><small>超限帧数</small><strong id="over"></strong></div>
<div><small>碰撞区间数</small><strong id="hits"></strong></div>
</div>
<div class="row chart"><h2>速度</h2><b id="speed"></b></div>
<canvas class="plot" id="v" role="img" aria-label="纵向速度与时间，点击定位"></canvas>
<div class="row chart"><h2>原始纵向加速度</h2><b id="accel"></b></div>
<canvas class="plot" id="a" role="img" aria-label="相邻帧速度差与时间，虚线为正负五米每二次方秒"></canvas>
<small>点击曲线定位 · 红色虚线为 ±5 m/s²</small>
<div class="bar action"><button id="jump">下次改道</button><button id="max">帧间加速度峰值</button><button id="end">查看终点</button></div>
</section></div>
<footer>覆盖率按已巡检的采样点计算。紫色虚线显示当时的前方引导，浅灰线显示全程实走轨迹。障碍物按合成场景的实际位置绘制，感知可能延迟收到数据。本回放未接入相机。子步峰值取积分过程中纵向加速度绝对值的最大值，曲线取相邻帧速度差除以时间差。</footer>
</main>
<script>
"use strict";
const cases=/*CASES*/;
const names={clear:"空场巡检",parked_cones:"停放车辆与路锥",crossing:"车辆横穿",oncoming:"对向来车",moved:"区域与车辆换位",mixed:"混合障碍",
  rear:"后方来车",late_cones:"延迟发现路锥",dense:"密集停放车辆",after_park:"挂 P 后后车追近"};
const labels={initial:"首次规划",follow:"沿引导行驶",unvisited:"前往未覆盖区域",deviation:"偏离引导",stalled:"通行受阻",obstacle:"前方障碍",traffic:"来车冲突",complete:"覆盖完成",
  launch:"起步",shift_d:"挂 D 挡",release:"松刹车",brake:"减速",coast:"滑行",track:"跟踪",hold:"保持静止",shift_p:"挂 P 挡",parked:"已驻车",blocked:"受阻",avoid:"调整方向",drive:"行驶",yield:"减速让行",cruise:"巡航",rollback:"防溜车"};
const el=id=>document.getElementById(id), label=x=>labels[x]??x;
const put=(id,v,bad=false)=>{el(id).textContent=v;el(id).classList.toggle("bad",!!bad)};
let record,frames,last,i,bounds,changes,peakIndex,playing=false,started,base;
function canvas(id){
  const node=el(id),dpr=window.devicePixelRatio||1,w=node.clientWidth,h=node.clientHeight;
  node.width=Math.round(w*dpr);node.height=Math.round(h*dpr);
  const g=node.getContext("2d");g.scale(dpr,dpr);g.lineCap="round";g.lineJoin="round";g.font="11px system-ui";
  return [g,w,h];
}
function line(g,pts,color,width=1,dash=[]){
  g.strokeStyle=color;g.lineWidth=width;g.setLineDash(dash);g.beginPath();
  for(const [x,y] of pts)g.lineTo(x,y);
  g.stroke();g.setLineDash([]);
}
function dot(g,x,y,r,color){g.fillStyle=color;g.beginPath();g.arc(x,y,r,0,2*Math.PI);g.fill()}
function drawMap(f){
  const [g,w,h]=canvas("map"),[l,r,b,t]=bounds;
  const scale=Math.min((w-22)/(r-l),(h-32)/(t-b));
  const xy=([x,y])=>[w/2+(x-(l+r)/2)*scale,(h-10)/2-(y-(b+t)/2)*scale];
  const step=scale>7?5:10;
  for(let x=Math.floor(l/step)*step;x<=r;x+=step){const X=xy([x,0])[0];line(g,[[X,0],[X,h]],"#e3eaf0")}
  for(let y=Math.floor(b/step)*step;y<=t;y+=step){const Y=xy([0,y])[1];line(g,[[0,Y],[w,Y]],"#e3eaf0")}
  for(const p of record.points){const [x,y]=xy(p);dot(g,x,y,3.5,"#8496ac");dot(g,x,y,2,"white")}
  const track=frames.map(p=>xy([p.x,p.y]));
  line(g,track,"#b9c8d8",3);line(g,track.slice(0,i+1),"#175ad1",3.2);
  line(g,f.route.map(xy),"#8956be",2.6,[7,5]);
  function car(x,y,a,color){
    g.save();g.translate(...xy([x,y]));g.rotate(-a);g.scale(scale,scale);
    g.fillStyle=color;g.beginPath();g.roundRect(-2.407,-1.09,4.814,2.18,.46);g.fill();
    line(g,[[.38,-.55],[1.24,0],[.38,.55]],"white",.27);g.restore();
  }
  f.actors.forEach(([kind,x,y,a],j)=>{
    if(kind==="vehicle"){
      const prior=frames[Math.max(0,i-9)].actors[j],next=frames[Math.min(last,i+1)].actors[j];
      const moves=prior&&next&&Math.hypot(next[1]-prior[1],next[2]-prior[2])>.03;
      if(moves)line(g,[xy(prior.slice(1)),xy([x,y])],"#bc4268",2,[3,4]);
      car(x,y,a,moves?"#bc4268":"#67788a");
    }else{
      const p=xy([x,y]);dot(g,...p,Math.max(3,scale*.35),"#e87b20");dot(g,...p,1.3,"white");
    }
  });
  car(f.x,f.y,f.yaw,"#175ad1");
  line(g,[[15,h-16],[15,h-11],[15+step*scale,h-11],[15+step*scale,h-16]],"#587086",1.5);
  g.fillStyle="#526981";g.fillText(step+" m",21+step*scale,h-9);
}
function plot(id,f){
  const [g,w,h]=canvas(id),a=id==="a",color=a?"#ad621e":"#007e75";
  const values=frames.map(p=>p[id]??0);
  const top=Math.max(a?6:4,Math.ceil(Math.max(...values.map(Math.abs))));
  const bottom=a?-top:Math.min(0,Math.floor(Math.min(...values)));
  const X=t=>30+(w-48)*(t-frames[0].t)/(frames[last].t-frames[0].t||1);
  const Y=v=>8+(h-34)*(top-v)/(top-bottom);
  g.fillStyle="#63778a";g.textAlign="right";
  for(const v of a?[-5,0,5]:[bottom,top/2,top]){
    const y=Y(v),limit=a&&v!==0;
    line(g,[[30,y],[w-18,y]],limit?"#d0717b":"#dbe4ed",1,limit?[4,4]:[]);
    g.fillText(v,24,y+4);
  }
  g.textAlign="center";
  const ticks=w<360?3:5;
  for(let j=0;j<=ticks;j++){
    const t=frames[0].t+(frames[last].t-frames[0].t)*j/ticks;
    g.fillText(t.toFixed(0)+"s",X(t),h-6);
  }
  line(g,frames.map((p,j)=>[X(p.t),Y(values[j])]),color,1.6);
  if(a)frames.forEach(p=>{if(Math.abs(p.a)>5)dot(g,X(p.t),Y(p.a),2.7,"#be273a")});
  const x=X(f.t),y=Y(values[i]);line(g,[[x,3],[x,h-24]],"#34506c",1.2,[3,3]);
  dot(g,x,y,5,"white");dot(g,x,y,3.5,color);
}
function show(j){
  i=Math.min(last,Math.max(0,j));const f=frames[i];
  el("time").value=i;el("back").disabled=!i;el("next").disabled=i===last;
  put("clock",f.t.toFixed(2)+" / "+frames[last].t.toFixed(2)+" s");
  put("speed",f.v.toFixed(2)+" m/s");put("accel",f.a==null?"—":f.a.toFixed(2)+" m/s²",Math.abs(f.a)>5);
  put("route","覆盖 "+(f.coverage*100).toFixed(1)+"%  ·  路线 "+f.revision+"  ·  "+label(f.reason));
  put("phase",[...new Set([label(f.status),label(f.phase)])].join(" / "));
  drawMap(f);plot("v",f);plot("a",f);
}
function load(){
  record=cases[+el("scene").value];frames=record.frames;last=frames.length-1;
  const s=record.summary;
  put("distance",s.distance_m??"—");put("mean",s.moving_mps?.toFixed(2)??"—");
  put("gap",s.min_gap_m?.toFixed(2)??"—",s.min_gap_m!=null&&s.min_gap_m<=0);
  put("peak",s.peak_substep?.toFixed(3)??"—",s.peak_substep>5);
  put("over",s.excess_frames??"—",s.excess_frames>0);put("hits",s.collision_intervals??"—",s.collision_intervals>0);
  put("result",s.parked?"已驻车":"未驻车",!s.parked);
  let l=Infinity,r=-Infinity,b=Infinity,t=-Infinity;
  function include([x,y]){l=Math.min(l,x);r=Math.max(r,x);b=Math.min(b,y);t=Math.max(t,y)}
  record.points.forEach(include);
  // 让初始来车可见。驶离场地的车辆不应把整条巡检轨迹压缩成一小块。
  frames[0].actors.forEach(p=>include(p.slice(1)));
  changes=[];peakIndex=0;
  frames.forEach((p,j)=>{
    include([p.x,p.y]);p.route.forEach(include);
    if(j&&p.revision!==frames[j-1].revision)changes.push(j);
    if(Math.abs(p.a)>Math.abs(frames[peakIndex].a))peakIndex=j;
  });
  bounds=[l-5,r+5,b-5,t+5];el("time").max=last;
  el("jump").disabled=!changes.length;el("play").disabled=!last;seek(0);
}
function locate(t){
  let lo=0,hi=last;
  while(lo<hi){const m=Math.ceil((lo+hi)/2);if(frames[m].t<=t)lo=m;else hi=m-1}
  return lo;
}
function seek(j){playing=false;cancelAnimationFrame(loop);put("play","播放");show(j)}
let loop;
function step(now){
  if(!playing)return;
  const j=locate(base+(now-started)*.001*Number(el("rate").value));
  if(j===last)return seek(last);
  if(j!==i)show(j);loop=requestAnimationFrame(step);
}
function play(){
  if(playing)return seek(i);
  if(i===last)show(0);
  playing=true;put("play","暂停");base=frames[i].t;started=performance.now();loop=requestAnimationFrame(step);
}
el("play").onclick=play; el("rate").onchange=()=>{if(playing){seek(i);play()}};
el("time").oninput=e=>seek(+e.target.value);el("back").onclick=()=>seek(i-1);el("next").onclick=()=>seek(i+1);
el("max").onclick=()=>seek(peakIndex);el("end").onclick=()=>seek(last);
el("jump").onclick=()=>seek(changes.find(j=>j>i)??changes[0]);
for(const id of ["v","a"]){
  const node=el(id);
  const scrub=e=>{
    const rect=node.getBoundingClientRect(),u=(e.clientX-rect.left-30)/(rect.width-48);
    seek(locate(frames[0].t+u*(frames[last].t-frames[0].t)));
  };
  node.onpointerdown=e=>{node.setPointerCapture(e.pointerId);scrub(e)};
  node.onpointermove=e=>{if(node.hasPointerCapture(e.pointerId))scrub(e)};
}
cases.forEach((c,j)=>el("scene").add(new Option((j+1)+" · "+(names[c.name]??c.name),j)));
el("scene").onchange=load;window.addEventListener("resize",()=>show(i));load();
</script></body></html>"""


def main():
    if not SOURCE.is_file():
        raise SystemExit("请先运行 python -B -m patrol.evaluate")
    page = render(json.loads(SOURCE.read_text(encoding="utf-8")))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(page, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
