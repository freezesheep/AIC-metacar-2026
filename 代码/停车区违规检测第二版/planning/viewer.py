"""将第二版局部时空规划结果写入本地可交互预览，不连接平台。"""
import json
from pathlib import Path


def write_viewer(out: Path, entries: list[dict]):
    """entries 顺序与回放一致，图片路径相对于 out。轨迹与航向均为世界坐标系。"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = json.dumps(entries, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = _PAGE.replace("REPLAY_JSON", data.replace("<", r"\u003c"))
    if entries and entries[0].get("simulated"):
        page=page.replace("离线分析", "合成闭环测试").replace("采集帧","模拟帧").replace(
            "后续实采帧仍沿历史路线。","模拟每次只执行前 0.4 秒再重新规划。蓝色虚线是模拟来车真值，仅供评测。")
    (out / "index.html").write_text(page, encoding="utf-8")


_PAGE = r"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file: data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>停车区 · 时空规划回放</title>
<style>
:root{color-scheme:dark;--bg:#0b121a;--card:#121e2a;--line:#2a3c4d;--muted:#a7bbcd;--mint:#72edd1;--warn:#ffc473;--red:#ff918a}
*{box-sizing:border-box}
body{background:var(--bg);color:#ebf3fb;margin:0;font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1470px,100%);margin:auto;padding:18px clamp(12px,2vw,30px) 24px}
header,nav,.row,.legend{display:flex;align-items:center;justify-content:space-between;gap:10px}
header{margin-bottom:15px;flex-wrap:wrap}
h1,h2,p{margin:0}h1{font-size:22px;letter-spacing:.05em}h2{font-size:16px}
b{font-weight:600}.muted,small{color:var(--muted)}small{font-size:13px}
button{background:#192c3d;color:#f0f6fb;padding:7px 12px;font:inherit;cursor:pointer}
button,article,nav{border-radius:10px;border:1px solid var(--line)}
button:disabled{opacity:.4;cursor:default}button:not(:disabled):hover{border-color:var(--mint)}
button.active{color:var(--mint);border-color:currentColor}input{accent-color:var(--mint);cursor:pointer}
input[type=range]{width:100%;margin:0;display:block}
nav,article{background:var(--card);padding:14px 16px}
nav{margin-bottom:14px}nav div{flex:1;min-width:90px}
nav output{font-size:14px;min-width:150px;text-align:right}
.layout{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(390px,1fr);gap:14px;align-items:start}
aside{display:grid;gap:14px;min-width:0}
#map{display:block;width:100%;margin:12px auto;max-width:min(76vh,780px);aspect-ratio:1;background:#0d1823;border-radius:6px}
.legend{color:var(--muted);font-size:13px;justify-content:center;flex-wrap:wrap;gap:5px 16px}
.legend span:before{content:"";display:inline-block;width:16px;border-top:3px solid var(--c);margin-right:5px;vertical-align:middle}
.legend .dash:before{border-top-style:dashed}.legend .area:before{border-top-width:10px;width:10px}
#status{font-size:19px;font-weight:650;letter-spacing:.06em}#reason{margin-top:8px}
.slider{margin:14px 0 4px}.slider input{flex:1;min-width:0}
#clock{color:var(--mint);font-size:19px;min-width:73px;text-align:right}
.stats{display:grid;grid-template-columns:repeat(3,1fr);border-top:1px solid var(--line);padding-top:12px;margin-top:12px;gap:6px}
.stats strong{display:block;font-size:21px;font-weight:570;white-space:nowrap}
.stats small{font-size:12px}#risk{margin-top:10px}
.details{overflow:auto;max-height:180px}table{border-collapse:collapse;width:100%;text-align:right;white-space:nowrap}
td,th{padding:6px 0 6px 8px;border-bottom:1px solid var(--line)}
td:first-child,th:first-child{text-align:left;padding-left:0}
th{font-size:12px;color:var(--muted);font-weight:400;position:sticky;top:0;background:var(--card)}
img{width:100%;height:auto;display:block;margin-top:10px;border-radius:5px}
#preview-link{cursor:zoom-in;color:var(--mint)}[hidden]{display:none!important}
footer{margin-top:12px;font-size:13px;color:var(--muted)}
@media(max-width:940px){.layout{grid-template-columns:100%}#map{max-width:680px}nav{flex-wrap:wrap}nav div{order:5;flex-basis:100%}}
@media(max-width:470px){main{padding:10px}nav,article{padding:10px}button{padding:5px 8px}nav output{min-width:0;font-size:12px}nav{gap:5px}small{font-size:12px}}
</style></head>
<body><main>
<header><h1>停车区 · 时空规划回放</h1><span class="muted">第二版　/　离线分析　/　未下发控制指令</span></header>
<nav>
<button id="prev">上一帧</button><button id="play">播放帧</button><button id="next">下一帧</button>
<div><input id="frame" type="range" min="0" aria-label="切换采集帧"></div><output id="stamp"></output>
</nav>
<div class="layout">
<article>
<div class="row"><h2>俯视占用图</h2><small>当前车头朝上　·　40 × 40 米</small></div>
<canvas id="map" width="1600" height="1600" aria-label="占用栅格与未来车身位置"></canvas>
<div class="legend">
<span style="--c:var(--mint)">主车规划</span><span class="dash" style="--c:#e8edf6">参考线</span>
<span style="--c:#ff9585">来车预测</span><span class="area" style="--c:#ed625d">动态占用</span>
<span class="area" style="--c:#d69446">扩展风险区</span>
<span class="area" style="--c:#694c66">近期通行痕迹</span>
</div></article>
<aside>
<article>
<div class="row"><span id="status" role="status"></span><small id="counter"></small></div>
<p id="reason"></p>
<div class="row"><small id="candidates"></small><small id="parking"></small></div>
<div class="row slider"><button id="simulate">推演</button>
<input id="horizon" type="range" min="0" step="0.01" aria-label="选择相对于本帧的预测时间">
<output id="clock"></output></div>
<div class="row muted"><small>当前采集帧</small><small id="end"></small></div>
<div class="stats">
<div><small>主车规划速度</small><strong id="speed"></strong></div>
<div><small>预计行驶距离</small><strong id="travel"></strong></div>
<div><small>最近来车中心距</small><strong id="nearest"></strong></div>
</div>
<p id="risk"></p>
</article>
<article><div class="row"><h2>动态目标</h2><small>当前帧的轨迹编号</small></div>
<div class="details">
<table><thead><tr><th>编号</th><th>观测</th><th>运动趋势</th><th>中心距 / m</th><th>误差 / m</th></tr></thead>
<tbody id="targets"></tbody></table></div>
<p id="none" class="muted" hidden>当前帧没有可用的动态轨迹。</p>
</article>
<article id="photo">
<div class="row"><h2>四路相机与感知结果</h2><small>点击图像查看原图</small></div>
<a id="preview-link" target="_blank" rel="noopener"><img id="preview" alt="采集时刻的四路相机画面和感知俯视图"></a>
</article>
</aside></div>
<footer>方向键切换采集帧，拖动推演时间可查看本帧的未来位置。主车按规划轨迹绘制，后续实采帧仍沿历史路线。其他车辆缺少尺寸时按主车尺寸估算。来车红色、橙色区域取自最近预测时刻的占用边界，叠加多种运动假设。中心距未扣除车身尺寸，不能据此判定可以安全通行。</footer>
</main>
<script type="application/json" id="data">REPLAY_JSON</script>
<script>
'use strict';
const $=id=>document.getElementById(id), text=(id,v)=>{$(id).textContent=v};
const entries=JSON.parse($('data').textContent),map=$('map'),ctx=map.getContext('2d');
const labels={drive:'沿线行驶',avoid:'主动避让',yield:'减速让行',hold:'保持停车',reposition:'转移停车位置',blocked:'无可行方案'};
const trends={turn:'转弯',linear:'直行',speed_change:'变速',stationary:'静止',unknown:'未知'};
const mint='#72edd1',red='#ff9585',gold='#ffc473',unit=20,mid=400;
const frame=$('frame'),slider=$('horizon');
let s,plan,path,hazards,image,index=0,timer=0,animate=0,warning=false;
const last=pts=>pts.length?pts[pts.length-1].t_s:0;
const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
function sample(points,t){
 if(!points.length||t<points[0].t_s-.001||t>last(points)+.001)return null;
 let j=1;
 while(j<points.length&&points[j].t_s<t)j++;
 if(j>=points.length)return points[points.length-1];
 const a=points[j-1],b=points[j],p=Math.min(1,Math.max(0,(t-a.t_s)/Math.max(1e-6,b.t_s-a.t_s)));
 const lerp=(a,b)=>a+(b-a)*p,d=b.yaw_rad-a.yaw_rad;
 return {xy_m:a.xy_m.map((v,i)=>lerp(v,b.xy_m[i])),
         yaw_rad:a.yaw_rad+p*Math.atan2(Math.sin(d),Math.cos(d)),
         sigma_m:lerp(a.sigma_m||0,b.sigma_m||0),speed_mps:lerp(a.speed_mps||0,b.speed_mps||0)};
}
function pix(xy){
 const dx=xy[0]-s.ego_xy_m[0],dy=xy[1]-s.ego_xy_m[1],a=s.yaw_rad;
 return [mid+unit*(Math.sin(a)*dx-Math.cos(a)*dy),mid-unit*(Math.cos(a)*dx+Math.sin(a)*dy)];
}
function line(points,color,w,dashes=[]){
 ctx.beginPath();ctx.setLineDash(dashes);
 points.forEach((p,i)=>i?ctx.lineTo(...p):ctx.moveTo(...p));
 ctx.strokeStyle=color;ctx.lineWidth=w;ctx.stroke();ctx.setLineDash([]);
}
function tag(x,y,txt,color){
 ctx.font='bold 16px system-ui';const w=ctx.measureText(txt).width+14;
 x=Math.max(3,Math.min(797-w,x));y=Math.max(22,Math.min(791,y));
 ctx.fillStyle='#06111fdf';ctx.fillRect(x,y-19,w,25);ctx.fillStyle=color;ctx.fillText(txt,x+7,y);
}
function body(p,l,w,color,ghost=false){
 const [x,y]=pix(p.xy_m),a=l*unit/2,b=w*unit/2;
 ctx.save();ctx.translate(x,y);ctx.rotate(s.yaw_rad-p.yaw_rad);
 ctx.beginPath();ctx.roundRect(-b,-a,2*b,2*a,7);
 ctx.fillStyle=ghost?'#0c182965':color;ctx.fill();
 ctx.strokeStyle=ghost?color:'#0c1829';ctx.lineWidth=2.5;
 if(ghost)ctx.setLineDash([5,4]);ctx.stroke();ctx.setLineDash([]);
 if(!ghost){
  ctx.fillStyle='#0c1829';ctx.fillRect(-b*.76,-a*.48,1.52*b,a*.25);ctx.fillRect(-b*.76,a*.42,1.52*b,a*.15);
  line([[-7,-a*.60],[0,-a*.79],[7,-a*.60]],'#10212e',3);
 }
 ctx.restore();
}
function halo(p){
 const [x,y]=pix(p.xy_m),r=Math.max(0,p.sigma_m||0)*unit;
 ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fillStyle='#ff6e5f38';ctx.fill();
 ctx.strokeStyle=red;ctx.lineWidth=1.5;ctx.setLineDash([6,5]);ctx.stroke();ctx.setLineDash([]);
}
function zoneCorners(h,t){
 const pts=h.points;
 let k=0;
 for(let i=1;i<pts.length;i++)
  if(Math.abs(pts[i].t_s-t)<Math.abs(pts[k].t_s-t))k=i;
 return (h.zones||[]).map(z=>({hard:z.hard[k],soft:z.soft[k]}));
}
function area(poly,hard){
 if(!poly?.length)return;
 const pts=poly.map(pix);
 line([...pts,pts[0]],hard?'#ff9387':'#ffca7a',hard?2:1.6,hard?[]:[5,5]);
 ctx.fillStyle=hard?'#fa34344a':'#f8a62833';ctx.fill();
}
function draw(){
 const t=+slider.value,blocked=plan.status==='blocked';
 const stopped=!blocked&&t>last(path)&&path.length&&path.at(-1).speed_mps<=.01;
 const ego=stopped?path.at(-1):sample(path,t);
 text('clock','+'+t.toFixed(2)+' s');
 ctx.setTransform(2,0,0,2,0,0);ctx.fillStyle='#0b1520';ctx.fillRect(0,0,800,800);
 if(image?.naturalWidth)ctx.drawImage(image,0,0,800,800);
 for(let i=0;i<=800;i+=100){line([[i,0],[i,800]],'#c1d6ed26',1);line([[0,i],[800,i]],'#c1d6ed26',1)}
 const xy=p=>pix(p.xy_m);
 const targets=hazards.map(h=>[h,sample(h.points,t)]);
 const zones=targets.flatMap(([h,p])=>p?zoneCorners(h,t):[]);
 for(const z of zones)area(z.soft,false);
 for(const z of zones)area(z.hard,true);
 for(const actual of s.truth||[]){
  line(actual.map(xy),'#7ac4ff',3,[7,4]);
  const at=sample(actual,t);if(at)body(at,4.814,2.18,'#7ac4ff',true);
 }
 for(const [h,p] of targets){
  line(h.points.map(xy),'#fd938b43',Math.max(2,unit*(h.width_m||s.width_m)*.95));
  line(h.points.map(xy),red,2,[6,5]);if(p&&!h.zones?.length)halo(p);
 }
 line((plan.reference||[]).map(p=>pix(p.xy_m||p)),'#f5f6ff',2.5,[9,8]);
 const route=path.map(xy);
 line(route,'#061421ce',8);line(route,blocked?gold:mint,4,blocked?[6,5]:[]);
 body({xy_m:s.ego_xy_m,yaw_rad:s.yaw_rad},s.length_m,s.width_m,mint,true);
 const rows=$('targets');rows.replaceChildren();
 $('none').hidden=targets.length>0;
 let nearest=Infinity;
 for(const [h,p] of targets){
  const track=(s.tracks||[]).find(o=>o.id===h.id);
  const d=p&&ego?dist(p.xy_m,ego.xy_m):null;
  if(d!=null)nearest=Math.min(nearest,d);
  if(p){
   body(p,h.length_m||s.length_m,h.width_m||s.width_m,red);
   const [x,y]=xy(p);if(x>=0&&y>=0&&x<=800&&y<=800)tag(x+28,y-22,'#'+h.id,red);
  }
  const source=!track?'历史':track.missed_s>0?'外推':track.partial?'截断':h.coast?'外推':'观测';
  const r=rows.insertRow();
  for(const v of ['#'+h.id,source,trends[track?.prediction_model]||'未知',d==null?'—':d.toFixed(2),p?(p.sigma_m||0).toFixed(2):'—']){
   r.insertCell().textContent=v;
  }
 }
 if(ego)body(ego,s.length_m,s.width_m,blocked?gold:mint);
 line([[21,748],[21,755],[121,755],[121,748]],'#ffffff',3);tag(18,784,'5 m','#ffffff');
 if(warning)tag(20,39,'底图未载入',gold);
 let travel=0;
 for(let j=1;j<path.length;j++){
  if(t<path[j-1].t_s)break;
  travel+=dist(path[j-1].xy_m,path[j].t_s>t&&ego?ego.xy_m:path[j].xy_m);
 }
 const metric=(id,x,u)=>{$(id).textContent=Number.isFinite(x)?x.toFixed(2):'—';
  if(Number.isFinite(x)){const m=document.createElement('small');m.textContent=' '+u;$(id).append(m)}};
 metric('speed',ego?.speed_mps,'m/s');metric('travel',ego?travel:null,'m');metric('nearest',nearest,'m');
 const note=$('risk');
 note.textContent=blocked?'规划器未找到可执行路径，图示仅用于排查。':
   !ego?'已超出主车规划时域。':stopped?'主车按规划终点保持停放，观察后续来车。':
   targets.some(x=>!x[1])?'部分目标已超出预测时域，未继续外推。':'';
 note.style.color=blocked?red:gold;note.hidden=!note.textContent;
}
function load(i){
 index=i;s=entries[i];plan=s.plan;path=plan.path||[];hazards=plan.hazards||[];
 frame.value=i;
 text('stamp','第 '+s.frame+' 帧　'+s.time_s.toFixed(2)+' s');
 text('counter',(i+1)+' / '+entries.length+' 组');
 text('reason',plan.reason||'');text('status',labels[plan.status]||plan.status);
 const d=plan.debug;
 text('candidates',d?('可选轨迹 '+d.feasible+' / '+d.candidates+'　'+plan.planning_ms+' ms'):'');
 text('parking',plan.park_allowed?'驻车复核通过':d?.stop_exposed?'当前位置不宜停车':'未批准驻车');
 $('parking').style.color=plan.park_allowed?mint:d?.stop_exposed?red:gold;
 $('status').style.color=plan.status==='blocked'?red:plan.status==='drive'?mint:gold;
 $('next').disabled=i===entries.length-1;$('prev').disabled=i===0;
 const end=Math.max(0,last(path),...hazards.map(h=>last(h.points)));
 slider.max=end;slider.disabled=$('simulate').disabled=!end;
 if(+slider.value>end)slider.value=end;
 text('end','预测至 +'+end.toFixed(2)+' s');
 $('photo').hidden=!s.preview;
 if(s.preview){$('preview').src=s.preview;$('preview-link').href=s.preview}
 image=null;warning=!s.overlay;
 if(s.overlay){
  const img=image=new Image();
  img.onload=()=>{if(img===image)draw()};
  img.onerror=()=>{if(img===image){warning=true;draw()}};
  img.src=s.overlay;
 }
 draw();
}
function stop(){
 clearTimeout(timer);cancelAnimationFrame(animate);timer=animate=0;
 $('play').classList.remove('active');$('simulate').classList.remove('active');
 text('play','播放帧');text('simulate','推演');
}
function select(i){stop();load(Math.max(0,Math.min(i,entries.length-1)))}
$('prev').onclick=()=>select(index-1);$('next').onclick=()=>select(index+1);
frame.oninput=()=>select(+frame.value);slider.oninput=()=>{stop();draw()};
$('play').onclick=()=>{
 if(timer){stop();return}stop();
 if(index===entries.length-1)load(0);
 text('play','暂停');$('play').classList.add('active');
 function step(){
  if(index>=entries.length-1){stop();return}
  const delay=1000*(entries[index+1].time_s-s.time_s);
  timer=setTimeout(()=>{load(index+1);step()},Math.max(120,Math.min(1500,delay)));
 }
 step();
};
$('simulate').onclick=()=>{
 if(animate){stop();return}stop();
 text('simulate','暂停');$('simulate').classList.add('active');
 const start=performance.now()-(+slider.value>=+slider.max?0:+slider.value)*1000;
 function step(now){
  const t=(now-start)/1000;slider.value=t;draw();
  if(t>=+slider.max)stop();else animate=requestAnimationFrame(step);
 }
 animate=requestAnimationFrame(step);
};
document.onkeydown=e=>{
 if(e.target===slider||e.target===frame||e.altKey||e.ctrlKey||e.metaKey)return;
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();select(index+(e.key==='ArrowRight'?1:-1))}
};
if(entries.length){
 frame.max=entries.length-1;frame.disabled=$('play').disabled=entries.length===1;
 slider.value=0;
 const wanted=Number(location.hash.slice(1));
 load(Math.max(0,entries.findIndex(p=>p.frame===wanted)));
}else document.querySelector('main').textContent='本次回放没有保存的规划帧。';
</script></body></html>"""
