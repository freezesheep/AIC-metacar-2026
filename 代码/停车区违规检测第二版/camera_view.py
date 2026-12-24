"""实跑照片的本地索引。结束后生成，双击 index.html 即可按感知源帧复核。"""
import json
from pathlib import Path


def compact_entry(entry):
    # 完整轮廓、预测序列等保留在样本中，页面只嵌入绘框和轨迹摘要。
    def fields(items, keys):
        return [{k: item[k] for k in keys if k in item} for item in items or () if item]

    return dict(
        seq=entry.get("seq"), t=entry.get("t"), fresh=entry.get("fresh_cameras") or [],
        images=fields(entry.get("images"), ("id", "file", "source_seq", "source_t")),
        boxes={cam: fields(items, ("xyxy", "label", "subtype", "confidence"))
               for cam, items in (entry.get("detections") or {}).items()},
        tracks=fields(entry.get("tracks"), ("id", "label", "subtype", "motion", "xy_m",
                                            "vxy_mps", "sigma_m", "missed_s", "confirmed")),
    )


def write_view(folder: Path, entries: list):
    """图片地址相对于本轮目录。使用数据块而非请求文件，兼容浏览器本地打开。"""
    data = json.dumps(entries, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (folder / "index.html").write_text(_PAGE.replace("__RECORDS__", data), encoding="utf-8")


_PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>停车区 · 四路相机记录</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101820;color:#ecf2f7;font:14px/1.5 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1520px;margin:auto;padding:16px}h1{font-size:19px;margin:0}header,nav,form,figcaption{display:flex;align-items:center;flex-wrap:wrap;gap:10px}main [hidden]{display:none}
header,figcaption{justify-content:space-between}output{color:#8feed7;font-weight:600}nav{margin:12px 0}input,button{font:inherit;accent-color:#8feed7}
button,#seq{background:#203344;border:1px solid #395063;color:inherit;border-radius:5px;padding:5px 9px}button{cursor:pointer}button:disabled{opacity:.45;cursor:default}
#seq{width:96px}#slider{flex:1;min-width:120px}section{display:grid;grid-template-columns:minmax(0,1fr) minmax(280px,26%);gap:14px}
#cams{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;align-content:start}figure,aside{margin:0;background:#192630;border-radius:7px;overflow:hidden}
figcaption,aside{padding:8px 12px}figcaption span,p,small{color:#b5c6d4}figcaption span{font-size:12px}a{position:relative;display:block;cursor:zoom-in}
img,canvas{display:block;width:100%}canvas{position:absolute;inset:0;height:100%;pointer-events:none}body.plain canvas{display:none}
.missing{aspect-ratio:4/3;display:grid;place-items:center;color:#bbcbd7}aside{align-self:start}article{padding:8px 0;border-top:1px solid #31424e}article b{float:right;font-weight:500}
small{display:block;font-size:13px}p{margin:5px 0 10px}.moving{color:#8feed7}
@media(max-width:950px){section{grid-template-columns:1fr}main{padding:10px}}
@media(max-width:580px){#cams{grid-template-columns:1fr}#slider{order:3;flex-basis:100%}}
</style>
<main>
<header><h1>停车区 · 四路相机记录</h1><output id="status"></output></header>
<nav aria-label="感知记录">
 <button id="prev">上一帧</button><input id="slider" type="range" min="0" value="0" aria-label="按时间查看">
 <button id="next">下一帧</button>
 <form id="jump"><label>源帧号 <input type="number" id="seq" min="0" required></label><button>定位</button></form>
 <label><input type="checkbox" checked id="boxes"> 显示检测框</label>
</nav>
<section><div id="cams"></div>
<aside><strong id="count"></strong><p>以下为融合轨迹，编号仅在本次跟踪中有效。点击相机画面可查看原图。</p><div id="tracks"></div></aside>
</section></main>
<script id="data" type="application/json">__RECORDS__</script>
<script>
const el=id=>document.getElementById(id), rows=JSON.parse(el('data').textContent), slider=el('slider');
const labels=new Map(Object.entries({vehicle:'车辆',cone:'路锥',barrier:'隔离设施',guardrail:'护栏',water_barrier:'水马',warning_board:'警示牌',fence:'围栏'}));
const nameOf=o=>labels.get(o.subtype)||labels.get(o.label)||'目标';
const fixed=(n,d=2)=>Number.isFinite(n)?n.toFixed(d):'—';
const pair=p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite);
function add(parent,tag,text=''){
 const e=document.createElement(tag);e.textContent=text;parent.append(e);return e;
}
function draw(canvas,img,boxes){
 const w=canvas.width=img.naturalWidth,h=canvas.height=img.naturalHeight;
 const ctx=canvas.getContext('2d'), size=Math.max(13,Math.round(w/38));
 ctx.lineWidth=Math.max(2,w/300);ctx.font='600 '+size+'px system-ui';
 for(const obj of boxes){
   const b=obj.xyxy;if(!Array.isArray(b)||b.length!==4||!b.every(Number.isFinite))continue;
   const [x,y,r,d]=b;if(r<=x||d<=y)continue;
   const color=obj.label==='vehicle'?'#79ffc4':obj.label==='cone'?'#ffd16e':'#f6a8ff';
   ctx.strokeStyle=color;ctx.strokeRect(x,y,r-x,d-y);
   const title=nameOf(obj)+(Number.isFinite(obj.confidence)?' '+Math.round(obj.confidence*100)+'%':'');
   const width=ctx.measureText(title).width+8,left=Math.max(0,Math.min(x,w-width)),top=Math.max(0,y-size-6);
   ctx.fillStyle=color;ctx.fillRect(left,top,width,size+5);ctx.fillStyle='#101820';ctx.fillText(title,left+4,top+size);
 }
}
function camera(row,i,name){
 const frame=row.images.find(f=>String(f.id)===String(i)), boxes=row.boxes[i]||[];
 const pane=add(el('cams'),'figure'), cap=add(pane,'figcaption');
 add(cap,'strong',name+'视 · '+boxes.length+' 框');
 if(!frame||typeof frame.file!=='string'||!/^frames\/[\w.-]+\.(png|jpe?g)$/i.test(frame.file)){
   add(pane,'div','未保存画面').className='missing';return;
 }
 const fresh=row.fresh.some(k=>String(k)===String(i));
 add(cap,'span',(fresh?'新图':'沿用')+' #'+(frame.source_seq??'—')+' · '+fixed(frame.source_t,3)+' s');
 const a=add(pane,'a'), img=add(a,'img'), canvas=add(a,'canvas');
 a.href=frame.file;a.target='_blank';a.rel='noopener';img.alt=name+'视相机原图';
 img.onload=()=>draw(canvas,img,boxes);
 img.onerror=()=>{a.remove();add(pane,'div','原图不可用').className='missing'};
 img.src=frame.file;
}
function show(i,requested){
 i=Math.min(rows.length-1,Math.max(0,i));slider.value=i;
 const row=rows[i], seq=row.seq??i;
 el('seq').value=seq;el('prev').disabled=i===0;el('next').disabled=i===rows.length-1;
 const note=requested!=null&&seq!==requested?'#'+requested+' 未记录，最近为 ':'';
 el('status').textContent=note+'#'+seq+'  ·  '+fixed(row.t,3)+' s  ·  '+(i+1)+' / '+rows.length;
 el('cams').replaceChildren();['前','右','左','后'].forEach((name,k)=>camera(row,k,name));
 el('count').textContent='融合轨迹 · '+row.tracks.length;
 el('tracks').replaceChildren();
 for(const tr of row.tracks){
   const card=add(el('tracks'),'article'), move=tr.motion==='moving', still=tr.motion==='stationary';
   const speed=(move||still)&&pair(tr.vxy_mps)?fixed(Math.hypot(...tr.vxy_mps))+' m/s':'速度未知';
   add(card,'b',speed).className=move?'moving':'';
   add(card,'strong','#'+(tr.id??'—')+' '+nameOf(tr)+' · '+(move?'运动':still?'静止':'待判'));
   const pos=pair(tr.xy_m)?tr.xy_m.map(v=>fixed(v)).join(', ')+' m':'未知';
   add(card,'small','位置 '+pos+'　σ '+fixed(tr.sigma_m)+' m');
   if(tr.missed_s>0||tr.confirmed===false)add(card,'small',tr.missed_s>0?'已外推 '+fixed(tr.missed_s)+' s':'尚未确认');
 }
}
function locate(n){
 let best=0;
 rows.forEach((r,i)=>{if(Math.abs((r.seq??i)-n)<Math.abs((rows[best].seq??best)-n))best=i});
 show(best,n);
}
if(!rows.length){
 el('status').textContent='本轮未保存相机画面';document.querySelector('nav').hidden=true;document.querySelector('section').hidden=true;
}else{
 slider.max=rows.length-1;
 slider.oninput=()=>show(+slider.value);
 el('prev').onclick=()=>show(+slider.value-1);el('next').onclick=()=>show(+slider.value+1);
 el('boxes').onchange=e=>document.body.classList.toggle('plain',!e.target.checked);
 el('jump').onsubmit=e=>{e.preventDefault();locate(el('seq').valueAsNumber)};
 document.onkeydown=e=>{if(e.target.id!=='seq'&&['ArrowLeft','ArrowRight'].includes(e.key)){
   e.preventDefault();show(+slider.value+(e.key==='ArrowLeft'?-1:1));
 }};
 window.onhashchange=()=>/^#\d+$/.test(location.hash)?locate(Number(location.hash.slice(1))):show(0);
 window.onhashchange();
}
</script></html>"""
