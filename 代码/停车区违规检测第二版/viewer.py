"""将本次实际保存的预览和轨迹摘要写成离线回放页。不依赖服务端。"""
import json


def write_viewer(out, entries):
    if not entries:
        return
    data=json.dumps(entries,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    page="""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>停车区 · 四路视觉回放</title>
<style>
*{box-sizing:border-box}body{background:#0e151d;color:#eaf0f4;margin:0;font:15px system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1640px;margin:auto;padding:20px}header,nav{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
header{justify-content:space-between}h1{font-size:22px;letter-spacing:.06em;margin:0}small,p{color:#afbecc}
img{width:100%;border-radius:8px;background:#10161d}nav{margin:12px 0}
button{padding:8px 16px;border-radius:5px;background:#1d3040;border:1px solid #354859;color:#fff;cursor:pointer}
button:disabled{opacity:.4;cursor:default}input{flex:1;min-width:130px;accent-color:#75d6af}
output{font-variant-numeric:tabular-nums}table{width:100%;border-collapse:collapse;text-align:left;font-variant-numeric:tabular-nums}
td,th{padding:7px 12px;border-bottom:1px solid #2a3746}th{color:#9aafc0;font-weight:400}
tr.moving{color:#80edbf}.scroll{overflow:auto}a{color:#80edbf}p{line-height:1.65}
</style>
<main><header><h1>停车区 · 四路视觉回放</h1><small>第二版　/　离线感知　/　无车辆控制</small></header>
<nav><button id="prev">上一帧</button><input id="slider" aria-label="选择保存的帧" type="range" min="0">
<button id="next">下一帧</button><output id="status"></output></nav>
<img id="view" alt="四路相机检测轮廓与俯视占用图">
<p>左侧依次为前、右、左、后相机。绿色代表车辆，橙色代表路锥，紫色代表隔离设施。右侧车头朝上，红色为已确认的目标核心，暗红为位置不确定区域。轨迹上两点和箭头分别指向预计 0.5 秒、1 秒和 2 秒后的位置。“外推”表示这组没有新的匹配框，“截断”表示只看到部分目标。用左右方向键切换。</p>
<div class="scroll"><table><thead><tr><th>轨迹</th><th>目标</th><th>状态</th><th>位置依据</th><th>完整观测次数</th><th>预测方式</th><th>世界坐标 / m</th><th>估计速度 / m·s⁻¹</th><th>2 秒后坐标 / m</th><th>位置不确定度 / m</th><th>未观测 / s</th></tr></thead>
<tbody id="rows"></tbody></table></div>
<p>轨迹编号仅在本次回放内有效。未知状态不显示速度。地面分类不表示允许通行，预测结果未经位置真值标定。<a href="frames.jsonl">完整数据</a>　<a href="summary.json">耗时统计</a></p></main>
<script>
const list=DATA_HERE, el=id=>document.getElementById(id),slider=el('slider');
const names={vehicle:'车辆',cone:'路锥',barrier:'隔离设施'},motion={moving:'运动',stationary:'静止',unknown:'未知'};
const kinds={water_barrier:'水马',guardrail:'钢护栏',fence:'围栏',warning_board:'警示板'};
const models={unknown:'未知',stationary:'静止',linear:'直行',speed_change:'变速',turn:'转弯'};
slider.max=list.length-1;
function show(i){
 i=Math.min(list.length-1,Math.max(0,i));slider.value=i;
 const s=list[i];el('view').src='preview/'+s.file+'.jpg';
 el('status').textContent='第 '+s.file+' 帧　'+s.time.toFixed(3)+' s　更新 '+s.fresh+' 路'
   +(s.ms==null?'':'　'+({torch:'PyTorch CUDA',cpu:'CPU',cuda:'ONNX CUDA'}[s.device]||s.device)+'  '+s.ms.toFixed(1)+' ms');
 el('prev').disabled=i===0;el('next').disabled=i===list.length-1;
 const rows=el('rows');rows.replaceChildren();
 for(const t of s.tracks){
 const r=rows.insertRow();r.className=t.motion;
 const future=t.motion==='moving' && t.predictions.length ? t.predictions.at(-1).xy_m.map(x=>x.toFixed(2)).join(' , ') : '—';
 for(const v of [t.id+(t.confirmed?'':' ?'),kinds[t.subtype]||names[t.label],motion[t.motion],t.missed_s>0?'外推':t.partial?'截断':'观测',t.full_hits,models[t.prediction_model]||'—',t.xy_m.map(x=>x.toFixed(2)).join(' , '),t.motion==='unknown'?'—':Math.hypot(...t.vxy_mps).toFixed(2),future,t.sigma_m.toFixed(2),t.missed_s.toFixed(2)]){
 r.insertCell().textContent=v;
 }
 }
}
slider.oninput=()=>show(+slider.value);el('prev').onclick=()=>show(+slider.value-1);el('next').onclick=()=>show(+slider.value+1);
document.onkeydown=e=>{if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();show(+slider.value+(e.key==='ArrowLeft'?-1:1))}};
show(0);
</script></html>"""
    (out/"index.html").write_text(page.replace("DATA_HERE",data),encoding="utf-8")
