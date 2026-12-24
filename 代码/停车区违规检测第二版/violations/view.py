"""把真实摄像头编号证据和独立的单轮巡检模拟记录整理为离线网页。"""
import base64
import json
from corpus import ART, ROOT, RUNS, SPLITS, read


def evidence(run):
    record=read(ART/"violations"/"cached"/(run+".json"))
    folder=RUNS/run
    frames={}
    for path in (folder/"samples").glob("*.json"):
        sample=read(path)
        for im in sample["images"]:
            frames[sample["scene_status"]["used_time"],str(im["id"])]=im
    rows=[]
    for car in record["cars"]:
        data=record["observations"].get(car["mark"],{})
        views=[]
        for v in data.get("observations",()):
            good=[score for text,score in v["reads"] if text==car["report_id"]]
            if good:
                views.append((max(good),v))
        selected=[]
        for score,v in sorted(views,key=lambda item:-item[0]):
            if any(abs(v["time_s"]-p["time_s"])<.12 for p in selected):
                continue
            meta=frames[v["time_s"],v["camera"]]
            src=base64.b64encode((folder/meta["file"]).read_bytes()).decode()
            selected.append(dict(v,image="data:image/png;base64,"+src,score=score))
            if len(selected)==2:
                break
        rows.append(dict(mark=car["mark"],code=car["report_id"],reason=car["reason"],
                         state=car["violation"],xy=car["center"],views=selected))
    return dict(name=run[9:11]+"时"+run[11:13]+"分",rows=rows,ids=record["preview"]["ids"],
                count=record["frames"])


def main():
    data=dict(runs=[evidence(run) for run in reversed(SPLITS["test"])],
              simulation=read(ART/"violations"/"mixed.json"))
    target=ROOT/"output"/"violations"/"index.html"
    target.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    target.write_text(PAGE.replace("/*DATA*/",text.replace("<",r"\u003c")),encoding="utf-8")
    print(target)


PAGE=r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>巡检复核 · 车辆编号和巡检轨迹</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f7;color:#132d3b;font:15px/1.6 system-ui,"Microsoft Yahei",sans-serif;font-variant-numeric:tabular-nums}main{margin:auto;max-width:1220px;padding:28px}h1,h2,p{margin:0}h1{font-size:26px}h2{font-size:19px}header,nav,.line{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}header{margin-bottom:20px}small,p{color:#516976}button,select{font:inherit;cursor:pointer;border:1px solid #c8d7dd;border-radius:9px;padding:7px 13px;background:white;color:inherit}button[aria-pressed=true]{border-color:#075b68;color:#fff;background:#075b68}button:hover{border-color:#087683}.cols{display:grid;grid-template-columns:1fr 1.22fr;gap:16px}.box{border:1px solid #dce4e6;border-radius:16px;background:white;padding:20px;min-width:0}#codes{font-size:22px;font-weight:700;letter-spacing:.02em;color:#087263;margin:6px 0 20px}.car{display:grid;grid-template-columns:3em 4em 1fr;gap:8px;width:100%;text-align:left;margin:7px 0;align-items:center;padding:11px 10px}.car i{font-style:normal;font-size:13px}.car small{color:inherit}.car[aria-pressed=false] i{color:#9c500c}.car[aria-pressed=false] i.ban{color:#b13d43}canvas{max-width:100%;height:auto;display:block;border-radius:10px;background:#e5edef}#picture{margin:12px auto}#meta{padding:3px 0 14px}#source{margin:15px 0 21px}#route{width:100%;margin-top:10px}input{accent-color:#087263;width:100%;margin:14px 0}#info{font-size:17px;font-weight:600}#status{color:#ab4600}.hint{margin-top:14px;font-size:13px}#strip{margin-bottom:12px}@media(max-width:780px){.cols{grid-template-columns:1fr}main{padding:14px}.box{padding:14px}}
</style><main>
<header><div><small>停车区违规检测　/　第二版</small><h1>车辆编号复核</h1></div><nav id="tabs"></nav></header>
<section class="cols"><article class="box"><small id="total"></small><div id="codes"></div>
<h2>静止车辆</h2><div id="list"></div><p class="hint">点击车辆核对原图。边界证据不足的车辆保留为待复查。</p></article>
<article class="box"><div class="line"><h2 id="title"></h2><nav id="angles"></nav></div>
<canvas id="picture" width="640" height="480"></canvas><p id="meta"></p><canvas id="detail" width="360" height="96"></canvas></article></section>
<p id="source">实录回放复用第二版逐帧跟踪和地面栅格，文字从原始图像重新识别。候选名单未发送，无法据此确定平台得分。</p>
<article class="box"><div class="line"><h2>遮挡与横穿来车 · 单轮巡检模拟</h2><nav id="anchors"></nav></div>
<p>浅灰色为实走全程，蓝色为已走路径。此处模拟贴纸的可读方向，独立于上方实录。</p>
<canvas id="route" width="1000" height="480"></canvas><input id="bar" type="range" min="0" value="0" aria-label="回放时间">
<div class="line"><span id="info"></span><b id="status"></b></div>
</article></main><script>
const d=/*DATA*/, el=k=>document.getElementById(k);
function btn(text,on,fn){let b=document.createElement("button");b.textContent=text;b.setAttribute("aria-pressed",on);b.onclick=fn;return b}
let seq=0;
function show(r=0,i=0,j=0){
 const run=d.runs[r],car=run.rows[i],id=++seq;
 el("tabs").replaceChildren(...d.runs.map((item,k)=>btn("12 月 23 日 "+item.name,k===r,()=>show(k))));
 el("codes").textContent=run.ids.join("　")||"当前无编号";
 el("total").textContent=run.count+" 组四路照片　·　"+run.ids.length+" 个违停候选号";
 el("list").replaceChildren(...run.rows.map((v,k)=>{const b=btn("",i===k,()=>show(r,k));b.className="car";
 for(const [key,t] of [["small",v.mark],["b",v.code||"未确认"],["i",v.reason]]){let a=document.createElement(key);a.textContent=t;if(v.state)a.className="ban";b.append(a)}return b}));
 el("title").textContent=(car.code||car.mark)+"  ·  "+car.xy.map(x=>x.toFixed(1)).join(", ")+" m";
 el("angles").replaceChildren(...car.views.map((v,k)=>btn("证据 "+(k+1),k===j,()=>show(r,i,k))));
 let main=el("picture").getContext("2d"),zoom=el("detail").getContext("2d");
 main.clearRect(0,0,640,480);zoom.clearRect(0,0,360,96);
 const v=car.views[j]; if(!v){el("meta").textContent="暂无完整读数";return}
 el("meta").textContent=v.time_s.toFixed(2)+" 秒　"+["前视","右视","左视","后视"][+v.camera]+"　"+(v.source==="door"?"车门":"车顶")+"　单次读数分数 "+v.score.toFixed(3);
 const img=new Image();img.onload=()=>{if(seq!==id)return;const [x,y,w,h]=v.box;
 main.drawImage(img,0,0);main.strokeStyle="#19fdb9";main.lineWidth=2;main.strokeRect(x-4,y-4,w+8,h+8);
 const s=Math.min(352/(w+8),88/(h+6));zoom.drawImage(img,x-4,y-3,w+8,h+6,180-(w+8)*s/2,48-(h+6)*s/2,(w+8)*s,(h+6)*s)};
 img.src=v.image;
}
const sim=d.simulation,fs=sim.path,slider=el("bar");slider.max=fs.length-1;
function jump(t){slider.value=fs.findIndex(f=>f.t>=t);draw()}
const found=fs.find(f=>f.direct.length)?.t??0, covered=fs.find(f=>f.coverage===1)?.t??fs.at(-1).t;
for(let [text,t] of [["首次读号",found],["完成覆盖",covered],["模拟提交",sim.summary.time_s]])el("anchors").append(btn(text,false,()=>jump(t)));
function draw(){
 let i=+slider.value,f=fs[i],g=el("route").getContext("2d");
 g.fillStyle="#eef4f6";g.fillRect(0,0,1000,480);g.font="bold 17px system-ui";
 const point=([x,y])=>[215+x*14,360-y*14];
 g.strokeStyle="#bacdd4";g.strokeRect(...point([6.5,24]),31*14,22*14);
 for(let k=1;k<fs.length;k++){g.beginPath();g.moveTo(...point(fs[k-1].xy));g.lineTo(...point(fs[k].xy));g.lineWidth=k<=i?5:3;g.strokeStyle=k>i?"#c2cdd1":"#3275bf";g.stroke()}
 for(let [x,y,name,col] of [[14,9,"B-03","#be4550"],[30,19,"B-05","#be4550"],[21,15,"路锥","#d97b15"],[20,-16+2.5*f.t,"来车","#586b77"]]){
   let [a,b]=point([x,y]);if(b<0||b>480)continue;g.fillStyle=col;g.fillRect(a-16,b-9,32,18);g.fillText(name,a+22,b+5)}
 g.beginPath();g.arc(...point(f.xy),10,0,2*Math.PI);g.fillStyle="#073b4c";g.fill();
 el("info").textContent=f.t.toFixed(2)+" 秒　车速 "+f.speed.toFixed(2)+" m/s　已确认 "+(f.direct.join("、")||"暂无");
 el("status").textContent=f.t>=sim.summary.time_s?"模拟提交 "+sim.summary.ids.join("、"):"巡检覆盖 "+(f.coverage*100).toFixed(0)+"%";
}
slider.oninput=draw;show(0,Math.min(1,d.runs[0].rows.length-1));jump(found);
</script></html>"""


if __name__=="__main__":
    main()
