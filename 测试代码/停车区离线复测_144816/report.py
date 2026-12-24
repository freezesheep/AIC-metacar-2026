"""读取对照批次和复测结果，生成可离线打开的交互路线图。"""
import json
import hashlib
from pathlib import Path
import re
from statistics import mean
from plan_cases import HERE, read, region_shape

BEFORE=HERE.parent/"停车区离线检查_144816"

def data(name, folder=HERE):
    return json.loads((folder/(name+"_results.json")).read_text(encoding="utf8"))

baseline=data("plan",BEFORE)["cases"]
planned=data("plan")["cases"]
other=data("holdout")
closed=data("closed")+data("random")
oldclosed=data("closed",BEFORE)+data("random",BEFORE)
branches=data("branch")
opening=data("opening")
vision=data("vision")
oldvision=data("vision",BEFORE)
motion=data("motion")
regions=read("static.json")["vla_extension"]["regions"]
checks=(HERE/"unittest.txt").read_text(encoding="utf-8-sig")
count=re.search(r"Ran (\d+) tests",checks)[1]
assert checks.strip().endswith("OK")
sources=json.loads((HERE/"protected.json").read_text(encoding="utf-8-sig"))
for item in sources:
    f=Path(item["Path"])
    assert hashlib.sha256(f.read_bytes()).hexdigest().upper()==item["Hash"], f
for a,b in zip(data("recheck"),data("recheck",BEFORE),strict=True):
    assert all(a[k]==b[k] for k in ("raw_sha256","answer","located","confirmed","cars"))
for a,b in zip(baseline,planned,strict=True):
    assert all(a[k]==b[k] for k in ("cars","cones","name"))
for a,b in zip(closed,oldclosed,strict=True):
    assert all(a[k]==b[k] for k in ("vehicle_xy","cones","radius_m","cone_sensor"))
all_plans=[c["original"] for c in planned]+[c["result"] for c in other]
assert all(d["views_near"]==6 and d["min_sampled_body_gap_m"]>=.5 for d in all_plans)
assert all(d["completed"] and d["park_clear"] and d["margin_ok"] and d["sighted_cars"]==len(d["vehicle_xy"])
           for d in closed+branches+opening)
assert not any(h["kind"]=="parked" for h in motion["active"])
assert all(c["complete"] and c["body_clearance_m"]>=.5 for c in vision["closed_loop"].values())
assert all(c["confirmed"]==c["tests"] and not c["false_motion"] for c in vision["single"].values())
def region_polys(rs):
    return [list(region_shape(r).exterior.coords) for r in rs]
curves=[]
for group,rows in [("途中换线",branches[::-1]),("实拍首帧",opening[::-1]),("局部视野闭环",closed)]:
    for row in rows:
        switch=row['reroutes']
        info=f'行驶 {row["travel_m"]:.2f} m，最小车身净空 {row["min_gap"]:.3f} m。确认锥桶 {row["confirmed_cones"]}/{len(row["cones"])}，局部绕行 {row["detours"]} 次。'
        if switch:
            t=switch[0]
            info+=f'在 {t["at_m"]} m 选定分岔，{t["branch_m"]} m 换线，避开原路径 {t["blocked_m"]} m 的占用。'
        curves.append([group,row['case'],info,region_polys(row.get("regions",regions)),
                       row["vehicle_xy"],row["cones"],row["actual_path"],row["start_path"]])
for n,row in enumerate(planned+other):
    d=row.get("original") or row["result"]
    info=f'最小采样净空 {d["min_sampled_body_gap_m"]:.3f} m，{d["feasible"]} 条可行候选。选中路线 {d["length_m"]:.2f} m，15 m 内可见 {d["views_near"]}/6 辆。'
    title=row["name"]
    if n<len(planned):
        old=baseline[n]["original"]
        info+=f'旧版 {old["length_m"]:.2f} m，近景 {old["views_near"]}/6 辆。'
        group="已知布局"
    else:
        title="变换场地 "+str(title)
        group="独立复测"
    curves.append([group,title,info,region_polys(row.get("regions",regions)),
                  row["cars"],row["cones"],d["path_xy"],[]])
print(len(curves),count)
old,new=[mean(c["original"]["length_m"] for c in batch) for batch in [baseline,planned]]
html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>停车区巡检 · 离线复测</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f6f7;color:#163242;font:16px/1.7 "Microsoft YaHei",sans-serif}}
main{{max-width:1020px;margin:auto;padding:2.5rem 4%}}h1{{font-size:clamp(26px,4vw,38px);margin:.4rem 0}}h2{{font-size:21px;margin:1.7em 0 .5em}}
header{{border-top:4px solid #08726b;padding-top:1em}}b,summary{{color:#006963}}small{{color:#516977}}a{{color:#066c78}}
section,article{{border-radius:12px;background:white;padding:1.2rem;margin:1rem 0}}
select{{width:100%;padding:10px;color:#163242;background:#fff;border:1px solid #a1b6bb;border-radius:6px;font:inherit}}
svg{{display:block;width:100%;height:clamp(290px,51vh,530px);background:#f8fafb;margin:1rem 0}}
table{{border-collapse:collapse;width:100%;font-size:15px}}td,th{{padding:9px 7px;border-bottom:1px solid #dce7ea;text-align:left}}th{{background:#e7efef}}summary{{cursor:pointer}}
p{{margin:.6em 0}}li{{margin:.35em 0}}.row{{display:flex;gap:18px;flex-wrap:wrap;font-size:14px}}.row i{{display:inline-block;width:11px;height:11px;margin-right:5px;border-radius:50%}}
</style><main><header><small>停车区违规检测　/　12 月 22 日 14:48 记录　/　离线复测</small>
<h1>障碍识别与巡检路线</h1>
<p>50 组已知布局都找到了能在 15 m 内观察全部六车的路线。20 组局部视野闭环均完成并驻车。结果来自本机回放、几何检查与简化车辆模型，未接入平台或提交答案。</p></header>
<section><select aria-label="选择测试路线" id="choose"></select>
<svg id="map" role="img" aria-label="巡检路线与障碍位置，图上方为世界坐标正 Y"></svg>
<div class="row"><span><i style="background:#047e70"></i>选中或模拟行驶轨迹</span><span>┄ 开场路线</span><span><i style="background:#405976"></i>车辆中心</span><span><i style="background:#ea6c16"></i>锥桶</span><span>浅黄为禁停区</span></div>
<p id="detail"></p><small>起点为空心圆，终点为实心方块。车辆和锥桶以符号表示，净空用原始密集轨迹另算。已知布局只有规划轨迹。</small></section>
<h2>对照数据</h2>
<table><thead><tr><th>同一组测试</th><th>改前</th><th>改后</th></tr></thead><tbody>
<tr><td>已知布局中六车都有近景</td><td>12 / 18</td><td>18 / 18</td></tr>
<tr><td>开场路线均长</td><td>{old:.2f} m</td><td>{new:.2f} m，缩短 {(1-new/old)*100:.1f}%</td></tr>
<tr><td>实测坐标加三锥</td><td>232.12 m · 5 辆</td><td>193.32 m · 6 辆</td></tr>
<tr><td>密集停车加三锥</td><td>232.12 m · 2 辆</td><td>125.83 m · 6 辆</td></tr>
<tr><td>局部视野闭环均长</td><td>{mean(r['travel_m'] for r in oldclosed):.2f} m</td><td>{mean(r['travel_m'] for r in closed):.2f} m</td></tr>
<tr><td>合成相机单目标确认</td><td>52 / 54</td><td>54 / 54</td></tr>
<tr><td>20 m 静止银车误动</td><td>3 / 3</td><td>0 / 3</td></tr>
<tr><td>同轴前后锥桶</td><td>驶到 12.83 m 后等待</td><td>{vision['closed_loop']['staggered']['duration_s']:.2f} s 通过，净空 {vision['closed_loop']['staggered']['body_clearance_m']:.3f} m</td></tr>
<tr><td>车后有遮挡的路障</td><td>净空 0.475 m</td><td>净空 1.264 m</td></tr></tbody></table>
<h2>测试怎样进行</h2><article>
<p><b>全图已知</b>　18 组沿用上次布局，另有 32 组改变场地尺寸、朝向、位置，并加入 2～5 个随机锥桶。检查整车净空、曲率、路线步长、终点和相机观察窗。在通过检查的离散候选中比较代价，不能证明任意连续空间中的全局最优。开场规划用时 {min(d['elapsed_ms'] for d in all_plans):.0f}～{max(d['elapsed_ms'] for d in all_plans):.0f} ms，独立于行驶控制帧。</p>
<p><b>局部视野</b>　15 Hz、两帧执行延迟。20 组中车辆用受视距和遮挡限制的坐标，锥桶用坐标或合成相机。沿用原对照脚本的目标更新条件。最低净空 {min(r['min_gap'] for r in closed):.3f} m，最大加速度绝对值 {max(r['max_abs_accel'] for r in closed):.2f} m/s²。{sum(r['frames'] for r in closed):,} 次更新中 {sum(r['frames_over_budget'] for r in closed)} 次超过 66.7 ms，最高 {max(r['peak_ms'] for r in closed):.2f} ms。9 m 短视距场景只确认 2 个锥桶，第三个最近 {closed[5]['cone_center_dist_m'][2]:.2f} m。第 8 组随机布局有一次 1.27 秒短暂让行，随后恢复。</p>
<p><b>额外闭环</b>　两组以 21 m 为视距，按每 1.6 m 刷新导航，前方和侧方相机确认回程障碍后提前切换通道。另三组使用真实开场四张照片，后续按新位姿生成可见车辆和路障，均已驻车。原轨迹的动态车流无法用这些测试重现。</p>
<p><b>合成视觉</b>　8 次 45 m 闭环包含同一纵列布局的纹理复测。全部完成，最低净空 1.149 m。完全遮住的路障在视野打开后才会确认。近景观察窗表示几何上可拍，不能直接换算成编号读出率。</p></article>
<h2>原图与事件回放</h2><ul>
<li>按原采样顺序重建停车图，774 组照片中按间隔处理 {motion['checks']} 组。没有彩色停车目标被标成运动。第 445～458 帧的网格锥桶跨后方、右方镜头得到确认，早期零散候选未立即成轨，远距离落点仍有偏差。</li>
<li>斜向会车事件按保存的观测和两次风险输入复现，让行两次降至一次。按四个原换点时刻和重建末段复查，换点由四次降至一次。旧速度回显下第二次补油峰值由 0.008844 降至 0.006667，平台加速度要以新一轮实跑为准。</li>
<li>两轮共 5,944 张照片的离线编号复算前后一致。最新一轮仍为 B-02、B-03、B-04、B-05，其中 B-03 由排除法推得。核对 {len(sources)} 个文件的摘要一致。</li></ul>
<p><a href="unittest.txt">{count} 项回归记录</a>　<a href="plan_results.json">全图规划</a>　<a href="holdout_results.json">独立布局</a>　<a href="vision_results.json">视觉明细</a>　<a href="branch_results.json">途中换线</a>　<a href="motion_results.json">原图动态回放</a>　<a href="recheck_results.json">读号复算</a></p>
<small>原始数据目录为 runs/20261222_144816_716331。复测结果独立保存，没有写入原日志。</small></main>
"""
js="""<script>
const pick=document.getElementById('choose'), map=document.getElementById('map'), detail=document.getElementById('detail')
let group
data.forEach(([name,title],i)=>{
 if(!group||group.label!==name){group=document.createElement('optgroup');group.label=name;pick.append(group)}
 group.append(new Option(name+'　·　'+title,i))
})
function paint(){
 const [group,title,desc,areas,cars,cones,track,ref]=data[+pick.value]
 const xy=[...areas.flat(),...cars,...cones,...track,...ref]
 const X=xy.map(p=>p[0]),Y=xy.map(p=>p[1])
 const x=Math.min(...X)-3,y=Math.min(...Y)-3
 map.setAttribute('viewBox',[x,-Math.max(...Y)-3,Math.max(...X)-x+3,Math.max(...Y)-y+3].join(' '))
 const line=p=>p.map(([u,v])=>u+','+(-v)).join(' ')
 const circles=(p,r,c)=>p.map(([u,v])=>'<circle cx="'+u+'" cy="'+(-v)+'" r="'+r+'" fill="'+c+'" stroke="white" stroke-width=".18"/>').join('')
 const [a,b]=track[0],[z,w]=track.at(-1)
 map.innerHTML=areas.map((p,i)=>'<polygon points="'+line(p)+'" fill="'+(i?'#fff3c9':'#e1ebf1')+'" stroke="#c6ced4" stroke-width=".15"/>').join('')+
 (ref.length?'<polyline fill="none" stroke="#879ba6" stroke-width=".5" stroke-dasharray=".8 .7" points="'+line(ref)+'"/>':'')+
 '<polyline stroke="#047e70" fill="none" stroke-width=".48" points="'+line(track)+'"/>'+
 circles(cars,1.28,'#405976')+circles(cones,.75,'#ea6c16')+
 '<circle cx="'+a+'" cy="'+(-b)+'" r=".77" fill="white" stroke="#047e70" stroke-width=".4"/>'+
 '<rect x="'+(z-.83)+'" y="'+(-w-.83)+'" width="1.66" height="1.66" fill="#047e70"/>'
 detail.textContent=desc
}
pick.onchange=paint;paint()
</script></html>"""
(HERE/"离线复测报告.html").write_text(html+"<script>const data="+json.dumps(curves,ensure_ascii=False,allow_nan=False)+"</script>"+js,encoding="utf8")

