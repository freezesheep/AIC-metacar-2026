"""离线可视化报告。先运行同目录测试脚本。"""
import json
import csv
from pathlib import Path
from unittest.mock import patch
from plan_cases import evaluate, read, coverage, HERE, RUN

def result(name):
    return json.loads((HERE/(name+"_results.json")).read_text(encoding="utf8"))

plan = result("plan")["cases"]
closed = result("closed") + result("random")
vision = result("vision")
rechecks = result("recheck")
cones = result("cone")
case = plan[3]
sample = read("samples/00000.json")
areas = read("static.json")["vla_extension"]["regions"]
routes = []
fn = coverage.plan_inspection

def capture(*args, **kw):
    pts, meta = fn(*args, **kw)
    routes.append([xy[:2] for xy in pts[::3]]+[pts[-1][:2]])
    return pts, meta

for variant in ("original","alternative"):
    with patch.object(coverage,"plan_inspection",capture):
        measured = evaluate(areas,sample,list(map(tuple,case["cars"])),case["cones"],
                            alternative=variant=="alternative")
    assert measured["length_m"] == case[variant]["length_m"]

def svg(cars, cones, points, initial=(), stops=()):
    def xy(p):
        return f'{80+7.65*p[0]:.1f},{416-7.65*p[1]:.1f}'
    def mark(p, r, color, stroke="white"):
        x,y=xy(p).split(',')
        return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" stroke="{stroke}" stroke-width="1.5"/>'
    def line(path, color, width, dash=""):
        return f'<polyline points="{" ".join(map(xy,path))}" stroke="{color}" fill="none" stroke-width="{width}" stroke-dasharray="{dash or "none"}" stroke-linejoin="round" stroke-linecap="round"/>'
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 520" role="img" aria-label="巡检轨迹和障碍物平面图">']
    for r in areas:
        x,y=xy([r["pos_x"]-r["length"]/2,r["pos_y"]+r["width"]/2]).split(',')
        fill="#fff3cc" if r["type"] else "#e0e9f7"
        out.append(f'<rect x="{x}" y="{y}" width="{7.65*r["length"]}" height="{7.65*r["width"]}" fill="{fill}"/>')
    for k in range(-10,61,10):
        x,y=xy([k,k]).split(',')
        out.append(f'<path d="M{x} 0V520 M0 {y}H600" stroke="#738699" opacity=".17"/>')
    out.append('<path d="M24 491H100.5" stroke="#415774" stroke-width="3"/><text x="26" y="480" fill="#415774" font-size="14">10 m</text>')
    if initial:
        out.append(line(initial,"#8594aa",2.6,"6 6"))
    out.append(line(points,"#007b79",3.7))
    for p in cars:
        out.append(mark(p,7.2,"#23375d"))
    for p in cones:
        out.append(mark(p,6.2,"#e95722"))
    for p in stops:
        out.append(mark(p,5,"none","#bc3381"))
    out.extend([mark(points[0],6.4,"#fff","#007b79"),mark(points[-1],6.3,"#007b79"),"</svg>"])
    return ''.join(out)

def card(title,desc,chart):
    return f'<article><b>{title}</b><p>{desc}</p>{chart}</article>'

def table(headers,rows):
    head = ''.join(f'<th>{h}</th>' for h in headers.split())
    body = ''.join('<tr>'+''.join(f'<td>{v}</td>' for v in r)+'</tr>' for r in rows)
    return f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'

blocks = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>停车区巡检 | 12 月 22 日实跑与离线测试</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6fa;color:#162f45;font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1120px;padding:32px 20px 60px;margin:auto}header,article,section{padding:22px;background:white;border:1px solid #dee6ee;border-radius:12px;margin:0 0 18px}
header{background:#102c40;color:white;padding:30px}header small{color:#8ce4d0}h1,h2,h3{line-height:1.38;margin:8px 0 12px}h1{font-size:clamp(25px,4vw,36px)}h2{font-size:22px}h3{font-size:18px}
p{margin:8px 0}b,summary{color:#056763}small,.key{color:#546777;font-size:14px}svg{width:100%;display:block}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.grid article{min-width:0;margin-bottom:8px}article p{font-size:14px}
.table{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px}
td,th{padding:8px 10px;border-bottom:1px solid #e5eaf1;white-space:nowrap;text-align:left;font-variant-numeric:tabular-nums}th{background:#eff4f8}
details{margin-top:16px}select{padding:9px;border:1px solid #b3c8ce;border-radius:6px;background:white;font-size:15px;color:#16394a}summary,select{cursor:pointer}
a{color:#007974}.map{max-width:700px;margin:auto}.map article{padding:12px;border:0;margin:0}
@media(max-width:720px){main{padding:12px}.grid{grid-template-columns:1fr}section,article{padding:14px}}
</style><main>
<header><small>AiC　/　停车区违规检测　/　2026-12-22 14:48:16</small>
<h1>车能绕过去，路线还可以更短</h1>
<p>同一组车位和三个路障，增加一种蛇形间距后，可行路线缩短 38.80 米，还能为全部六辆车提供近景。相机里前后重叠的锥桶仍可能让主车停住。</p></header>
<section><h2>本轮实跑</h2><p>118.522 秒发送 B-02、B-03、B-04、B-05。预读与终读一致。T03 车门候选只有 6 像素高，本轮没有安排补拍，B-03 由排除法补齐。T04 临近车位线，仍待复核。记录中 17 次写盘忙，保存了 3,096 张图，坏图为 0。</p>
<div class="grid">''']
events = read("route.json")["traffic"]
positions = [[float(r["x_m"]),float(r["y_m"])] for r in csv.DictReader((RUN/"controls.csv").open(encoding="utf-8-sig"))]
blocks.append(card("实测路径和停车点","粉色圆圈标出四次重新选择的停车点。",
           svg(case["cars"],[],positions[::3]+positions[-1:],stops=[e["finish_xy"] for e in events if "finish_xy" in e])))
blocks.append('''<article><b>仍需关注的时刻</b>
<p>32.457～34.641 秒　同一辆迎面银车两次让行，中间恢复 0.267 秒，站距未变。</p>
<p>44.512～44.681 秒　远处彩车被估出移动速度。原图回放可复现这一误判，本次未直接刹停。</p>
<p>48.546～54.875 秒　横穿车只经历一次连续让行。起步后 56.719 秒加速度达到 +4.92 m/s²，接近项目 5 m/s² 保护参考值。</p>
<p>107.927～109.878 秒　同一后车触发四次换点，前三次没有记录明确的窗内冲突时刻。建议远期预测连续确认，近程危险即时处理。</p>
<p>118.222 秒　P 挡回显时距选定终点 0.21 米，整车距禁停区约 5.54 米。收尾请求使完成标志为假。挂挡后只有一条位置记录。</p></article></div>
<h3>从原图独立复算</h3>''')
blocks.append(table("原图批次 图像数 定位数 直接定号数 判违数 离线拟报",[[r["run"][:15],r["photos"],r["located"],r["confirmed"],r["violations"],"、".join(r["answer"] or [])] for r in rechecks]))
blocks.append('<p>本轮预读、终读和离线复算三者一致。12 月 20 日旧记录实际只发送了 B-01、B-06。用当前版本复算时，B-06 直接识别，另三个违规编号由排除法补齐。这次复算未上报。</p>')
blocks.append('''<small>12 月 20 日为另一种布局的历史比赛，拍摄路线也不同。复算不能补出没有拍到的视角，发送记录不代表平台评分。</small></section>
<section><h2>同一场地的两种选路</h2>
<p class="key">深蓝点为静止车，橙点为锥桶，浅黄为禁停区，浅蓝为停车排。青色实线为路线，空心点为起点。标记大小仅用于辨认。</p><div class="grid">''')
for k, title, pts in zip(("original","alternative"),("原候选集合","仅测试时替换横向间距"),routes):
    a=case[k]
    blocks.append(card(title,f'{a["length_m"]} m　·　近景 {a["views_near"]}/6　·　最小净空 {a["min_sampled_body_gap_m"]} m',svg(case["cars"],case["cones"],pts)))
blocks.append('''</div><p>全图已知，车辆按半径 2.55 米占用，三只锥桶半径 0.35 米。沿用原曲率、整车净空、终点检查以及代价计算。近景指原视角选择器能安排相机距目标不超过 15 米、视线未受遮挡的观察窗。该指标不保证能读出编号。</p>
<p>18 组开场路线都通过了几何检查，其中 12 组安排了六车近景。真实位置加三锥时，原方案漏掉近景的恰好是 T03。搜索其他间距后，按原有算法算出的代价从 299.032 降到了 117.197。这可以证明本次原方案仍有改进空间。</p>
<details><summary>查看 18 组已知地图的开场结果</summary>''')
blocks.append(table("布局 类型 路长/m 近景车数 最小净空/m 规划/ms",[[r["name"],"外圈" if r["original"]["kind"]=="perimeter" else "蛇形",*[r["original"][k] for k in ("length_m","views_near","min_sampled_body_gap_m","elapsed_ms")]] for r in plan]))
blocks.append('''</details></section><section><h2>行驶中逐步发现目标</h2>
<p>灰色虚线为开场计划，青色实线为离线控制模型走出的路径。选取一个布局查看绕行。</p><select id="layout" aria-label="切换测试布局">''')
blocks.extend(f'<option value="{i}">{r["case"]}</option>' for i,r in enumerate(closed))
blocks.append('</select><div class="map">')
for i,r in enumerate(closed):
    blocks.append('<div class="plot"'+(" hidden" if i else "")+'>'+card(r["case"],f'行驶 {r["travel_m"]} m　·　绕行 {r["detours"]} 次　·　最近 {r["min_gap"]} m　·　{r["result"]}',svg(r["vehicle_xy"],r["cones"],r["actual_path"]+[r["end_xy"]],r["start_path"]))+'</div>')
blocks.append(f'<p>完成并确认驻车 {sum(r["completed"] and r["park_clear"] for r in closed)}/{len(closed)} 组。最小采样净空 {min(r["min_gap"] for r in closed)} 米。共 {sum(r["frames"] for r in closed):,} 帧，{sum(r["frames_over_budget"] for r in closed)} 帧超过 66.7 毫秒，峰值 {max(r["peak_ms"] for r in closed)} 毫秒。短视距组只确认两个锥桶，第三个未进入有效视野。</p>')
blocks.append('''</div><script>document.getElementById("layout").onchange=function(){document.querySelectorAll(".plot").forEach((p,i)=>{p.hidden=i!==this.selectedIndex})}</script>
<p>15 Hz，转向与踏板延迟两帧。六车坐标进入视距后按遮挡发布，常规视距 17 米，短视距 9 米。两组标为相机的测试由四路合成图检测锥桶。车身按 4.6 × 1.85 米估计。这里没有模拟移动交通和 OCR。控制耗时排除合成图绘制、写盘与 OCR。</p>
<details><summary>查看 20 组闭环结果</summary>''')
blocks.append(table("布局 结束状态 可见车数 确认锥数 近距/m 耗时/s 控制P95/ms 控制峰值/ms 超66.7ms帧数",
    [[r["case"],r["result"],r["sighted_cars"],str(r["confirmed_cones"])+"/"+str(len(r["cones"])),r["min_gap"],r["at_s"],r["p95_ms"],r["peak_ms"],r["frames_over_budget"]] for r in closed]))
blocks.append('''</details></section><section><h2>图像检测为何影响绕行</h2>
<p>54 种单目标前视布局都有检出，52 种在 9 帧内得到跟踪确认。20 米处静止银车三个横向位置都曾被误判为移动。正中远锥和路栏在纯色背景下未得到稳定确认，加入路面纹理后可确认。</p>
<p>45 米直路实验中，两个锥桶分别位于 (17, 0) 和 (29, 0)，另一个位于 (24, −3)。前后锥的投影容易被竖向闭运算合并。保持几何布局不变，仅在测试进程调整连接像素范围，观察主车何时确认近锥。</p>''')
blocks.append(table("竖向核高/像素 确认近锥时主车x/m 结束时主车x/m 结果 最小净空/m",
    [[h,r["ego_x_first_confirmed_m"]["0"],r["actual_end_x"],"完成" if r["complete"] else "50 秒仍让行",r["body_clearance_m"]] for h,r in cones.items()]))
blocks.append('''<p>原设置为 11 像素。较小值在这组图像上有效，其他反光带宽度仍需验证。另一组红车挡住路障的测试完成绕行，但对红车的最小净空只有 0.475 米，低于配置的 0.50 米。</p>
<details><summary>查看前视直路场景</summary>''')
names=["前后对齐三锥","远锥侧移 1.5 米","并排三锥","两道路栏","红车和锥桶","蓝车和锥桶镜像","红车遮住锥桶和路栏","前后对齐三锥加纹理"]
blocks.append(table("布局 完成 用时/s 最小净空/m 峰值/ms",[[label,"是" if r["complete"] else "否",r["duration_s"],r["body_clearance_m"],r["update_max_ms"]] for label,r in zip(names,vision["closed_loop"].values())]))
blocks.append('</details></section><section><h2>复现与原始数据</h2><p>在 AiC 项目的虚拟环境中，依次运行同目录下的 plan_cases.py、closed_loop.py、random_sweep.py、vision_cases.py、cone_check.py、recheck.py 和 report.py。测试只读取历史文件，不连接平台。随机种子为 20261222。</p>')
blocks.append('　'.join(f'<a href="{name}_results.json">{title}</a>' for name,title in zip(("plan","closed","random","vision","cone","recheck"),("开场规划","闭环控制","随机布局","相机检测","重叠锥桶","原图复算"))))
blocks.append('</section></main></html>')
(HERE/'离线测试报告.html').write_text(''.join(blocks),encoding='utf8')

