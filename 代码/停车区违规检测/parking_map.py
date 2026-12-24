"""俯视图统一用 SDK 世界坐标，X 向右、Y 向上，航向角顺时针。"""
import math
from html import escape

COLORS = [("#cdf3e5", "#0d896e"), ("#ffdfd6", "#cc5036"), ("#e7e1ff", "#7861b3")]


def valid_xy(obj):
    return all(isinstance(obj.get(k), (float, int)) and math.isfinite(obj[k])
               for k in ("pos_x", "pos_y"))


def drawable(obj):
    return valid_xy(obj) and all(isinstance(obj.get(k), (float, int)) and math.isfinite(obj[k])
                                 for k in ("length", "width", "ori_z")) and min(obj["length"], obj["width"]) > 0


class SiteMap:
    def __init__(self, regions, samples, result):
        self.regions = [r for r in regions if drawable(r)]
        self.route = result.get("route", [])
        self.markers = result.get("markers", [])
        self.cars = result.get("vehicles", [])
        self.slots = result.get("slots", [])
        self.history = [(s["pose_gnss"]["pos_x"], s["pose_gnss"]["pos_y"])
                        for s in samples if valid_xy(s["pose_gnss"])]
        points = list(self.history) + list(self.route)
        points.extend(m["center"] for m in self.markers)
        for sample in samples:
            pose, car = sample["pose_gnss"], sample["main_vehicle"]
            if drawable(dict(car, **pose)):
                radius = math.hypot(car["length"], car["width"]) / 2
                points.extend((pose["pos_x"] + a * radius, pose["pos_y"] + a * radius) for a in (-1, 1))
        for obj in self.regions:
            angle = math.radians(-obj["ori_z"])
            c, s = math.cos(angle), math.sin(angle)
            for a in (-obj["length"]/2, obj["length"]/2):
                for b in (-obj["width"]/2, obj["width"]/2):
                    points.append((obj["pos_x"]+a*c-b*s, obj["pos_y"]+a*s+b*c))
        for car in self.cars:
            points.extend(car["polygon"])
        xs, ys = zip(*(points or [(0, 0)]))
        self.ox, self.oy = (max(xs)+min(xs))/2, (max(ys)+min(ys))/2
        self.scale = min(940 / max(20, max(xs)-min(xs)), 600 / max(16, max(ys)-min(ys)))

    def xy(self, x, y):
        return 510 + (x-self.ox)*self.scale, 355 - (y-self.oy)*self.scale

    def coords(self, points):
        return " ".join("%.2f,%.2f" % self.xy(*p) for p in points)

    def rect(self, obj, fill, stroke, title, ego=False):
        x, y = self.xy(obj["pos_x"], obj["pos_y"])
        w, h = obj["length"]*self.scale, obj["width"]*self.scale
        arrow = f'<path d="M0 0 H{w/2+8} l-6 -5 m6 5 l-6 5" stroke="white" stroke-width="2.5" fill="none"/>' if ego else ''
        return (f'<g transform="translate({x:.2f} {y:.2f}) rotate({obj["ori_z"]:.2f})">'
                f'<title>{escape(title)}</title><rect x="{-w/2:.2f}" y="{-h/2:.2f}" width="{w:.2f}" height="{h:.2f}" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>{arrow}</g>')

    def base(self):
        step = next(n*10**k for k in range(-1, 10) for n in (1,2,5) if n*10**k*self.scale >= 55)
        parts = ['<rect width="1020" height="710" fill="#f6f9fc"/>']
        for v, mid, extent in [(0,self.ox,510), (1,self.oy,355)]:
            start = math.floor((mid-extent/self.scale)/step)
            for i in range(start, start+int(2*extent/self.scale/step)+2):
                p = self.xy(i*step,i*step)[v]
                d = f'M0 {p:.1f}H1020' if v else f'M{p:.1f} 0V710'
                parts.append(f'<path d="{d}" stroke="#e1e9f0"/>')
        for r in self.regions:
            title = f'{r["id"]} · {r["length"]:g} × {r["width"]:g} m · {r["ori_z"]:g}°'
            parts.append(self.rect(r, *COLORS[r["type"]], title))
        for r in self.slots:
            if drawable(r):
                parts.append(self.rect(r, "none", "#498479", "恢复车位"))
        for pts, color, extra in ((self.route, "#7053b8",'stroke-dasharray="8 5"'),
                                  (self.history, "#2563c2", "")):
            if len(pts) >= 2:
                parts.append(f'<polyline points="{self.coords(pts)}" fill="none" stroke="{color}" stroke-width="3" {extra}/>')
        if self.route:
            distance = 15
            for start, end in zip(self.route, self.route[1:]):
                distance += math.dist(start, end)
                if distance < 20:
                    continue
                distance = 0
                x, y = self.xy(*end)
                angle = math.degrees(math.atan2(start[1]-end[1], end[0]-start[0]))
                parts.append(f'<path transform="translate({x:.2f} {y:.2f}) rotate({angle:.2f})" '
                             'd="M9 0 L-8 -7 L-5 0 L-8 7Z" fill="#6746b3"/>')
            parts.append('<text x="14" y="695" font-size="16" fill="#435473">'
                         '紫色虚线 计划路线　蓝色实线 已走轨迹　实心点 近景目标　虚线圈 远景提示　T / F 为地图标记</text>')
        elif self.markers:
            parts.append('<text x="14" y="695" font-size="16" fill="#435473">'
                         '蓝线为实采轨迹，圆点为估计车心，问号表示编号待核。区域按车心归属。</text>')
        for m in self.markers:
            x, y = self.xy(*m["center"])
            if m.get("polygon"):
                color = {"violation":"#bd371d","normal":"#056e54"}.get(m["status"],"#ac6909")
                why = escape("、".join(m["reasons"]) or "正常")
                parts.append(f'<polygon points="{self.coords(m["polygon"])}" fill="{color}" fill-opacity=".6" '
                             f'stroke="{color}" stroke-width="1.5"><title>{why}</title></polygon>')
            code = m["sticker"] or m.get("candidate")
            label = escape(m.get("report_id", m["sticker"]) or (code+"?" if code else m["mark"]))
            tip = escape(f'{m["mark"]} · {m["zone"]} · {m["sightings"]} 次观测')
            paint = ('r="19" fill="#fbbf24" fill-opacity=".25" stroke="#985008" stroke-dasharray="5 3"'
                     if m["coarse"] else 'r="8" fill="#073b52" stroke="white"')
            parts.append(f'<g transform="translate({x:.1f} {y:.1f})"><title>{tip}</title>'
                         f'<circle {paint} stroke-width="2"/><text x="0" y="{-24 if m["coarse"] else -12}" '
                         f'text-anchor="middle" font-size="16" font-weight="bold" fill="#172a43" '
                         f'stroke="white" stroke-width="4" paint-order="stroke">{label}</text></g>')
        for car in self.cars:
            poly = car["polygon"]
            if not poly:
                continue
            color = {"violation":"#c8372d","normal":"#136a58"}.get(car["status"],"#ac6909")
            x, y = self.xy(*(sum(z)/len(z) for z in zip(*poly)))
            label = escape(str(car.get("sticker") or "?"))
            why = escape("、".join(car["reasons"]))
            parts.append(f'<g><title>{label} {why}</title><polygon points="{self.coords(poly)}" fill="{color}" fill-opacity=".85"/>'
                         f'<text x="{x}" y="{y+5}" text-anchor="middle" font-size="15" fill="#172a43" stroke="white" stroke-width="3" paint-order="stroke">{label}</text></g>')
        parts.append(f'<text x="14" y="24" fill="#53667b" font-size="16">↑ Y　→ X　每格 {step:g} m　绿色 停车区　红色 禁停区　紫色 功能区　蓝色 主车</text>')
        return ''.join(parts)

    def moving(self, sample):
        obj = dict(sample["main_vehicle"], **sample["pose_gnss"])
        return self.rect(obj, "#185fc5", "#153f89", "主车", True) if drawable(obj) else ''

    def svg(self, sample):
        return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 710">'
                + self.base() + self.moving(sample) + '</svg>')

