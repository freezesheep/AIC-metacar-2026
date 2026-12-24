"""导航时保存俯视图。灰色历史点仅供复盘，不参与控制。"""

from navigation.map_builder import SiteMap
from platform_api import observation


class ObstacleView:
    def __init__(self, nav):
        self.canvas = SiteMap(nav.ext, [nav.start])
        self.path = self.previous = ""
        self.plan = 0
        self.past = {}
        self.next_t = 0.0
        self.visible_ids = set()

    def update(self, nav, msg, *, force=False):
        t = msg.scene_status.used_time
        tracks = nav.world.tracks
        ids = {o.id for o in tracks if o.confirmed}
        changed = self.plan != nav.active_plan
        # 车排边缘切换像素带会频繁增加新点，限制 SVG 刷新，避免阻塞控制。
        if not force and not changed and t < self.next_t and (
            ids == self.visible_ids or t < self.next_t - 0.55
        ):
            return
        self.next_t = t + 0.8
        self.visible_ids = ids
        if changed:
            self.previous, self.plan = self.path, nav.active_plan
            self.path = ""
            if nav.tracker is not None:
                frame = nav.course.site.frame
                rows = nav.tracker.points
                points = [self.canvas.xy(*frame.world(*p[:2])) for p in rows[::4]]
                points.append(self.canvas.xy(*frame.world(*rows[-1, :2])))
                self.path = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        overlay = [
            f'<polyline points="{self.previous}" stroke="#8495ac" stroke-dasharray="6 5" '
            'fill="none" stroke-width="2"/>',
            f'<polyline points="{self.path}" stroke="#0876ba" fill="none" stroke-width="3"/>',
        ]
        for key, (x, y) in self.past.items():
            if key not in ids:
                overlay.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="#94a3b8"/>')
        for o in tracks:
            x, y = self.canvas.xy(o.x, o.y)
            if o.confirmed:
                self.past[o.id] = x, y
            color = "#7041ba" if o.remembered else "#bc2a37" if o.confirmed else "#b07806"
            label = {"cone": "锥", "barrier": "栏", "parked_car": "车", "guardrail": "银栏",
                     "motorcycle": "摩托", "pedestrian": "行人"}.get(o.kind, "物")
            views = "、".join({0: "前", 1: "右", -1: "左"}.get(v, str(v)) for v in o.views)
            if o.remembered:
                label += "·记"
            if o.kind == "guardrail":
                dx, dy = o.half_edge
                a, b = self.canvas.xy(o.x - dx, o.y - dy)
                u, v = self.canvas.xy(o.x + dx, o.y + dy)
                overlay.append(f'<line x1="{a:.2f}" y1="{b:.2f}" x2="{u:.2f}" y2="{v:.2f}" '
                               f'stroke="{color}" stroke-width="3"/>')
            points = " ".join(
                "%.2f,%.2f" % self.canvas.xy(a, b) for a, b in o.shape.exterior.coords
            )
            overlay.append(
                f'<g fill="{color}"><title>#{o.id} {o.kind} ({o.x:.2f}, {o.y:.2f}) m '
                f'{views}视观测 {o.hits} 次，最后实测 {o.last_seen:.2f} s，估计误差 {o.sigma:.2f} m</title>'
                f'<polygon points="{points}" fill-opacity=".22" stroke="{color}" />'
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.8"/>'
                f'<text x="{x + 6:.2f}" y="{y + 17:.2f}" font-size="13" stroke="white" '
                f'stroke-width="3" paint-order="stroke">{label}{o.id} ({o.x:.1f}, {o.y:.1f})</text></g>'
            )
        overlay.append(
            '<rect x="20" y="610" width="1040" height="42" rx="6" fill="#153452"/>'
            f'<text x="38" y="636" font-size="15" fill="white">{t:.2f} s　路线 {self.plan}'
            '　蓝 当前路线　虚线 上次路线　红 已确认　紫 记忆　黄 待确认　灰 历史　阴影 占用范围　单位 m</text>'
        )
        svg = self.canvas.svg(observation(msg)).replace("</svg>", "".join(overlay) + "</svg>")
        folder = nav.log.folder
        temp = folder / "obstacle_map.tmp"
        temp.write_text(svg, encoding="utf-8")
        temp.replace(folder / "obstacle_map.svg")
        if changed and self.plan:
            (folder / f"map_{self.plan:02d}.svg").write_text(svg, encoding="utf-8")
