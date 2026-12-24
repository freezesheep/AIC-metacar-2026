"""独立四目感知融合入口，不依赖平台、旧版代码或模型训练环境。"""
import math

import cv2
import numpy as np

from .geometry import Camera, CENTER, SIZE, RESOLUTION, PIXEL_TO_EGO, rotation
from .tracking import Tracker


class Fusion:
    """一轮回放使用一个实例。grid 为车头朝上的 uint8 俯视栅格。"""

    def __init__(self):
        self.tracker = Tracker()
        self.grid = np.zeros((SIZE, SIZE), np.uint8)
        self._records = {}
        self._hashes = {}
        self._surfaces = {}
        self._time = None
        self._scene = None

    def update(self, sample, detections, surfaces=None):
        """返回可 JSON 序列化的跟踪摘要。大数组直接读取实例的 grid 属性。"""
        status = sample["scene_status"]
        now = float(status["used_time"])
        pose = sample["pose_gnss"]
        ego = np.array([pose["pos_x"], pose["pos_y"]], float)
        if not math.isfinite(now) or not np.isfinite(ego).all() or "ori_z" not in pose:
            raise ValueError("需要有效仿真时间、GNSS 平面坐标与航向")
        attitude = rotation(pose)
        scene = (status.get("sub_scene_name"), sample.get("main_vehicle", {}).get("id"))
        if self._time is not None and (scene != self._scene or now < self._time):
            self.__init__()
        if now == self._time:
            return self._records
        self._time, self._scene = now, scene

        local_to_world = np.eye(3)
        local_to_world[:2, :2] = rotation({"ori_z": pose["ori_z"]})[:2, :2]
        local_to_world[:2, 2] = ego
        pixel_to_world = local_to_world @ PIXEL_TO_EGO
        self._to_pixel = np.linalg.inv(pixel_to_world)
        self.grid.fill(0)
        images = {str(im["id"]): im for im in sample.get("images", [])}
        warnings, duplicate, carried, observations = [], [], [], []
        cams = sample.get("sensor", {}).get("ego_rgb_cams") or []
        if not cams:
            warnings.append("no_calibration")
        for info in cams:
            key = str(info.get("id"))
            image = images.get(key, {})
            digest = image.get("sha256")
            if digest and self._hashes.get(key) == digest:
                # 同一张照片不能伴随新 GNSS 位置重投影并增加确认次数。
                duplicate.append(key)
                if surfaces is not None and key in surfaces and key in self._surfaces:
                    capture, old_grid, old_uv = self._surfaces[key]
                    if now-capture <= .30:
                        # 只把上次已定位的地面换到当前车体坐标，不把旧像素视为新观测。
                        ground = cv2.warpPerspective(old_grid, old_uv @ pixel_to_world, (SIZE, SIZE),
                                                     flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
                        np.maximum(self.grid, ground, out=self.grid)
                        carried.append(key)
                continue
            self._hashes[key] = digest
            self._surfaces.pop(key, None)
            try:
                camera = Camera(info, ego, attitude, image)
            except (KeyError, TypeError, ValueError, OverflowError):
                warnings.append(f"camera_{key}_invalid_calibration")
                continue
            accepted = []
            for box in detections.get(key, ()):
                try:
                    obs = camera.project_box(box)
                except (KeyError, TypeError, ValueError, OverflowError):
                    warnings.append(f"camera_{key}_invalid_box")
                    continue
                accepted.append(box)
                if obs is not None:
                    observations.append(obs)
            if surfaces is not None and key in surfaces:
                try:
                    ground = camera.ground_grid(surfaces[key], accepted, pixel_to_world)
                    np.maximum(self.grid, ground, out=self.grid)
                    if digest:
                        self._surfaces[key] = (now, ground, self._to_pixel)
                except (ValueError, TypeError, cv2.error):
                    warnings.append(f"camera_{key}_invalid_surface")
        tracks = self.tracker.update(observations, now)
        self._occupancy(tracks, sample.get("main_vehicle", {}))
        self._records = dict(time_s=now, ego_xy_m=ego.tolist(), tracks=tracks,
                             grid=dict(shape=list(self.grid.shape), m_per_cell=RESOLUTION,
                                       ego_uv=[CENTER, CENTER], uv_to_world=pixel_to_world.tolist(),
                                       counts=np.bincount(self.grid.ravel(), minlength=7).tolist()),
                             duplicate_cameras=duplicate, carried_surface_cameras=carried,
                             warnings=warnings)
        return self._records

    def _pixel(self, xy):
        return tuple(np.rint(self._to_pixel[:2, :2] @ xy + self._to_pixel[:2, 2]).astype(int))

    def _occupancy(self, tracks, ego):
        # 先铺未知范围，再画稳定中心，避免后来的不确定区域抹去实体。
        length, width = float(ego.get("length", 4.8)), float(ego.get("width", 2.18))
        half = np.rint(np.array([width, length]) / (2 * RESOLUTION)).astype(int)
        cv2.rectangle(self.grid, tuple(CENTER-half), tuple(CENTER+half), 6, -1)
        for track in tracks:
            center = self._pixel(track["xy_m"])
            radius = {"vehicle": 2.66, "cone": .22, "barrier": track.get("occupancy_radius_m",.85)}[track["label"]]
            extent = min(10., radius + track["sigma_m"])
            cv2.circle(self.grid, center, math.ceil(extent/RESOLUTION), 5, -1)
        for track in tracks:
            if (not track["confirmed"] or track["missed_s"] > .4 or track["partial"]
                    or track["sigma_m"] > 1.):
                continue
            core = {"vehicle": 1.03, "cone": .21, "barrier": .28}[track["label"]]
            cv2.circle(self.grid, self._pixel(track["xy_m"]), round(core/RESOLUTION), 4, -1)

    def render(self):
        """600×600 BGR，轨迹点对应未来 0.5、1、2 秒，顶部指向主车前方。"""
        colors = np.array([[35, 25, 21], [94, 86, 76], [53, 201, 248], [235, 237, 240],
                           [58, 71, 241], [69, 84, 155], [189, 168, 41]], dtype=np.uint8)
        scale = 3
        img = cv2.resize(colors[self.grid], (SIZE*scale, SIZE*scale), interpolation=cv2.INTER_NEAREST)

        def point(xy):
            return tuple(np.asarray(self._pixel(xy))*scale + scale//2)

        for track in self._records.get("tracks", []):
            xy, moving = track["xy_m"], track["motion"] == "moving"
            color = (124, 255, 222) if moving else (248, 248, 248)
            p = point(xy)
            if moving:
                previous=p
                for index,future in enumerate(track["predictions"]):
                    tip=point(future["xy_m"])
                    if index==2:
                        cv2.arrowedLine(img,previous,tip,color,2,cv2.LINE_AA,tipLength=.22)
                    else:
                        cv2.line(img,previous,tip,color,2,cv2.LINE_AA)
                        cv2.circle(img,tip,3,(25,25,25),-1,cv2.LINE_AA)
                        cv2.circle(img,tip,2,color,-1,cv2.LINE_AA)
                    previous=tip
            text = str(track["id"]) if track["confirmed"] else f'{track["id"]}?'
            for thickness, ink in [(3, (15, 15, 15)), (1, color)]:
                cv2.putText(img, text, (p[0]+4, p[1]-6), cv2.FONT_HERSHEY_SIMPLEX,
                            .45, ink, thickness, cv2.LINE_AA)
        cv2.arrowedLine(img, (301, 309), (301, 284), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(img, (15, 582), (90, 582), (255, 255, 255), 2)
        cv2.putText(img, "5 m", (15, 574), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255))
        return img
