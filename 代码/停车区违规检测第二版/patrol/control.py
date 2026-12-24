"""时空轨迹到 MetaCar 指令。仅使用仿真时间，不访问平台。"""
import math

from .near_guard import NearGuard


DRIVE, PARKING = 1, 3
MAX_SPEED = 3.90             # m/s，局部规划和巡检区段可以进一步降速
LATERAL = 1.76               # m/s²，给 1.85 留出转向执行误差
WHEELBASE, WHEEL_ANGLE = 2.70, .68
HOLD = .020
MAX_THROTTLE = .0082         # 低速下驱动响应有明显死区和延迟
MAX_BRAKE = .060


def _clip(x, low, high):
    return max(low, min(high, x))


def _reference(plan, speed, predicted, age_s=0.):
    # 速度参考看未来约 0.6 s。规划末尾始终有制动后备段，不能用末速度控制。
    path = plan.get("path") or []
    if (plan.get("status") == "blocked" or len(path) < 2
            or not math.isfinite(age_s) or age_s < 0.):
        return None
    cap = float(plan.get("speed_limit_mps", MAX_SPEED))
    if not math.isfinite(cap):
        return None
    cap = _clip(cap, 0., MAX_SPEED)
    # search 把每段的曲率存在该段终点。相对于第一段终点推进 age_s，
    # 保留原有提前量。速度前视则相对于采样时刻推进。
    turn_t = age_s + float(path[1]["t_s"])
    speed_t = age_s + .6
    preview = curvature = next_speed = None
    t_prev = -1.
    v_prev = k_prev = 0.
    for i, p in enumerate(path):
        t, k, v = float(p["t_s"]), float(p["curvature"]), float(p["speed_mps"])
        if not (math.isfinite(t) and math.isfinite(k) and math.isfinite(v)
                and t > t_prev and t >= 0. and v >= 0.):
            return None
        if i and t > age_s + 1e-9 and next_speed is None:
            # 让行时，即使前视看到了等待结束后的加速，也不能提前启动。
            next_speed = v
        if t >= speed_t and preview is None:
            preview = v if age_s == 0. or i == 0 else v_prev+(v-v_prev)*(speed_t-t_prev)/(t-t_prev)
        if i and t >= turn_t and curvature is None:
            curvature = k if i == 1 else k_prev+(k-k_prev)*(turn_t-t_prev)/(t-t_prev)
        if t >= age_s and abs(k) > .001:
            # 弯前留出执行延迟，按可用减速度回推当前限速。
            cap = min(cap, math.sqrt(LATERAL/abs(k)) + 1.55*max(0., t-age_s-.40))
        t_prev, v_prev, k_prev = t, v, k
    if next_speed is None:
        return None
    target = min(cap, v_prev if preview is None else preview)
    if plan.get("status") == "hold" or next_speed < .04:
        target = 0.
    kmax = min(1/5.5, LATERAL/max(1., speed*speed, predicted*predicted))
    return target, _clip(k_prev if curvature is None else curvature, -kmax, kmax)


class Controller:
    """每个场景使用独立实例。parked 表示停车条件仍成立且已经收到 P 挡回显。"""

    def __init__(self):
        self.scene = self.time = self.last = None
        self.speed = self.filtered = self.k = 0.
        self.anchor = self.release = self.launch = None
        self.gear_request = False
        self.xy = None
        self.near_guard = NearGuard()

    def update(self, sample, plan, *, age_s=0., observation=None):
        """age_s 是当前遥测与规划源帧的仿真时间差。实时入口另行限制可复用时长。"""
        # 同步回放在这里检查，实时入口在跟踪新/旧计划之前检查同一保护。
        if observation is not None and self.near_guard.update(sample, observation):
            stopped = self.update(sample, dict(status="blocked", park_allowed=False, path=[]))
            return dict(stopped, phase="near_guard", **self.near_guard.diagnostics())
        scene = sample["scene_status"]
        car, pose = sample["main_vehicle"], sample["pose_gnss"]
        key = (scene.get("sub_scene_name"), car.get("id"))
        t = float(scene["used_time"])
        xy = (float(pose["pos_x"]), float(pose["pos_y"]))
        # 缺失底盘遥测的照片回放只能用于感知，不能据此认定已停稳。
        valid = "speed" in car
        speed = float(car.get("speed", 0.))
        brake_echo = float(car.get("brake", 0.))
        gear = car.get("gear")
        gear = getattr(gear, "value", gear)
        if not all(map(math.isfinite, (t, *xy, speed, brake_echo))):
            raise ValueError("时间、位置、车速和制动回显必须有限")
        if self.time is not None:
            dt = t-self.time
            if (key != self.scene or dt < 0. or dt > 1.65
                    or math.dist(self.xy, xy) > 1.+10.*dt):
                self.__init__()
            elif dt <= 1e-6:
                # 重复帧不积分、不推进换挡计时。若同帧撤销许可或发现无解，立即让制动接管。
                revoked = self.gear_request and not (plan.get("park_allowed") and plan.get("status") == "hold")
                blocked = not valid or _reference(plan, speed, speed, age_s) is None
                if not revoked and not (blocked and self.last["phase"] != "blocked"):
                    return self.last
                self.anchor = self.launch = self.release = None
                self.gear_request = False
                brake = MAX_BRAKE if speed > 1. else HOLD
                safe_gear = PARKING if blocked and gear == PARKING else DRIVE
                self.last = dict(self.last, command=dict(self.last["command"], gear=safe_gear,
                                 throttle=0., brake=brake), parked=False, phase="blocked",
                                 target_mps=0., target_accel_mps2=-2.95 if speed > 1. else 0.)
                return self.last
        dt = t-self.time if self.time is not None else .10
        # 记录带符号的原始差分。滤波仅供闭环使用，不裁掉真实的加速度峰值。
        accel = (speed-self.speed)/dt if valid and self.time is not None and self.speed is not None else None
        self.filtered += (1.-math.exp(-dt/.11))*((accel or 0.)-self.filtered)
        self.time, self.scene, self.xy, self.speed = t, key, xy, speed if valid else None
        predicted = max(0., speed+.20*_clip(self.filtered, -3., 3.))
        ref = _reference(plan, speed, predicted, age_s) if valid else None
        target, curvature = ref if ref is not None else (0., self.k)
        if abs(speed) < .10 and target == 0.:
            curvature = 0.
        step = .40*min(dt, .20)
        limit = LATERAL/max(1., speed*speed, predicted*predicted)
        self.k = _clip(_clip(curvature, self.k-step, self.k+step), -limit, limit)
        steering = -math.atan(WHEELBASE*self.k)/WHEEL_ANGLE

        def emit(phase, a=0., throttle=0., brake=0., park=False):
            self.gear_request = park
            if brake > 0. or gear != DRIVE or park:
                self.launch = self.release = None
            cmd = dict(gear=PARKING if park else DRIVE, throttle=throttle,
                       brake=brake, steering=steering)
            self.last = dict(command=cmd, phase=phase, target_mps=target, accel_mps2=accel,
                             target_accel_mps2=a, curvature=self.k, parked=bool(park and gear == PARKING))
            return self.last

        # 同时验证速度、位置稳定和新鲜的停车许可。让行期间保持 D 挡。
        if (ref is not None and target == 0. and plan.get("status") == "hold"
                and plan.get("park_allowed") and abs(speed) <= .05 and gear in (DRIVE, PARKING)):
            if self.anchor is None or math.dist(self.anchor[1], xy) > .015 or dt > .65:
                self.anchor = t, xy
            elif t-self.anchor[0] >= .20:
                return emit("parked" if gear == PARKING else "shift_p", brake=HOLD, park=True)
        else:
            self.anchor = None

        if gear == PARKING and target == 0.:
            # 正在复核或没有可执行的脱离路径时保留已有 P，不发布驻车完成信号。
            state = emit("blocked" if ref is None else "hold", brake=HOLD)
            state["command"]["gear"] = PARKING
            return state
        if not valid or gear != DRIVE or self.gear_request:
            return emit("shift_d" if valid else "missing_speed", brake=HOLD)
        if speed < -.12:
            return emit("rollback", a=1.0, brake=HOLD)
        if target == 0. and abs(speed) <= .10:
            return emit("blocked" if ref is None else "hold", brake=HOLD)

        # 制动由轨迹速度差驱动。无解优先停车，常规末段保持有效减速度直至静止。
        error = target-predicted
        # 贴近参考速度时降低增益，避免迟到的转向阻力与油门交替过补偿。
        rate = 1.45 if abs(error) < .50 else 2.15
        desired = _clip(rate*error, -2.25, 1.60)
        if target == 0.:
            desired = -_clip(speed/.32, .70, 2.95 if ref is None else 2.05)
        elif target < speed-.95:
            # 轨迹要求持续减速。提前建压，实测减速度达到目标后随反馈减小制动。
            desired = min(desired, -_clip(2.40+.65*(2.25+self.filtered), 1.95, 2.95))
        elif target < speed-.55:
            desired = min(desired, -1.95)
        if target == 0. or (desired < -.72 and speed > target+.05):
            brake = _clip((-desired-.22)/45., .006, MAX_BRAKE)
            if self.filtered < -3.0 or (accel or 0.) < -3.70:
                brake = 0.
            return emit("blocked" if ref is None else "brake", desired, brake=brake)

        if self.release is None:
            self.release = t
        if brake_echo > .005 or (speed < .12 and t-self.release < .16):
            return emit("release")
        if speed >= .12:
            self.launch = None
        if (accel or 0.) >= 3.35 or self.filtered >= 2.55 or desired < -.65:
            return emit("coast", min(0., desired))
        # 急弯滚阻增大，仅在已有转向回显时补偿，回正立即收掉额外油门。
        turn = min(steering**2, float(car.get("steering", 0.))**2)
        if speed < .12:
            if self.launch is None:
                self.launch = t
            # 静止时避免积分积累。长时间未动只小幅提高突破静摩擦的油门。
            pedal = (.0070 if t-self.launch < 1.6 else .0074) + .0016*turn
            return emit("launch", desired, throttle=min(MAX_THROTTLE, pedal))
        # 实录显示微油门死区及约 0.2 s 的踏板延迟。前馈为主，弱加速度反馈修正。
        feedback = _clip(.00012*(desired-self.filtered), -.0014, .00045)
        pedal = .00538+.0033*turn+.00110*desired+feedback
        ceiling = min(MAX_THROTTLE, (.0071 if speed < .70 else .0076) + .0020*turn)
        if speed > target+.35:
            return emit("coast", min(0., desired))
        return emit("track", desired, throttle=_clip(pedal, 0., ceiling))
