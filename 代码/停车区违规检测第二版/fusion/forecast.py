"""从近期独立完整观测估计平面速度、转率、纵向加速度。所有时间均使用仿真秒。"""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np

HORIZONS = (.5, 1., 2.)
LOOKBACK = 2.35
MAX_SPEED = 6.0


def ramp(x, start, end):
    return min(1., max(0., (x-start)/(end-start)))


def clip_speed(vector):
    return vector * min(1., MAX_SPEED/max(.001, math.hypot(*vector)))


@dataclass
class Kinematics:
    velocity: np.ndarray
    sigma_v: float
    acceleration: float = 0.
    yaw_rate: float = 0.
    residual: float = 0.
    parked: bool = False
    turn_hold: float = .65

    def advance(self, dt):
        """中点积分。长时预测逐渐减弱操纵输入，制动到零后不反向。"""
        speed = math.hypot(*self.velocity)
        if speed < 1e-4 or dt <= 0:
            return np.zeros(2), self.velocity.copy()
        if abs(self.acceleration) + abs(self.yaw_rate) < 1e-5:
            return dt*self.velocity, self.velocity.copy()
        angle = math.atan2(self.velocity[1], self.velocity[0])
        dx = dy = t = 0.
        while t < dt - 1e-8 and speed > 1e-4:
            step = min(.15, dt-t)
            mid = t + step*.5
            decay = math.exp(-max(0., mid-.65)/1.3)
            # 油门常在达到巡航速度时收回。制动按渐停，正加速采用较短延续期。
            drive = decay if self.acceleration <= 0 else math.exp(-mid/.85)
            speed1 = max(0., min(MAX_SPEED, speed+step*self.acceleration*drive))
            distance = (speed+speed1)*.5*step
            turn = self.yaw_rate*step*math.exp(-max(0.,mid-self.turn_hold)/1.3)
            dx += distance*math.cos(angle+turn*.5)
            dy += distance*math.sin(angle+turn*.5)
            angle += turn
            speed = speed1
            t += step
        return np.array([dx, dy]), np.array([speed*math.cos(angle),speed*math.sin(angle)])


class MotionHistory:
    """历史只存含地面接触点的测量。缺帧、预测值和裁切框都不能用来拟合新运动。"""

    def __init__(self):
        self.samples = deque(maxlen=32)
        self.estimate = None
        self.turn_rate = 0.

    def append(self, now, obs, kalman_v, sigma_v):
        if self.samples and self.samples[-1][0] >= now:
            return
        interval = now-self.samples[-1][0] if self.samples else 0.
        if self.samples and interval > .8:
            # 长遮挡后不沿用遮挡前的加速度或转向趋势。
            gap = now-self.samples[-1][0]
            prev = self.samples[-1]
            # 用遮挡前的速度独立验证重现位置，新框不能参与对自身的预测。
            shift = np.asarray(obs.xy)-prev[1:3]-gap*self.estimate.velocity
            if math.hypot(*shift) > min(2.1, max(.75, 3.*math.hypot(obs.sigma, prev[3]))):
                self.samples.clear()
            self.turn_rate = 0.
        while self.samples and now - self.samples[0][0] > LOOKBACK:
            self.samples.popleft()
        # 高频相机只替换过密的末点。始终保留最新观测及足够长的时间跨度，
        # 否则在 60 Hz 时 32 帧不足以分辨静止、直行和持续转向。
        if len(self.samples)>=2 and self.samples[-1][0]-self.samples[-2][0] < LOOKBACK/32:
            self.samples.pop()
        self.samples.append((now, *obs.xy, obs.sigma, obs.confidence))
        self.estimate = Kinematics(kalman_v.copy(), sigma_v)
        if len(self.samples)<4 or now-self.samples[0][0] < .48:
            return
        t,x,y,sigma,score = np.asarray(self.samples).T
        t = t - now
        point = np.column_stack((x,y))
        # 距离较远时地面投影纵深抖动大，在位置不确定度和检测置信度上同时降权。
        w = np.exp(.40*t) * np.clip(score,.15,1.) / (.10**2 + sigma**2)
        w /= w.sum()
        tc = t - w@t
        var = max(1e-6, (w*tc)@tc)
        slope = (w*tc)@point / var
        err = point-w@point-tc[:,None]*slope
        norms = np.hypot(err[:,0],err[:,1])
        # 限制孤立的大偏差。使用宽门限，持续转弯时允许两端有一致弯曲。
        scale = max(.09, float(np.median(norms)))
        w *= np.minimum(1., (1.8*scale+.2*sigma)/np.maximum(.001,norms))**2
        w /= w.sum()
        center = w@t
        tc = t-center
        var = max(1e-6, (w*tc)@tc)
        slope = (w*tc)@point / var
        err = point-w@point-tc[:,None]*slope
        n_eff = 1./(w@w)
        # 将二次项正交化，便于比较匀速与有加速度两种拟合。
        q = .5*(tc**2-var)
        cross = (w*tc)@q / var
        q -= cross*tc
        qq = max(1e-8, (w*q)@q)
        accel = (w*q)@err / qq
        bend = math.hypot(*accel)*math.sqrt(qq)
        residual = err-q[:,None]*accel
        noise = math.sqrt((w*residual[:,0])@residual[:,0]+(w*residual[:,1])@residual[:,1])
        baseline = max(.06, .61*(w@sigma), noise)
        sig_fit = baseline / math.sqrt(max(.04,n_eff*var))
        linear_speed = math.hypot(*slope)
        # 加速度必须在超过一秒的多次测量中有一致证据，不能由最后两帧相减决定。
        strength = (ramp(-t[0],.90,1.65)*ramp(n_eff,4.,6.5)
                    *ramp(bend/baseline,.45,1.40)
                    *(1.-ramp(math.hypot(*accel),3.5,6.)))
        # 远处框底只变一像素就可能产生米级假加速度。按平均投影不确定度收缩操纵量。
        geometry_quality = 1.-ramp(float(w@sigma),.25,.72)
        strength *= geometry_quality
        dt = -center-cross
        trend = slope+strength*accel*dt
        speed = max(.40,linear_speed)
        along = (slope@accel)/speed
        turn = (slope[0]*accel[1]-slope[1]*accel[0])/speed**2
        # 远距框底的纵深误差很大，侧向却可能稳定。单独比较弧高与法向
        # 残差，以免纵深误差压掉了真实的转向，或把一次框底跳变当转弯。
        rate = 0.
        hold = .65
        if linear_speed > .9 and n_eff > 3.8:
            lateral = (slope[0]*residual[:,1]-slope[1]*residual[:,0])/linear_speed
            jitter = max(.07, .13*(w@sigma), math.sqrt((w*lateral)@lateral))
            signal = abs(turn)*linear_speed*math.sqrt(qq*max(1.,n_eff-3.))/jitter
            cutoff = 1.3 + .65*geometry_quality
            evidence = (ramp(-t[0],1.,1.8)*ramp(n_eff,3.8,5.5)
                        *ramp(linear_speed, .9, 1.8)*ramp(signal, cutoff, 3.4)
                        *(1.-ramp(abs(turn),.90,1.4)))
            lateral_share = min(1., abs(turn)*linear_speed/max(.05, abs(along)))
            rate = min(.85,max(-.85,turn)) * max(lateral_share*strength,evidence)
            if rate*self.turn_rate > 0:
                # 多次同向弯曲才延长转向趋势，方向反转立即回到短时模型。
                hold += .65*evidence*ramp(abs(self.turn_rate),.10,.35)
        mix = 1.-math.exp(-interval/.18)
        self.turn_rate += mix*(rate-self.turn_rate)
        rate = self.turn_rate if linear_speed>.9 else 0.
        # 用弧上的切向量替代二次曲线末端导数，避免向心加速度导致虚假提速。
        if abs(rate) > .035:
            angle = rate*dt
            u,v = slope/linear_speed
            direction = np.array([u*math.cos(angle)-v*math.sin(angle),
                                  v*math.cos(angle)+u*math.sin(angle)])
            trend = direction*(linear_speed*(1.+.3*var*rate**2)+along*strength*dt)
        # 近期移动幅度和回归速度同时很小时抑制车身框抖动。足够明确的低速移动仍保留。
        recent = t >= -1.
        stationary = (recent.sum()>=3 and t[recent][0]<=-.65 and linear_speed<.34
                      and math.hypot(*(point[-1]-point[recent][0]))<.40
                      and math.hypot(*kalman_v)<.65)
        if stationary:
            self.turn_rate = 0.
            self.estimate = Kinematics(np.zeros(2), sig_fit, residual=noise, parked=True)
            return
        # 只在速度趋势可辨时提高长窗口权重，启停阶段仍需保留滤波器对最近观测的响应。
        blend = (.35+.4*ramp(-t[0],.7,1.8)) / (1.+(.9*sig_fit)**2)
        blend *= .35+.65*geometry_quality
        blend = max(blend, .90*strength)
        if abs(rate)>.035:
            blend=max(blend,.85*ramp(abs(rate),.02,.26))
        # 新起步或反向行驶时，长窗口中的静止或反向点使平均速度滞后。
        # 要求最近位移大于量测噪声且与卡尔曼速度同向，才提高近期速度权重。
        delta = point[-1]-point[recent][0]
        local_dt = float(-t[recent][0])
        if (local_dt>=.55 and delta@kalman_v>0 and math.hypot(*delta)>max(.30, 2.5*sigma[-1])
                and (math.hypot(*kalman_v)>1.34*linear_speed or slope@kalman_v<0)):
            blend = min(.28,blend)
            trend = delta/local_dt
            if strength>.45 and accel@kalman_v>0 and geometry_quality>.5:
                # 起步后，长窗口平均速度仍偏小。用近期速度和加速度估计末端速度。
                trend = trend + accel*(local_dt*.48)
                blend = .65
            else:
                strength *= .4
        velocity = clip_speed((1.-blend)*kalman_v + blend*trend)
        sigma_v = math.hypot((1-blend)*sigma_v, blend*sig_fit*(1+strength))
        if linear_speed < .40 or np.dot(slope,velocity) < 0:
            strength = 0.
        elif along>.15 and strength>.25:
            # 若近期速度已不再上升，逐步退出长窗口中的旧加速趋势。
            expected = linear_speed+along*max(0.,dt-.32)
            overshoot = expected-math.hypot(*kalman_v)
            shrink = ramp(overshoot, .05, .4)
            strength *= 1.-shrink
            velocity += .7*shrink*(kalman_v-velocity)
        # 平面斜率的法向分量负责转弯，切向分量负责加减速。
        along = min(1.6,max(-3.,along))*strength
        self.estimate = Kinematics(velocity, max(.10,sigma_v), float(along), float(rate), noise,
                                   turn_hold=float(hold))

    def forecast(self, now, xy, sigma, motion, partial):
        if self.estimate is None:
            age = None
            velocity = np.zeros(2)
            estimate = Kinematics(velocity, 2.)
        else:
            estimate = self.estimate
            age = now - self.samples[-1][0]
        if age is None or age > .80:
            motion = "unknown"
        moving = motion == "moving"
        offset, velocity = estimate.advance(age or 0.) if moving else (np.zeros(2), np.zeros(2))
        # 观测时间和输出时间之间的位移已含在滤波状态，不重复叠加。
        uncertainty_v = estimate.sigma_v
        if age is not None:
            uncertainty_v = math.hypot(uncertainty_v, age*1.3)
        if motion == "unknown":
            uncertainty_v = max(1.5, uncertainty_v)
        if partial:
            uncertainty_v = max(1., uncertainty_v)
        acceleration = estimate.acceleration if moving else 0.
        yaw = estimate.yaw_rate if moving else 0.
        future = []
        for dt in HORIZONS:
            displacement = estimate.advance(dt + age)[0]-offset if moving else np.zeros(2)
            spread = math.hypot(sigma, estimate.residual, uncertainty_v*dt, .75*dt**2)
            future.append(dict(dt_s=dt, xy_m=(xy+displacement).round(3).tolist(),
                               sigma_m=round(spread,3)))
        model = ("stationary" if motion=="stationary" else "unknown" if not moving else
                 "turn" if abs(yaw)>.05 else "speed_change" if abs(acceleration)>.10 else "linear")
        return dict(motion=motion, vxy_mps=velocity.round(3).tolist(), predictions=future,
                    last_full_age_s=round(age,3) if age is not None else None,
                    prediction_model=model, yaw_rate_rad_s=round(yaw,4), acceleration_mps2=round(acceleration,3),
                    velocity_sigma_mps=round(float(uncertainty_v),3))
