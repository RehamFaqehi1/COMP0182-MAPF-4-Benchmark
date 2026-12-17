"""One opt-in, zero-translation look at the surveyed sign wall.

An unlabelled line of sight is a suggestion, never evidence for a pose.
Only a positive sighting in two new stationary fits may end the search.
"""
import math
import time

import numpy as np

from field_map import footprint_halves
from field_review import chassis_side
from global_localisation import AMBIGUOUS, delta
from scan_fit import project
from sign_wall import WALL_NORMAL, WALL_PLANE, WALL_YAW, exclude_backwards, team_grid

# Tangential projections of the three measured B sight lines, rounded.
# Only used for aiming. No ID, label, answer or start pose is associated.
SLOTS = (-1.20, -.65, .03)
TANGENT = np.array([WALL_NORMAL[1], -WALL_NORMAL[0]])
MAX_TURN = math.radians(100)
RATE = .32
# Enclose the configured padded square plus a separate 2 cm drift allowance.
PADDED_HALF = footprint_halves()[1]
DISC = math.hypot(PADDED_HALF, PADDED_HALF) + .02
NS = 1_000_000_000


def disc_clearance(atlas, centre):
    """Distance to walls or unknown within the padded rotation disc, capped at DISC+1 mm."""
    p = (np.asarray(centre[:2])-atlas.origin) / atlas.r
    size = np.array(atlas.cells.shape[::-1])
    r = (DISC+.001) / atlas.r
    if not np.isfinite(p).all() or np.any(p<=0) or np.any(p>=size):
        return 0.
    edge = min(r, np.minimum(p,size-p).min())
    x, y = np.maximum(0,np.floor(p-r).astype(int))
    u, v = np.minimum(size-1,np.floor(p+r).astype(int))
    j, i = np.nonzero(atlas.cells[y:v+1, x:u+1])
    d = np.maximum(np.abs(np.stack((i+x, j+y), axis=1)+.5-p)-.5, 0.)
    return float(min(edge,np.linalg.norm(d,axis=1).min(initial=r))*atlas.r)


def disc_clear(atlas, centre):
    return disc_clearance(atlas,centre)>DISC+1e-9


def arc_clear(points, turn, *, heading=0., pad=0.):
    """Closed square swept along the actual short arc, including braking.

    Checking at <=1 degree spacing needs half a step of extra corner
    displacement. Reserve 2 cm translation and 10 degrees at both ends.
    Map cells use a circumscribed disc. Laser returns are points.
    """
    if not math.isfinite(heading+turn+pad) or abs(turn)>math.radians(35):
        return False
    lo,hi = min(0.,turn)-math.radians(10), max(0.,turn)+math.radians(10)
    samples = math.ceil(math.degrees(hi-lo))
    a = heading + np.linspace(lo,hi,samples+1)
    u = np.stack((np.cos(a),np.sin(a)),axis=0)
    v = np.stack((-np.sin(a),np.cos(a)),axis=0)
    bound = PADDED_HALF + .02 + pad + math.hypot(PADDED_HALF, PADDED_HALF)*(hi-lo)/(2*samples)
    xy = np.asarray(points).reshape(-1,2)
    return bool(np.all(np.maximum(abs(xy@u),abs(xy@v))>bound))


def map_arc(atlas, pose, turn):
    if disc_clear(atlas,pose):
        return True
    centre = np.asarray(pose[:2])
    pix = (centre-atlas.origin)/atlas.r
    size = np.array(atlas.cells.shape[::-1])
    if np.min(np.minimum(pix,size-pix))*atlas.r<=DISC:
        return False
    j,i = np.nonzero(atlas.cells)
    xy = (np.stack((i,j),axis=1)+.5-pix)*atlas.r
    pad = atlas.r/math.sqrt(2)
    return arc_clear(xy[np.linalg.norm(xy,axis=1)<=DISC+pad],turn,heading=pose[2],pad=pad)


def coverage(points, laser, *, remaining=None):
    """Reject blind sectors and close obstacles using unmerged, untrimmed returns."""
    points = np.asarray(points, dtype=float)
    if len(points)<100 or not np.isfinite(points).all():
        raise RuntimeError("转向所需的雷达有效回波不足")
    radii = np.hypot(*points.T)
    near = points[radii<=DISC]
    if len(near) and (remaining is None or not arc_clear(near,remaining)):
        # The scan is already in the chassis frame. The car can continue to
        # rotate before stopping. Even one close return must still stop it.
        i = int(np.argmin(radii))
        x, y = points[i]
        side = chassis_side(math.atan2(y, x)) if radii[i] >= .05 else "中心附近"
        hits = int(np.count_nonzero(radii <= DISC))
        raise RuntimeError(f"检测到近距离回波，最近一束在采样时的车身{side}，"
                           f"距车中心 {100*radii[i]:.1f} cm。转身需要超过 {100*DISC:.2f} cm，"
                           f"本帧范围内共 {hits} 束。立即确认停车，检查旁车和门柱")
    a = np.sort(np.arctan2(*(points-laser).T[::-1]))
    if np.max(np.diff(np.r_[a,a[0]+math.tau])) > math.radians(16):
        raise RuntimeError("雷达有大段盲区，无法确认转身空间")
    return float(np.min(radii))


def candidates(fit):
    best = fit["best"]
    return [best] + [v for v in fit["alternatives"] if best["score"]-v["score"] <= .16]


def plan(atlas, fit, points):
    if (fit["accepted"] or fit["reason"] != AMBIGUOUS or fit["sign"] or
            not team_grid(dict(origin=[*atlas.origin, 0.], resolution=atlas.r), atlas.cells)):
        raise RuntimeError("只在组内实测图、单纯雷达歧义且未读到牌时考虑转向")
    best = fit["best"]
    if best["wall_fraction"] < .83 or best["score"] < .78 or best["crossed_fraction"] > .055:
        raise RuntimeError("雷达贴墙证据不足，先核对遮挡和地图")
    plausible = candidates(fit)
    room = [disc_clearance(atlas,v["pose"]) for v in plausible]
    if min(room)<=.17:
        raise RuntimeError(f"候选 {room.index(min(room))+1}/{len(room)} 距墙或未知区仅 "
                           f"{min(room)*100:.1f} cm，转身需要超过 {100*DISC:.2f} cm。"
                           "不转动。请在允许重新摆车时让车头朝门牌墙，再用 locate")
    laser = np.asarray(fit["laser_xy"])
    choices = []
    for i, item in enumerate(plausible):
        if best["score"]-item["score"] > .045 or item["wall_fraction"] < .84:
            continue
        pose = item["pose"]
        for slot in SLOTS:
            target = WALL_NORMAL * WALL_PLANE + TANGENT * slot
            dx, dy = target - pose[:2]
            distance = math.hypot(dx,dy)
            bearing = math.atan2(dy,dx)
            incidence = abs(math.remainder(bearing-WALL_YAW,math.tau))
            aim = math.remainder(bearing-pose[2], math.tau)
            if (not .32 <= distance <= 2.65 or incidence > math.radians(48)
                    or abs(aim)<math.radians(12) or abs(aim)>MAX_TURN+math.radians(9)):
                continue
            # Look through an actual opening, not at the end of a divider.
            # Shrink the fan with distance. Require a direct return from the
            # outer wall and reject any nearer interruption of its centre.
            axis = np.array([math.cos(aim),math.sin(aim)])
            ray = np.asarray(points) - laser
            to = axis * distance - laser
            off = np.arctan2(ray[:,1]*to[0]-ray[:,0]*to[1], ray@to)
            fan = abs(off) <= math.atan2(.11,distance)
            plane = np.array([math.cos(WALL_YAW-pose[2]),math.sin(WALL_YAW-pose[2])])
            err = np.asarray(points)@plane + pose[:2]@WALL_NORMAL - WALL_PLANE
            support = int(np.count_nonzero(fan & (abs(err)<.105)))
            if (support < max(4, .65*fan.sum()) or
                    np.any((abs(off)<math.atan2(.055,distance)) & (err < -.13))):
                continue
            excluded = sum(exclude_backwards(q["pose"],dict(bearing=aim)) for q in plausible)
            if not excluded:
                continue
            turn = max(-MAX_TURN, min(MAX_TURN,aim))
            cost = abs(turn) + 12*(best["score"]-item["score"]) + .6*incidence + .12*distance
            choices.append((cost,dict(yaw=turn, candidate=i+1, wall_hits=support,
                                      range_m=distance, opposite=excluded)))
    if not choices:
        raise RuntimeError("有限转角内没找到能区分候选的门牌视线。核对遮挡，换方向后重新静止定位")
    near = points[np.linalg.norm(points,axis=1)<=DISC]
    for _,choice in sorted(choices,key=lambda x:x[0]):
        # If centre aim just grazes the envelope, leave the marker up to
        # eight degrees off-centre. Still require positive visual evidence.
        for trim in (0,4,8):
            theta = choice["yaw"]-math.copysign(math.radians(trim),choice["yaw"])
            if abs(theta)<math.radians(12):
                continue
            if ((not len(near) or arc_clear(near,theta)) and
                    all(map_arc(atlas,q["pose"],theta) for q in plausible)):
                return dict(choice,yaw=theta,poses=[q["pose"] for q in plausible],
                            short_arc=bool(min(room)<=DISC or len(near)))
    raise RuntimeError("转身路径与墙、未知区或近距离回波重叠，保持静止")


def compatible(view, fit):
    """Never accept an unrelated solution after pivoting or infer a pose by non-detection."""
    if not fit["accepted"] or not (fit.get("sign") or {}).get("laser_support"):
        raise RuntimeError("观察后没有同时得到门牌和后墙证据，不能根据没看到牌推断位置")
    after = fit["best"]["pose"]
    for x,y,yaw in view["poses"]:
        d, a = delta(after,(x,y,yaw+view["measured_yaw"]))
        if d <= .055 and a <= math.radians(6):
            return
    raise RuntimeError("观察后新定位与原候选和实转角不符，检查车轮打滑或遮挡")


class Pivot:
    """Short, bounded feedback controller. Check both ROS and steady elapsed time."""
    def __init__(self, yaw, transform, reference):
        if not math.radians(12) <= abs(yaw) <= MAX_TURN:
            raise ValueError("观察转角超限")
        self.yaw, self.tf, self.reference = yaw, transform, reference
        self.last_scan = self.last_odom = self.first = self.count = 0
        self.began = None
        self.settled = None
        self.feedback = {}
        self.angle = 0.
        self.nearest = math.inf

    def scan(self, t, msg):
        if t <= self.last_scan:
            return
        if (self.last_scan and t-self.last_scan > 300_000_000 or
                not 180 <= len(msg.ranges) <= 5000 or
                not 6.1 <= len(msg.ranges)*abs(msg.angle_increment) <= 6.45 or
                not 0 <= msg.range_min <= .16 or not .5 < msg.range_max <= 100):
            raise RuntimeError("转向雷达角度、量程或时间间隔异常")
        # Invalid near returns must not disappear in the in-range projection.
        raw = np.asarray(msg.ranges)
        if np.any((raw>0)&(raw<msg.range_min)):
            raise RuntimeError("出现小于量程的近距离回波")
        pts = project(msg, self.tf)
        base = self.tf.translation
        self.nearest = min(self.nearest, coverage(pts, np.array([base.x,base.y]),
            remaining=self.yaw-self.angle if abs(self.yaw)<=math.radians(35) else None))
        self.last_scan = t
        self.count += 1

    def odom(self, t, pose, speed, omega):
        if t <= self.last_odom:
            return
        if not self.first:
            self.first = t
        a = math.remainder(pose[2]-self.reference[2],math.tau)
        if not all(math.isfinite(x) for x in (*pose,speed,omega)):
            raise RuntimeError("观察转向里程计数值无效")
        drift=math.dist(pose[:2],self.reference[:2])
        if speed>.018 or drift>.016:
            raise RuntimeError(f"观察转向时出现平移，位移 {drift*100:.1f} cm，速度 {speed:.3f} m/s")
        if self.last_odom and t-self.last_odom>250_000_000:
            raise RuntimeError(f"转向里程计中断 {(t-self.last_odom)/NS:.3f} 秒，请查时钟和网络")
        if (abs(omega)>.48 or a*math.copysign(1,self.yaw)<-.035 or abs(a)>abs(self.yaw)+.06 or
                (self.last_odom and abs(a-self.angle) > .02+.48*(t-self.last_odom)/NS)):
            raise RuntimeError(f"观察转向角度异常，累计 {math.degrees(a):+.1f}°，"
                               f"角速度 {omega:+.3f} rad/s，请检查轮子与地面")
        still = speed<=.008 and abs(omega)<=.025
        if self.began is None and (not still or abs(a)>.018):
            raise RuntimeError("转前没有停稳")
        self.settled = (self.settled or t) if still else None
        self.angle, self.last_odom = a,t

    def step(self, ros, now):
        # ROS time and sensor stamps can stall together. Repeated control
        # ticks must not keep an earlier angular command alive in that case.
        for label, stamp, limit in (("里程计", self.last_odom, .21), ("雷达", self.last_scan, .27)):
            if abs(ros-stamp)>limit*NS:
                raise RuntimeError(f"转向期间{label}过期，请确认停车，检查时钟和通信")
            previous, changed = self.feedback.get(label, (stamp, now))
            if stamp < previous or now < changed or (stamp == previous and now-changed > limit):
                raise RuntimeError(f"转向期间{label}时间戳未推进，请确认停车，检查时钟和通信")
            self.feedback[label] = (stamp, now if stamp != previous else changed)
        if self.began is None:
            if self.count<3 or self.last_odom-self.first<.2*NS:
                raise RuntimeError("转前停车和环视数据不足")
            self.began, self.clock = now,ros
        elapsed = now-self.began
        progress = (ros-self.clock)/NS
        if (min(progress,elapsed)<0 or max(progress,elapsed)>abs(self.yaw)/RATE+2.2 or
                (progress>1.2 and abs(self.angle)<.07)):
            raise RuntimeError("转向反馈停滞或超时")
        left = abs(self.yaw)-math.copysign(1,self.yaw)*self.angle
        if left <= .024:
            return 0.
        # Do not request cruise speed at the first wheel feedback sample.
        return math.copysign(min(RATE,.082+.50*min(elapsed,progress),max(.082,2.*left)),self.yaw)


def driver(sensor, pub=None):
    """Exclusive source of velocity, no navigation or competing operator."""
    node = sensor.node
    peer = getattr(sensor,"waiting_peer",None)
    if peer is not None:
        # Callbacks keep WheelLock armed. Check actual receipt as the waiting
        # car has no reason to consume the queued scans during the pivot.
        if (not peer.wheels.ready(peer.now()) or abs(peer.now()-peer.seen)>350_000_000 or
                node.get_publishers_info_by_topic(f"/{peer.name}/cmd_vel")):
            raise RuntimeError(peer.name+" 等待车反馈中断或存在速度发布者，取消转向")
        peer.graph()
    topic = f"/{sensor.name}/cmd_vel"
    writers = node.get_publishers_info_by_topic(topic)
    readers = node.get_subscriptions_info_by_topic(topic)
    if (len(readers)!=1 or readers[0].topic_type!="geometry_msgs/msg/Twist" or
            (writers if pub is None else
             len(writers)!=1 or writers[0].node_name!=node.get_name() or
             writers[0].node_namespace!=node.get_namespace() or pub.get_subscription_count()!=1)):
        raise RuntimeError("速度口不独占或底盘未连接，请退出遥控、nav 和其他发车程序")
    if len(node.get_publishers_info_by_topic("/map"))!=1:
        raise RuntimeError("转向时未确认唯一场地地图")
    sensor.graph()
    if len(node.get_publishers_info_by_topic(f"/{sensor.name}/camera/video_encoded"))!=1:
        raise RuntimeError("未确认唯一的实物相机")


def turn(sensor, view):
    """Publish only after fresh stationary checks. Never retry a failed turn."""
    import rclpy
    from geometry_msgs.msg import Twist
    from locate import WheelLock
    node = sensor.node
    control = Pivot(view["yaw"],sensor.laser_tf,sensor.wheels.origin)
    driver(sensor)
    pub = node.create_publisher(Twist,f"/{sensor.name}/cmd_vel",1)
    sensor.pivot = control
    try:
        deadline = time.monotonic()+2.5
        while time.monotonic()<deadline and rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.03)
            if (control.count>=3 and control.last_odom-control.first>=200_000_000 and
                    pub.get_subscription_count()==1):
                break
        else:
            raise RuntimeError("无法确认转向前停车、雷达和底盘连接")
        driver(sensor,pub)
        print("准备原地观察。Ctrl+C 请求停车，随时准备人工断电。",flush=True)
        tick = check = 0.
        stopped = None
        last_driven = None
        while rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.012)
            now = time.monotonic()
            if now-check>=.1:
                driver(sensor,pub)
                check=now
                now=time.monotonic()
            if tick and now-tick>.20:
                raise RuntimeError("转向控制循环长时间没有更新，立即确认停车")
            if now-tick<.04:
                continue
            ros=sensor.now()
            if not sensor.image_stamp or abs(ros-sensor.image_stamp)>500_000_000:
                raise RuntimeError("转向前或转向期间相机中断，立即确认停车")
            speed = control.step(ros,now)
            tick=now
            if stopped is None and not speed:
                stopped = control.last_odom
            # A stalled link can buffer commands until the router recovers.
            # Do not refresh angular motion from the same odometry sample.
            # Keep checking deadlines and always allow an immediate zero.
            if stopped is None:
                if control.last_odom == last_driven:
                    continue
                last_driven = control.last_odom
            msg = Twist()
            msg.angular.z = speed if stopped is None else 0.
            view["commanded"] = True
            pub.publish(msg)
            if (stopped is not None and control.settled and
                    control.last_odom-max(stopped,control.settled)>=250_000_000):
                if abs(view["yaw"]-control.angle)>.06:
                    raise RuntimeError("实转角未达到观察角")
                view.update(measured_yaw=control.angle, nearest_m=control.nearest)
                print(f"里程计确认停稳，实转 {math.degrees(control.angle):+.1f}°。正在重新定位。")
                return
        raise RuntimeError("ROS 已停止，请现场确认停车")
    finally:
        try:
            if view.get("commanded"):
                if "measured_yaw" not in view:
                    view["last_odom_yaw"] = control.angle
                view["zero_requests"] = 0
                for _ in range(5):
                    if not rclpy.ok():
                        break
                    pub.publish(Twist())
                    view["zero_requests"] += 1
                    time.sleep(.025)
        finally:
            sensor.pivot = None
            sensor.queue.clear()
            sensor.wheels = WheelLock()
            node.destroy_publisher(pub)
            if view.get("commanded") and "measured_yaw" not in view:
                print(f'观察中断，已请求零速度 {view["zero_requests"]} 次，未确认实车停稳。'
                      '请立即按现场办法确认停车，重新定位。',flush=True)
