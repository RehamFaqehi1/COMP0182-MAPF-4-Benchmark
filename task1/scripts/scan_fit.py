"""Read-only, stationary LiDAR overlay. It neither localises nor moves a robot."""
from collections import deque
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import time

import cv2
import numpy as np

from field_map import occupancy, read_map, wait_map


def project(scan, tf):
    """Project finite, in-range returns using the laser frame at scan time."""
    if not math.isfinite(scan.angle_increment) or not scan.angle_increment:
        raise ValueError("Bad scan angles")
    t, q = tf.translation, tf.rotation
    vals = [t.x, t.y, q.x, q.y, q.z, q.w, scan.angle_min]
    if not all(map(math.isfinite, vals)) or abs(math.hypot(*vals[2:6])-1) > .001:
        raise ValueError("Bad laser transform")
    r = np.asarray(scan.ranges, dtype=float)
    ok = np.isfinite(r) & (r > 0) & (r >= scan.range_min) & (r <= scan.range_max)
    angle = scan.angle_min + np.flatnonzero(ok)*scan.angle_increment
    x, y = np.cos(angle)*r[ok], np.sin(angle)*r[ok]
    return np.column_stack((
        t.x + (1-2*(q.y*q.y + q.z*q.z))*x + 2*(q.x*q.y-q.z*q.w)*y,
        t.y + 2*(q.x*q.y+q.z*q.w)*x + (1-2*(q.x*q.x+q.z*q.z))*y))


def compare(info, cells, points):
    """Distance to the closest occupied cell centre; count off-map hits as unmatched."""
    if not len(points) or not np.any(cells == 100):
        raise ValueError("没有可比较的回波或墙格")
    r = info["resolution"]
    x, y = np.floor((points - info["origin"][:2])/r).astype(int).T
    h, w = cells.shape
    valid = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    distance = cv2.distanceTransform(np.uint8(cells != 100), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    errors = np.full(len(points),np.inf)
    errors[valid] = r * distance[y[valid], x[valid]].astype(float)
    matched = errors <= .10+1e-7
    return matched, dict(returns=len(points), off_map=int((~valid).sum()),
                         wall_fraction=round(float(np.mean(matched)),4),
                         median_in_map_m=round(float(np.median(errors[valid])),4) if valid.any() else None)


def collect(node, robot, path, *, watch_resets=False):
    return sampler(node, robot, path, watch_resets=watch_resets)()


def sampler(node, robot, path, *, watch_resets=False):
    """Keep the motion and reset monitors alive between repeated read-only samples."""
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan
    from tf2_ros import Buffer, TransformListener
    from mission.field_check import FieldCheck
    node.base_frame = robot + "/base_footprint"
    node.tf_buffer = Buffer()
    node.tf_listener = TransformListener(node.tf_buffer, node)
    monitor = FieldCheck(node)
    if watch_resets:
        monitor.watch_resets()
    wait_map(node, path)
    scans = deque(maxlen=8)
    node.create_subscription(LaserScan, "/"+robot+"/scan", scans.append, qos_profile_sensor_data)

    def take(evidence=None):
        monitor.await_still(fresh=evidence is not None)
        scans.clear()
        return _five(node, robot, monitor, scans, evidence)

    return take


def _five(node, robot, monitor, scans, evidence):
    import rclpy
    from rclpy.time import Time
    from tf2_ros import TransformException
    from field_notes import centre
    samples, stamps, poses, rays = [], [], [], []
    limit = time.monotonic()+8
    while rclpy.ok() and time.monotonic() < limit:
        rclpy.spin_once(node, timeout_sec=.05)
        pose = monitor.check()
        if not monitor.stopped():
            raise RuntimeError("请先将小车停稳再检查")
        if not scans:
            continue
        scan = scans[0]
        stamp = Time.from_msg(scan.header.stamp)
        if (scan.header.frame_id != robot+"/base_scan" or stamp.nanoseconds <= (stamps[-1] if stamps else 0)
                or abs(node.get_clock().now().nanoseconds-stamp.nanoseconds)>500_000_000):
            scans.popleft()
            continue
        try:
            tf = node.tf_buffer.lookup_transform("map", scan.header.frame_id, stamp)
        except TransformException:
            continue
        scans.popleft()
        points = project(scan, tf.transform)
        if len(points) < 10:
            continue
        if evidence is not None:
            t = tf.transform.translation
            rays.append(np.column_stack((np.tile([t.x, t.y, len(samples)], (len(points), 1)), points)))
        samples.append(points)
        stamps.append(stamp.nanoseconds)
        poses.append(pose)
        if len(stamps)==5:
            # Don't combine rays from opposite sides of an AMCL reset.
            try:
                centre(poses)
            except ValueError as exc:
                raise RuntimeError("5 帧内定位变化超过 3 cm 或 0.08 rad，停稳并核对墙角再试") from exc
            if evidence is not None:
                evidence["rays"] = np.concatenate(rays)
            return pose, np.concatenate(samples), stamps
    raise RuntimeError("收不齐 5 帧带同一时刻 TF 的新雷达数据。检查定位、雷达和时钟")


def preview_check(info, cells, rays, stamps):
    """Replay the same five stationary scans through the pre-dispatch guard."""
    from global_localisation import Atlas, TrackingGuard
    guard = TrackingGuard(Atlas(info, cells))
    for i, stamp in enumerate(stamps):
        batch = rays[rays[:, 2] == i]
        if not len(batch):
            raise ValueError("对图缺少本帧雷达原点，请停稳后重试")
        guard.observe(stamp, batch[:, 3:], batch[0, :2])
    try:
        guard.check(stamps[-1], before_start=True)
    except RuntimeError as error:
        return dict(guard.report, ok=False, reason=str(error))
    return dict(guard.report, ok=True)


def save(folder, info, cells, points, pose, tags):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    matched, report = compare(info, cells, points)
    report.update(**tags, pose=pose, wall_tolerance_m=.10)
    x0, y0, _ = info["origin"]
    h, w = cells.shape
    r = info["resolution"]
    from field_review import display_frame
    saved = tags.get("recorded_start")
    if saved:
        from mission.field_check import start_error, describe_start
        from mission.node import MissionNode
        delta = start_error(saved,pose,MissionNode.position_tolerance_m,MissionNode.heading_tolerance_rad)
        report["start_error"] = delta
        print("如果实车在起点，" + describe_start(delta) + "。已换起点时，请先核对再更新 A。")
    frame, rotation = display_frame(saved or [0,0,0],tags.get("view_yaw",math.pi/2))
    fig, ax = plt.subplots(figsize=(8.5,7.2))
    ax.imshow(np.where(cells==100,0,np.where(cells==0,1,2)),origin="lower",
              extent=(x0,x0+w*r,y0,y0+h*r),interpolation="nearest",
              cmap=ListedColormap(["#1e3145", "#fcfdfa", "#c5d2d6"]),vmin=0,vmax=2,
              transform=frame+ax.transData)
    for mask, c, label in [(matched,"#03ab92","Within 10 cm"), (~matched,"#e74d25","Further / off map")]:
        ax.scatter(*frame.transform(points[mask]).T,s=8,c=c,lw=0,label=label)
    x,y=frame.transform(pose[:2])
    yaw=pose[2]+rotation
    ax.arrow(x,y,.28*math.cos(yaw),.28*math.sin(yaw),color="#0463df",width=.033,head_width=.12)
    if saved:
        ax.scatter(0,0,marker="+",s=175,lw=2.5,color="#773dca",label="Saved A",zorder=4)
        occupied = np.argwhere(cells==0)
        xy = frame.transform((occupied[:,::-1]+.5)*r + [x0,y0])
        bounds = np.vstack([np.percentile(xy,[.5,99.5],axis=0),[x,y],[0,0]])
        ax.set(xlim=(bounds[:,0].min()-.36,bounds[:,0].max()+.36),
               ylim=(bounds[:,1].min()-.45,bounds[:,1].max()+.36),
               xlabel="Right from saved A (m)",ylabel="Up from saved A (m)")
    else:
        ax.set(xlim=(max(x0,x-3.5),min(x0+w*r,x+3.5)),ylim=(max(y0,y-3.5),min(y0+h*r,y+3.5)),
               xlabel="map x (m)",ylabel="map y (m)")
    ax.set_aspect("equal")
    guard = tags.get("preview_check", {})
    blocked = guard.get("ok") is False
    caption = "5 scans at rest   |   Check visually. Moving objects also give unmatched returns."
    if blocked:
        caption = "STOP   |   Check localisation before recording A. Wall proximity alone is insufficient."
        if guard["longest_drift"] >= 4:
            caption = (f"STOP   |   Persistent scan offset {guard['last_drift_m']*100:.1f} cm,"
                       f" {guard['last_drift_deg']:+.1f} deg. Check pose before recording A.")
    ax.set_title(f"{tags['mode']}  /  {tags['robot']}  /  {report['wall_fraction']:.1%} near mapped walls"
                 f"\n{caption}", loc="left",pad=13,color="#a42418" if blocked else "#1e3145")
    ax.legend(loc="lower center",ncol=2,framealpha=.95)
    fig.tight_layout()
    folder.mkdir(parents=True,exist_ok=False)
    fig.savefig(folder/"alignment.png",dpi=145)
    plt.close(fig)
    np.savetxt(folder/"returns.csv",np.column_stack((points,matched)),delimiter=",",
               header="x_m,y_m,near_wall",comments="",fmt=["%.5f","%.5f","%d"])
    (folder/"alignment.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(f"{tags['robot']} 停稳后 5 帧共 {len(points)} 个回波，其中 {report['wall_fraction']:.1%} "
          "落在已知墙格附近（10 cm 内）。仅供对图，不能据此自动放行。")
    print(folder/"alignment.png")
    if blocked:
        raise RuntimeError("STOP：雷达定位偏移检查未通过，先不要记 A 或发车。"+guard["reason"])
    if guard:
        print("本次 5 帧通过预览的定位偏移检查。仍需目视核对所在房间、墙角和车头。")


def main():
    import rclpy
    from rclpy.parameter import Parameter
    sim = os.environ["USE_SIM_TIME"]=="true"
    robot, slot = os.environ["ROBOT_NAME"], os.environ["SESSION"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+",slot):
        raise ValueError("Invalid session")
    mode = "SIM" if sim else "REAL"
    path = Path(os.environ["MAP"])
    info,pixels,key = read_map(path)
    rclpy.init(args=[])
    node = rclpy.create_node("lab7_scan_fit", parameter_overrides=[Parameter("use_sim_time",value=sim)])
    try:
        evidence = {} if not sim and os.getenv("FIELD_SESSION") else None
        pose, points, stamps = sampler(node, robot, path)(evidence)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    now = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    folder=Path("logs/alignment")/f"{mode}_{slot}"/(robot+"_"+now)
    tags = dict(mode=mode,robot=robot,session=slot,domain=os.environ["ROS_DOMAIN_ID"],
                map_sha256=key,scan_stamps_ns=stamps)
    if evidence is not None:
        tags["preview_check"] = preview_check(info, occupancy(info,pixels), evidence["rays"], stamps)
    if not sim and os.getenv("FIELD_SESSION") and os.getenv("FIELD_VIEW_YAW"):
        from field_overlay import load_stops
        stops = load_stops(Path("logs/poses")/f"{mode}_{slot}", robot,tags["domain"],key)
        if "A" in stops:
            tags.update(recorded_start=stops["A"],view_yaw=float(os.environ["FIELD_VIEW_YAW"]))
    save(folder,info,occupancy(info,pixels),points,pose,tags)


if __name__=="__main__":
    try:
        main()
    except (RuntimeError,ValueError,OSError,KeyError) as error:
        raise SystemExit(str(error))
