"""Operator-confirmed local fit at measured A. Only publishes an AMCL initial pose."""
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

from field_map import occupancy, read_map, station_clearance
from first_leg import position
from scan_fit import collect


def fit(info, cells, pose, points):
    """Fit a small rigid displacement to the boundary of known free space."""
    from scipy import ndimage
    from scipy.optimize import least_squares
    step = info["resolution"]
    origin = np.asarray(info["origin"][:2])
    # Unknown beyond the perimeter must not create a second (outer) wall face.
    walls = cells != 0
    if len(points) < 100 or not walls.any() or not np.isfinite(points).all():
        raise ValueError("雷达数据不足，保持原定位")
    sd = (ndimage.distance_transform_edt(~walls)-ndimage.distance_transform_edt(walls))*step
    sd -= np.sign(sd)*step*.5
    centre = np.array(pose[:2])
    def residual(delta):
        x,y,angle = delta
        c,s = math.cos(angle),math.sin(angle)
        moved = (points-centre) @ np.array([[c,s],[-s,c]]) + centre + [x,y]
        coords = ((moved-origin)/step-.5).T[::-1]
        return ndimage.map_coordinates(sd,coords,order=1,mode="constant",cval=.30)
    fits = [least_squares(residual,[0,0,a],loss="soft_l1",f_scale=.035,
                          bounds=([-.2]*3,[.2]*3)) for a in (0,.065,-.065)]
    best = min(fits,key=lambda r:r.cost)
    dx,dy,da = best.x
    if not all(r.success and np.linalg.norm(r.x-best.x)<.015 for r in fits):
        raise ValueError("不同初始角度的雷达拟合未收敛到同一结果，未改变定位。请核对 RViz 墙角")
    if np.linalg.cond(best.jac)>50:
        raise ValueError("墙面不足以可靠估计位置与朝向，未改变定位。请核对 RViz 墙角")
    if math.hypot(dx,dy)>.08 or abs(da)>math.radians(8):
        raise ValueError(f"估算平移 {100*math.hypot(dx,dy):.1f} cm、转角 {math.degrees(da):+.1f}°，"
                         "超出自动校正范围（8 cm、8°）。未改变定位。请在 RViz 用 2D Pose Estimate 核对真实位置和朝向")
    before = np.mean(np.abs(residual([0,0,0])))
    after = np.mean(np.abs(best.fun))
    if after>.04 or before-after<.002 or after>.9*before:
        raise ValueError("校正收益不足或雷达误差仍大，未改变定位。请核对 RViz 墙角")
    return np.asarray(pose)+best.x, before, after


def check_graph(node,robot, *, watching_resets=False):
    if any(n in ("controller_server","bt_navigator","planner_server") for n in node.get_node_names()):
        raise RuntimeError("确认已停稳，先退出 nav，保留 localise")
    targets = [(s.node_namespace, s.node_name)
               for s in node.get_subscriptions_info_by_topic(f"/{robot}/initialpose")]
    # Recording A is read-only. FieldCheck.watch_resets listens on the same
    # topic to detect a reset during capture. It is not an extra AMCL.
    if watching_resets:
        own = (node.get_namespace(), node.get_name())
        if own in targets:
            targets.remove(own)
    if targets != [("/"+robot,"amcl")]:
        raise RuntimeError("未确认唯一的目标 AMCL。核对 B 窗口 localise 和车名，勿重复启动定位")


def initial_message(node, target):
    from geometry_msgs.msg import PoseWithCovarianceStamped
    msg = PoseWithCovarianceStamped()
    msg.header.frame_id = "map"
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.pose.pose.position.x, msg.pose.pose.position.y = map(float,target[:2])
    msg.pose.pose.orientation.z = math.sin(target[2]/2)
    msg.pose.pose.orientation.w = math.cos(target[2]/2)
    msg.pose.covariance[0] = msg.pose.covariance[7] = .035**2
    msg.pose.covariance[35] = math.radians(2)**2
    return msg


def main():
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    slot,robot = os.environ["SESSION"],os.environ["ROBOT_NAME"]
    path = Path(os.environ["MAP"])
    info,pixels,key = read_map(path)
    if os.environ["USE_SIM_TIME"]!="false" or os.environ.get("FIELD_SESSION")!=slot:
        raise ValueError("请用 field.py 的单车实机场次")
    start = position(Path("logs/poses")/("REAL_"+slot),"A",
                     dict(robot=robot,mode="REAL",domain=os.environ["ROS_DOMAIN_ID"],map_sha256=key))
    rclpy.init(args=[])
    node = rclpy.create_node("check_initial_pose")
    try:
        pose,points,_ = collect(node,robot,path)
        check_graph(node,robot)
        target,old,new = fit(info,occupancy(info,pixels),pose,points)
        for pt in (pose,target):
            if math.dist(pt[:2],start[:2])>.20 or abs(math.remainder(pt[2]-start[2],2*math.pi))>.30:
                raise ValueError("当前位置或朝向偏离记录的 A，请现场核对")
        if not station_clearance(path,{"A":target})["A"]:
            raise ValueError("建议位置与墙或未知区冲突，未改变定位")
        print(f"{robot} 估算校正 Δx={(target[0]-pose[0])*100:+.1f} cm，"
              f"Δy={(target[1]-pose[1])*100:+.1f} cm，角度 {math.degrees(target[2]-pose[2]):+.1f}°")
        print(f"平均墙面误差 {old*100:.2f} → {new*100:.2f} cm。只更新 AMCL，不发速度。")
        if not sys.stdin.isatty() or input(f"确认车在 A、遥控已退出且车静止，输入 {slot} 应用，回车取消 > ").strip()!=slot:
            raise ValueError("已取消")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

    # Collect fresh data after the operator prompt, not a queued scan from before it.
    rclpy.init(args=[])
    node = rclpy.create_node("apply_initial_pose")
    try:
        pub = node.create_publisher(PoseWithCovarianceStamped,f"/{robot}/initialpose",1)
        current,fresh,_ = collect(node,robot,path)
        check_graph(node,robot)
        again,_,_ = fit(info,occupancy(info,pixels),current,fresh)
        if (math.dist(current,pose)>.015 or math.dist(again,target)>.02 or
                pub.get_subscription_count()!=1):
            raise RuntimeError("定位、雷达拟合或 AMCL 连接发生变化，未更新")
        pub.publish(initial_message(node, target))
        time.sleep(.5)
        print("已发送初始位姿。等 RViz 雷达稳定，核对墙角，再启动 nav 并重新 preview。")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__=="__main__":
    try:
        main()
    except (OSError,RuntimeError,ValueError) as exc:
        raise SystemExit(str(exc))
