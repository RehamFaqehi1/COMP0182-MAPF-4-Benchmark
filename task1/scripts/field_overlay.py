"""Show registered field poses and the live TF heading. Never publish a pose or goal."""
import math
import os
from pathlib import Path
import re
import sys

from field_map import check_live
from first_leg import position


def load_stops(folder, robot, domain, key):
    """Use each station's newest capture, including re-recordings during this view."""
    wanted = dict(mode="REAL", robot=robot, domain=domain, map_sha256=key)
    poses = {}
    for station in ("A","B1","B2","B3","P1","P2","P3"):
        try:
            poses[station] = position(folder, station, wanted)
        except (OSError, KeyError, TypeError, ValueError):
            # A missing, in-progress or failed capture is not a usable point.
            continue
    return poses


def markers(poses, current=None):
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker, MarkerArray
    from rclpy.duration import Duration
    items = MarkerArray()

    def item(name, number, kind, rgb, duration=2.):
        m = Marker()
        m.header.frame_id = "map"
        m.ns, m.id, m.type = name, number, kind
        m.pose.orientation.w = 1.
        m.color.r, m.color.g, m.color.b, m.color.a = *rgb, 1.
        m.lifetime = Duration(seconds=duration).to_msg()
        items.markers.append(m)
        return m

    for key, pose in poses.items():
        x,y,yaw = map(float,pose)
        rgb = ((.55,.13,.82) if key=="A" else
               (.93,.32,.04) if key.startswith("B") else (.02,.50,.34))
        ring = item(key,0,Marker.LINE_STRIP,rgb)
        r = .135 if key=="A" else .052
        ring.scale.x = .014
        ring.points = [Point(x=x+r*math.cos(i*math.pi/16),y=y+r*math.sin(i*math.pi/16),z=.028)
                       for i in range(33)]
        text = item(key,1,Marker.TEXT_VIEW_FACING,rgb)
        offset = .20 if key=="A" else .15
        text.pose.position = Point(x=x-offset*math.sin(yaw),y=y+offset*math.cos(yaw),z=.25)
        text.text, text.scale.z = key, .125
        arrow = item(key,2,Marker.ARROW,rgb)
        arrow.pose.position = Point(x=x,y=y,z=.045)
        arrow.pose.orientation.z = math.sin(yaw/2)
        arrow.pose.orientation.w = math.cos(yaw/2)
        arrow.scale.x, arrow.scale.y, arrow.scale.z = (.32 if key=="A" else .14),.033,.02
    if current is not None:
        # A short-lived, high blue arrow remains visible if the model meshes
        # are missing; a stale transform must never leave a permanent robot icon.
        x,y,yaw = current
        arrow = item("live_tf",0,Marker.ARROW,(.01,.38,1.),duration=.42)
        arrow.pose.position = Point(x=x,y=y,z=.30)
        arrow.pose.orientation.z = math.sin(yaw/2)
        arrow.pose.orientation.w = math.cos(yaw/2)
        arrow.scale.x, arrow.scale.y, arrow.scale.z = .22,.072,.035
    return items


def main():
    import rclpy
    from rclpy.qos import QoSProfile, DurabilityPolicy
    from rclpy.time import Time
    from tf2_ros import Buffer, TransformListener, TransformException
    from nav_msgs.msg import OccupancyGrid
    from visualization_msgs.msg import MarkerArray
    robot,slot = os.environ["ROBOT_NAME"],os.environ["FIELD_SESSION"]
    if (os.environ["USE_SIM_TIME"]!="false" or not re.fullmatch(r"tb_[\w]+",robot)
            or not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,31}",slot)):
        raise ValueError("请从本场 field.py rviz 打开")
    folder = Path("logs/poses")/("REAL_"+slot)
    path = Path(os.environ["MAP"])
    rclpy.init(args=[])
    node = rclpy.create_node("field_stops",namespace=robot)
    tf = Buffer()
    listener = TransformListener(tf,node)
    pub = node.create_publisher(MarkerArray,f"/{robot}/field_stops/{slot.replace('-','_')}",1)
    poses = {}
    key = None

    def on_map(msg):
        nonlocal key
        key = None
        poses.clear()
        try:
            key = check_live(msg,path)
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            node.get_logger().warning(f"录点图层隐藏，{exc}")

    def refresh():
        poses.clear()
        if key and len(node.get_publishers_info_by_topic("/map"))==1:
            poses.update(load_stops(folder,robot,os.environ["ROS_DOMAIN_ID"],key))

    def show():
        if key is None or not pub.get_subscription_count():
            return
        current = None
        try:
            t = tf.lookup_transform("map",f"{robot}/base_footprint",Time())
            age = node.get_clock().now().nanoseconds-Time.from_msg(t.header.stamp).nanoseconds
            p,q = t.transform.translation,t.transform.rotation
            yaw = math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
            if abs(age)<=500_000_000 and math.isfinite(p.x+p.y+yaw):
                current = p.x,p.y,yaw
        except TransformException:
            pass
        pub.publish(markers(poses,current))

    node.create_subscription(OccupancyGrid,"/map",on_map,
                             QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node.create_timer(1.,refresh)
    node.create_timer(.2,show)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):
        pass
    finally:
        del listener
        node.destroy_node()
        # The Humble signal handler may already have closed this context.
        if rclpy.ok():
            try:
                rclpy.try_shutdown()
            except RuntimeError as exc:
                if "rcl_shutdown already called" not in str(exc):
                    raise


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,KeyError) as exc:
        print(f"录点图层未加载，{exc}",file=sys.stderr)
        raise SystemExit(1)
