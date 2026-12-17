"""Offline only. Isolated Humble loopback with a toy differential drive and ray-cast map.
Private Zenoh routers in a loopback-only namespace. Optical readings are synthetic.
"""
import math
import os
import time
from pathlib import Path
import socket

if ([name for _, name in socket.if_nameindex()] != ["lo"]
        or not os.environ.get("PARENT_NAMESPACE")
        or str(os.stat("/proc/self/ns/net").st_ino) == os.environ["PARENT_NAMESPACE"]
        or os.environ.get("ROS_LOCALHOST_ONLY") != "0"
        or os.environ.get("RMW_IMPLEMENTATION") != "rmw_zenoh_cpp"
        or os.environ.get("ROS_DOMAIN_ID") != "48"
        or os.environ.get("ROBOT_NAME") not in ("tb_shadow", "tb_second")):
    raise SystemExit("Start the isolated virtual robot using python3 rehearse.py")
with socket.socket() as probe:
    probe.bind(("192.0.2.50", 0))
import yaml
import numpy as np
import rclpy
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import qos_profile_sensor_data
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import TransformStamped, Twist
from field_map import read_map, occupancy, square_margin, footprint_halves

info,pix,key=read_map(os.environ["MAP"])
path=Path("case/real_mission.yaml")
settings=yaml.safe_load(path.read_text())
p=np.array(settings['start_pose'],float)
ns=os.environ["ROBOT_NAME"]
if ns == "tb_second":
    p=np.array([-1.666,-.442,-2.11])

odo=np.zeros(3)  # Wheel odometry has its own local origin, never the map pose.

rng=np.random.default_rng(int(os.environ.get("NOISE_SEED","86")))
walls=occupancy(info,pix)
h,w=walls.shape
r=info['resolution']
origin=info['origin']
base=f'{ns}/base_footprint'
laser=f'{ns}/base_scan'
odom=f'{ns}/odom'
# Let SIGINT interrupt the loop before invalidating publication handles.
rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
n=rclpy.create_node("virtual_burger_"+ns)
op=n.create_publisher(Odometry,'/'+odom,10)
sp=n.create_publisher(LaserScan,f'/{ns}/scan',qos_profile_sensor_data)

tf=TransformBroadcaster(n); stat=StaticTransformBroadcaster(n)

PADDED_HALF = footprint_halves()[1]


def trans(a,b,t,x=0.,y=0.,yaw=0.,z=0.):
    tr=TransformStamped()
    tr.header.stamp=t;tr.header.frame_id=a;tr.child_frame_id=b
    tr.transform.translation.x=float(x);tr.transform.translation.y=float(y);tr.transform.translation.z=z
    tr.transform.rotation.z=math.sin(yaw/2);tr.transform.rotation.w=math.cos(yaw/2)
    return tr
stat.sendTransform([trans(base,laser,n.get_clock().now().to_msg(),x=-.03,z=.17)])
cmd=[0.,0.,0.]
def speed(v):
    cmd[:]=[v.linear.x,v.angular.z,time.monotonic()]
n.create_subscription(Twist,f'/{ns}/cmd_vel',speed,10)
angles=np.arange(360)*math.pi/180
ds=np.arange(.04,3.5,.006)[None,:]
def scan(t):
    x,y,a=p
    x-=.03*math.cos(a);y-=.03*math.sin(a)
    s=LaserScan()
    s.header.stamp=t;s.header.frame_id=laser
    s.angle_min=0.;s.angle_max=float(angles[-1]);s.angle_increment=math.pi/180
    s.scan_time=.1;s.range_min=.04;s.range_max=3.5
    cols=((x-origin[0]+np.cos(angles+a)[:,None]*ds)/r).astype(int)
    rows=((y-origin[1]+np.sin(angles+a)[:,None]*ds)/r).astype(int)
    hits=walls[np.clip(rows,0,h-1),np.clip(cols,0,w-1)]!=0
    line=np.where(hits.any(axis=1),ds[0,hits.argmax(axis=1)],np.inf)
    line+=rng.normal(0,float(os.getenv("RANGE_NOISE","0.003")),len(line))
    s.ranges=line.tolist()
    return s
import cv2
import av
from fractions import Fraction
from ffmpeg_image_transport_msgs.msg import FFMPEGPacket
cv2.setNumThreads(1)
vp=n.create_publisher(FFMPEGPacket,f'/{ns}/camera/video_encoded',qos_profile_sensor_data)
codec=av.CodecContext.create('libx264','w')
codec.width=720; codec.height=480; codec.pix_fmt='yuv420p'
codec.time_base=Fraction(1,10); codec.framerate=Fraction(10,1); codec.thread_count=1
codec.options={'preset':'ultrafast','tune':'zerolatency','x264-params':'keyint=10:repeat-headers=1:scenecut=0'}
seq=0
marks=[]
def ranges(pos,direction,limit):
    dist=np.arange(.045,limit,.007)
    places=pos[None,:]+direction[None,:]*dist[:,None]
    idx=np.floor((places-np.array(origin[:2]))/r).astype(int)
    blocked=walls[np.clip(idx[:,1],0,h-1),np.clip(idx[:,0],0,w-1)]!=0
    return dist[np.argmax(blocked)] if np.any(blocked) else limit
ids=[int(i) for i in os.getenv("LAYOUT","42/7/23").split("/")]
for k,i in enumerate(ids,1):
    bx,by,yaw=settings['rooms']['room_'+str(k)]['view_pose']
    vec=np.array([math.cos(yaw),math.sin(yaw)])
    step=ranges(np.array([bx,by]),vec,1.26)-.045
    center=np.array([bx,by])+step*vec
    side=np.array([vec[1],-vec[0]])
    code=cv2.aruco.drawMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),i,144)
    code=cv2.copyMakeBorder(code,36,36,36,36,cv2.BORDER_CONSTANT,value=250)
    marks.append((center,side,code,i))
    print("synthetic marker",i,"distance from B",k,round(step,3),flush=True)
def sign(t):
    global seq
    cam=p[:2]
    front=np.array([math.cos(p[2]),math.sin(p[2])])
    right=np.array([front[1],-front[0]])
    frame=np.full((480,720),154,np.uint8)
    frame[300:]=115
    visible=[]
    for center,side,code,i in marks:
        d=center-cam
        if d@front<.10 or abs(d@right)>.77*(d@front) or np.linalg.norm(d)>1.95:continue
        if ranges(cam,d/np.linalg.norm(d),np.linalg.norm(d))<np.linalg.norm(d)-.01:continue
        proj=[]
        for u,v in [(-1,-1),(1,-1),(1,1),(-1,1)]:
            rel=d+side*u*(.084*216/176)
            z=rel@front
            proj.append([360+525*(rel@right)/z,240+525*v*(.084*216/176)/z])
        matrix=cv2.getPerspectiveTransform(np.float32([[0,0],[215,0],[215,215],[0,215]]),np.float32(proj))
        cv2.warpPerspective(code,matrix,(720,480),dst=frame,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_TRANSPARENT)
        visible.append(i)
    cv2.putText(frame,'SYNTHETIC  /  H.264  720x480', (12,30),cv2.FONT_HERSHEY_DUPLEX,.57,28,1)
    frame=cv2.GaussianBlur(frame,(3,3),.7)
    video=av.VideoFrame.from_ndarray(frame,format="gray")
    video.pts=seq
    out=codec.encode(video)[0]
    msg=FFMPEGPacket()
    msg.header.frame_id=ns+'/camera_optical_frame'
    msg.header.stamp.sec=int(t//1_000_000_000);msg.header.stamp.nanosec=int(t%1_000_000_000)
    msg.width=720;msg.height=480;msg.encoding="h264;yuv420p;bgr8;bgr8"
    msg.flags=int(out.is_keyframe);msg.pts=seq;msg.data=bytes(out)
    seq+=1
    if seq%10==0:print("synthetic camera",seq,visible,flush=True)
    return msg
last=time.monotonic();tick=0

def cycle():
    global last,tick
    now=time.monotonic();dt=min(.1,now-last);last=now;tick+=1
    v,a,when=cmd
    if now-when>.25:v=a=0.
    # Encoders follow commanded motion. Only the simulated body slips.
    odo[0]+=v*dt*math.cos(odo[2]+a*dt/2)
    odo[1]+=v*dt*math.sin(odo[2]+a*dt/2)
    odo[2]+=a*dt
    v*=float(os.getenv("GRIP","1"))
    a*=float(os.getenv("ANG_GRIP","1"))
    a+=v*float(os.getenv("YAW_PER_M","0"))
    p[0]+=v*dt*math.cos(p[2]+a*dt/2)
    p[1]+=v*dt*math.sin(p[2]+a*dt/2)
    p[2]+=a*dt
    t=n.get_clock().now()
    f=trans(odom,base,t.to_msg(),*odo)
    tf.sendTransform(f)
    o=Odometry();o.header=f.header;o.child_frame_id=base
    o.pose.pose.position.x=f.transform.translation.x;o.pose.pose.position.y=f.transform.translation.y;o.pose.pose.orientation=f.transform.rotation
    o.twist.twist.linear.x=v;o.twist.twist.angular.z=a
    op.publish(o)
    if tick%5==0:
        sp.publish(scan(t.to_msg()))
        vp.publish(sign(t.nanoseconds))
        if tick%25==0:
            print(f"{now:.3f} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {v:.4f} {a:.4f} {square_margin(info,pix,p,PADDED_HALF):.4f}",flush=True)
n.create_timer(.02,cycle)
try:rclpy.spin(n)
except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
finally:
    n.destroy_node()
    if rclpy.ok(): rclpy.try_shutdown()
