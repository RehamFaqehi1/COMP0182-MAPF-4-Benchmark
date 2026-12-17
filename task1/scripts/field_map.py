"""Read and check the approved field map, with an optional exact pixel subdivision.

No mapping, filtering, obstacle removal or robot I/O on import. A finer copy
changes the planning grid but supplies no new measurements.
"""
import hashlib
import math
from pathlib import Path
import time

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
LAB9 = ROOT/"task2/maps/physical_arena.yaml"
REFERENCE = "bc4ca003b9143412f8b72be5707cac7aae352cbf044f4f19086571d60dc0187b"
# Git blob ids of the course SIM and its derived obstacle variant. A change of
# name or yaml alone does not turn either simulation into a physical scan.
SIM_BLOBS = {"ad81767759c8981326566f17ce547034b1253de3","5646189c99b0a33edb4b7d873489e65223ca9653"}


def read_map(path, *, physical=True):
    path = Path(path)
    doc = path.read_bytes()
    info = yaml.safe_load(doc)
    if not isinstance(info,dict) or info.get("mode") != "trinary" or info.get("negate") not in (0,1):
        raise ValueError("需要 ROS trinary 地图，检查 mode 和 negate")
    origin = info.get("origin")
    if (not isinstance(origin,list) or len(origin)!=3 or origin[2]!=0 or
            any(type(v) not in (float,int) or not math.isfinite(v) for v in origin)):
        raise ValueError("地图原点应为 [x, y, 0]。换图后重新采点")
    if not (0 < info["resolution"] < 1 and 0 <= info["free_thresh"] < info["occupied_thresh"] <= 1):
        raise ValueError("地图比例或阈值异常")
    file = Path(info["image"])
    if file.suffix.lower() not in (".png",".pgm") or file.is_absolute() or ".." in file.parts:
        raise ValueError("地图 YAML 的 image 应指向本目录的灰度 .pgm 或 .png。先保留原文件")
    data = (path.parent/file).read_bytes()
    key = hashlib.sha256(doc+b"\0"+data).hexdigest()
    if physical and hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest() in SIM_BLOBS:
        raise ValueError("这是课程仿真图或加障碍物的版本。请使用老师确认的扫描图")
    pixels = cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.ndim!=2 or pixels.dtype != np.uint8:
        raise ValueError("需要 8 位单通道地图图像")
    return info,pixels,key


def is_reference(path):
    """Strictly equivalent Lab 9 raster, including unchanged metric geometry."""
    m,pixels,_ = read_map(path)
    ref,base,key = read_map(LAB9)
    if key != REFERENCE:
        return False
    scale = pixels.shape[0]//base.shape[0]
    if scale not in range(1,7) or pixels.shape != tuple(v*scale for v in base.shape):
        return False
    return (all(m[k]==ref[k] for k in ("negate","origin","occupied_thresh","mode"))
            and m["free_thresh"] in (ref["free_thresh"], .18)
            and abs(m["resolution"]*scale-ref["resolution"]) < 1e-10
            and np.array_equal(pixels, np.repeat(np.repeat(base,scale,0),scale,1)))


def preserve_unknown(copy):
    """Keep Nav2 trinary grey 205 unknown on reload. Only modify a session copy.

    ROS Humble writes 205 for unknown but loads 50/255 < .25 as free.
    Only act on a matching three-tone palette, never reinterpret a custom scale.
    """
    copy=Path(copy)
    if copy.resolve()==LAB9.resolve():
        raise ValueError("Do not change the original map")
    info,pixels,_=read_map(copy)
    if (info["negate"] or info["free_thresh"] <= 50/255 or not np.any(pixels==205)
            or not set(np.unique(pixels)).issubset({0,205,254,255})):
        return 0
    before=occupancy(info,pixels)
    updated=dict(info,free_thresh=.18)
    after=occupancy(updated,pixels)
    changed=(after!=before)
    if not (np.array_equal(changed,pixels[::-1]==205) and np.all(after[changed]==-1)):
        raise ValueError("Cannot preserve all grey cells safely")
    copy.write_text(yaml.safe_dump(updated,sort_keys=False))
    return int(changed.sum())


def subdivide(source, destination, scale):
    if type(scale)!=int or scale not in range(2,7):
        raise ValueError("Choose integer subdivision from 2 to 6")
    m,pixels,key = read_map(source)
    if pixels.size*scale*scale>4_000_000 or m["resolution"]/scale < .005:
        raise ValueError("这张图已经很细或过大，请用原图核对")
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=False)
    img=destination/"map.pgm"
    copy=destination/"map.yaml"
    fine=np.repeat(np.repeat(pixels,scale,0),scale,1)
    if not cv2.imwrite(str(img),fine):
        raise OSError("Cannot write map copy")
    copy.write_text(yaml.safe_dump(dict(m,image=img.name,resolution=m["resolution"]/scale),sort_keys=False))
    check,arr,_=read_map(copy)
    if (not np.array_equal(arr,fine) or check["origin"]!=m["origin"]
            or abs(check["resolution"]*scale-m["resolution"]) > 1.e-10):
        raise ValueError("地图副本核验失败")
    print(f"子格 {scale}×{scale}，分辨率 {check['resolution']:.5f} m，尺寸、原点、墙和未知区不变。源图 {key[:10]}")
    return copy


def occupancy(info,pixels):
    probability = (pixels if info["negate"] else 255-pixels)[::-1]/255.
    return np.where(probability>info["occupied_thresh"],100,
                    np.where(probability<info["free_thresh"],0,-1)).astype(np.int8)


def check_geometry(meta, info, shape):
    width = getattr(meta,"width",None) or getattr(meta,"size_x",None)
    height = getattr(meta,"height",None) or getattr(meta,"size_y",None)
    p,q = meta.origin.position,meta.origin.orientation
    if ((height,width) != shape or not abs(meta.resolution-info["resolution"])<1e-7
            or not math.dist([p.x,p.y], info["origin"][:2])<1e-5
            or not math.dist([q.x,q.y,q.z,abs(q.w)], [0.,0.,0.,1.])<1e-5):
        raise RuntimeError("在线地图的大小、分辨率或原点与选定文件不同。先停下，检查 localise 和地图")


def check_live(msg, path):
    info,pixels,key = read_map(path)
    if msg.header.frame_id != "map":
        raise RuntimeError("需要 map 坐标系")
    check_geometry(msg.info,info,pixels.shape)
    data = np.asarray(msg.data,dtype=np.int8)
    expected = occupancy(info,pixels).reshape(-1)
    if not np.array_equal(data,expected):
        raise RuntimeError("实时 /map 不是选定的地图，格子内容不同。不要继续")
    return key


def wait_map(node, path, timeout=7.):
    """The session must have one reliable map publisher matching the saved raster."""
    import rclpy
    from nav_msgs.msg import OccupancyGrid
    from rclpy.qos import QoSProfile, DurabilityPolicy
    received = []
    sub=node.create_subscription(OccupancyGrid,"/map",received.append,
        QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    try:
        stop=time.monotonic()+timeout
        while time.monotonic()<stop and rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.12)
            pubs=node.get_publishers_info_by_topic("/map")
            if len(pubs)>1:
                raise RuntimeError("不止一个 /map 发布者。关闭自己的旧定位或建图进程并核对共享域")
            if received and len(pubs)==1:
                key=check_live(received[-1],path)
                print(f"PASS: /map 与本轮选图逐格一致，指纹 {key[:12]}", flush=True)
                return key
        raise RuntimeError("没有取得 /map，请先启动 localise 并核对 ROS 域")
    finally:
        node.destroy_subscription(sub)


def square_margin(info,pixels,pose,half):
    """Signed separating-axis margin between the padded pose and closed wall cells."""
    return _cell_margin(info, occupancy(info, pixels), pose, half)


def track_margins(info, pixels, poses, half):
    """Use one map snapshot for all poses, without caching across live updates."""
    cells = occupancy(info, pixels)
    return [_cell_margin(info, cells, p, half) for p in poses]


def _cell_margin(info, cells, pose, half):
    x,y,yaw = pose
    if not all(math.isfinite(v) for v in (x,y,yaw,half)) or half<=0:
        raise ValueError("Invalid pose or footprint")
    r=info["resolution"]
    x0,y0,_=info["origin"]
    height,width=cells.shape
    c,s=math.cos(yaw),math.sin(yaw)
    margin=min(x-x0,y-y0,x0+width*r-x,y0+height*r-y) - half*(abs(c)+abs(s))
    # Work on a crop to avoid expanding the complete unknown region of a fine map.
    ix,iy=math.floor((x-x0)/r),math.floor((y-y0)/r)
    n=math.ceil((math.sqrt(2)*half+.15)/r)+1
    if not (0<=ix<width and 0<=iy<height):
        return margin
    xa,ya=max(0,ix-n),max(0,iy-n)
    rows,cols=np.nonzero(cells[ya:iy+n+1,xa:ix+n+1]!=0)
    if not rows.size:
        return min(margin,.10)
    dx=x0+(cols+xa+.5)*r-x
    dy=y0+(rows+ya+.5)*r-y
    box=half*(abs(c)+abs(s))+r/2
    edge=half+(abs(c)+abs(s))*r/2
    gaps=np.maximum.reduce((np.abs(dx)-box,np.abs(dy)-box,np.abs(c*dx+s*dy)-edge,
                             np.abs(-s*dx+c*dy)-edge))
    return float(min(margin,.10,gaps.min()))


def footprint_halves():
    """Bare and padded half-widths in metres, shared by localisation and navigation."""
    tuning = yaml.safe_load((ROOT/"task1/config/nav_tuning.yaml").read_text())
    body, extra = tuning["body_radius_m"], tuning["body_clearance_m"]
    if not (body > 0 and extra >= 0 and math.isfinite(body + extra)):
        raise ValueError("Invalid footprint dimensions")
    return body, body + extra


def _padded_half():
    return footprint_halves()[1]


def start_hint(info, pixels, pose):
    """A static placement suggestion for the person setting down the car.

    Test the recorded heading and a small variation either way. These are
    alternative placements, never a pose update, a move or a route.
    """
    cells = occupancy(info, pixels)
    half = _padded_half()
    gap = _cell_margin(info, cells, pose, half)
    if gap >= .03 or gap < -.06:
        return ""
    x, y, yaw = pose
    sides = ("正前方", "左前方", "左侧", "左后方", "正后方", "右后方", "右侧", "右前方")
    for cm in (4, 6, 8, 10):
        options = []
        for i, side in enumerate(sides):
            direction = yaw + i * math.pi / 4
            u, v = x + cm/100 * math.cos(direction), y + cm/100 * math.sin(direction)
            worst = min(_cell_margin(info, cells, (u,v,yaw+math.radians(a)),half)
                        for a in (-8, 0, 8))
            options.append((worst, side))
        spare, side = max(options)
        if spare >= .04 and spare-gap >= .025:
            amount = "不足 1 mm" if abs(gap)<.001 else f"约 {abs(gap)*100:.1f} cm"
            detail = "带余量车身压到边界" if gap<=0 else "带余量车身离边界"
            return (f"起点 A 在静态图上{detail}{amount}。若定位正确、现场允许调整起点，"
                    f"停稳后可往车的{side}重新摆放约 {cm} cm，车头方向不变，再重新定位。"
                    f"新摆位图上预计余量约 {spare*100:.1f} cm，未计入现场障碍。")
    return ""


def station_margins(path, points):
    """Static-only padded footprint margins, capped at 10 cm. Never move a stop."""
    info, pixels, _ = read_map(path)
    half = _padded_half()
    return {name: square_margin(info,pixels,pose,half) for name,pose in points.items()}


def station_clearance(path, points):
    """Check the measured heading as well as the centre. A path may end with a turn."""
    return {name: gap>0 for name,gap in station_margins(path, points).items()}


def reading_hint(path, points):
    """Compare one alternative for each tight reading stop, as advice only."""
    candidates = {}
    for key, (x,y,yaw) in points.items():
        if key not in ("B1","B2","B3"):
            continue
        candidates[key] = (x,y,yaw)
        candidates[key+"_back"] = (x-.08*math.cos(yaw), y-.08*math.sin(yaw), yaw)
    if candidates:
        margins = station_margins(path, candidates)
        for key in ("B1","B2","B3"):
            if key in margins and margins[key] < .03 and margins[key+"_back"] >= .05:
                yield (f"{key} 静态带余量车身间隙约 {100*margins[key]:.1f} cm。若反复受阻，"
                       f"可从原读牌点沿车尾方向约 8 cm 处核对（图上约 {100*margins[key+'_back']:.1f} cm）。"
                       "如可调整站位，先看自动选点预览。只在原点不合适且现场允许时重录。未更改坐标。")


if __name__=="__main__":
    import os
    import rclpy
    rclpy.init()
    node=rclpy.create_node("field_map_check")
    try:
        wait_map(node,Path(os.environ["MAP"]))
    except (RuntimeError,ValueError,OSError) as exc:
        raise SystemExit(str(exc))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
