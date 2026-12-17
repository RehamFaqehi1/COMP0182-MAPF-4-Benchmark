"""Best-effort, single-host display feed. Never accepts a command or calls ROS."""
import hashlib
import json
import os
import socket


def channel(session, robot, domain, key):
    # Linux abstract namespace, local to this user and the WSL network namespace.
    tag = json.dumps([os.getuid(), session, robot, str(domain), key]).encode()
    return b"\0comp0182-" + hashlib.sha256(tag).hexdigest().encode()


def one(data, *, history=False):
    def room(s):
        return "B" + s[-1] if s else None

    short = "requested_B1" in data
    order = ["B1"] if short else [room(s) for s in data.get("visit_order", ("room_1","room_2","room_3"))]
    views = {"B1": data["requested_B1"]} if short else {
        room(k): v for k,v in data.get("view_poses",{}).items()
    }
    events = [[v["t_s"],"A","arrived",str(i+1)] for i,v in enumerate(data.get("arrivals",[]))]
    signs = [[v["t_s"],room(v["room"]), v["label"], int(v["marker_id"]),
              len(v["image_stamps_ns"])] for v in data.get("signs",[])]
    end = data.get("duration_s")
    done = end is not None or data.get("phase")=="camera_preflight"
    return dict(short=short,order=order,views=views,target=data.get("target"),signs=signs,
                events=events,track=data["track"] if history else data["track"][-5:],
                end=end,done=done,ok=done and data.get("success") is True)


def send(file, data):
    """Drop the update when the viewer is closed or slow. No filesystem or IP endpoints."""
    meta = data.get("survey") or data
    if data.get("mode")!="REAL" or not meta.get("session"):
        return
    where = channel(meta["session"],data["robot"],meta["domain"],meta["map_sha256"])
    payload=one(data)
    payload.update(run=file.parent.name+"/"+file.name)
    with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM|socket.SOCK_NONBLOCK) as stream:
        stream.sendto(json.dumps(payload,allow_nan=False,separators=(",",":")).encode(),where)
