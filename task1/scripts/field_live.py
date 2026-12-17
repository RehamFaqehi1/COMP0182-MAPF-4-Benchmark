"""Local read-only display of measured TF and progress, never a motion or stop interface."""
import csv
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
import re
import socket
import time

from field_map import read_map
from field_replay import region
from field_signal import channel


def script_data(obj):
    return (json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":"))
            .replace("&",r"\u0026").replace("<",r"\u003c").replace(">",r"\u003e"))


def rows(path):
    """A partially written last line is not a sample."""
    if not path.is_file():
        return
    text=path.read_text(encoding="utf-8")
    yield from csv.DictReader(io.StringIO(text[:text.rfind("\n")+1]))


def pair_frame(folder,profile=None):
    """Read complete rows only. A SIM archive may only be used by the offline demo."""
    file=folder/"summary.json"
    if not file.is_file():
        return None
    data=json.loads(file.read_text(encoding="utf-8"))
    meta=data["details"]
    if profile is None:
        if data["mode"]!="SIM":
            raise ValueError("演示必须使用 Gazebo 记录")
    elif (data.get("mode")!="REAL" or meta.get("session")!=profile["session"] or
            data.get("robots")!=dict(zip("AB",profile["robots"])) or
            str(meta.get("domain"))!=str(profile["domain"]) or
            meta.get("map_sha256")!=profile["map_sha256"]):
        raise ValueError("轮次的车辆顺序、域、场次或地图不一致。请核对双车轮次")
    track=[]
    for row in rows(folder/"tf.csv"):
        pt=[round(float(row[k]),4) for k in ("t_s","ax","ay","bx","by")]
        if (not all(map(math.isfinite,pt)) or pt[0]<0 or (track and pt[0]<track[-1][0])):
            raise ValueError("双车轨迹时间或位置异常")
        track.append(pt)
    events=[]
    for r in rows(folder/"events.csv"):
        detail=r["detail"]
        # Drop arbitrary diagnostic text such as paths and middleware errors.
        if not re.fullmatch(r"[0-9A-Za-z .+/-]{0,60}",detail):
            detail=""
        action=r["event"] if re.fullmatch("[a-z_]{1,30}",r["event"]) else "other"
        events.append([float(r["t_s"]),r["agent"],action,detail])
    options=folder/"options.json"
    paths=json.loads((folder/"plan.json").read_text(encoding="utf-8"))
    candidates=[v["paths"] for v in json.loads(options.read_text(encoding="utf-8"))] if options.is_file() else [paths]
    end=data.get("duration_s")
    done=end is not None or data.get("reason") not in ("incomplete","",None)
    return dict(track=track,events=events,options=candidates,
                done=done,ok=done and data.get("success") is True,end=end)


class Receiver:
    """Last five readings repeated in each packet. Stop drawing if progression stops."""
    def __init__(self,profile):
        self.stream=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
        self.stream.setblocking(False)
        self.state=None
        self.run=None
        self.retired=set()
        try:
            self.stream.bind(channel(profile["session"],profile["robots"][0],
                                      profile["domain"],profile["map_sha256"]))
        except OSError as exc:
            self.close()
            raise RuntimeError("同一场次只开一份看板。请检查另一个终端") from exc

    def close(self):
        self.stream.close()

    def poll(self):
        for _ in range(32):
            try:
                msg=json.loads(self.stream.recv(32768))
            except BlockingIOError:
                break
            key=msg.pop("run")
            if key in self.retired:
                continue
            if self.run!=key:
                if self.run is not None:
                    self.retired.add(self.run)
                self.run=key
                self.state=None
            past=self.state["track"] if self.state else []
            if self.state and (self.state["done"] or (
                    past and (not msg["track"] or msg["track"][-1][0]<past[-1][0]))):
                continue
            fresh=[]
            for pt in msg["track"]:
                if len(pt)!=4 or not all(map(math.isfinite,pt)) or pt[0]<0:
                    raise ValueError("轨迹位置不完整")
                if not fresh or pt[0]>fresh[-1][0]:
                    if not past or pt[0]>past[-1][0]:
                        fresh.append(pt)
            past.extend(fresh)
            self.state=dict(msg,track=past)
        return self.state


def render(info,pixels,profile,trial=None,examples=None):
    config=dict(arena=region(info,pixels),names=profile["robots"],session=profile["session"],
                trial=trial,map=profile["map_sha256"][:12],examples=examples)
    return Path(__file__).with_suffix(".html").read_text(encoding="utf-8").replace(
        "@@SETTINGS@@",script_data(config))


def compact(frame):
    """Calculate statistics before thinning the visible trace for Windows file sharing."""
    trace=frame["track"]
    stats={}
    if trace:
        if len(trace[0])==5:
            stats["nearest"]=min(math.dist(p[1:3],p[3:5]) for p in trace)
        else:
            stats["metres"]=sum(math.dist(a[1:3],b[1:3]) for a,b in zip(trace,trace[1:])
                                if b[0]-a[0]<1)
    stride=max(1,math.ceil(len(trace)/480))
    return dict(frame,track=trace[:-1:stride]+trace[-1:],**stats)


def save_frame(folder,seq,frame):
    tmp=folder/"pulse.tmp"
    tmp.write_text("window.receive("+script_data([seq,frame])+");\n",encoding="utf-8")
    tmp.replace(folder/"pulse.js")


def follow(profile,folder,lab8,trial,open_file):
    """Single writer, static browser page. No server, permissions or network ports."""
    info,pixels,key=read_map(folder/"arena/map.yaml")
    if profile["map_sha256"]!=key:
        raise ValueError("场次地图已变更")
    receiver=None
    if trial is None:
        receiver=Receiver(profile)
        read=receiver.poll
    else:
        run=lab8/"results/runs"/("REAL_"+profile["session"]+"_"+trial)
        def read():
            return pair_frame(run,profile)
    try:
        out=folder/"live"/datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True)
        page=out/"index.html"
        page.write_text(render(info,pixels,profile,trial),encoding="utf-8")
        seq=0
        save_frame(out,seq,None)
        print("只读本场任务。请保留这个终端，另开窗口执行任务。Ctrl+C 只会关闭看板，不会停车。")
        open_file(page)
        previous=None
        while True:
            try:
                frame=read()
                if frame:
                    frame=compact(frame)
                encoded=script_data(frame)
                if encoded!=previous:
                    seq+=1
                    save_frame(out,seq,frame)
                    previous=encoded
            except (PermissionError,FileNotFoundError,json.JSONDecodeError):
                # Writer rotating its log, or a sharing violation. Never send a false heartbeat.
                pass
            time.sleep(.32)
    except KeyboardInterrupt:
        print("已关闭看板。车辆控制和任务终端继续独立运行。")
    finally:
        if receiver:
            receiver.close()
