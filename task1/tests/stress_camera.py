"""Reproducible *synthetic* stress tests for the Lab 7 Python detector.

No camera, map, actual robots or recorded frames. Feed the same detections into
a single-frame rule and the mission's real confirmation code. Do not interpret
synthetic trials as probabilities of field failures.
"""
import argparse
import csv
from pathlib import Path
from runpy import run_path

import cv2
import numpy as np

LAB = Path(__file__).resolve().parents[1]
detect = run_path(str(LAB/"exercises/aruco_reader.py"))["detect_markers"]
confirm = run_path(str(LAB/"packages/mission/mission/marker_reader.py"))["_confirmed_marker"]
LABELS = {7:"banana",23:"apple",42:"strawberry"}
CASES = ["front", "oblique", "blur", "covered", "interrupt", "two", "distractor", "other_only"]
WIDTHS = [18, 32, 48, 72]
SEED = 182
N_FRAMES = 8
FREQUENCY = 10


def make_marks():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    draw = getattr(cv2.aruco,"generateImageMarker",None) or cv2.aruco.drawMarker
    return {k:draw(dictionary,k,120) for k in LABELS}


def marker(frame, src, rng, x, side, slant, covered):
    # A planar marker with four jittered corner projections in a 320x200 crop.
    y = 100+rng.uniform(-4,4)
    w, h = side/2, side/2
    x += rng.uniform(-3,3)
    u = side*.30 if slant else 0.
    pts = np.float32([(x-w+u,y-h+u*.55), (x+w-u*.5,y-h),
                      (x+w-u*.5,y+h), (x-w+u,y+h-u*.55)])
    pts += rng.uniform(-.6,.6,(4,2)).astype(np.float32)
    dst = cv2.getPerspectiveTransform(np.float32([(0,0),(119,0),(119,119),(0,119)]),pts)
    image = cv2.warpPerspective(src, dst, (320,200), borderValue=255)
    if covered:
        # A light obstruction across the right edge and border.
        image[:,int(x+.25*side):] = 255
    np.minimum(frame, image, out=frame)


def sequence(marks, key, case, width, seed):
    rng = np.random.default_rng(seed)
    other = {7:23,23:42,42:7}[key]
    frames = []
    for i in range(N_FRAMES):
        frame = np.full((200,320),255,np.uint8)
        if case == "other_only" or (case=="distractor" and i==0):
            marker(frame,marks[other],rng,210,width,False,False)
        elif case != "interrupt" or i not in (1,3):
            marker(frame,marks[key],rng,115,width,case=="oblique",case=="covered")
            if case=="two":
                marker(frame,marks[other],rng,225,width,False,False)
        sigma = rng.uniform(1.7,2.4) if case=="blur" else rng.uniform(.45,.75)
        frame = cv2.GaussianBlur(frame,(0,0),sigma)
        noisy = (frame*.8+25+rng.normal(0.,6.,frame.shape)).clip(0,255).astype(np.uint8)
        ids, _ = detect(cv2.cvtColor(noisy,cv2.COLOR_GRAY2BGR),"DICT_4X4_50")
        ns = 10**9+int((i+1)*10**9/FREQUENCY)
        frames.append(dict(ids=ids,labels=[LABELS.get(j,"?") for j in ids],
                           source_stamp_ns=ns, clock_now_ns=ns+10**7, received_age_s=.01,
                           status="LIVE" if ids else "NO_MARKER"))
    return frames


def evaluate(frames, correct, count):
    result = confirm(frames,10**9,count,1.,expected=LABELS)
    if result is None:
        return "refused"
    return "target" if result[0] == correct else "other"


def write(file,rows):
    with file.open("x",newline="",encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(out):
    if out.exists():
        raise ValueError("Use a new output directory")
    cv2.setNumThreads(1)
    marks = make_marks()
    rows, summary = [], []
    for case in CASES:
        for side in WIDTHS:
            tests = []
            for key in LABELS:
                for j in range(8):
                    # Shared random seed by size, sign and repeat across conditions.
                    seed = SEED*1000000+side*1000+key*10+j
                    frames = sequence(marks,key,case,side,seed)
                    tests.append(dict(mode="SYNTHETIC",case=case,nominal_px=side,station_id=key,
                                 seed=seed,ids="|".join(" ".join(map(str,z["ids"])) or "-" for z in frames),
                                 one=evaluate(frames,key,1),three=evaluate(frames,key,3),opencv=cv2.__version__))
            rows.extend(tests)
            summary.append(dict(case=case,nominal_px=side,sequences=len(tests),
                       **{k+"_"+label:sum(t[k]==label for t in tests)
                          for k in ("one","three") for label in ("target","other","refused")}))
    out.mkdir(parents=True,exist_ok=False)
    write(out/"sequences.csv",rows)
    write(out/"summary.csv",summary)
    print(f"{len(rows)} synthetic sequences of {N_FRAMES} frames with OpenCV {cv2.__version__}.")
    print("target = designated station ID, other = another accepted ID, refused = no decision.")
    for case in CASES:
        g=[r for r in rows if r["case"]==case]
        print(case, " ".join(str([sum(r[m]==key for r in g) for key in ("target","other","refused")])
                             for m in ("one","three")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args().out)
