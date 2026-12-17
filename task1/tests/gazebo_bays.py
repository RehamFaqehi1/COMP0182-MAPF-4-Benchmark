"""Isolated Gazebo pair placements. Coordinates are only for spawning and judging."""
from pathlib import Path
import sys
import json
import math
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_gazebo_locate as bench


def cases(atlas, info, pixels, rng, n):
    def at(x,y,deg):
        return [*(bench.CENTRE + bench.FRAME @ [x,y]), bench.ROTATION+math.radians(deg)]
    if n==0:
        turn=next(bench.sideways_cases(bench.np.random.default_rng(1215218),1))[1]
        still=at(-.675,-.78,90)
        yield "turn_A",turn,still,"auto"
        yield "turn_B",still,turn,"auto"
    for i in range(n):
        d=.78 if i==0 else rng.uniform(.72,.96)
        def bay(x,top=False):
            for _ in range(50):
                dx, angle=(0.,0.) if not i else (rng.uniform(-.015,.015),rng.uniform(-4.,4.))
                p = at(x+dx, d if top else -d, (-90 if top else 90)+angle)
                if bench.square_margin(info,pixels,p,.15)>0:
                    return p
            raise ValueError("No valid bay sample")
        yield f"LL_UR_{i}",bay(-.675),bay(.685,True),"auto"
        yield f"LL_UL_{i}",bay(-.675),bay(-.675,True),"auto"
        yield f"UR_LR_{i}",bay(.685,True),bay(.685),"auto"
        yield f"LR_UL_{i}",bay(.685),bay(-.675,True),"auto"


if __name__=="__main__":
    if "--private" not in sys.argv:
        sys.exit(bench.private_gazebo(__file__, ["--pair", *sys.argv[1:]]))
    original = bench.amcl_trial
    def active(*args,**kwargs):
        return original(*args,**kwargs,seek=True)
    exercise = bench.run_exam
    def judge(args,box):
        status=exercise(args,box)
        report=json.loads((box/"results.json").read_text())
        expected=4*args.n if args.n else 2
        if not args.n:
            for case in report["trials"]:
                name=bench.CAR if case["location"]=="turn_A" else bench.PEER
                view=case["robots"][name].get("view",{})
                if (not view.get("commanded") or abs(view.get("measured_yaw",0))<.1
                        or view.get("zero_requests")!=5):
                    raise AssertionError("missing turn or stop requests")
        return status or int(report["pairs_verified"]!=expected)
    with patch.object(bench,"pair_cases",cases), patch.object(bench,"amcl_trial",active), \
            patch.object(bench,"run_exam",judge):
        sys.exit(bench.main())
