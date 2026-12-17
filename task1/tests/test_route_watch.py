"""Deterministic stationary observations. Never opens the robot network."""
import contextlib
import io
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import cv2
import numpy as np
import yaml

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB/"scripts"), str(LAB/"exercises")]
from route_watch import advice, returns_at, same_view, watch
from field_map import read_map
from field_review import diagnose


class ObservationChecks(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root/"map.yaml"
        self.path.write_text(yaml.safe_dump(dict(
            mode="trinary", image="m.pgm", resolution=.05, origin=[0., 0., 0.],
            free_thresh=.18, occupied_thresh=.65, negate=0)))
        walls = np.zeros((40,50), np.uint8)
        walls[[0,-1],:] = 254
        walls[:,[0,-1]] = 254
        cv2.imwrite(str(self.root/"m.pgm"), np.flipud(254-walls))
        self.walls = walls
        self.key = read_map(self.path)[2]
        self.pose = [.425,1.025,0.]
        self.stop = [2.025,1.025,0.]

    def sample(self, index, blocked=False, *, past=False, pose=None, issue=None):
        a = self.walls.copy()
        if blocked:
            a[1:-1,25] = 254
        origin = NS(position=NS(x=0.,y=0.),orientation=NS(x=0.,y=0.,z=0.,w=1.))
        grid = NS(metadata=NS(size_x=50,size_y=40,resolution=.05,origin=origin),
                  data=a.ravel(),header=NS(frame_id="map"))
        pose = pose or list(self.pose)
        t = (index+1)*10**9
        rays = np.asarray([[.425,1.025,j,2.425 if past else 1.275,1.025] for j in range(5)])
        obs = dict(pose=pose,rays=rays,hits=rays[:,3:],map_ns=t+450000000,
                   stamps=[t+k*100000000 for k in range(5)])
        leg = dict(start="A", end="B1", error="No path" if blocked else "",
                   path=[] if blocked else [[x,20] for x in range(8,41)])
        report = dict(legs=[leg], points=dict(A=pose,B1=list(self.stop)),
                      resolution_m=.05,origin=[0.,0.],start_error=dict(ok=True),ready=not blocked)
        diagnose(grid,report,self.path,obs["hits"])
        if issue:
            leg["issue"] = issue
        return grid,report,obs

    def check_sequence(self, samples):
        calls = iter(samples)
        with contextlib.redirect_stdout(io.StringIO()):
            return watch(lambda:next(calls),self.path)

    def test_fresh_grids_can_retain_the_same_valid_camera_stops(self):
        from route_watch import stationary_preview
        from scout import ViewBlocked

        for failure in (None, "view", "route"):
            with self.subTest(failure=failure):
                grids = [self.sample(i) for i in range(3)]
                calls = []
                def compute(grid, *args, observation, locked=None, **kwargs):
                    i = next(k for k, t in enumerate(grids) if t[0] is grid)
                    self.assertIs(observation, grids[i][2])
                    calls.append((i, locked and locked["choice"]))
                    if i == 1 and locked:
                        if failure == "view":
                            raise ViewBlocked("B1", " blocked")
                        if failure == "route":
                            return dict(ready=False)
                    option = locked["choice"] if locked else min(i, 1)+1
                    result = grids[i][1]
                    result["scout"] = dict(ordered=True, choice=option)
                    result["points"]["B1"][0] += option * .04
                    return result
                with patch.dict(sys.modules, check_mission_config=NS(preview=compute)):
                    plan = stationary_preview((), {}, "corridor", scout=True)
                frames = iter(grids)
                def take():
                    grid, _, obs = next(frames)
                    return grid, plan(grid, obs), obs
                with contextlib.redirect_stdout(io.StringIO()):
                    _, report, _ = watch(take, self.path)
                self.assertTrue(report["ready"])
                self.assertTrue(report["scout"]["retained"])
                self.assertEqual(calls, [(0,None),(1,1)] + ([(1,None),(2,2)] if failure else []))
                self.assertEqual(len(report["watch"]["samples"]), 3 if failure else 2)

    def test_obstructed_reading_line_never_falls_back_to_a_drive_approval(self):
        from route_watch import stationary_preview
        from scout import ViewBlocked
        def compute(grid, *args, scout=False, **kwargs):
            if scout:
                raise ViewBlocked("B2", " 视线被挡")
            return dict(ready=True)
        with patch.dict(sys.modules, check_mission_config=NS(preview=compute)):
            plan = stationary_preview((), {}, "corridor", scout=True)
        report = plan(None, {})
        self.assertFalse(report["ready"])
        self.assertEqual(report["view_blocked"], "B2")

    def test_ahead_scan_waits_for_laptop_without_changing_stamps_or_limits(self):
        from route_watch import wait_for_scan, recent
        samples=[self.sample(i) for i in range(2)]
        for _,_,obs in samples:
            stamps=list(obs["stamps"])
            now=stamps[-1]-315_000_000
            obs["map_ns"]=now
            with self.assertRaises(RuntimeError):
                recent(obs,now,1.)
            def spin(seconds):
                nonlocal now
                now+=int(seconds*1e9)
            self.assertEqual(wait_for_scan(stamps[-1],lambda:now,spin),.315)
            self.assertGreaterEqual(now,stamps[-1])
            obs["map_ns"]=now
            recent(obs,now,1.)
            self.assertEqual(stamps,obs["stamps"])
            with self.assertRaises(RuntimeError):
                recent(obs,now+3_000_000_000,1.)
        self.assertTrue(self.check_sequence(samples)[1]["ready"])
        self.assertEqual(wait_for_scan(1000,lambda:2000,self.fail),0.)
        with self.assertRaisesRegex(RuntimeError,"超前"):
            wait_for_scan(2_000_000_000,lambda:1_400_000_000,self.fail)

    def test_direction_follows_car_not_map_or_screen(self):
        from route_watch import bearing
        for yaw,word in [(0.,"正前方"),(np.pi/4,"右前方"),(np.pi/2,"正右侧"),
                         (np.pi,"正后方"),(-np.pi/2,"正左侧"),(-np.pi/4,"左前方")]:
            text=bearing([.4,.4,yaw],[.83,.4])
            self.assertIn(word,text)
            self.assertIn("43 cm",text)
        self.assertIn("接近",bearing([0.,0.,0.],[.02,0.]))

    def test_five_beams_are_not_five_frames(self):
        _,_,sample=self.sample(1,True)
        rays=sample["rays"]
        self.assertEqual(returns_at([1.275,1.025],rays),(5,0))
        self.assertEqual(returns_at([1.275,1.025],np.repeat(rays[:1],32,axis=0)),(1,0))
        self.assertEqual(returns_at([1.075,1.025],rays),(0,5))
        self.assertEqual(returns_at([1.675,1.025],rays),(0,0))
        both=np.vstack([rays,self.sample(2,True,past=True)[2]["rays"]])
        self.assertEqual(returns_at([1.275,1.025],both),(5,0))

    def test_blocked_then_open_keeps_the_old_grid_and_needs_two_good(self):
        samples=[self.sample(i,b) for i,b in enumerate([True,True,False,False])]
        first=bytes(samples[0][0].data)
        _,result,obs=self.check_sequence(samples)
        self.assertTrue(result["ready"])
        self.assertEqual(first,obs["history"]["costs_0"].tobytes())
        self.assertEqual(first,bytes(samples[0][0].data))
        self.assertEqual(len(result["watch"]["samples"]),4)
        self.assertIn("末两次","".join(advice(result["watch"])))

    def test_one_good_between_blocks_or_at_end_cannot_pass(self):
        for status in ([True,False,True,False],[False,True,False,True]):
            _,result,_=self.check_sequence([self.sample(i,b) for i,b in enumerate(status)])
            self.assertFalse(result["ready"])

    def test_last_good_frame_does_not_hide_a_previous_obstruction(self):
        _,r,_=self.check_sequence([self.sample(i,b) for i,b in enumerate([1,0,1,0])])
        clues="".join(advice(r["watch"]))
        self.assertIn("第 3 次",clues)
        self.assertIn("#3.1",clues)
        self.assertIn("正前方",clues)
        self.assertIn("实物",clues)
        self.assertFalse(r["ready"])

    def test_too_slow_solve_invalidates_the_observations(self):
        from route_watch import recent
        _,_,obs=self.sample(0)
        recent(obs,2_000_000_000,6)
        for now,t in [(1_000_000_000,1),(3_920_000_000,10),(2_000_000_000,31)]:
            with self.assertRaises(RuntimeError):
                recent(obs,now,t)

    def test_rays_passing_through_never_clear_an_obstacle(self):
        for past,expected in [(False,"实物"),(True,"旧占用")]:
            _,result,_=self.check_sequence([self.sample(i,True,past=past) for i in range(4)])
            self.assertFalse(result["ready"])
            mark=result["watch"]["samples"][0]["marks"][0]
            self.assertEqual(mark["where"],"A→B1")
            self.assertIn(expected,"".join(advice(result["watch"])))

    def test_obstruction_works_with_only_installed_ros_and_scripts(self):
        with patch.dict(sys.modules, {"corridor_planner": None}):
            _, r, _ = self.check_sequence([self.sample(i, True) for i in range(4)])
        self.assertFalse(r["ready"])
        self.assertIn("实物","".join(advice(r["watch"])))

    def test_nonadvancing_scans_or_costmap_or_new_map_fail_closed(self):
        for change in ["time","scan","lag","map"]:
            samples=[self.sample(0),self.sample(1)]
            _,b,obs=samples[-1]
            if change=="time":
                obs["map_ns"]=samples[0][2]["map_ns"]
            elif change=="scan":
                obs["stamps"]=samples[0][2]["stamps"]
            elif change=="lag":
                obs["map_ns"]+=4*10**9
            else:
                b["map_sha256"]="foreign"
            with self.assertRaises(RuntimeError):
                self.check_sequence(samples)

    def test_drift_or_static_conflict_stops_without_more_observations(self):
        for pose in ([.47,1.025,0.],[.425,1.025,.12]):
            _,r,_=self.check_sequence([self.sample(0),self.sample(1,pose=pose)])
            self.assertFalse(r["ready"])
            self.assertIn("位置或朝向",r["watch"]["stop"])
        _,r,_=self.check_sequence([self.sample(0,True,issue="static_footprint")])
        self.assertFalse(r["ready"])

    def test_different_order_stop_and_detour_reset_continuity(self):
        a=self.sample(0)[1]
        for change in ["route","order","stop","occluded"]:
            b=self.sample(1)[1]
            if change=="route":
                b["legs"][0]["path"][6][1]+=3
            elif change=="order":
                b["legs"][0]["end"]="B2"
            elif change=="stop":
                b["points"]["B1"][0]+=.04
            else:
                b["view_blocked"]="B1"
            self.assertFalse(same_view(a,b))
            self.assertFalse(same_view(b,a))

    def test_geometry_and_station_set_must_match_both_ways(self):
        a=self.sample(0)[1]
        for change in (dict(origin=[-.05,0]), dict(resolution_m=.01), dict(method="other"),
                       dict(points={"A":a["points"]["A"]})):
            b={**a,**change}
            self.assertFalse(same_view(a,b))
            self.assertFalse(same_view(b,a))

    def test_open_but_changing_corridors_show_previous_line_and_no_ticket(self):
        samples=[self.sample(i) for i in range(4)]
        for i,(_,r,_) in enumerate(samples):
            r["legs"][0]["path"][12][1]+=3*(i%2)
        _,r,_=self.check_sequence(samples)
        self.assertFalse(r["ready"])
        self.assertFalse(r["watch"]["accepted"])
        self.assertIn("15.0 cm",r["watch"]["stop"])
        self.assertEqual(r["legs"][0]["reviewed_path"][12][1],20)

    def test_short_interlock_no_ticket_after_unstable_view(self):
        from first_leg import review
        grid,r,obs=self.check_sequence([self.sample(i,b) for i,b in enumerate([1,1,1,0])])
        self.assertFalse(r["ready"])
        r["reachable"]=True
        with patch.dict(os.environ,FIELD_WATCH="1"), patch("route_watch.live",return_value=(grid,r,obs)), \
                patch("check_mission_config.save_preview"),patch("field_review.advice",return_value=[]):
            data = dict(mode="REAL",robot="tb_fake",start=self.pose,goal=self.stop,session="k",
                        map_sha256=self.key,domain="44",route="corridor")
            with self.assertRaisesRegex(RuntimeError,"连续"):
                review(data,self.root)
        self.assertFalse((self.root/"ticket.json").exists())

    def test_guided_review_only_for_matching_private_sim(self):
        import json
        from check_mission_config import sim_review
        _,r,_=self.check_sequence([self.sample(0),self.sample(1)])
        r.update(mode="SIM",robot="tb_exam")
        with patch.dict(os.environ, {"USE_SIM_TIME":"true","LAB7_ARENA_SIM":"1",
                        "LAB7_SIM_REVIEW":"1","MAP":str(self.path)},clear=True):
            with patch("check_mission_config.Path.read_text", return_value=json.dumps(r)), \
                    patch("field_map.read_map", return_value=(None,None,self.key)):
                self.assertEqual(sim_review("tb_exam")["mode"], "SIM")
                with self.assertRaises(RuntimeError):
                    sim_review("tb_other")
                for flags in ({"USE_SIM_TIME":"false"},{"FIELD_SESSION":"real"},{"LAB7_ARENA_SIM":""}):
                    with patch.dict(os.environ,flags), self.assertRaises(RuntimeError):
                        sim_review("tb_exam")
                with patch("field_map.read_map",return_value=(None,None,"other")), self.assertRaises(RuntimeError):
                    sim_review("tb_exam")
            with patch.dict(os.environ,LAB7_SIM_REVIEW="0"):
                self.assertIsNone(sim_review("tb_exam"))

    def test_guided_reroute_cannot_dispatch_changed_path(self):
        from check_mission_config import check_sim_route
        _,r,_=self.check_sequence([self.sample(0),self.sample(1)])
        r.update(method="corridor",reachable=True)
        same=self.sample(2)[1]
        same.update(method="corridor",reachable=True)
        check_sim_route(r,same)
        for change in (dict(reachable=False), dict(method="shortest"), dict(scout={"version":1})):
            with self.assertRaises(RuntimeError):
                check_sim_route(r, {**same,**change})
        same["legs"][0]["path"][7][1]+=4
        with self.assertRaises(RuntimeError):
            check_sim_route(r,same)
