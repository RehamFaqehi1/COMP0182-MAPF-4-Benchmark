"""Synthetic tests for the shared Task 1 / Task 2 stationary locator."""
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from benchmark_localisation import DEFAULT, LASER, Simulator, evaluate, placement, symmetric
from field_map import occupancy, read_map
from global_localisation import Atlas, TrackingGuard, delta, in_map, merge_scans
import locate
from locate import fresh_solution, pose_of, Sensor, separate, WheelLock
from sign_wall import SignFrames, WALL_YAW, exclude_backwards, team_grid, wall_support


class GlobalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        info, pixels, _ = read_map(DEFAULT)
        grid = occupancy(info, pixels)
        cls.atlas = Atlas(info, grid)
        cls.sim = Simulator(info, grid, True)
        cls.p = [-1.66, -.44, 1.04]

    def points(self, pose):
        scans = self.sim.batch(pose, np.random.default_rng(87), "smooth")
        return merge_scans(scans, LASER)

    def test_heading_and_position_have_no_prior(self):
        for heading in (-math.pi+.001, -1., .85, math.pi-.002):
            p = [*self.p[:2], heading]
            fit = self.atlas.solve(self.points(p), LASER)
            self.assertTrue(fit["accepted"], fit)
            distance, angle = delta(fit["best"]["pose"], p)
            self.assertLess(distance, .025)
            self.assertLess(angle, .03)
        self.assertLess(delta([0,0,-math.pi+.001],[0,0,math.pi-.002])[1], .004)

    def test_declared_side_rejects_a_conflict_without_changing_the_winner(self):
        from benchmark_localisation import CENTRE, FRAME, ROTATION
        for x, bay, wrong in ((.69,"a1","a2"),(-.63,"a2","a1")):
            p=np.r_[CENTRE+FRAME@[x,-.87],ROTATION+math.pi/2+.08]
            pts=self.points(p)
            base=self.atlas.solve(pts,LASER)
            correct=self.atlas.solve(pts,LASER,bay=bay)
            conflict=self.atlas.solve(pts,LASER,bay=wrong)
            self.assertEqual(correct["best"],base["best"])
            self.assertEqual(conflict["best"],base["best"])
            self.assertTrue(correct["accepted"],correct["reason"])
            self.assertFalse(conflict["accepted"])
            self.assertIn("摆放不符",conflict["reason"])
            self.assertLess(delta(correct["best"]["pose"],p)[0],.025)
            reverse=[*p[:2],p[2]-math.pi]
            self.assertFalse(self.atlas.solve(self.points(reverse),LASER,bay=bay)["accepted"])
        info,pix,cells=symmetric()
        with self.assertRaisesRegex(ValueError,"实测图"):
            Atlas(info,cells).solve(pts,LASER,bay="a2")
        with self.assertRaises(ValueError):
            self.atlas.solve(pts,LASER,bay="a1",peer_xy=[.7,.2])

    def test_declared_bay_keeps_nearby_alternatives_and_does_not_rank_by_fruit(self):
        from benchmark_localisation import CENTRE, FRAME, ROTATION
        guesses = [dict(pose=np.r_[CENTRE+FRAME@[x,y],ROTATION+math.pi/2+turn])
                   for x,y,turn in ((.68,-.9,0),(-.65,-.86,0),(.6,-.51,.1),
                                    (.36,-.56,.5),(.75,-.9,math.pi))]
        keep,reason=self.atlas._start_choices("a1",guesses,list(range(len(guesses))))
        self.assertIsNone(reason)
        self.assertEqual(keep,[0,2,3])

    def test_noisy_start_heading_requires_perpendicular_runs(self):
        from global_localisation import _start_axis
        rng = np.random.default_rng(170)
        step = np.linspace(-.6, .6, 95)
        end = np.full_like(step, .6)
        corner = np.vstack([np.c_[step, end], np.c_[end, -step]])
        for angle in [-.18, .2]:
            c, s = math.cos(angle), math.sin(angle)
            noisy = corner @ np.array([[c, s], [-s, c]]) + rng.normal(0, .009, corner.shape)
            self.assertAlmostEqual(_start_axis(noisy), angle, delta=math.radians(.5))
            self.assertIsNone(_start_axis(noisy[:95]))
            self.assertIsNone(_start_axis(noisy[::3]))

    def test_combined_noise_repeats_calibration_and_shadow_across_frames(self):
        from benchmark_localisation import MIXED, start_lidar
        # 12 includes an occluding object plus a missing angular sector.
        args = MIXED, 12, 20261216, "a2"
        truth, scans, dist, _, _ = start_lidar(*args)
        again, replay, _, _, _ = start_lidar(*args)
        np.testing.assert_array_equal(truth, again)
        self.assertEqual(len(scans), 8)
        self.assertGreaterEqual(np.isinf(dist).sum(), 16)
        for frame, other in zip(scans, replay):
            np.testing.assert_array_equal(frame, other)
            self.assertTrue(np.isfinite(frame).all())
            self.assertTrue(90 < len(frame) <= 230)
        self.assertFalse(np.array_equal(scans[0], scans[-1]))

    def test_rescan_uses_new_beams_at_the_same_hidden_placement(self):
        from benchmark_localisation import MIXED, start_lidar
        # The second batch alone loses a section of the wall. Keep the
        # same sensor, wall offsets and occlusion for the next eight scans.
        args = MIXED, 8, 1850384, "a2"
        truth, scans, _, _, _ = start_lidar(*args, frames=16)
        _, first, _, _, _ = start_lidar(*args)
        for old, new in zip(first, scans):
            np.testing.assert_array_equal(old, new)
        info, pixels, _ = read_map(DEFAULT)
        atlas = Atlas(info, occupancy(info, pixels), signed_recheck=True)
        fits = [atlas.solve(merge_scans(scans[a:b], LASER), LASER, bay="a2")
                for a,b in ((0,5),(5,8),(8,11),(11,16))]
        self.assertEqual([f["accepted"] for f in fits], [True,False,True,True])
        self.assertTrue(locate.consistent_bay(fits[:2]))
        fresh_solution(*fits[-2:], previous=fits[:2])
        d, a = delta(truth, fits[-1]["best"]["pose"])
        self.assertLess(d, .05)
        self.assertLess(a, math.radians(5))

    def test_bay_jitter_alternates_robots_without_changing_the_map(self):
        from benchmark_gazebo_locate import CENTRE, FRAME, ROTATION, start_cases
        from field_map import square_margin
        info, pixels, _ = read_map(DEFAULT)
        before = pixels.copy()
        for pair in (False, True):
            def generate():
                return list(start_cases(info, pixels, np.random.default_rng(553), 10, pair=pair))
            samples = generate()
            self.assertEqual(generate(), samples)
            self.assertEqual(len(samples), 10)
            for i, row in enumerate(samples):
                self.assertEqual(row[0].split("_")[0], "right" if i % 2 else "left")
                if pair:
                    self.assertEqual(row[-1], "auto")
                for j, pose in enumerate(row[1:3] if pair else row[1:]):
                    x = .68 if (i+j) % 2 else -.63
                    offset = (pose[:2]-CENTRE)@FRAME - [x,-.96]
                    self.assertLessEqual(max(abs(offset)), .05)
                    self.assertLessEqual(abs(pose[2]-ROTATION-math.pi/2), math.radians(12))
                    self.assertGreater(square_margin(info, pixels, pose, .15), 0.)
        np.testing.assert_array_equal(before, pixels)

    def test_symmetric_box_and_one_visible_wall_are_not_enough(self):
        for case in ("alias", "blind"):
            result = list(evaluate(DEFAULT, case, 3, 614))
            self.assertFalse(any(r["accepted"] for r in result))
        with self.assertRaises(ValueError):
            self.atlas.solve(np.column_stack((np.ones(110), np.linspace(-1.,1.,110))))

    def test_untrusted_scan_and_transform(self):
        for p in (np.zeros((8,2)), np.full((360,2), np.nan), np.full((360,2), 9.)):
            with self.assertRaises(ValueError):
                self.atlas.solve(p)
        with self.assertRaises(ValueError):
            self.atlas.solve(self.points(self.p), [.8,0.])
        with self.assertRaises(ValueError):
            pose_of(NS(x=0,y=0), NS(x=0,y=0,z=0,w=0))
        for points in (np.tile(LASER,(100,1)), np.full((100,2), 1e20), np.full((1,2),np.nan)):
            with self.assertRaises(ValueError):
                self.atlas.measure([self.p], points, LASER)

    def test_unknown_is_never_a_wall(self):
        info, pix, grid = symmetric()
        grid[grid == 100] = -1
        with self.assertRaises(ValueError):
            Atlas(info, grid)
        grid[0,0] = 100
        atlas = Atlas(info, grid)
        xy = np.tile([.0, 1.2], (120,1))
        item = atlas.measure([[0,0,0]], xy, np.zeros(2))[0]
        self.assertEqual(item["wall_fraction"], 0.)

    def test_five_frames_reject_bad_ranges_and_preserve_missing_directions(self):
        p = self.points(self.p)
        bad = (p-LASER)*1.24+LASER
        v = merge_scans([p,p,bad,bad,p], LASER)
        self.assertTrue(np.allclose(v, p))
        with self.assertRaises(ValueError):
            merge_scans([p]*2, LASER)
        with self.assertRaises(ValueError):
            merge_scans([p[:60]]*5, LASER)
        with self.assertRaisesRegex(ValueError,"变化过大"):
            merge_scans([p, bad, p + .22*(p-LASER)/np.linalg.norm(p-LASER,axis=1)[:,None]], LASER)

    def test_temporal_bins_preserve_actual_bearings_and_scan_direction(self):
        for offset in (-.46, .29, .50):
            theta = np.deg2rad(np.arange(360)+offset)
            rays = np.c_[np.cos(theta),np.sin(theta)]+LASER
            got = merge_scans([rays,rays[::-1],rays],LASER)
            self.assertEqual(got.shape, (360,2))
            self.assertLess(np.max(np.min(np.linalg.norm(
                rays[:,None,:]-got[None,:,:],axis=2),axis=1)), 1e-8)
        extra = np.concatenate([rays, np.c_[np.cos(theta-.008),np.sin(theta-.008)]*2+LASER])
        fwd = merge_scans([extra]*3,LASER)
        back = merge_scans([extra[::-1]]*3,LASER)
        self.assertTrue(np.allclose(fwd,back))

    def test_lift_after_solves_blocks_the_send(self):
        s = Sensor.__new__(Sensor)
        s.name, s.target, s.extrinsic = "tb_a", self.p, LASER
        s.times = [100]
        s.report = {"estimates":[{"best":{"score":.92}}]}
        s.samples = [self.points(self.p)]
        s.matches_now(self.atlas)
        self.assertEqual(s.report["last_check"]["stamp_ns"],100)
        s.samples = [self.points([-.542,-1.114,1.9])]
        with self.assertRaisesRegex(RuntimeError,"未挪车"):
            s.matches_now(self.atlas)

    def test_direction_only_with_metric_map_and_matching_wall(self):
        info,pix,_ = read_map(DEFAULT)
        cells = occupancy(info,pix)
        for k in (1,2,3,4):
            m = dict(info, resolution=info["resolution"]/k)
            grid = np.repeat(np.repeat(cells,k,0),k,1)
            self.assertTrue(team_grid(m,grid))
            self.assertFalse(team_grid(dict(m,origin=[0,0,0]),grid))
            grid[-1,-1]=0 if grid[-1,-1] else 100
            self.assertFalse(team_grid(m,grid))
        cue = dict(bearing=0.,side_fraction=.11,stamps_ns=[1,2,3])
        self.assertTrue(exclude_backwards([0,0,WALL_YAW+math.pi],cue))
        self.assertFalse(exclude_backwards([0,0,WALL_YAW],cue))
        pts = np.column_stack((np.full(16,1.016),np.linspace(-.12,.12,16)))
        self.assertTrue(wall_support([0,0,WALL_YAW],pts,LASER,cue))
        for scale in (.01,.6):
            self.assertFalse(wall_support([0,0,WALL_YAW],pts,LASER,dict(cue,side_fraction=scale)))
        self.assertFalse(wall_support([0,0,WALL_YAW],pts*.6,LASER,cue))
        info,pix,cells = symmetric()
        with self.assertRaisesRegex(ValueError,"实测地图"):
            Atlas(info,cells).solve(self.points(self.p),LASER,sign=cue)

    def test_partner_can_eliminate_only_a_coincident_runner_up(self):
        from benchmark_localisation import CENTRE, FRAME, ROTATION
        from global_localisation import paired_anchor

        def measured(x,y,a):
            pose = np.r_[CENTRE + FRAME @ [x,y],ROTATION+a]
            samples = self.sim.batch(pose,np.random.default_rng(10885),"boxes")
            return pose, merge_scans(samples,LASER)
        _,a = measured(.685,-.78,math.pi/2)
        truth,b = measured(-.675,.78,-math.pi/2)
        cue = dict(bearing=0.,side_fraction=.05,stamps_ns=[1,2,3])
        first = self.atlas.solve(a,LASER,sign=cue)
        second = self.atlas.solve(b,LASER)
        self.assertTrue(first["accepted"])
        self.assertFalse(second["accepted"])
        xy = paired_anchor(second,first)
        self.assertIsNotNone(xy)
        checked = self.atlas.solve(b,LASER,peer_xy=xy)
        self.assertTrue(checked["accepted"],checked["reason"])
        self.assertEqual(checked["best"],second["best"])
        self.assertLess(delta(checked["best"]["pose"],truth)[0],.04)
        self.assertIsNone(paired_anchor(second,dict(first,sign=None)))
        self.assertIsNone(paired_anchor(second,dict(first,accepted=False)))
        self.assertIsNone(paired_anchor(second,dict(first,peer={"excluded":1})))
        self.assertIsNone(paired_anchor(second,dict(first,best=second["best"])))
        self.assertIsNone(paired_anchor(dict(second,reason="wrong map"),first))
        self.assertIsNone(paired_anchor(second,dict(first,best=dict(first["best"],pose=[2,2,0]))))
        with self.assertRaises(ValueError):
            self.atlas.solve(b,LASER,peer_xy=second["best"]["pose"][:2])

    def test_opposing_bays_only_help_for_declared_order_and_opposite_alias(self):
        from global_localisation import paired_anchor, diagonal_geometry, AMBIGUOUS
        from sign_wall import WALL_NORMAL

        a = [0., 0., WALL_YAW]
        left = np.array([-WALL_NORMAL[1], WALL_NORMAL[0]])
        b = [*(1.5*WALL_NORMAL + 1.32*left), WALL_YAW+math.pi]
        self.assertTrue(diagonal_geometry(a,b))
        self.assertFalse(diagonal_geometry(b,a))
        self.assertFalse(diagonal_geometry(a,[*b[:2],WALL_YAW]))
        self.assertFalse(diagonal_geometry(a,[*(1.5*WALL_NORMAL),b[2]]))
        self.assertFalse(diagonal_geometry(a,[*b[:2],b[2]-.25]))
        self.assertFalse(diagonal_geometry(a,[math.nan,*b[1:]]))
        first = dict(accepted=True,sign=dict(laser_support=True),
                     best=dict(pose=a,score=.97,wall_fraction=.98))
        rival = [.27,.1,WALL_YAW]
        second = dict(accepted=False,reason=AMBIGUOUS,alternatives=[dict(pose=rival)],
                      best=dict(pose=b,score=.98,wall_fraction=.97))
        locate.diagonal_check([first, second])
        mirror = dict(second, best=dict(pose=rival), alternatives=[second["best"]])
        with self.assertRaisesRegex(RuntimeError, "同一侧.*未换用次选"):
            locate.diagonal_check([first, mirror])
        self.assertEqual(mirror["best"]["pose"], rival)
        with self.assertRaisesRegex(RuntimeError, "实物牌"):
            locate.diagonal_check([dict(first, sign=None), second])
        self.assertIsNone(paired_anchor(second,first))
        self.assertEqual(paired_anchor(second,first,diagonal=True),a[:2])
        self.assertIsNone(paired_anchor(second,dict(first,sign=None),diagonal=True))
        self.assertIsNone(paired_anchor(dict(second,sign={"laser_support":True}),first,diagonal=True))
        for wrong in ([.43,0.,WALL_YAW],[0.,0.,b[2]],[.15,0.,WALL_YAW+.28]):
            test=dict(second,alternatives=[dict(pose=wrong)])
            self.assertIsNone(paired_anchor(test, first, diagonal=True))

    def test_mirrored_pair_needs_independent_sign_and_two_strong_twins(self):
        from global_localisation import AMBIGUOUS, opposed_pair
        from sign_wall import WALL_NORMAL
        centre = np.array([-.3, .05])
        left = np.array([-WALL_NORMAL[1], WALL_NORMAL[0]])
        offset = .84*WALL_NORMAL + .63*left
        a = [*(centre-offset), WALL_YAW]
        b = [*(centre+offset), WALL_YAW+math.pi]
        def item(p):
            return dict(pose=p, score=.93, wall_fraction=.98, crossed_fraction=.01)
        first = dict(accepted=True, sign=dict(laser_support=True), best=item(a), bay="a1")
        second = dict(accepted=False, reason=AMBIGUOUS, best=item(a), alternatives=[item(b)])
        atlas = NS(centre=centre)
        self.assertEqual(locate.mirror_anchor(atlas, first, second), a)
        self.assertTrue(opposed_pair(centre, a, [item(b), item(a)]))
        for change in (dict(sign=None), dict(accepted=False), dict(bay=None),
                       dict(sign=dict(laser_support=False)), dict(peer={"robot":"B"})):
            self.assertIsNone(locate.mirror_anchor(atlas, dict(first, **change), second))
        for change in (dict(accepted=True), dict(reason="insufficient beams"), dict(sign={"x":1}),
                       dict(alternatives=[]), dict(best=dict(item(a), score=.87))):
            self.assertIsNone(locate.mirror_anchor(atlas, first, dict(second, **change)))
        for bad in (dict(crossed_fraction=.09), dict(wall_fraction=.79),
                    dict(pose=[b[0]+.12, *b[1:]]), dict(pose=[*b[:2], b[2]+.13])):
            self.assertFalse(opposed_pair(centre, a, [item(a), dict(item(b), **bad)]))

    def test_undeclared_or_unsigned_fit_cannot_use_opposing_prior(self):
        with self.assertRaisesRegex(ValueError, "对角复核"):
            self.atlas.solve(self.points(self.p), LASER, opposed_to=self.p)
        with self.assertRaisesRegex(ValueError, "对角复核"):
            self.atlas.solve(self.points(self.p), LASER, opposed_to=self.p, diagonal=True)

    def test_sim_diagonal_samples_have_space_and_reproducible_independent_depth(self):
        from benchmark_gazebo_locate import diagonal_cases
        from global_localisation import diagonal_geometry
        from field_map import square_margin
        from sign_wall import WALL_NORMAL
        info, pixels, _ = read_map(DEFAULT)
        def cases():
            return list(diagonal_cases(info,pixels,np.random.default_rng(773),20))
        samples=cases()
        self.assertEqual(samples,cases())
        depths=[]
        for _,a,b,mode in samples:
            self.assertTrue(diagonal_geometry(a,b))
            self.assertEqual(mode,"auto")
            for p in (a,b):
                self.assertGreater(square_margin(info,pixels,p,.15),0.)
            depths.append((np.array(a[:2])+b[:2]) @ WALL_NORMAL)
        self.assertGreater(np.ptp(depths),.15)

    def test_physical_contradiction_requires_many_different_long_rays(self):
        from benchmark_localisation import symmetric
        info,_,cells=symmetric()
        grid=Atlas(info,cells)
        angles=np.deg2rad(np.arange(-17,18))
        rays=1.7*np.column_stack([np.cos(angles),np.sin(angles)])
        p=[.66,0.,0.]
        def count(a,xy):
            return a.wall_crossings(p,xy,np.zeros(2),np.ones(len(xy)))
        self.assertGreaterEqual(count(grid,rays),15)
        self.assertEqual(count(grid,rays*.5),0)
        self.assertLess(count(grid,np.repeat(rays[10:13],12,axis=0)),4)
        cells[:, -5:]=-1  # unknown is not a solid wall
        self.assertEqual(count(Atlas(info,cells),rays),0)

    def test_deep_bay_with_coincident_alternative_and_solid_wall(self):
        from benchmark_localisation import diagonal_trials
        trials=list(diagonal_trials(DEFAULT,"boxes",3,45905))
        self.assertTrue(any(row["accepted"] and not row["individual"] and row["wall_fan"]
                            for row in trials))
        self.assertTrue(all(not row["accepted"] or
                            (row["error_cm"]<5. and row["error_deg"]<5.) for row in trials))

    def test_occlusion_cannot_create_a_safe_alternate_room(self):
        # Frozen, dense screen in one quadrant. The result may abstain.
        for row in evaluate(DEFAULT, "heavy", 5, 147):
            if row["accepted"]:
                self.assertLess(row["error_cm"], 5.)
                self.assertLess(row["error_deg"], 5.)

    def test_close_peer_hides_true_room_in_coarse_peaks(self):
        # Frozen regression from a stress set. An 11.5 cm obstacle at 30 cm
        # shifted the coarse peak and the initial fit preferred the far room.
        info, pix, _ = read_map(DEFAULT)
        info = dict(info, resolution=info["resolution"]/3)
        pix = np.repeat(np.repeat(pix,3,0),3,1)
        grid = occupancy(info,pix)
        rng = np.random.default_rng([983392,3,1133])
        p = placement(rng,info,pix,grid)
        samples = Simulator(info,grid,False).batch(p,rng,"boxes-peer")
        fit = self.atlas.solve(merge_scans(samples,LASER),LASER)
        self.assertFalse(fit["accepted"])
        options = [fit["best"], *fit["alternatives"]]
        self.assertLess(min(delta(p,q["pose"])[0] for q in options),.035)
        self.assertGreater(delta(options[0]["pose"],options[1]["pose"])[1],3.)

    def test_screen_that_resembles_a_partition_cannot_win_by_a_small_margin(self):
        from benchmark_localisation import box_ranges, ANGLES
        info, pix, _ = read_map(DEFAULT)
        info = dict(info, resolution=info["resolution"]/3)
        pix = np.repeat(np.repeat(pix,3,0),3,1)
        rng = np.random.default_rng([983392,7,1236])
        p = placement(rng,info,pix,occupancy(info,pix))
        dist = box_ranges(p,rng,.02)
        width = rng.integers(24,89)
        j = np.arange(width)
        ids = (rng.integers(360)+j)%360
        dist[ids] = np.minimum(dist[ids],rng.uniform(.17,.64)/np.cos(np.deg2rad(j-width*.5)))
        samples = []
        for _ in range(5):
            d = dist+rng.normal(0,.016,360)
            ok = (d>.1)&(d<3.5)&(rng.random(360)>.1)
            samples.append(LASER+d[ok,None]*np.c_[np.cos(ANGLES[ok]),np.sin(ANGLES[ok])])
        fit = self.atlas.solve(merge_scans(samples,LASER),LASER)
        self.assertFalse(fit["accepted"])
        self.assertLess(fit["gap"],fit["required_gap"])

    def test_alignment_uses_the_same_guard_as_preview(self):
        from scan_fit import preview_check
        info,pixels,_=read_map(DEFAULT)
        xy=in_map(self.points(self.p),self.p)
        origin=in_map(np.asarray([LASER]),self.p)[0]
        stamps=[1_000_000_000+i*100_000_000 for i in range(5)]
        def check(offset):
            rays=np.vstack([np.column_stack((np.tile([*(origin+offset),i],(len(xy),1)),xy+offset))
                            for i in range(5)])
            return preview_check(info,occupancy(info,pixels),rays,stamps)
        self.assertTrue(check([0.,0.])["ok"])
        wrong=check([.12,0.])
        self.assertFalse(wrong["ok"])
        self.assertIn("偏移", wrong["reason"])

    def test_local_refit_needs_all_perturbations_and_all_sectors(self):
        xy=self.points(self.p)
        angles=np.arctan2(*xy.T[::-1])
        leaders=np.array([self.p,[1.,1.,0.]])
        def fit(seeds,points,mask,hints,*,local=False):
            if not local:
                return seeds+[.05,0,0]
            self.assertEqual(len(seeds),72)
            result=np.tile(self.p,(72,1))
            result[-1,0]+=failure
            return result
        def measure(poses,points,laser,mask):
            votes=np.ones_like(mask,dtype=float)
            if len(poses)==24:
                votes[12:]=.3
            return None,votes
        with patch.object(self.atlas,"_refine",side_effect=fit),patch.object(self.atlas,"_measure",side_effect=measure):
            args=(leaders,angles,xy,LASER,None)
            failure=0.
            self.assertGreater(self.atlas.stability(*args)["max_shift_m"],.03)
            fine=self.atlas.stability(*args,recheck=True)
            self.assertEqual(fine["local_fits"],72)
            self.assertLess(fine["max_shift_m"],.03)
            failure=.04
            self.assertGreater(self.atlas.stability(*args,recheck=True)["max_shift_m"],.03)

    def test_slide_along_a_wall_can_have_high_fit_and_still_be_wrong(self):
        guard = TrackingGuard(self.atlas)
        xy = in_map(self.points(self.p), self.p)
        centre = in_map([LASER], self.p)[0]
        def sample(i, offset):
            guard.observe(i*100_000_000, xy+offset, centre+offset)
        for i in range(1,5):
            sample(i,[.04,0.])
        guard.check(405_000_000, before_start=True)
        for i in range(5,8):
            sample(i,[.12,0.])
        self.assertGreater(guard.report["wall_fraction"], .7)
        self.assertEqual((guard.good,guard.bad,guard.streak), (0,0,3))
        sample(7,[.12,0.])  # duplicate stamp
        sample(8,[-.10,-.06])  # inconsistent direction
        self.assertEqual(guard.streak,1)
        sample(9,[0.,0.])
        sample(15,[0.,0.])  # scan gap
        self.assertEqual(guard.good,1)
        for i in range(16,20):
            sample(i,[.12+.002*(i%2),.001])
        sample(20,[0.,0.])
        with self.assertRaisesRegex(RuntimeError,"定位偏移"):
            guard.check(2_000_000_000)

    def test_guard_is_latched_only_after_persistent_loss(self):
        guard = TrackingGuard(self.atlas)
        points = self.points(self.p)
        centre = in_map([LASER], self.p)[0]
        xy = in_map(points, self.p)
        t = 1_000_000_000
        for i in range(2):
            guard.observe(t+i*100_000_000, xy, centre)
        guard.check(t+110_000_000, before_start=True)
        guard.observe(t+200_000_000, xy+[.44,-.34], centre+[.44,-.34])
        self.assertEqual(guard.bad, 1)
        guard.observe(t+200_000_000, xy, centre)
        self.assertEqual(guard.bad, 1)
        guard.observe(t+300_000_000, xy, centre)
        self.assertEqual(guard.bad, 0)
        for i in range(4,8):
            guard.observe(t+i*100_000_000, xy+[.44,-.34], centre+[.44,-.34])
        guard.observe(t+800_000_000, xy, centre)
        with self.assertRaisesRegex(RuntimeError, "locate"):
            guard.check(t+800_000_000)
        guard = TrackingGuard(self.atlas)
        guard.observe(t, xy, centre)
        with self.assertRaises(RuntimeError):
            guard.check(t+600_000_000)


class VisualTests(unittest.TestCase):
    def setUp(self):
        self.camera = SignFrames()
        self.dt = 100_000_000

    def frame(self, code, offset=0):
        image = np.full((480,720),255,np.uint8)
        dictionary = self.camera.reader.dictionary
        draw = (cv2.aruco.generateImageMarker if hasattr(cv2.aruco,"generateImageMarker")
                else cv2.aruco.drawMarker)
        image[188:292,308+offset:412+offset] = draw(dictionary,code,104)
        return image

    def test_fresh_non_overlapping_triplets(self):
        for i in (1,1,2):
            self.camera.push(self.frame(7),i*self.dt)
        self.assertIsNone(self.camera.cue(2*self.dt,0))
        self.camera.push(self.frame(7),3*self.dt)
        cue=self.camera.cue(3*self.dt,0)
        self.assertLess(abs(cue["bearing"]),.01)
        self.assertNotIn("code",cue)
        self.assertIsNone(self.camera.cue(3*self.dt,self.dt))
        self.assertIsNone(self.camera.cue(9*self.dt,0))
        fit = dict(accepted=True,best=dict(pose=[0.,0.,math.pi-.01]),sign=cue)
        new = dict(fit, best=dict(pose=[0.,0.,-math.pi+.01]),
                   sign=dict(cue,stamps_ns=[4*self.dt,5*self.dt,6*self.dt]))
        fresh_solution(fit,new)
        for item in (fit,dict(new,sign=None),dict(new,sign=dict(new["sign"],bearing=.1))):
            with self.assertRaisesRegex(RuntimeError,"两批门牌"):
                fresh_solution(fit,item)

    def test_changed_or_unrecognised_or_duplicate_card_resets(self):
        for bad in (self.frame(42), self.frame(9), self.frame(7,100),
                    np.minimum(self.frame(7),self.frame(7,-150))):
            for i,image in enumerate((self.frame(7),self.frame(7),bad),1):
                self.camera.push(image,self.camera.last+self.dt)
            self.assertIsNone(self.camera.cue(self.camera.last,0))

    def test_auto_camera_choice_is_per_robot_and_latched(self):
        a, b = Sensor.__new__(Sensor),Sensor.__new__(Sensor)
        for s in (a,b):
            s.name,s.signs,s.sign_code = "tb_test",SignFrames(),None
            s.optional_signs,s.after_camera=True,0
            s.now=lambda: 3*self.dt
        for i in range(1,4):
            a.signs.push(self.frame(7),i*self.dt)
        a.select_view(.7)
        b.select_view(.7)
        self.assertTrue(a.cue)
        self.assertIsNotNone(b.signs)
        b.select_view(1.4)
        self.assertIsNone(b.signs)
        self.assertIsNone(b.cue)
        a.after_camera = 3*self.dt
        a.now=lambda: 6*self.dt
        a.select_view(1.4)
        self.assertIsNotNone(a.signs)
        self.assertIsNone(a.cue)
        for i in (4,5,6):
            a.signs.push(self.frame(42),i*self.dt)
        with self.assertRaisesRegex(RuntimeError,"门牌不同"):
            a.select_view(2.)


class AdmissionTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("rclpy"), "requires ROS message types")
    def test_stationary_rescan_consumes_new_beams_once_and_keeps_five_scan_pose(self):
        # Exercise the actual single-car acquisition loop, with no ROS graph.
        def fit(x, ok=True):
            return dict(accepted=ok, reason="" if ok else "unstable", bay="a2",
                        stability={"max_shift_m": .01 if ok else .04},
                        best=dict(score=.92, pose=[x, 0., 1.]), independent_gap=.24)

        def attempt(sequence, sizes, *, failed=False):
            node = Mock()
            node.get_publishers_info_by_topic.return_value = ["map_server"]
            sensor = Mock(bay="a2", signs=None, report={"estimates":[]})
            sensor.name = "sample"
            batches = iter(sequence)
            def solve(*args, **kwargs):
                sensor.report["estimates"].append(next(batches))
            with (patch("tf2_ros.Buffer"), patch("tf2_ros.TransformListener"),
                  patch.object(locate, "wait_map", return_value="map"),
                  patch.object(locate, "collect") as collect,
                  patch.object(locate, "solve_while_listening", side_effect=solve),
                  patch.object(locate, "square_margin", return_value=.1)):
                args = (node, [sensor], None, Path("map.yaml"), {"map_sha256":"map"},
                        False, None, None, None)
                if failed:
                    with self.assertRaisesRegex(RuntimeError, "unstable"):
                        locate.run(*args)
                    sensor.matches_now.assert_not_called()
                else:
                    locate.run(*args)
                    sensor.matches_now.assert_called_once()
                self.assertEqual([c.args[2] for c in collect.call_args_list], sizes)
                sensor.send.assert_not_called()
            return sensor

        normal = attempt([fit(.001),fit(.002)], [5,3,1])
        self.assertEqual(normal.target[0], .001)
        self.assertNotIn("rescan_after", normal.report)
        for i in (1,2):
            first = [fit(0.)]*(i-1) + [fit(.002, False)]
            taken = [5,3][:i]
            fresh = attempt(first+[fit(.003),fit(.004)], taken+[3,5,1])
            self.assertEqual(fresh.report["rescan_after"], i)
            self.assertEqual(fresh.target[0], .004)
            attempt(first+[fit(.003,False)], taken+[3], failed=True)

    def test_rescan_cannot_change_the_room_or_ignore_weak_support(self):
        noisy = dict(accepted=False,reason="unstable",bay="a2",stability={"max_shift_m":.04},
                     best=dict(score=.91,pose=[0.,0.,1.]),independent_gap=.22)
        ok = dict(noisy, accepted=True, reason="")
        self.assertTrue(locate.consistent_bay([noisy]))
        fresh_solution(ok, ok, previous=[noisy])
        for update in (dict(reason=locate.AMBIGUOUS),dict(bay=None),dict(independent_gap=.05),
                       dict(sign={"excluded":3}),dict(peer={"robot":"b"}),dict(stability=None),
                       dict(best=dict(score=.70,pose=[0.,0.,1.]))):
            self.assertFalse(locate.consistent_bay([dict(noisy,**update)]))
        for new in (dict(ok,bay="a1"),dict(ok,best=dict(score=.91,pose=[.04,0.,1.])),
                    dict(ok,best=dict(score=.92,pose=[0.,0.,1.05])),noisy):
            with self.assertRaises(RuntimeError):
                fresh_solution(new,new,previous=[noisy])

    def test_moving_drifting_or_stale_wheels(self):
        w = WheelLock()
        for i in range(3):
            w.push(1_000_000_000+i*100_000_000, [0,0,.3], .003, .0)
        self.assertTrue(w.ready(1_200_000_010))
        self.assertFalse(w.ready(2_200_000_000))
        w.frozen = True
        for pose, speed, turn in [([0,0,.3],.06,0), ([0,0,.3],0,.1), ([.04,0,.3],0,0),
                                  ([0,0,.37],0,0), ([0,0,.3],float("nan"),0)]:
            with self.assertRaises(RuntimeError):
                w.push(1_300_000_000, pose, speed, turn)
        with self.assertRaises(RuntimeError):
            w.push(2_100_000_000, [0,0,.3],0,0)

    def test_double_solve_and_independent_names(self):
        first = dict(accepted=True, reason="", best={"pose": [0.,0.,math.pi-.01]})
        second = dict(accepted=True, reason="", best={"pose": [.01,0.,-math.pi+.01]})
        fresh_solution(first, second)
        for other in (dict(second,accepted=False,reason="ambiguous"),
                      dict(second,best={"pose":[.03,0.,-math.pi]}),
                      dict(second,best={"pose":[0.,0.,0.]})):
            with self.assertRaises(RuntimeError):
                fresh_solution(first, other)
        separate([[0,0,0],[0,1,0]])
        with self.assertRaises(RuntimeError):
            separate([[0,0,0],[.12,.1,3.1]])

    def test_duplicate_or_old_scans_do_not_count(self):
        s=Sensor.__new__(Sensor)
        s.seen, s.name, s.frame, s.queue = 0, "tb_a", "tb_a/base_scan", []
        s.now=lambda: 3_010_000_000
        def msg(t):
            return NS(header=NS(frame_id=s.frame, stamp=NS(sec=t,nanosec=0)))
        for t in [1,3,3,4]:
            s.scan(msg(t))
        self.assertEqual(len(s.queue),1)
        mixed=msg(3)
        mixed.header.frame_id="tb_b/base_scan"
        with self.assertRaises(RuntimeError):
            s.scan(mixed)
        s.received, s.reply = 3_000_000_000, None
        old=msg(3)
        old.header.frame_id="map"
        s.estimate(old)
        self.assertIsNone(s.reply)
        old.header.stamp.nanosec=1
        s.estimate(old)
        self.assertIs(old, s.reply)
        s.report=dict(write="verified", amcl_stamp_ns=locate.stamp(old),
                      tf_stamp_ns=3_000_000_000,checked_scan_ns=3_000_000_000)
        self.assertTrue(s.verified())
        old.header.stamp.nanosec=2
        self.assertFalse(s.verified())
        s.report["amcl_stamp_ns"]+=1
        s.now=lambda:4_000_000_000
        self.assertFalse(s.verified())

    def test_one_stationary_update_only_for_missing_pose_after_fresh_scans(self):
        s=Sensor.__new__(Sensor)
        s.name, s.reply, s.received = "tb_a", None, 100
        s.update, s.pub, check = Mock(), Mock(), Mock()
        s.report = dict(write="sent_unconfirmed",request_ns=101)
        s.now=lambda: 107
        s.times = [101,102,103]
        s.refresh_missing(check)
        s.times.append(104)
        s.update.service_is_ready.return_value=False
        s.refresh_missing(check)
        s.update.service_is_ready.return_value=True
        s.reply=object()
        s.refresh_missing(check)
        s.reply=None
        check.assert_not_called()
        with patch.dict(sys.modules, {"std_srvs.srv": NS(Empty=Mock())}):
            with self.assertRaises(RuntimeError):
                s.refresh_missing(Mock(side_effect=RuntimeError("not still")))
            s.update.call_async.assert_not_called()
            s.refresh_missing(check)
            s.refresh_missing(check)
        check.assert_called_once()
        s.update.call_async.assert_called_once()
        s.pub.publish.assert_not_called()
        self.assertEqual(s.report["write"],"sent_unconfirmed")
        self.assertIsNone(s.reply)

    def test_offsets_distinguish_missing_data_from_a_future_stamp(self):
        s = Sensor.__new__(Sensor)
        s.odom_offset, s.scan_offset = 315_000_000, None
        self.assertEqual(s.timing_hint(), "")
        s.odom_offset, s.scan_offset = 482_000_000, -510_000_000
        self.assertIn("里程计比接收时间晚 0.482", s.timing_hint())
        self.assertIn("雷达比接收时间早 0.510", s.timing_hint())

    def test_one_stale_robot_blocks_the_pair(self):
        s=Sensor.__new__(Sensor)
        s.name = "tb_b"
        s.wheels = WheelLock()
        t=3_000_000_000
        for i in range(4):
            s.wheels.push(t-300_000_000+i*100_000_000,[.2,.5,.0],0.,0.)
        s.now=lambda:t
        s.used=s.seen=t
        s.require_fresh()
        s.used=t-600_000_000
        with self.assertRaisesRegex(RuntimeError,"tb_b"):
            s.require_fresh()
        s.used=t
        s.seen=t-600_000_000
        with self.assertRaisesRegex(RuntimeError,"tb_b"):
            s.require_fresh()

    def test_post_write_requires_consistent_fresh_scans_tf_and_bounded_covariance(self):
        from builtin_interfaces.msg import Time
        s = Sensor.__new__(Sensor)
        s.name, s.base = "tb_a","tb_a/base_footprint"
        s.report = dict(request_ns=3_010_000_000, write="sent_unconfirmed")
        s.target = [.1,.05,0.]
        s.received, s.last = 2_999_000_000, 3_320_000_000
        s.now = lambda: s.last
        s.wheels, s.node = Mock(),Mock()
        s.wheels.ready.return_value = True
        s.tracks = []
        def pos(x):
            return NS(x=x,y=.05)
        rot = NS(x=0.,y=0.,z=0.,w=1.)
        hdr = lambda t: NS(frame_id="map", stamp=Time(sec=3,nanosec=t))
        s.reply=NS(header=hdr(11_000_000),pose=NS(
            pose=NS(position=pos(.1),orientation=rot),covariance=[.001]*36))
        s.extrinsic = LASER
        a=np.deg2rad(np.arange(360))
        s.samples = [LASER+np.c_[np.cos(a),np.sin(a)]]*3
        s.times = [3_005_000_000,3_105_000_000,3_205_000_000]
        s.used = s.times[-1]
        atlas = Mock()
        atlas.measure.return_value=[{"score":.95}]
        atlas.problem.return_value=""
        def check(t,x=.10):
            s.node.tf.lookup_transform.return_value=NS(header=hdr(t*1_000_000),
                transform=NS(translation=pos(x),rotation=rot))
            return s.confirm(atlas)
        for bad in (float("nan"), -.01, .01):
            s.reply.pose.covariance[0]=bad
            with self.assertRaisesRegex(RuntimeError,"不确定"):
                check(12)
        s.reply.pose.covariance[0]=.001
        for t in (9,15,15,100,180):
            self.assertFalse(check(t))
        # The first of the three scans was taken before the write.
        self.assertFalse(s.verified())
        self.assertFalse(check(195,.135))
        self.assertFalse(check(200,.12))
        self.assertFalse(check(210,.08))
        self.assertEqual(len(s.tracks),1)
        s.times, s.used = [3_105_000_000,3_205_000_000,3_305_000_000],3_305_000_000
        self.assertFalse(check(300))
        s.last = 3_410_000_000
        self.assertTrue(check(410))
        self.assertTrue(s.verified())
        self.assertEqual(s.report["checked_scans_ns"],s.times)

    def test_duplicate_sources_and_running_nav_refuse_initialisation(self):
        s=Sensor.__new__(Sensor)
        s.name,s.signs,s.pub,s.node = "tb_a",None,Mock(),Mock()
        s.node.get_publishers_info_by_topic.return_value = [Mock(),Mock()]
        with self.assertRaisesRegex(RuntimeError,"唯一"):
            s.graph()
        s.node.get_publishers_info_by_topic.return_value = [Mock()]
        s.node.get_node_names.return_value=["planner_server"]
        with self.assertRaisesRegex(RuntimeError,"退出 nav"):
            s.graph()
        s.pub.publish.assert_not_called()

    def test_archive_tickets_but_not_captures_or_plans(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(locate,"LAB",Path(temp)/"task1"):
            slot=Path(temp)/"task2/results/field/duo"
            slot.mkdir(parents=True)
            out=Path(temp)/"attempt"
            out.mkdir()
            leg=locate.LAB/"logs/first_leg/REAL_duo/20260101"
            leg.mkdir(parents=True)
            tickets=[leg/"ticket.json",slot/"pass_demo.review",slot/"mission_review.json"]
            keep=[slot/"pass_demo.json",slot/"profile.json",leg/"routes.json"]
            for f in tickets + keep:
                f.write_text("data")
            locate.retire_reviews(slot,out)
            self.assertTrue(all(not f.exists() and (out/"old_reviews"/f.name).exists() for f in tickets))
            self.assertTrue(all(f.read_text()=="data" for f in keep))

    def test_cross_session_map_and_robot_cannot_be_injected(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(locate,"LAB",Path(temp)/"task1"):
            f=Path(temp)/"task2/results/field/a"
            f.mkdir(parents=True)
            (f/"profile.json").write_text(json.dumps(
                dict(session="a",domain="28",mode="pair",robots=["tb_a","tb_b"])))
            opts=dict(SESSION="a", FIELD_SESSION="a", ROS_DOMAIN_ID="28", ROBOT_NAME="tb_a",
                      MAP=str(f/"arena/map.yaml"), USE_SIM_TIME="false",
                      ROS_LOCALHOST_ONLY="0", LOCATE_PEER="tb_b", LOCATE_MODE="observe")
            with patch.dict(os.environ, opts):
                _, _, names, apply = locate.configuration()
                self.assertEqual(names, ["tb_a","tb_b"])
                self.assertFalse(apply)
                for key,value in (("LOCATE_PEER","tb_a"),("ROS_DOMAIN_ID","29"),("ROBOT_NAME","tb_z"),
                                  ("USE_SIM_TIME","true"),("MAP","/tmp/map.yaml"),("LOCATE_MODE","")):
                    with patch.dict(os.environ, {key:value}), self.assertRaises(ValueError):
                        locate.configuration()


if __name__ == "__main__":
    unittest.main()
