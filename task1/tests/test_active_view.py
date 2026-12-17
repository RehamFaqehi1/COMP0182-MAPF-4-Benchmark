"""One-look decisions and failure paths, no live ROS graph."""
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

LAB=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(LAB/"scripts"),str(LAB/"exercises")]
from active_view import (DISC, RATE, MAX_TURN, Pivot, compatible, coverage,
                         disc_clear, driver, plan, turn)
from benchmark_localisation import DEFAULT, CENTRE, FRAME, ROTATION, LASER
from field_map import occupancy, read_map
from global_localisation import AMBIGUOUS, Atlas
from locate import Sensor, look_once, observe_before_turn


class GazeboSceneTests(unittest.TestCase):
    def test_router_delay_requires_independent_reception_and_no_late_spin(self):
        import gazebo_link_pause as link
        sample=dict(mode="pause", turn=True, cut=[10.], resume=[11.201], gap=.04,
                    peer_zero=1.203, zero=.17, span=3., angle_1_2=20., end=25.,
                    accepted=False, write="none", requested=5, moving_rx=[], timeout=None)
        self.assertTrue(link.passed(sample))
        for fields in (dict(cut=[]), dict(gap=.32), dict(gap=math.nan), dict(gap=None),
                       dict(peer_zero=None), dict(peer_zero=.2), dict(zero=None), dict(limit=2.4),
                       dict(moving_rx=[1.209]),dict(write="verified"),dict(requested=1),dict(reused_feedback=1),
                       dict(mode="timeout"),dict(resume=[]),dict(end=math.nan)):
            self.assertFalse(link.passed({**sample, **fields}),fields)
        self.assertTrue(link.passed({**sample, "mode":"timeout","timeout":.29}))
        with patch.dict(link.os.environ,PARENT_NAMESPACE=str(link.os.stat("/proc/self/ns/net").st_ino)):
            with self.assertRaises(RuntimeError):
                link.experiment()

    def test_zenoh_only_in_new_loopback_namespace(self):
        import benchmark_gazebo_locate as bench
        with patch.object(bench.subprocess, "call") as run:
            bench.private_gazebo("placeholder", ["--zenoh"])
            cmd = run.call_args.args[0]
            env = run.call_args.kwargs["env"]
            self.assertEqual(cmd[0],"unshare")
            self.assertIn("--mount-proc",cmd)
            self.assertIn("--kill-child",cmd)
            self.assertIn(f"ip addr add {bench.TEST_PEER}/32 dev lo", cmd[cmd.index("-ec")+1])
            self.assertEqual(env["RMW_IMPLEMENTATION"],"rmw_zenoh_cpp")
            self.assertNotIn("ZENOH_CONFIG_OVERRIDE",env)
            with patch.dict(bench.os.environ,env,clear=True):
                with self.assertRaisesRegex(RuntimeError, "独立回环"):
                    bench.gazebo_environment()
                with self.assertRaisesRegex(RuntimeError, "独立回环"):
                    with bench.simulation_routers(Path("unused"),True):
                        self.fail("must reject the parent namespace")
            bench.private_gazebo("placeholder", [])
            self.assertEqual(run.call_args.kwargs["env"]["RMW_IMPLEMENTATION"],"rmw_fastrtps_cpp")

    def test_stress_moves_only_the_four_inner_walls(self):
        import xml.etree.ElementTree as ET
        from benchmark_gazebo_locate import arena_walls
        from benchmark_localisation import BOXES

        original = BOXES.copy()

        def positions(offset):
            root = ET.fromstring('<world><model name="map_walls"/></world>')
            arena_walls(root, shift_cm=offset)
            return {link.get("name"): np.fromstring(link.findtext("pose"), sep=" ")
                    for link in root.findall("model/link")}

        baseline = positions(0)
        for cm in (-2, 2):
            current = positions(cm)
            self.assertEqual(current.keys(), baseline.keys())
            for name, start in baseline.items():
                direction = {"wall_4": 1, "wall_5": 1, "wall_6": -1, "wall_7": -1}.get(name, 0)
                np.testing.assert_allclose(current[name] - start,
                                           [direction * cm / 100, 0, 0, 0, 0, 0], atol=1e-10)
        np.testing.assert_array_equal(BOXES, original)


class LookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        info,pixels,_=read_map(DEFAULT)
        cls.atlas=Atlas(info,occupancy(info,pixels))

    def setUp(self):
        self.here = [*(CENTRE+FRAME@[.79,-.93]), math.pi/2+ROTATION+math.radians(65)]
        self.there = [*(CENTRE+FRAME@[-.97,.88]),self.here[2]-math.pi]
        self.item = dict(pose=self.here,score=.94,wall_fraction=.99,crossed_fraction=0.)
        self.fit = dict(reason=AMBIGUOUS, accepted=False, best=self.item, sign=None,
                        alternatives=[dict(self.item,pose=self.there,score=.88)],
                        laser_xy=LASER.tolist())
        angles = np.linspace(-math.pi,math.pi,720,endpoint=False)
        rays = np.stack((np.cos(angles),np.sin(angles)),axis=1)
        self.scan = rays + LASER
        from sign_wall import WALL_NORMAL, WALL_PLANE, WALL_YAW
        axis = WALL_YAW-self.here[2]
        normal = np.array([math.cos(axis),math.sin(axis)])
        p = (WALL_PLANE-self.here[:2]@WALL_NORMAL-LASER@normal)
        self.points = LASER + rays * (p/np.maximum(.7,rays@normal))[:,None]
        # Opening towards the nearest board, with a divider in front of its neighbours.
        self.points[angles>-.85]=self.scan[angles>-.85]

    def test_reciprocal_requires_two_views_and_a_unique_joint_answer(self):
        from global_localisation import reciprocal_check
        atlas=NS(centre=np.zeros(2), origin=[0.,0.], r=.05, cells=None,
                 stability=Mock(return_value=dict(wall_axes=9,max_shift_m=.01,
                                                  max_yaw_rad=.01,refit_gap=.12)))
        def fit(x,yaw):
            return dict(reason=AMBIGUOUS, stamps_ns=[1000000000], gap=.08,
                        independent_gap=.02, required_independent=.018,
                        axis_mod_quarter_turn=0., laser_xy=[0.,0.],
                        best=dict(self.item, pose=[x,.4,yaw]),
                        alternatives=[dict(pose=[-x,-.4,yaw+math.pi],score=.86),
                                      dict(pose=[0.,1.,.4],score=.6),
                                      dict(pose=[1.,1.,.4],score=.5)])
        a,b=fit(-.75,0.),fit(.75,math.pi)
        rays=np.array([[1.5,.025],[1.5,-.025],[1.9,.12],[1.9,-.12]])
        def solve(left=a,right=b,scan=rays):
            return reciprocal_check(atlas,[left,right],[rays,scan])
        with patch("sign_wall.team_grid",return_value=False):
            self.assertIsNone(solve())
        with patch("sign_wall.team_grid",return_value=True):
            self.assertEqual([c["rays"] for c in solve()],[2,2])
            for insufficient in (rays[1:],rays[:-1],rays[2:]):
                self.assertIsNone(solve(scan=insufficient))
            for change in (dict(stamps_ns=[1250000001]),dict(gap=.025),
                           dict(independent_gap=-.12),dict(sign={"bearing":0.}),
                           dict(best=dict(b["best"],wall_fraction=.70))):
                self.assertIsNone(solve(right=dict(b,**change)))
            atlas.stability.return_value["max_shift_m"]=.05
            self.assertIsNone(solve())

    def test_aim_uses_geometry_not_card_identity(self):
        g=plan(self.atlas,self.fit,self.points)
        self.assertAlmostEqual(g["yaw"],math.radians(-60),delta=.07)
        self.assertGreater(g["wall_hits"],3)
        self.assertNotIn("fruit",g)
        self.assertGreater(g["opposite"],0)
        for change in (dict(reason="insufficient"),dict(accepted=True),dict(sign={"x":1}),
                       dict(alternatives=[]),dict(best=dict(self.item,score=.42))):
            with self.assertRaises(RuntimeError):
                plan(self.atlas,dict(self.fit,**change),self.points)
        with self.assertRaisesRegex(RuntimeError,"视线"):
            plan(self.atlas,self.fit,self.scan)
        with self.assertRaisesRegex(RuntimeError,"转身"):
            plan(self.atlas,dict(self.fit,alternatives=[dict(self.item,pose=[0,500,0])]),self.points)

    def late_sensor(self):
        s=NS(name="tb_test",report={"estimates":[self.fit]}, batches=[self.points], now=lambda:1_200_000_000,
             image_stamp=1_000_000_000,sign_code=None,cue=None)
        s.select_view=lambda elapsed: Sensor.select_view(s,elapsed)
        return s

    def test_late_positive_reacquires_without_moving_or_losing_evidence(self):
        s=self.late_sensor()
        def new_frames(_node,sensors,n,*,final):
            self.assertEqual((sensors,n,final),([s],3,True))
            s.now=lambda:1_500_000_000
            for t in (1_300_000_000,1_350_000_000,1_400_000_000):
                s.signs.frames.append((t, 42, .5, .5, .05))
        with patch("locate.collect",side_effect=new_frames),patch("locate.look_once") as motion:
            check=Mock()
            observe_before_turn(None,s,self.atlas,None,None,True,check)
            check.assert_called_once()
            motion.assert_not_called()
        retry=s.report["stationary_retry"]
        self.assertEqual(retry["initial_batches"],1)
        self.assertEqual(s.sign_code,42)
        self.assertFalse(s.optional_signs)
        self.assertNotIn("view",s.report)
        fit=dict(accepted=True,best=self.item,sign=dict(laser_support=True))
        compatible(retry,fit)
        for invalid in (dict(accepted=False),dict(sign=None),dict(best=dict(pose=[0.,0.,0.]))):
            with self.assertRaises(RuntimeError):
                compatible(retry,dict(fit,**invalid))
        s.signs.frames.clear()
        for t in (1_410_000_000,1_450_000_000,1_480_000_000):
            s.signs.frames.append((t, 28, .5, .5, .05))
        with self.assertRaisesRegex(RuntimeError,"门牌不同"):
            s.name="test"
            s.select_view(0.)

    def test_old_frames_do_not_replace_a_fresh_look_or_enable_dry_motion(self):
        s=self.late_sensor()
        def old(*args,**kwargs):
            for t in (1_050_000_000,1_090_000_000,1_130_000_000):
                s.signs.frames.append((t, 42, .5, .5, .05))
        with patch("locate.collect",side_effect=old), patch("active_view.turn") as motion:
            with self.assertRaisesRegex(RuntimeError,"只读"):
                observe_before_turn(None,s,self.atlas,None,None,False,Mock())
            motion.assert_not_called()
        self.assertNotIn("stationary_retry",s.report)
        self.assertIn("view",s.report)

    def test_stale_or_conflicting_graph_aborts_before_either_path(self):
        s=self.late_sensor()
        with patch("locate.collect"),patch("locate.look_once") as motion:
            with self.assertRaisesRegex(RuntimeError,"stale"):
                observe_before_turn(None,s,self.atlas,None,None,True,Mock(side_effect=RuntimeError("stale")))
            motion.assert_not_called()

    def test_dry_run_cannot_turn_or_retire_approvals(self):
        s=NS(name="tb_test",report={"estimates":[self.fit]}, batches=[self.points])
        with patch("active_view.turn") as tx,patch("locate.retire_reviews") as old:
            with self.assertRaisesRegex(RuntimeError,"只读"):
                look_once(s,self.atlas,None,None,False)
            tx.assert_not_called()
            old.assert_not_called()

    def test_aborted_pivot_cannot_reuse_pre_turn_observations(self):
        sensor = NS(name="tb_test",report={"estimates": [self.fit]}, batches=[self.points],
                    image_stamp=1, now=lambda:1, samples=[])
        def interrupt(_, view):
            view["commanded"] = True
            raise KeyboardInterrupt
        with TemporaryDirectory() as directory, patch("active_view.turn", side_effect=interrupt), \
                patch("locate.merge_scans", return_value=self.points), \
                patch.object(self.atlas,"measure",return_value=[self.item]), \
                patch("locate.save_scan") as save, patch("locate.retire_reviews"):
            with self.assertRaises(KeyboardInterrupt):
                look_once(sensor,self.atlas,Path(directory)/"map.yaml",Path(directory),True)
        save.assert_called_once()
        self.assertIs(sensor.report["view"]["before"][0], self.fit)
        self.assertNotIn("estimates",sensor.report)
        self.assertEqual(sensor.batches,[])

    def test_after_positive_sign_and_relative_yaw_required(self):
        view = dict(poses=[[1,1,3]],measured_yaw=.3)
        fit = dict(accepted=True,sign=dict(laser_support=True),
                   best=dict(pose=[1,1,3.3-2*math.pi]))
        compatible(view,fit)
        for bad in [dict(accepted=False),dict(sign=None),dict(sign=dict(laser_support=False)),
                    dict(best=dict(pose=[1,1,3])),dict(best=dict(pose=[.92,1,3.3]))]:
            with self.assertRaises(RuntimeError):
                compatible(view,dict(fit,**bad))

    def test_short_arc_admits_free_side_and_checks_all_intermediate_corners(self):
        from active_view import arc_clear, map_arc
        yaw=math.radians(13)
        self.assertTrue(arc_clear([[.221,0]],yaw))
        self.assertFalse(arc_clear([[.163,.163]],yaw))
        self.assertFalse(arc_clear([[.205,0]],math.radians(40)))
        grid=NS(cells=np.zeros((240,240)),r=.005,origin=np.zeros(2))
        grid.cells[120,164]=-1
        self.assertTrue(map_arc(grid,(.60,.60,0),yaw))
        self.assertFalse(map_arc(grid,(.60,.60,math.pi/4),yaw))
        p=np.vstack((self.scan,[.221,0]))
        self.assertAlmostEqual(coverage(p,LASER,remaining=yaw),.221)
        with self.assertRaises(RuntimeError):
            coverage(p,LASER,remaining=math.radians(80))

    def test_stationary_peer_must_have_feedback_and_no_operator(self):
        node=Mock()
        peer=NS(name="tb_y",now=lambda: 1_000_000_000,seen=0,wheels=Mock(),graph=Mock())
        s=NS(node=node,name="tb_x",graph=Mock(),waiting_peer=peer)
        for stamp in (0,1_000_000_000):
            peer.seen=stamp
            node.get_publishers_info_by_topic.return_value=[Mock()]
            with self.assertRaisesRegex(RuntimeError,"等待车"):
                driver(s)

    def test_full_swept_disc_and_unknown_cell(self):
        a=NS(cells=np.zeros((100,100),dtype=int),origin=np.zeros(2),r=.01)
        self.assertTrue(disc_clear(a,(.5,.5)))
        for d in [0,.005,DISC]:
            self.assertFalse(disc_clear(a,(d,.5)))
        a.cells[65,65]=-1
        self.assertFalse(disc_clear(a,(.5,.5)))
        a.cells[65,65]=0
        a.cells[67,67]=100
        self.assertTrue(disc_clear(a,(.5,.5)))
        self.assertAlmostEqual(coverage(self.scan,LASER),1-np.linalg.norm(LASER),places=4)
        with self.assertRaisesRegex(RuntimeError,"盲区"):
            coverage(self.scan[40:],LASER)
        with self.assertRaisesRegex(RuntimeError,"近距离"):
            coverage(np.r_[self.scan,[[.21,0]]], LASER)

    def test_close_returns_report_nearest_and_count_all_without_averaging(self):
        for point, sector in [([0., -.195], "正右侧"), ([.02, 0.], "中心附近")]:
            cloud = np.vstack((self.scan, [.22, 0.], point, [-.21, 0.]))
            with self.assertRaisesRegex(RuntimeError, sector + ".*共 3 束"):
                coverage(cloud, LASER)
        with self.assertRaisesRegex(RuntimeError, "正前方.*共 1 束"):
            coverage(np.vstack((self.scan, [DISC, 0.])), LASER)

    def test_motion_publisher_must_be_exclusive(self):
        node=Mock()
        s=NS(node=node,name="tb_x",graph=Mock())
        node.get_publishers_info_by_topic.side_effect=lambda k: [] if k.endswith("cmd_vel") else [1]
        node.get_subscriptions_info_by_topic.return_value=[NS(topic_type="geometry_msgs/msg/Twist")]
        driver(s)
        node.get_publishers_info_by_topic.side_effect=lambda k:[NS(node_name="teleop")]
        for pub in (None,Mock()):
            with self.assertRaisesRegex(RuntimeError,"速度"):
                driver(s,pub)
        node.get_subscriptions_info_by_topic.return_value=[]
        with self.assertRaises(RuntimeError):
            driver(s)

    def test_duplicate_wheel_reading_cannot_refresh_motion_or_delay_a_stop(self):
        try:
            import rclpy
        except ImportError:
            self.skipTest("needs ROS message definitions")
        node=Mock()
        pub=node.create_publisher.return_value
        pub.get_subscription_count.return_value=1
        sensor=NS(node=node,laser_tf=None,wheels=NS(origin=[0,0,0]),name="tb_a",
                  now=lambda:1,image_stamp=1,queue=[])
        view=dict(yaw=-.7)
        times=iter((3,3,4,4,4))
        targets=iter((-.12,-.16,-.21,0.,-.17))
        clock=Mock()
        clock.monotonic.side_effect=lambda:clock.monotonic.call_count*.05+2
        def step(*_):
            p.last_odom=next(times)*100_000_000
            return next(targets)
        p=NS(count=3,last_odom=300_000_000,first=5,step=step,angle=-.09,settled=None)
        with patch("active_view.driver"), patch("active_view.Pivot",return_value=p), \
                patch.object(rclpy,"ok",return_value=True), patch("active_view.time",clock), \
                patch.object(rclpy,"spin_once",side_effect=[None]*6+[KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                turn(sensor,view)
        cmd=[x.args[0].angular.z for x in pub.publish.call_args_list]
        self.assertEqual(cmd,[-.12,-.21]+[0.]*7)
        self.assertEqual(view["zero_requests"],5)

    def test_zero_on_cancel(self):
        try:
            import rclpy
        except ImportError:
            self.skipTest("needs ROS message definitions")
        node=Mock()
        pub=node.create_publisher.return_value
        pub.get_subscription_count.return_value=1
        sensor=NS(node=node,laser_tf=None,wheels=NS(origin=[0,0,0]),name="tb_a",now=lambda:1,image_stamp=1,
                  queue=[])
        view=dict(yaw=-.7)
        p=NS(count=3,last_odom=300_000_000,first=5,step=lambda *_:-.22,angle=-.09)
        with patch("active_view.driver"),patch("active_view.Pivot",return_value=p), \
                patch.object(rclpy,"ok",return_value=True),patch("active_view.time.sleep"), \
                patch.object(rclpy,"spin_once",side_effect=[None,None,KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                turn(sensor,view)
        cmds=[x.args[0] for x in pub.publish.call_args_list]
        self.assertTrue(all(x.linear.x==0 and x.linear.y==0 for x in cmds))
        self.assertEqual(view["last_odom_yaw"],-.09)
        self.assertEqual(view["zero_requests"],5)
        self.assertNotIn("measured_yaw",view)
        self.assertEqual([x.angular.z for x in cmds],[-.22,0.,0.,0.,0.,0.])
        node.destroy_publisher.assert_called_once()
        self.assertIsNone(sensor.pivot)


class ControllerTests(unittest.TestCase):
    def test_simulated_stop_needs_continuous_independent_measurements(self):
        from gazebo_seek_faults import settlement
        steady=[(i*.10,1.,2.,math.pi-.001*(-1)**i) for i in range(10)]
        self.assertEqual(settlement(steady,.2,pose=True),.2)
        self.assertIsNone(settlement(steady,None,pose=True))
        self.assertIsNone(settlement(steady,.6,pose=True))
        self.assertIsNone(settlement(steady[:4]+steady[6:],.2,pose=True))
        for changed in ((.7,1.002,2.,math.pi),(.7,1.,2.,3.11),(.7,1.,math.nan,0.)):
            self.assertIsNone(settlement(steady[:7]+[changed]+steady[8:],.2,pose=True))
        self.assertIsNone(settlement([(t,0.,.009) for t,*_ in steady],.2))
        self.assertEqual(settlement([(t,0.,0.) for t,*_ in steady],.2),.2)

    def pivot(self,yaw=.8):
        p=Pivot(yaw,None,[0.,0.,0.])
        for i in range(3):
            p.odom(800_000_000+i*100_000_000,[0.,0.,0.],0.,0.)
        p.last_scan=1_000_000_000
        p.count=3
        return p

    def test_slowdown_stop_without_reversal(self):
        for sign in (1,-1):
            p=self.pivot(.8*sign)
            self.assertEqual(p.step(10**9,0),.082*sign)
            for k in range(1,27):
                t=10**9+k*10**8
                p.odom(t,[0.,0.,k*.03*sign],0.,.3*sign)
                p.last_scan=t
                v=p.step(t,.1*k)
                self.assertTrue(0<=v*sign<=RATE)
                if k==6:
                    self.assertEqual(v,sign*RATE)
                if k==24:
                    self.assertLess(abs(v),RATE)
            self.assertEqual(v,0)
        for a in (0,math.nan,MAX_TURN+.002):
            with self.assertRaises(ValueError):
                self.pivot(a)

    def test_stale_stuck_translation_and_jump_stop(self):
        for motion in ([.02,0.,0.],[0.,0.,-.08],[0.,0.,.25]):
            p=self.pivot()
            p.step(10**9,0.)
            with self.assertRaises(RuntimeError):
                p.odom(1_100_000_000,motion,0.,0.)
        for t,miss,s in [(1.28,"scan",.28),(1.22,"odom",.22),(2.3,"",1.3),(1.1,"",8.)]:
            p=self.pivot()
            p.step(10**9,0.)
            if miss!="scan":
                p.last_scan=int(t*10**9)
            if miss!="odom":
                p.last_odom=int(t*10**9)
            with self.assertRaises(RuntimeError):
                p.step(int(t*10**9),s)

    def test_frozen_clock_and_duplicate_feedback_cannot_sustain_motion(self):
        # The apparent sensor ages stay below both ROS thresholds.
        for sensor, end in (("里程计",.22),("雷达",.28)):
            p=self.pivot()
            p.step(10**9,0.)
            for i in range(1,5):
                if sensor=="雷达":
                    p.last_odom += 10_000_000
                self.assertGreater(p.step(10**9,i*.05),0.)
            with self.assertRaisesRegex(RuntimeError,sensor+"时间戳未推进"):
                p.step(10**9,end)

    def test_even_one_return_stops_with_direction_in_chassis_frame(self):
        # A forward beam on a scanner rotated left, mounted behind the centre.
        # Translation shifts the beam into the rear left sector.
        q = math.sqrt(.5)
        tf = NS(translation=NS(x=-.10, y=0.), rotation=NS(x=0., y=0., z=q, w=q))
        p = Pivot(.5, tf, [0., 0., 0.])
        msg = NS(range_min=.1, range_max=3.5, angle_min=0.,
                 angle_increment=math.pi/180, ranges=[1.]*360)
        msg.ranges[0] = .18
        with self.assertRaisesRegex(RuntimeError, "采样时的车身左后方.*20.6 cm.*共 1 束"):
            p.scan(10**9, msg)
        self.assertEqual(p.count, 0)

    def test_raw_scan_validation(self):
        tf=NS(translation=NS(x=0.,y=0.),rotation=NS(x=0.,y=0.,z=0.,w=1.))
        p=Pivot(.5,tf,[0.,0.,0.])
        msg=NS(range_min=.1,range_max=3.5,angle_min=0.,angle_increment=math.pi/180,
               ranges=[1.]*360)
        p.scan(10**9,msg)
        self.assertEqual(p.count,1)
        for v in (0.04,.19):
            msg.ranges[0]=v
            with self.assertRaises(RuntimeError):
                p.scan(1_100_000_000,msg)
        with self.assertRaises(RuntimeError):
            p.scan(1_400_000_000,msg)
