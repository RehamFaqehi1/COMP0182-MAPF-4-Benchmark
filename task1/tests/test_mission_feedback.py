"""Synthetic observations, idle odometry and an interrupted mission. No movement."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import json
import os
import hashlib
import time
import math
from types import SimpleNamespace
from unittest.mock import Mock, patch

# The reader itself can be checked without ROS installation.
LAB = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lab7_reader", LAB/"packages/mission/mission/marker_reader.py")
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)

START = 1_000_000_000
LABELS = {7: "banana", 23: "apple", 42: "strawberry"}


def observation(n, marker=7, label=None, age=0.):
    stamp = START + n * 100_000_000
    return dict(status="LIVE", source_stamp_ns=stamp, clock_now_ns=stamp, received_age_s=age,
                ids=[marker], labels=[label if label is not None else LABELS.get(marker, "?")])


class MarkerTests(unittest.TestCase):
    def test_field_preflight_distinguishes_a_missing_reader_from_stalled_images(self):
        cam=reader.MarkerReader.__new__(reader.MarkerReader)
        cam._node=Mock()
        cam._subscription=SimpleNamespace(topic_name="/tb_test/vision/observations")
        cam._max_age_s=1.
        cam._clock="ros_system"
        with patch.dict(os.environ,FIELD_SESSION="demo"):
            cam._observations=Mock(return_value=[])
            cam._node.count_publishers.return_value=0
            with self.assertRaisesRegex(TimeoutError,"demo rviz"):
                cam.wait_for_camera()
            cam._observations.assert_called_with(10.)
            cam._node.count_publishers.return_value=1
            cam._observations.return_value=[observation(i) for i in (1,1,0,12,12)]
            with self.assertRaisesRegex(TimeoutError,"demo camera"):
                cam.wait_for_camera()
            cam._observations.return_value=[dict(observation(i),status="NO_MARKER") for i in (2,3)]
            cam.wait_for_camera()
            cam._clock="ros_sim"
            cam._observations.return_value=[observation(1)]
            cam.wait_for_camera()
            cam._observations.assert_called_with(60.)

    def read(self, *observations):
        self.stamps = []
        return reader._confirmed_marker(observations, START, 3, 1., expected=LABELS, evidence=self.stamps)

    def test_only_advancing_post_arrival_images_count(self):
        self.assertIsNone(self.read(*(observation(i) for i in (-1, 0, 1, 2, 2, 2))))
        self.assertFalse(self.stamps)
        self.assertEqual(self.read(*(observation(i) for i in (1, 1, 2, 1, 3))),
                         (7, "banana", START + 300_000_000))
        self.assertEqual(self.stamps, [1_100_000_000, 1_200_000_000, 1_300_000_000])

    def test_delayed_approach_images_before_wheel_stop_do_not_vote(self):
        cam=reader.MarkerReader.__new__(reader.MarkerReader)
        cam._node=Mock()
        cam._node.get_clock().now.return_value.nanoseconds=START
        cam._node.field.latest={"odom":(123.,START+315_000_000)}
        cam._latest=None
        cam.stamps=[]
        cam._clock="ros_system"
        cam._timeout_s=cam._max_age_s=1.
        cam._required_frames=3
        cam._expected=LABELS
        cam._observations=lambda _: iter([observation(i,7 if i<=3 else 23) for i in range(1,7)])
        self.assertEqual(cam.read_marker()[:2],(23,"apple"))
        self.assertEqual(cam.stamps,[1_400_000_000,1_500_000_000,1_600_000_000])

    def test_disagreement_or_dropout_breaks_the_streak(self):
        for unclear in (observation(3, 23), observation(3, 13), observation(3, age=4.0),
                        observation(3, label="apple"), observation(3) | {"status": "STALE"},
                        observation(3) | {"ids": [7, 23], "labels": ["banana", "apple"]}):
            self.assertIsNone(self.read(observation(1), observation(2), unclear, observation(4)))
        self.assertIsNone(self.read(observation(1), observation(2), observation(20)))

    def test_correct_after_noise(self):
        self.assertEqual(self.read(observation(1), observation(2, 13), observation(3, 23),
                                   observation(4, 23), observation(5, 23))[0], 23)
        self.assertEqual(self.stamps[0], START + 300_000_000)


@unittest.skipUnless(importlib.util.find_spec("mission"), "source the Lab 7 mission overlay for ROS checks")
class MissionTests(unittest.TestCase):
    def setUp(self):
        from mission.field_check import FieldCheck
        from rclpy.time import Time
        node = Mock()
        node.base_frame = "tb_test/base_footprint"
        node.target_fruit = "apple"
        node.get_clock().now.return_value = Time(nanoseconds=1_400_000_000)
        node.position_tolerance_m, node.heading_tolerance_rad = .25, .35
        self.health = FieldCheck(node)
        self.health.data = {"track": []}
        self.health.started = time.monotonic()
        self.tf = node.tf_buffer.lookup_transform.return_value
        self.tf.header.stamp = Time(nanoseconds=1_300_000_000).to_msg()
        self.tf.transform.rotation = SimpleNamespace(w=1., x=0., y=0., z=0.)
        self.tf.transform.translation = SimpleNamespace(x=1., y=2., z=0.)
        node.get_parameter.return_value.value = True
        self.health.latest = {k: (time.monotonic(), 1_300_000_000) for k in ("scan", "odom")}
        self.health.still_since = START

    def test_record_then_verify_real_start_only(self):
        with tempfile.TemporaryDirectory() as folder:
            before = os.getcwd()
            os.chdir(folder)
            try:
                self.health.node.mission_context = {"start": [1., 2., 0.], "survey": None}
                with (patch.object(self.health, "await_still"),
                      patch("mission.field_check.planner_route", return_value="clearance"),
                      patch.object(self.health, "verify_start") as verify):
                    self.health.start()
                    verify.assert_not_called()
                    self.health.node.get_parameter.return_value.value = False
                    self.health.start()
                    verify.assert_called_once_with([1., 2., 0.])
            finally:
                os.chdir(before)

    def send_odom(self, milliseconds, velocity=0.):
        from nav_msgs.msg import Odometry
        from rclpy.time import Time
        o = Odometry()
        tick = Time(nanoseconds=milliseconds*1_000_000)
        o.header.stamp, o.header.frame_id = tick.to_msg(), "tb_test/odom"
        o.child_frame_id = self.health.node.base_frame
        o.twist.twist.linear.x = velocity
        self.health.node.get_clock().now.return_value = tick
        self.health.odom(o)

    def test_drive_tf_wait_budget_distinguishes_timestamp_direction_and_recovers(self):
        from rclpy.time import Time
        health = self.health
        now = 1_400_000_000
        behind = now - 195_000_000
        with patch("mission.field_check.time.monotonic") as elapsed:
            elapsed.return_value = 1.
            # AMCL alone can lag while wheel transforms are current.
            health.check_drive_time(now, behind)
            self.assertIsNone(health.drive_late_since)
            self.tf.header.stamp = Time(nanoseconds=behind).to_msg()
            health.check_drive_time(now, behind)
            elapsed.return_value = 1.25
            health.check_drive_time(now, behind)
            health.check_drive_time(now, now+315_000_000)
            self.assertIsNone(health.drive_late_since)
            elapsed.return_value = 1.5
            health.check_drive_time(now, behind)
            elapsed.return_value = 1.9
            with self.assertRaisesRegex(RuntimeError, "底盘 TF.*195 ms"):
                health.check_drive_time(now, behind)
            self.assertAlmostEqual(health.data["drive_tf_lag_s"], .195)

    def test_feedback_failure_keeps_both_clock_and_reception_evidence(self):
        with patch("mission.field_check.time.monotonic",return_value=82.0):
            self.health.latest={"scan":(81.4,1_350_000_000),"odom":(81.96,1_360_000_000)}
            with self.assertRaisesRegex(RuntimeError,"Lost fresh scan feedback"):
                self.health.check()
            saved=self.health.data["feedback_failure"]
            self.assertEqual(saved["age_s"]["scan"],.05)
            self.assertEqual(saved["silence_s"]["scan"],.6)
            self.health.latest={"scan":(81.98,1_380_000_000),"odom":(81.98,2_100_000_000)}
            with self.assertRaisesRegex(RuntimeError,"Lost fresh odom feedback"):
                self.health.check()
            self.assertEqual(self.health.data["feedback_failure"]["age_s"]["odom"],-.7)
            self.assertEqual(saved["sensor"],"scan")
            self.health.latest.clear()
            with self.assertRaisesRegex(RuntimeError,"没有有效样本"):
                self.health.check()
            self.assertEqual(self.health.data["feedback_failure"]["age_s"],{})

    def test_stop_does_not_bridge_silence_or_bad_velocity(self):
        self.assertTrue(self.health.stopped())
        self.send_odom(2000)
        self.assertFalse(self.health.stopped())
        self.send_odom(2110)
        self.send_odom(2120, float("nan"))
        self.send_odom(2220)
        self.assertFalse(self.health.stopped())
        self.send_odom(2370)
        self.assertTrue(self.health.stopped())
        self.send_odom(2380, .1)
        self.assertFalse(self.health.stopped())

    def test_stop_needs_post_cancel_readings(self):
        with patch("rclpy.ok", return_value=False):
            self.assertFalse(self.health.observe_stop())
        self.assertFalse(self.health.stopped())
        stamps = iter([1390, 1400, 1420, 1530, 1580])
        with patch("rclpy.ok", return_value=True), patch("rclpy.spin_once",
                side_effect=lambda *a, **kw: self.send_odom(next(stamps))) as spin:
            self.assertTrue(self.health.observe_stop())
            self.assertEqual(spin.call_count, 5)
        self.assertFalse(self.health.observe_stop(timeout=0.))

    def test_stop_uses_recent_idle_samples_even_with_a_315ms_lead(self):
        from rclpy.time import Time
        stamps=iter(range(1720,2100,50))
        def receive(*args,**kw):
            tick=next(stamps)
            self.send_odom(tick)
            self.health.node.get_clock().now.return_value=Time(nanoseconds=(tick-315)*1_000_000)
        with patch("rclpy.ok",return_value=True),patch("rclpy.spin_once",side_effect=receive) as spin:
            self.assertTrue(self.health.observe_stop())
        # Four readings establish idle wheels. The fourth is still ahead
        # until two more arrive. No arrival stamp is rewritten.
        self.assertEqual(spin.call_count,6)
        self.assertEqual(self.health.latest["odom"][1],1_970_000_000)

    def test_future_stop_sample_cannot_survive_a_moving_wheel(self):
        from rclpy.time import Time
        stamps=iter(range(1720,2020,50))
        def receive(*args,**kw):
            tick=next(stamps)
            self.send_odom(tick,.1 if tick==1920 else 0.)
            self.health.node.get_clock().now.return_value=Time(nanoseconds=(tick-315)*1_000_000)
        with patch("rclpy.ok",side_effect=[True]*6+[False]),patch("rclpy.spin_once",side_effect=receive):
            self.assertFalse(self.health.observe_stop())

    def test_unusable_ranges_do_not_refresh_laser(self):
        from sensor_msgs.msg import LaserScan
        from rclpy.time import Time
        msg = LaserScan()
        msg.header.frame_id = "tb_test/base_scan"
        msg.header.stamp = Time(nanoseconds=1_400_000_000).to_msg()
        msg.range_min, msg.range_max = .1, 3.5
        msg.ranges = [float("inf"), float("nan"), -1., 0., 6.]
        self.health.scan(msg)
        self.assertEqual(self.health.latest["scan"][1], 1_300_000_000)
        msg.ranges.append(.7)
        self.health.scan(msg)
        self.assertEqual(self.health.latest["scan"][1], 1_400_000_000)

    def test_camera_requires_stationary_verified_pose(self):
        self.health.check((1., 2., 0.))
        self.health.still_since = None
        with self.assertRaisesRegex(RuntimeError, "hold"):
            self.health.check((1., 2., 0.))

    def test_map_jump_and_old_odom(self):
        self.health.check()
        self.tf.transform.translation.x = 2.
        with self.assertRaisesRegex(RuntimeError, "jump"):
            self.health.check()
        self.health.latest["odom"] = (time.monotonic()-1., START)
        with self.assertRaisesRegex(RuntimeError, "odom"):
            self.health.check()

    def test_real_start_position_and_heading(self):
        self.health.verify_start((1.,2.,math.tau))
        self.assertEqual(self.health.data["measured_start"], [1., 2., 0.])
        for pose in ((1.51, 2., 0.), (1., 2., .5)):
            with self.assertRaisesRegex(RuntimeError,"Start A mismatch"):
                self.health.verify_start(pose)
        self.health.still_since = None
        with self.assertRaisesRegex(RuntimeError,"Start A mismatch"):
            self.health.verify_start((1.,2.,0.))

    def test_selecting_survey_without_replacing_camera_settings(self):
        import yaml
        from mission.node import active_mission
        with tempfile.TemporaryDirectory() as tmp:
            old = Path.cwd()
            os.chdir(tmp)
            try:
                config = Path("config")
                config.mkdir()
                template = config/"real_mission.yaml"
                template.write_text(yaml.safe_dump(dict(marker_id_to_fruit=LABELS)))
                mapfile = Path("trial.yaml")
                mapfile.write_bytes(b"image: trial.pgm")
                Path("trial.pgm").write_bytes(b"sample")
                fingerprint = hashlib.sha256(mapfile.read_bytes()+bytes([0])+b"sample").hexdigest()
                folder = Path("survey")
                folder.mkdir()
                rooms = {f"room_{i}":dict(view_pose=[i,0,1], goal_pose=[i,1,2]) for i in (1,2,3)}
                survey = dict(robot="tb_test", domain="45", map_sha256=fingerprint, session="demo")
                selected = folder/"real_mission.yaml"
                config_data = dict(marker_id_to_fruit=LABELS,start_pose=[1.,2.,0.], rooms=rooms,
                                   target_fruit="banana",survey=survey)
                selected.write_text(yaml.safe_dump(config_data))
                with patch.dict(os.environ, MISSION_DIR="survey", ROS_DOMAIN_ID="45", MAP="trial.yaml"):
                    settings, context = active_mission(sim=False,robot="tb_test")
                    self.assertEqual(settings[0],"banana")
                    self.assertEqual(context["survey"]["session"], "demo")
                    with self.assertRaisesRegex(ValueError, "robot or domain"):
                        active_mission(sim=False,robot="tb_other")
                    with patch.dict(os.environ, ROS_DOMAIN_ID="12"), self.assertRaisesRegex(ValueError, "domain"):
                        active_mission(sim=False,robot="tb_test")
                    with self.assertRaisesRegex(ValueError, "SIM configuration"):
                        active_mission(sim=True,robot="tb_test")
                    template.write_text(yaml.safe_dump(dict(marker_id_to_fruit={7: "apple"})))
                    with self.assertRaisesRegex(ValueError, "labels"):
                        active_mission(sim=False,robot="tb_test")
                    Path("trial.pgm").write_bytes(b"changed")
                    with self.assertRaisesRegex(ValueError, "occupancy image"):
                        active_mission(sim=False,robot="tb_test")
                    config_data.pop("survey")
                    selected.write_text(yaml.safe_dump(config_data))
                    with self.assertRaisesRegex(ValueError, "make assemble"):
                        active_mission(sim=False,robot="tb_test")
            finally:
                os.chdir(old)

    def test_sim_preflight_waits_for_new_feedback_after_costmap(self):
        from runpy import run_path
        preflight = run_path(str(LAB/"scripts/check_mission_config.py"))["sim_scout"]
        for interrupted in (True, False):
            seq = []
            node = Mock()
            node.field.data = {"mode": "SIM"}
            def still(*, fresh):
                self.assertTrue(fresh)
                seq.append("still")
                if interrupted:
                    raise RuntimeError("no fresh feedback")
            node.field.await_still.side_effect = still
            node.field.check.side_effect = lambda: seq.append("pose")
            def plan(*args, **kwargs):
                seq.append("plan")
                return {"reachable":True}
            with patch("mission.field_check.planner_route", return_value="corridor"), \
                    patch.dict(preflight.__globals__, read_grid=lambda *a:seq.append("grid"), preview=plan), \
                    patch.dict(os.environ, LAB7_SCOUT="", LAB7_ARENA_SIM=""):
                if interrupted:
                    with self.assertRaisesRegex(RuntimeError,"no fresh feedback"):
                        preflight(node)
                    self.assertEqual(seq, ["grid","still"])
                else:
                    preflight(node)
                    self.assertEqual(seq, ["grid","still","pose","plan","still"])

    def test_one_retry_only_for_a_missing_costmap_reply(self):
        from runpy import run_path
        snapshot = run_path(str(LAB/"scripts/check_mission_config.py"))["get_snapshot"]
        for outcome in ("late", "lost", "ambiguous", "server_error"):
            with self.subTest(outcome=outcome):
                node, first, second = Mock(), Mock(), Mock()
                publishers = node.get_publishers_info_by_topic
                publishers.side_effect = [[Mock()], [Mock(), Mock()] if outcome == "ambiguous" else [Mock()]]
                node.get_subscriptions_info_by_topic.return_value = [SimpleNamespace(node_namespace="/global_costmap")]
                client = node.create_client.return_value
                client.call_async.side_effect = [first, second]
                first.done.return_value = outcome == "server_error"
                first.result.side_effect = RuntimeError("server rejected query")
                second.done.return_value = outcome == "late"
                second.result.return_value = SimpleNamespace(map="new snapshot")
                with (patch("rclpy.init"), patch("rclpy.try_shutdown"), patch("rclpy.create_node", return_value=node),
                      patch("rclpy.spin_until_future_complete"), patch("mission.field_check.planner_route", return_value="clearance")):
                    if outcome == "late":
                        self.assertEqual(snapshot("tb_test"), ("new snapshot", "clearance"))
                    else:
                        expected = TimeoutError if outcome == "lost" else RuntimeError
                        with self.assertRaises(expected):
                            snapshot("tb_test")
                self.assertEqual(client.call_async.call_count, 2 if outcome in ("late", "lost") else 1)
                self.assertEqual(first.cancel.called, outcome != "server_error")
                self.assertEqual(second.cancel.called, outcome == "lost")
                node.destroy_node.assert_called_once()

    def test_preview_uses_all_parking_options_and_rejects_a_blocked_leg(self):
        from runpy import run_path
        from nav2_msgs.msg import Costmap
        preview = run_path(str(LAB/"scripts/check_mission_config.py"))["preview"]
        g = Costmap()
        g.header.frame_id = "map"
        g.metadata.resolution = .05
        g.metadata.size_x = g.metadata.size_y = 25
        g.metadata.origin.orientation.w = 1.
        g.data = [0]*625
        views = {f"room_{i}":(.25*i,.3,0.) for i in (1,2,3)}
        goals = {f"room_{i}":(.25*i,.9,0.) for i in (1,2,3)}
        settings = "apple", views, goals, {}, {}
        ctx = dict(start=(.5,.12,.1))
        result = preview(g, settings, ctx, "clearance")
        self.assertTrue(result["reachable"])
        self.assertEqual([r["end"] for r in result["legs"]], ["B1","B2","B3","P1","P2","P3"])
        g.data[10*25:11*25] = type(g.data)("B", [255]*25)
        denied = preview(g, settings, ctx, "shortest")
        self.assertFalse(denied["reachable"])
        self.assertEqual([bool(r["error"]) for r in denied["legs"]], [False]*3+[True]*3)
        g.header.frame_id = "odom"
        with self.assertRaisesRegex(ValueError, "map-frame"):
            preview(g, settings, ctx, "shortest")

    def test_duplicate_non_target_id_is_not_a_unique_survey(self):
        import rclpy
        from mission.autonomous_search import load_exercise
        sys.path.insert(0, str(LAB/"tests"))
        try:
            from check_task2 import SimulatedHandles
        finally:
            sys.path.pop(0)

        class Mission(SimulatedHandles, load_exercise(LAB/"exercises/autonomous_search.py")):
            pass
        test = Mission(((7, "banana"), (23, "apple"), (7, "banana")))
        with patch.multiple(rclpy, ok=lambda: True, spin_once=test.spin_once,
                            spin_until_future_complete=test.spin_until_future_complete):
            with self.assertRaisesRegex(RuntimeError, "repeated"):
                test.run_mission()
        self.assertEqual(test.events[-1], ("read", "room_3"))

    def test_late_accepted_response_only_cancels_the_returned_handle(self):
        import runpy
        cls = runpy.run_path(str(LAB/"exercises/autonomous_search.py"))["AutonomousSearch"]
        for outcome, expected in [(None,"unknown"), (False,"rejected_late"), (True,"accepted_late")]:
            node = Mock()
            node.field.data = {}
            reply = Mock()
            reply.done.side_effect = [False, outcome is not None]
            reply.result.return_value.accepted = outcome
            with patch("rclpy.spin_until_future_complete") as wait:
                cls.recover_late_reply(node, reply)
            wait.assert_called_once_with(node, reply, timeout_sec=1.)
            self.assertEqual(node.field.data["goal_reply"], expected)
            if outcome:
                node.cancel.assert_called_once_with(reply.result.return_value)
            else:
                node.cancel.assert_not_called()
            node.action.send_goal_async.assert_not_called()

    def test_lost_reply_never_cancels_other_goals(self):
        from runpy import run_path
        from unique_identifier_msgs.msg import UUID
        cls = run_path(str(LAB/"exercises/autonomous_search.py"))["AutonomousSearch"]
        mine, other = UUID(uuid=[3]*16), UUID(uuid=[4]*16)
        for outcome in ("match", "wrong", "rejected", "lost", "zero"):
            with self.subTest(outcome=outcome):
                node, sent = Mock(), Mock()
                node.field.data = {}
                node.cancel_unanswered.side_effect = lambda goal_id: cls.cancel_unanswered(node, goal_id)
                sent.done.return_value = False
                node.cancel_client.wait_for_service.return_value = True
                cancel = node.cancel_client.call_async.return_value
                cancel.done.return_value = outcome != "lost"
                cancel.result.return_value = SimpleNamespace(
                    return_code=1 if outcome == "rejected" else 0,
                    goals_canceling=[SimpleNamespace(goal_id=other if outcome == "wrong" else mine)])
                with patch("rclpy.spin_until_future_complete"):
                    cls.recover_late_reply(node, sent, UUID() if outcome == "zero" else mine)
                if outcome == "zero":
                    node.cancel_client.call_async.assert_not_called()
                else:
                    node.cancel_client.call_async.assert_called_once()
                    info = node.cancel_client.call_async.call_args.args[0].goal_info
                    self.assertEqual(info.goal_id, mine)
                    self.assertEqual((info.stamp.sec, info.stamp.nanosec), (0, 0))
                self.assertIs(node.field.data["cancel_acknowledged"], outcome == "match")
                self.assertEqual(node.field.data["goal_reply"], "unknown")
                node.observe_stop.assert_called_once()
                node.action.send_goal_async.assert_not_called()

    def test_aborted_action_needs_new_wheel_feedback(self):
        import runpy
        cls = runpy.run_path(str(LAB/"exercises/autonomous_search.py"))["AutonomousSearch"]
        for stale in [False, True]:
            node = Mock()
            node.field.data = {"goal_reply":"accepted"}
            node.search.side_effect = RuntimeError("Nav2 did not succeed at the goal")
            node.field.observe_stop.return_value = not stale
            node.observe_stop.side_effect = lambda: cls.observe_stop(node)
            with self.assertRaisesRegex(RuntimeError,"Nav2"):
                cls.run_mission(node)
            self.assertIs(node.field.data["stop_observed"], not stale)
            node.field.finish.assert_called_once_with(None, "Nav2 did not succeed at the goal")

    def test_camera_preflight_failure_is_counted_without_motion(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path.cwd()
            os.chdir(tmp)
            try:
                with patch.dict(os.environ, LAB7_SCOUT="123"):
                    self.health.camera_unavailable("test camera unavailable")
                data = json.loads(self.health.file.read_text())
                self.assertEqual(data["requested_view_policy"], "ordered")
                self.assertFalse(data["success"])
                self.assertIsNone(data["duration_s"])
                self.assertEqual(data["phase"], "camera_preflight")
                self.assertEqual(data["reason"], "test camera unavailable")
                self.assertEqual(data["arrivals"], [])
                self.health.node.action.send_goal_async.assert_not_called()
            finally:
                os.chdir(old)

    def test_failed_attempt_keeps_camera_timestamps(self):
        with tempfile.TemporaryDirectory() as d:
            path = self.health.file = Path(d) / "attempt.json"
            self.health.data["signs"] = []
            self.health.sign("room_1", 7, "banana", [11, 12, 13])
            self.health.finish(None, "signal lost")
            data = json.loads(path.read_text())
            self.assertFalse(data["success"])
            self.assertEqual(data["reason"], "signal lost")
            self.assertEqual(data["signs"][0]["image_stamps_ns"], [11, 12, 13])
