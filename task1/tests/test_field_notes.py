"""Synthetic captures: reject ambiguous signs or surveys from different frames."""
import importlib.util
import json
import math
from pathlib import Path
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

spec = importlib.util.spec_from_file_location("field_notes", Path(__file__).parents[1]/"scripts/field_notes.py")
notes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(notes)

LABELS = {7: "banana", 23: "apple", 42: "strawberry"}


def stops():
    records = {key: dict(robot="tb_fake", domain=1, mode="REAL", map_sha256="example",
                         success=True, pose=[0., 0., 0.]) for key in notes.STOPS}
    for i, (marker, fruit) in enumerate(LABELS.items(), start=1):
        records[f"B{i}"].update(pose=[float(i), 0., 1.], marker_id=marker, label=fruit,
                                image_stamps_ns=[i*100 + j for j in (1, 2, 3)])
        records[f"P{i}"].update(pose=[float(i), .6, 1.])
    return records


class CaptureTests(unittest.TestCase):
    def test_only_the_capture_nodes_own_reset_listener_is_ignored(self):
        from fit_initial_pose import check_graph
        node=Mock()
        node.get_node_names.return_value=["amcl","capture_station"]
        node.get_namespace.return_value="/"
        node.get_name.return_value="capture_station"
        amcl=NS(node_name="amcl",node_namespace="/tb_demo")
        own=NS(node_name="capture_station",node_namespace="/")
        other=NS(node_name="other",node_namespace="/")
        subs=node.get_subscriptions_info_by_topic
        for listeners in ([amcl],[own,amcl],[amcl,own]):
            subs.return_value=listeners
            check_graph(node,"tb_demo",watching_resets=True)
        with self.assertRaises(RuntimeError):
            check_graph(node,"tb_demo")
        for listeners in ([own],[own,own,amcl],[own,other,amcl],[amcl,amcl]):
            subs.return_value=listeners
            with self.assertRaises(RuntimeError):
                check_graph(node,"tb_demo",watching_resets=True)
        subs.return_value=[amcl,own]
        node.get_node_names.return_value.append("planner_server")
        with self.assertRaisesRegex(RuntimeError,"退出 nav"):
            check_graph(node,"tb_demo",watching_resets=True)

    def test_start_needs_three_fresh_advancing_camera_frames_without_needing_a_sign(self):
        from aruco import ObservationCheck
        camera = ObservationCheck(False)
        for i,t in enumerate((1,1,2,3)):
            packet=json.dumps(dict(clock="ros_system",clock_now_ns=t*100000000,
                                   source_stamp_ns=t*100000000,frame_id="tb_fake/camera_optical_frame",
                                   received_age_s=.001,status="NO_MARKER",image_width=720,image_height=480))
            camera.receive(packet,i*.1,t*100000000)
            self.assertEqual(notes.live_camera(camera,i*.1),i==3)
        self.assertFalse(notes.live_camera(camera,1.31))

    def test_yaw_wrap(self):
        x, y, yaw = notes.centre([(0.1, 1., 3.14 * (-1)**i) for i in range(6)])
        self.assertEqual((x, y), (.1, 1.))
        self.assertAlmostEqual(abs(yaw), math.pi, places=4)

    def test_pose_drift_or_no_fresh_data(self):
        for sample in [(1, 0, 0), (0, 0, 1), (math.nan, 1., 1.)]:
            with self.assertRaises(ValueError):
                notes.centre([(0, 0, 0)]*5 + [sample])
        with self.assertRaises(ValueError):
            notes.centre([(0, 0, 0)]*2)

    def test_full_survey(self):
        config = notes.candidate(stops(), "apple", LABELS)
        self.assertEqual(config["rooms"]["room_2"]["view_pose"], [2., 0., 1.])
        self.assertEqual(config["rooms"]["room_2"]["goal_pose"], [2., .6, 1.])
        self.assertNotIn("label", config["rooms"]["room_2"])

    def test_invalid_survey(self):
        for bad in [dict(robot="tb_other"), dict(mode="SIM"), dict(domain=2), dict(map_sha256="wrong"),
                    dict(success=False), dict(marker_id=7, label="banana"), dict(label="banana"),
                    dict(image_stamps_ns=[1, 1, 2]), dict(pose=[2., .57, 1.])]:
            s = stops()
            s["B2"].update(bad)
            with self.subTest(case=bad), self.assertRaises(ValueError):
                notes.candidate(s, "apple", LABELS)

    def test_missing_stop_or_unknown_target(self):
        s = stops()
        with self.assertRaises(ValueError):
            notes.candidate(s, "pear", LABELS)
        del s["P1"]
        with self.assertRaises(ValueError):
            notes.candidate(s, "apple", LABELS)
