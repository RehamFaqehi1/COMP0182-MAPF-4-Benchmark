"""Offline synthetic maps and recorded messages. No ROS graph or robot needed."""
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB/"scripts"), str(LAB/"exercises")]
from corridor_planner import centreline, raster_line, sweep_fits
from field_review import diagnose, display_frame, view_yaw
from field_overlay import load_stops


class ReviewChecks(unittest.TestCase):
    @unittest.skipUnless(find_spec("rclpy"),"source Humble")
    def test_receipt_times_are_diagnostic_and_keep_their_signs(self):
        from check_hardware import time_note
        healthy = time_note(315_000_000, -45_000_000)
        self.assertIn("+315 ms", healthy)
        self.assertIn("-45 ms", healthy)
        self.assertNotIn("核对", healthy)
        self.assertIn("这帧偏晚到", time_note(0, -195_000_000))
        for far in (-500_000_000, 600_000_000):
            self.assertIn("半秒", time_note(far, 0))
            self.assertIn("半秒", time_note(0, far))

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.raster = np.full((34,45),255,np.uint8)
        self.raster[0,:] = 0
        self.raster[1,:] = 205
        cv2.imwrite(str(self.folder/"grid.pgm"),np.flipud(self.raster))
        self.source = self.folder/"grid.yaml"
        self.source.write_text(yaml.safe_dump(dict(mode="trinary", image="grid.pgm",
            origin=[0.,0.,0.], resolution=.05, occupied_thresh=.65, free_thresh=.18, negate=0)))
        self.costs = np.zeros(self.raster.shape,np.uint8)
        self.costs[0,:]=254
        self.costs[1,:]=255
        origin = NS(position=NS(x=0.,y=0.),orientation=NS(x=0.,y=0.,z=0.,w=1.))
        self.grid=NS(metadata=NS(size_x=45,size_y=34,resolution=.05,origin=origin),
                     data=self.costs.ravel(),header=NS(frame_id="map"))

    def test_placement_advice_uses_current_heading_and_preserves_unknown_space(self):
        from field_map import read_map, start_hint
        info, pixels, _ = read_map(self.source)
        original = pixels.copy()
        for yaw, side in ((math.pi/2,"正前方"), (0.,"左侧"), (math.pi,"右侧")):
            pose = [1.,.247,yaw]
            text = start_hint(info,pixels,pose)
            self.assertIn(side, text)
            self.assertIn("重新定位", text)
            self.assertEqual(pose,[1.,.247,yaw])
        self.assertEqual(start_hint(info,pixels,[1.,1.,0.]),"")
        self.assertEqual(start_hint(info,pixels,[1.,.02,0.]),"")
        self.assertTrue(np.array_equal(original, pixels))

    def issue(self, msg="No route"):
        report = dict(origin=[0,0],resolution_m=.05,points={"B3":[.525,.525,.2],"P2":[1.525,.525,.2]},
                      legs=[dict(start="B3",end="P2",path=[],error=msg)])
        before=self.costs.copy()
        diagnose(self.grid,report,self.source,np.array([[.575,.525]]))
        np.testing.assert_array_equal(self.costs,before)
        return report["legs"][0]["issue"],report

    def test_253_is_not_a_wall_and_no_dynamic_mark_is_cleared(self):
        self.costs[10,10:12]=253,254
        issue, report = self.issue()
        self.assertEqual((issue,report["blocked_stations"]),("endpoint",["B3"]))
        self.assertEqual(report["extra_mark_count"],1)
        self.assertEqual(report["stations"]["B3"]["extra_m"],.05)
        self.assertEqual(report["stations"]["B3"]["hit_to_extra_m"],0.)
        self.costs[10,30]=255
        self.assertEqual(self.issue()[1]["blocked_stations"],["B3","P2"])

    def test_different_interventions_for_disconnected_turn_or_static_pose(self):
        self.assertEqual(self.issue()[0],"turn")
        self.costs[:,19]=253
        self.assertEqual(self.issue()[0],"disconnected")
        self.assertEqual(self.issue("P2 的带余量车身重叠")[0],"static_footprint")
        self.assertEqual(self.issue("当前定位下的 A")[0],"live_pose")
        self.grid.metadata.resolution=.04
        with self.assertRaises(RuntimeError):
            self.issue()

    def test_room_direction_is_independent_of_start_and_rotates_back(self):
        poses = dict(A=[.5,-.28,2.2],P1=[-1.,1.],P3=[1.,0.])
        yaw=view_yaw(poses)
        frame,_=display_frame(poses["A"],yaw)
        a,b=frame.transform([poses["P1"],poses["P3"]])
        self.assertLess(a[0],b[0])
        self.assertAlmostEqual(a[1],b[1])
        np.testing.assert_allclose(frame.transform(poses["A"][:2]),[0.,0.],atol=1e-9)
        np.testing.assert_allclose(frame.inverted().transform(a),poses["P1"])
        self.assertEqual(view_yaw({"A":poses["A"]}),2.2)

    def test_no_stale_rviz_point_after_a_failed_capture(self):
        sample = dict(mode="REAL", robot="tb_test", domain="71",map_sha256="abc",
                      station="A",pose=[1.,2.,.25],success=True)
        def render():
            return load_stops(self.folder,"tb_test","71","abc")
        (self.folder/"A_01.json").write_text(json.dumps(sample))
        self.assertEqual(render(),{"A":sample["pose"]})
        for diff in (dict(robot="tb_other"),dict(domain="7"),dict(map_sha256="xyz"),dict(success=False)):
            (self.folder/"A_02.json").write_text(json.dumps(sample|diff))
            self.assertFalse(render())

    def test_sweep_checks_border_tangencies_and_oblique_segments(self):
        c=np.zeros((40,40),np.uint8)
        c[10,20]=254
        w=np.pad(c>=254,1,constant_values=1)
        self.assertTrue(sweep_fits((5,14),(33,14),.05,.15,w))
        self.assertFalse(sweep_fits((5,14),(33,14),.05,.175,w))
        self.assertFalse(sweep_fits((5,1),(33,1),.05,.15,w))
        self.assertFalse(sweep_fits((5,5),(35,15),.05,.15,w))
        self.assertEqual(sweep_fits((4,6),(24,25),.05,.15,w),
                         sweep_fits((24,25),(4,6),.05,.15,w))

    def test_interpolated_cells_and_steering_vertices_obey_constraints(self):
        for value in (253,254,255):
            c = np.zeros((55,64),np.uint8)
            c[:38,25:29]=value
            copy=c.copy()
            path,vertices=centreline(c,.05,(8,7),(54,27),.15)
            np.testing.assert_array_equal(c,copy)
            self.assertEqual((path[0],path[-1]),((8,7),(54,27)))
            self.assertEqual(path,[path[0]]+[p for a,b in zip(vertices,vertices[1:]) for p in raster_line(a,b)[1:]])
            for (x,y),(u,v) in zip(path,path[1:]):
                self.assertLess(max(c[y,x],c[v,u],c[y,u],c[v,x]),253)
            for a,b in zip(vertices,vertices[1:]):
                self.assertTrue(sweep_fits(a,b,.05,.15,np.pad(c>=254,1,constant_values=1)))
            c[:,25]=value
            self.assertEqual(centreline(c,.05,(8,7),(54,27),.15),([],[]))

    def test_when_one_guide_goes_into_a_pinch_try_other_valid_bends(self):
        from corridor_planner import plan
        c=np.zeros((55,64),np.uint8)
        c[5:38,25:29]=253
        grid=NS(metadata=NS(size_y=55,size_x=64,resolution=.05),data=c.ravel())
        with patch.dict(os.environ,LAB7_ANGLED_CORRIDOR="1"):
            path,_=plan(nav2_cost_map=grid,start_point=(8,7),goal_point=(54,27))
        self.assertEqual((path[0],path[-1]),((8,7),(54,27)))
        for (x,y),(u,v) in zip(path,path[1:]):
            self.assertLess(max(c[y,x],c[v,u],c[y,u],c[v,x]),253)

    @unittest.skipUnless(find_spec("mission") and find_spec("nav2_msgs"),"source Humble and Lab 7")
    def test_watched_preflight_rejects_a_different_open_path_before_any_goal(self):
        from check_mission_config import before_dispatch, preview
        start=(.425,.525,0.)
        ctx=dict(start=start,survey={"session":"demo"})
        views={f"room_{i}":(.325+.4*i,.525,0.) for i in (1,2,3)}
        goals={k:(x,1.125,yaw) for k,(x,_,yaw) in views.items()}
        f=Mock(name="field",data={"planner_route":"corridor"})
        f.name="tb_test"
        f.stopped.return_value=True
        f.check.return_value=start
        node=NS(field=f,mission_context=ctx,target_fruit="apple",view_poses=views,goal_poses=goals)
        path=self.folder/"routes.json"
        with patch.dict(os.environ,MAP=str(self.source),USE_SIM_TIME="false",LAB7_SCOUT="",
                        FIELD_SESSION="demo",FIELD_REVIEW=str(path)), \
                patch("field_map.wait_map"), patch("check_mission_config.read_grid",return_value=self.grid):
            report=preview(self.grid,("apple",views,goals),ctx,"corridor",
                           observation=dict(pose=start,stamps=list(range(5)),hits=[]))
            self.assertTrue(report["ready"])
            report.update(mode="REAL",target="apple",robot=f.name,survey=ctx["survey"],watch=dict(accepted=True))
            path.write_text(json.dumps(report))
            before_dispatch(node)
            f.verify_start.assert_called_once_with(start)
            # Destination and reachability are unchanged. The previously
            # inspected path into one of the three rooms differs by four cells.
            previous=report["legs"][-1]["path"]
            x,y=previous[3]
            previous[3:9]=([[x+i,y] for i in range(4)] +
                           [[x+4,v] for u,v in previous[3:9]] +
                           [[x+i,y+5] for i in range(3,-1,-1)])
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(RuntimeError,"复检失败"):
                before_dispatch(node)
            self.assertFalse(f.data["recheck"]["ready"])
            self.assertIn("B3 → P3",f.data["recheck"]["reason"])
            self.assertEqual(f.verify_start.call_count,1)
            failed=Path(f.data["recheck"]["evidence"])
            self.assertTrue((failed/"routes.png").exists())
            diagram=json.loads((failed/"routes.json").read_text())
            self.assertFalse(diagram["ready"])
            np.testing.assert_array_equal(diagram["legs"][-1]["reviewed_path"],previous)
            self.assertTrue(json.loads(path.read_text())["ready"])

    @unittest.skipUnless(find_spec("mission") and find_spec("nav2_msgs"),"source Humble and Lab 7")
    def test_live_start_and_recheck_archives_are_distinct(self):
        from check_mission_config import preview, save_preview, failed_recheck
        from field_map import read_map
        ctx=dict(start=(.425,.525,0.))
        obs=dict(pose=(.765,.525,0.),stamps=list(range(5)),hits=np.array([[.5,.1]]))
        with patch.dict(os.environ,MAP=str(self.source),USE_SIM_TIME="false",FIELD_SESSION="synthetic"):
            result=preview(self.grid,(None,dict(room_1=(1.525,.525,0.))),ctx,
                           "corridor",first_only=True,observation=obs)
            self.assertFalse(result["ready"])
            self.assertTrue(result["reachable"])
            self.assertEqual(result["points"]["A"],obs["pose"])
            self.assertAlmostEqual(result["start_error"]["distance_m"],.34)
            self.assertEqual(result["map_sha256"],read_map(self.source)[2])
            result.update(robot="tb_test",mode="REAL")
            out=self.folder/"own"
            save_preview(self.grid,result,out,observation=obs)
            original=(out/"routes.json").read_bytes()
            sub=Path(failed_recheck(out,self.grid,result,dict(hits=[])))
            self.assertEqual(original,(out/"routes.json").read_bytes())
            self.assertTrue((sub/"routes.png").is_file())
            with np.load(sub/"snapshot.npz",allow_pickle=False) as snap:
                np.testing.assert_array_equal(snap["costs"],self.costs)
                self.assertFalse(snap["hits"].size)


@unittest.skipUnless(find_spec("mission") and find_spec("rclpy"),"source Humble and Lab 7")
class RosChecks(unittest.TestCase):
    def test_discovery_late_or_absent_does_not_send_an_unverified_goal(self):
        from mission.field_check import _read_parameters
        for found in (False,True):
            node=Mock()
            one,two=Mock(),Mock()
            node.create_client.side_effect=[one,two]
            one.wait_for_service.return_value=False
            two.wait_for_service.return_value=found
            future=two.call_async.return_value
            future.done.return_value=True
            future.exception.return_value=None
            future.result.return_value.values=["read"]
            with patch("mission.field_check.rclpy.spin_until_future_complete"):
                self.assertEqual(_read_parameters(node,"/read",["x"],1),["read"] if found else None)
            self.assertEqual(node.destroy_client.call_count,2)
            one.call_async.assert_not_called()
            self.assertEqual(two.call_async.call_count,int(found))

    def test_only_one_read_retry_and_no_retry_on_mismatched_robot(self):
        from mission.field_check import verify_controller
        node=Mock()
        one,two=Mock(),Mock()
        node.create_client.side_effect=[one,two]
        first=one.call_async.return_value
        first.done.return_value=False
        second=two.call_async.return_value
        second.done.return_value=True
        second.exception.return_value=None
        params=[NS(type=3,double_value=.07),NS(type=4,string_value="/tb_test/odom"),NS(type=1,bool_value=False)]
        second.result.return_value.values=params
        with patch("rclpy.spin_until_future_complete"):
            verify_controller(node,"tb_test",.07)
            self.assertEqual(node.destroy_client.call_count,2)
            first.cancel.assert_called_once()
            node.create_client.side_effect=[two]
            with self.assertRaisesRegex(RuntimeError,"tb_other"):
                verify_controller(node,"tb_other",.07)

    def test_start_wrap_and_rejection(self):
        from mission.field_check import start_error
        a=[0.,0.,math.pi-.01]
        self.assertTrue(start_error(a,[0.,0.,-math.pi+.01],.25,.35)["ok"])
        self.assertFalse(start_error(a,[.34,0.,math.pi],.25,.35)["ok"])
        with self.assertRaises(ValueError):
            start_error(a,[math.nan,0.,0.],.25,.35)

    def test_live_arrow_expires_and_differs_from_saved_pose(self):
        from field_overlay import markers
        a={"A":[.5,.2,.3]}
        items=markers(a,(.6,.2,.3)).markers
        self.assertEqual([m.ns for m in items],["A"]*3+["live_tf"])
        self.assertEqual(len(markers(a).markers),3)
        self.assertGreater(items[-1].color.b,items[-1].color.r)
        self.assertEqual(items[-1].lifetime.sec,0)
        self.assertLessEqual(items[-1].lifetime.nanosec,500000000)
