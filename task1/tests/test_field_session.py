"""Field workflow tests. Only generated files, temporary directories and dry runs."""
import contextlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("field", ROOT/"field.py")
field = importlib.util.module_from_spec(spec)
spec.loader.exec_module(field)
from field_map import (LAB9, check_live, is_reference, occupancy, preserve_unknown, read_map, station_clearance,
                       square_margin, subdivide)
import first_leg
import field_notes
from scan_fit import compare, project
spec = importlib.util.spec_from_file_location("corridor", ROOT/"task1/exercises/corridor_planner.py")
planner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(planner)


class FieldSession(unittest.TestCase):
    def setUp(self):
        ctx=contextlib.ExitStack()
        self.addCleanup(ctx.close)
        self.root=Path(ctx.enter_context(tempfile.TemporaryDirectory()))
        ctx.enter_context(patch.multiple(field,ROOT=self.root,SEVEN=self.root/"task1",EIGHT=self.root/"task2",
                                       STORE=self.root/"task2/results/field"))
        self.out=ctx.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.runprocess=ctx.enter_context(patch.object(field.subprocess,"run"))
        self.base="one solo tb_fake 61 --map lab9"

    def test_lab7_targets_start_without_inherited_windows_overlay(self):
        overlay = str((field.SEVEN/"ros2_ws/install").resolve())
        other = ["/opt/ros/humble/lib", overlay+"_extra/lib", "/usr/local/custom"]
        paths = os.pathsep.join([other[0], overlay+"/mission/python", *other[1:]])
        with patch.dict(os.environ, PYTHONPATH=paths, LD_LIBRARY_PATH=overlay+"/planner/lib"):
            env = field.clean_env(single_lab=True)
            self.assertEqual(env["PYTHONPATH"], os.pathsep.join(other))
            self.assertNotIn("LD_LIBRARY_PATH", env)
            self.assertEqual(field.clean_env()["PYTHONPATH"], paths)
            self.assertEqual(os.environ["LD_LIBRARY_PATH"], overlay+"/planner/lib")

    def test_clock_change_detects_return_to_start_and_allows_descheduling(self):
        self.assertAlmostEqual(field.clock_spread([(0, .02), (.5, .52), (0, .01)]), .49)
        self.assertAlmostEqual(field.clock_spread([(.5, .52), (-1, 2), (.50, .52)]), 0)
        with patch.object(field.time, "monotonic", side_effect=[0, 1]), \
                patch.object(field.time, "time", return_value=8):
            self.assertEqual(field.clock_bounds(), (7, 8))

    def test_start_failure_distinguishes_before_and_after_dispatch(self):
        for target in ("locate","scan-fit","note","assemble","preview-b1","preview-mission"):
            tip = field.failed_step(target, ["solo","start","apple","--a1"])
            self.assertIn("本轮未发车", tip)
            self.assertIn("无需手动开 Nav2", tip)
        for target in ("mission","drive-b1"):
            tip = field.failed_step(target, ["solo","start","b1"])
            self.assertNotIn("未发车", tip)
            self.assertIn("确认车已停稳", tip)
        self.assertNotIn("start", field.failed_step("preview-b1", ["solo","preview-b1"]))

    def test_failure_reports_joint_clock_slew_without_adding_a_wait_or_a_retry(self):
        self.cmd(self.base)
        self.runprocess.reset_mock()
        self.runprocess.side_effect=field.subprocess.CalledProcessError(1,["make","-s","check-hardware"])
        for end,expected in [((1.36,1.37),True), (None, False), ((1.,1.5),False)]:
            with patch.object(field, "clock_bounds", return_value=(1,1)), \
                    patch.object(field, "raw_clock_bounds", side_effect=[(1,1),end]), \
                    patch.object(field.time, "sleep") as wait, \
                    self.assertRaises(field.subprocess.CalledProcessError):
                self.cmd("solo check")
            wait.assert_not_called()
            self.assertEqual("doctor --clock" in self.out.getvalue(), expected)
            if expected:
                self.assertIn("0.360", self.out.getvalue())
        self.assertEqual(self.runprocess.call_count,3)

    def test_clock_check_offline(self):
        with patch.object(field, "doctor"), patch.object(field, "check_clock") as check:
            field.main(["doctor"])
            check.assert_not_called()
            field.main(["doctor", "--clock"])
            check.assert_called_once_with()
            with self.assertRaises(ValueError):
                field.main(["doctor", "--clok"])
            self.runprocess.assert_not_called()
        with patch.object(field.time, "monotonic", side_effect=[0, 1, 2, 3]), \
                patch.object(field, "clock_bounds", side_effect=[(1,1),(.6,.6),(1,1)]), \
                patch.object(field.time,"sleep"), self.assertRaisesRegex(ValueError,"0.400"):
            field.check_clock(3)

    def test_clock_check_catches_joint_slew_and_skips_missing_raw_ticks(self):
        # MONOTONIC and wall time can look perfectly consistent during a WSL correction.
        for raw, text in (
            ([(0,0),(.37,.38),(0,0)], "漂移至少 0.370"),
            ([(0,0),(-1,2),(0,0)], None),
            ([None,None,None], None),
        ):
            with self.subTest(raw=raw), patch.object(field.time, "monotonic", side_effect=[0,1,2,3]), \
                    patch.object(field, "clock_bounds", return_value=(1,1)), \
                    patch.object(field, "raw_clock_bounds", side_effect=raw), patch.object(field.time, "sleep"):
                if text:
                    with self.assertRaisesRegex(ValueError, text):
                        field.check_clock(3)
                else:
                    field.check_clock(3)
        self.runprocess.assert_not_called()

    def test_raw_clock_bounds_include_delay_without_privileges(self):
        with patch.object(field, "time", NS(CLOCK_MONOTONIC_RAW=4, time=lambda:10,
                                            clock_gettime=lambda _: next(ticks))):
            ticks = iter([3, 4])
            self.assertEqual(field.raw_clock_bounds(), (6,7))
        with patch.object(field, "time", NS()):
            self.assertIsNone(field.raw_clock_bounds())

    def cmd(self,args):
        self.out.seek(0)
        self.out.truncate()
        field.main(args.split())
        return self.out.getvalue()

    def note(self,p,at,pose,who=0,stamp="20261214_100000_100000",**values):
        folder=field.notes(p["session"])
        folder.mkdir(parents=True,exist_ok=True)
        data=dict(mode="REAL",station=at,pose=pose,domain=p["domain"],map_sha256=p["map_sha256"],
                  robot=p["robots"][who],success=True)
        data.update(values)
        (folder/f"{at}_{stamp}.json").write_text(json.dumps(data))

    def test_angled_corridor_session(self):
        self.cmd(self.base)
        p=field.load("solo")
        self.assertNotIn("angled_corridor",p)
        for enabled in (False,True):
            p["angled_corridor"]=enabled
            (field.STORE/"solo/profile.json").write_text(json.dumps(p))
            for action in ("nav","preview-b1"):
                self.assertIn("LAB7_ANGLED_CORRIDOR="+str(int(enabled)),
                              self.cmd(f"solo {action} --show"))
        self.assertAlmostEqual(planner.half_width(),.15)
        with patch.dict(os.environ,{"LAB7_ANGLED_CORRIDOR":"1"}):
            self.assertAlmostEqual(planner.half_width(),.15)

    def test_optional_amcl_only_applies_to_this_single_robot_launch(self):
        self.cmd(self.base)
        with patch.dict(os.environ, {"FIELD_AMCL":"compact"}):
            self.assertNotIn("FIELD_AMCL",field.clean_env())
            self.assertIn("FIELD_AMCL=stock",self.cmd("solo localise --show"))
            self.assertIn("FIELD_AMCL=compact",self.cmd("solo localise compact --show"))
            self.assertNotIn("FIELD_AMCL",self.cmd("solo nav --show"))
            with self.assertRaises(ValueError):
                self.cmd("solo localise compcat")
        self.runprocess.assert_not_called()

    def test_static_hint_is_read_only_and_limited_to_tight_view_poses(self):
        from field_map import reading_hint
        points={"B1":(1,2,0),"A":(3,1,.2),"P2":(.3,.5,.6),"B2":(.6,.2,.4)}
        with patch("field_map.station_margins",return_value={"B1":.016,"B1_back":.09,
                                                          "B2":.012,"B2_back":.02}) as margins:
            hints=list(reading_hint("map",points))
            self.assertEqual(len(hints),1)
            self.assertIn("B1",hints[0])
            poses=margins.call_args[0][1]
            self.assertAlmostEqual(poses["B1_back"][0],.92)
            self.assertNotIn("A_back",poses)
            self.assertNotIn("P2_back",poses)
        self.assertEqual(points["B1"],(1,2,0))

    def test_new_session_dry_commands_never_dispatch(self):
        self.cmd(self.base+" --scale 3")
        self.assertIn("fit-initial-pose", self.cmd("solo realign --show"))
        p=field.load("solo")
        self.assertEqual(p["unknown_preserved"], 18946*9)
        self.assertTrue(is_reference(field.STORE/"solo/arena/map.yaml"))
        text=self.cmd("solo nav --show")
        for arg in ["check-map","nav","USE_SIM_TIME=false","ROS_LOCALHOST_ONLY=0","ROS_DOMAIN_ID=61",
                    "MAP=../task2/results/field/solo/arena/map.yaml","LAB7_ROUTE=corridor","REAL_SPEED=0.1"]:
            self.assertIn(arg,text)
        self.assertIn("B1_SOURCE=reference",self.cmd("solo drive-b1 ref --show"))
        self.assertIn("B1_SOURCE=measured",self.cmd("solo drive-b1 --show"))
        self.assertIn("check-hardware",self.cmd("solo check --show"))
        self.assertIn("check-link",self.cmd("solo ready --show"))
        self.assertIn("scan-fit",self.cmd("solo align --show"))
        self.assertIn("cd task2",self.cmd("solo teleop --show"))
        self.runprocess.assert_not_called()
        with self.assertRaises(ValueError):
            self.cmd(self.base)

    def test_router_preview_and_rejected_targets_are_offline(self):
        preview=self.cmd("router 192.0.2.11 192.0.2.12 --show")
        self.assertIn("192.0.2.11,192.0.2.12",preview)
        for bad in ["router 192.0.2.11 192.0.2.11", "router 127.0.0.1",
                    "router 224.0.0.1", "router 0.0.0.0", "router 255.255.255.255",
                    "router 192.0.2.11 192.0.2.12 192.0.2.13", "survey router tb_fake 61"]:
            with self.assertRaises(ValueError):
                self.cmd(bad)
        self.runprocess.assert_not_called()

    def test_router_lifetime_and_zenoh_scope(self):
        with patch.dict(os.environ, {"RMW_IMPLEMENTATION":""}), patch.object(field, "zenoh_files"):
            self.cmd(self.base)
            self.cmd("solo check")
            self.assertEqual(self.runprocess.call_args.kwargs["env"]["RMW_IMPLEMENTATION"],"rmw_zenoh_cpp")
            self.assertEqual(os.environ["RMW_IMPLEMENTATION"],"")
            paths=[]
            def launch(cmd,cwd,env,check):
                paths.append(Path(cwd))
                self.assertEqual(Path(cwd,".env").read_text(),
                                 "ZENOH_TARGETS=192.0.2.11,192.0.2.12\nZENOH_PORT=7447\n")
                self.assertEqual(env["DISTRO"],"humble")
                self.assertEqual(env["RMW_IMPLEMENTATION"],"rmw_zenoh_cpp")
                self.assertIn("127.0.0.1:7447",env["ZENOH_CONFIG_OVERRIDE"])
            self.runprocess.side_effect=launch
            self.cmd("router 192.0.2.11 192.0.2.12")
            self.assertFalse(paths[0].exists())
        with patch.dict(os.environ, {"RMW_IMPLEMENTATION":"rmw_fastrtps_cpp"}):
            self.assertEqual(field.clean_env()["RMW_IMPLEMENTATION"], "rmw_fastrtps_cpp")

    def test_labels_and_command_origin(self):
        self.cmd(self.base)
        with patch.dict(os.environ,{"MAKEFLAGS":"-n","MISSION_DIR":"bad","ROS_DOMAIN_ID":"3","ROBOT_NAME":"tb_wrong"}):
            self.cmd("solo check")
            call=self.runprocess.call_args
            self.assertIn("ROBOT_NAME=tb_fake",call.args[0])
            self.assertIn("ROS_DOMAIN_ID=61",call.args[0])
            self.assertNotIn("MAKEFLAGS",call.kwargs["env"])
            self.assertNotIn("MISSION_DIR",call.kwargs["env"])
        self.runprocess.reset_mock()
        for bad in ["solo assemble pear","solo run r01 stop","solo note S2","solo drive-b1 maybe"]:
            with self.assertRaises(ValueError):
                self.cmd(bad)
        self.runprocess.assert_not_called()

    def test_no_accidental_motion(self):
        self.cmd(self.base)
        for action in ("teleop","drive-b1","mission"):
            with patch.object(sys.stdin,"isatty",return_value=False), self.assertRaises(ValueError):
                self.cmd("solo "+action)
        with patch.object(sys.stdin,"isatty",return_value=True),patch("builtins.input",return_value=""),self.assertRaises(ValueError):
            self.cmd("solo drive-b1 ref")
        self.runprocess.assert_not_called()

    def mock_survey(self):
        self.cmd(self.base+" --angled")
        p=field.load("solo")
        for key in field.STATIONS:
            self.note(p,key,[.1,.2,.3])
        folder=field.notes("solo")/"20261214_100100_123456"
        folder.mkdir()
        (folder/"real_mission.yaml").write_text(yaml.safe_dump(dict(
            survey=dict(robot="tb_fake",domain="61",session="solo",map_sha256=p["map_sha256"]),
            target_fruit="apple")))
        self.preview_calls=[]
        def run(cmd,**_):
            self.preview_calls.append(cmd)
            if cmd[2].startswith("preview-"):
                root=("logs/previews/REAL_" if cmd[2]=="preview-mission" else "logs/first_leg/REAL_solo/")
                out=field.SEVEN/(root+"20261214_123456_"+str(len(self.preview_calls)))
                out.mkdir(parents=True)
                (out/"routes.png").write_bytes(b"synthetic")
                (out/"routes.json").write_text("{}")
        self.runprocess.side_effect=run
        return field.STORE/"solo"/"mission_review.json"

    def test_start_aborts_when_combined_scan_and_camera_check_fails(self):
        self.mock_survey()
        with patch.object(sys.stdin,"isatty",return_value=False),self.assertRaises(ValueError):
            self.cmd("solo start apple")
        self.runprocess.assert_not_called()
        def run(cmd,**kwargs):
            if cmd[2]=="note":
                raise field.subprocess.CalledProcessError(1,cmd)
        self.runprocess.side_effect=run
        with patch.object(field,"managed_nav") as nav,patch.object(sys.stdin,"isatty",return_value=True), \
                patch("builtins.input") as consent,self.assertRaises(field.subprocess.CalledProcessError):
            self.cmd("solo start apple --a1")
        history=[c.args[0] for c in self.runprocess.call_args_list]
        self.assertEqual([c[2] for c in history],["locate","note"])
        self.assertIn("LOCATE_SIGNS=0",history[0])
        self.assertIn("LOCATE_BAY=a1",history[0])
        self.assertIn("FIELD_START=1",history[-1])
        consent.assert_not_called()
        nav.assert_not_called()

    def test_b1_does_not_boot_navigation_for_a_known_blocked_start(self):
        self.mock_survey()
        def run(cmd,**kwargs):
            if cmd[2]=="note":
                self.note(field.load("solo"),"A",[.1,.2,.3],stamp="20261215_103100_111115",
                          map_footprint_clear=False)
        self.runprocess.side_effect=run
        with patch.object(field,"managed_nav") as nav,patch.object(sys.stdin,"isatty",return_value=True), \
                self.assertRaisesRegex(ValueError,"短程起点"):
            self.cmd("solo start b1 --a1")
        nav.assert_not_called()
        self.assertEqual([c.args[0][2] for c in self.runprocess.call_args_list],["locate","note"])
        profile=field.load("solo")
        self.assertEqual(field.snapshot(profile,"B1",profile["robots"][0]),[.1,.2,.3])

    def test_start_never_uses_an_old_start_or_old_mission(self):
        self.mock_survey()
        self.cmd("solo start apple --show")
        self.runprocess.assert_not_called()
        with patch.object(field,"managed_nav") as nav, patch.object(sys.stdin,"isatty",return_value=True), \
                patch("builtins.input") as consent:
            with self.assertRaisesRegex(ValueError,"新起点"):
                self.cmd("solo start apple")
            self.assertEqual([x[2] for x in self.preview_calls],
                             ["locate","note"])
            self.assertIn("LOCATE_SIGNS=auto",self.preview_calls[0])
            old=self.runprocess.side_effect
            def run(cmd,**kwargs):
                if cmd[2]=="note":
                    self.note(field.load("solo"),"A",[.1,.2,.3],stamp="20261215_103000_111111")
                old(cmd,**kwargs)
            self.runprocess.side_effect=run
            with self.assertRaisesRegex(ValueError,"录点有更新"):
                self.cmd("solo start apple")
            nav.assert_not_called()
            consent.assert_not_called()

    def test_start_uses_new_capture_and_confirmation_then_closes_nav(self):
        ticket=self.mock_survey()
        old=self.runprocess.side_effect
        folder=field.notes("solo")
        def run(cmd,**kwargs):
            old(cmd,**kwargs)
            if cmd[2]=="note":
                stamp=f"20261215_103000_{len(self.preview_calls):06d}"
                self.note(field.load("solo"),"A",[.1,.2,.3],stamp=stamp)
            if cmd[2]=="assemble":
                new=folder/"20261215_103100_111111"
                new.mkdir()
                (new/"real_mission.yaml").write_bytes(next(folder.glob("*/real_mission.yaml")).read_bytes())
        self.runprocess.side_effect=run
        with patch.object(sys.stdin,"isatty",return_value=True),patch.object(field,"open_image"), \
                patch.object(field,"managed_nav") as nav,patch("builtins.input",return_value="") as consent:
            with self.assertRaisesRegex(ValueError,"已取消"):
                self.cmd("solo start b1 --manual")
            self.assertEqual(self.preview_calls[0][2],"scan-fit")
            self.assertIn("FIELD_START=1",next(x for x in self.preview_calls if x[2]=="note"))
            nav.return_value.__exit__.assert_called_once()
            self.assertEqual(self.preview_calls[-1][2],"preview-b1")
            consent.return_value="solo"
            self.cmd("solo start apple")
            self.assertIn("LAB7_TURN_PROGRESS=1",nav.call_args.args[0])
            self.assertEqual(nav.return_value.__exit__.call_count,2)
            self.assertEqual(consent.call_count,2)
            self.assertEqual([c[2] for c in self.preview_calls[-2:]],["preview-mission","mission"])
            self.assertIn("FIELD_WATCH=1",self.preview_calls[-2])
            self.assertIn("LAB7_SCOUT=123",self.preview_calls[-1])
            self.assertFalse(ticket.exists())

    @unittest.skipUnless(hasattr(os,"killpg"),"WSL process groups")
    def test_nav_owned_process_stops_even_when_preview_fails(self):
        msg="[lifecycle_manager_navigation]: Managed nodes are active"
        cmd=[sys.executable,"-u","-c",f"import time; print({msg!r}); time.sleep(30)"]
        with self.assertRaisesRegex(RuntimeError,"preview"):
            with field.managed_nav(cmd,self.root,os.environ,self.root,timeout=3) as proc:
                self.assertIsNone(proc.poll())
                raise RuntimeError("preview")
        self.assertIsNotNone(proc.poll())
        cmd[-1]="print('[lifecycle_manager_localization]: Managed nodes are active')"
        with self.assertRaisesRegex(ValueError,"提前退出"):
            with field.managed_nav(cmd,self.root,os.environ,self.root,timeout=3):
                self.fail("wrong manager")

    def test_managed_nav_reports_a_blocked_last_leg_without_reusing_old_warnings(self):
        goal = "Received a goal, begin computing control effort.\n"
        fail = "detected collision ahead!\n"*3+"Controller patience exceeded\nGoal failed\n"
        path = self.root/"test.log"
        field.nav_failure_note(path)
        for log in (goal+fail+goal+"Goal failed", goal+fail+"Reached the goal!",
                    goal+"detected collision ahead!\nGoal failed"):
            path.write_text(log)
            field.nav_failure_note(path)
        self.assertNotIn("预判", self.out.getvalue())
        path.write_text(goal+fail)
        field.nav_failure_note(path)
        self.assertIn("连续预判", self.out.getvalue())
        self.assertIn(str(path), self.out.getvalue())

    def test_scout_is_bound_to_the_specific_review(self):
        ticket=self.mock_survey()
        with patch.object(sys.stdin,"isatty",return_value=True),patch.object(field,"open_image"), \
                patch("builtins.input",return_value="solo") as consent:
            self.cmd("solo preview --scout")
            self.assertTrue(ticket.exists())
            with self.assertRaises(ValueError):
                self.cmd("solo mission")
            consent.assert_not_called()
            self.cmd("solo mission --scout")
            self.assertEqual(len(self.preview_calls),2)
            self.assertTrue(all("LAB7_SCOUT=1" in c for c in self.preview_calls))
            self.assertFalse(ticket.exists())
            self.cmd("solo preview")
            with self.assertRaises(ValueError):
                self.cmd("solo mission --scout")
            with self.assertRaises(ValueError):
                self.cmd("solo go-b1 --scout")
            self.assertEqual(consent.call_count,1)

    def test_scout_order_cannot_change_after_review(self):
        ticket=self.mock_survey()
        with patch.object(sys.stdin,"isatty",return_value=True),patch.object(field,"open_image"), \
                patch("builtins.input",return_value="solo") as consent:
            self.cmd("solo preview --scout-123")
            with self.assertRaises(ValueError):
                self.cmd("solo mission --scout")
            consent.assert_not_called()
            self.cmd("solo mission --scout-123")
            self.assertFalse(ticket.exists())
            self.assertTrue(all("LAB7_SCOUT=123" in c for c in self.preview_calls))
            self.cmd("solo preview --scout")
            with self.assertRaises(ValueError):
                self.cmd("solo mission --scout-123")
            self.assertEqual(consent.call_count,1)

    def test_turn_progress_is_opt_in(self):
        self.mock_survey()
        self.assertIn("LAB7_TURN_PROGRESS=1",self.cmd("solo nav turns --show"))
        self.assertNotIn("LAB7_TURN_PROGRESS",self.cmd("solo nav --show"))
        with self.assertRaises(ValueError):
            self.cmd("solo nav invalid --show")

    def test_combined_review_confirms_only_current_plot(self):
        ticket=self.mock_survey()
        with patch.object(sys.stdin,"isatty",return_value=True),patch.object(field,"open_image") as show:
            for action in ["go","go-b1"]:
                full=action=="go"
                with patch("builtins.input",return_value="solo"):
                    self.cmd("solo "+action)
                a,b=self.preview_calls[-2:]
                self.assertEqual(a[2],"preview-mission" if full else "preview-b1")
                self.assertEqual(b[2],"mission" if full else "drive-b1")
                image=show.call_args.args[0]
                self.assertEqual(image.name,"routes.png")
                self.assertIn(("FIELD_REVIEW="+str(image.with_suffix(".json").relative_to(field.SEVEN)))
                              if full else "B1_REVIEW="+image.parent.name, b)
                self.assertFalse(ticket.exists())
            with self.assertRaisesRegex(ValueError,"已使用"):
                self.cmd("solo mission")
            self.assertEqual(len(self.preview_calls),4)

    def test_declined_dry_and_failed_go_never_start(self):
        self.mock_survey()
        with patch.object(field,"open_image") as show,patch.object(sys.stdin,"isatty",return_value=True):
            for action in ["go","go-b1"]:
                self.cmd("solo "+action+" --show")
            self.runprocess.assert_not_called()
            show.assert_not_called()
            for action in ["go","go-b1"]:
                with patch("builtins.input",return_value=""), self.assertRaisesRegex(ValueError,"取消"):
                    self.cmd("solo "+action)
            self.assertEqual([c[2] for c in self.preview_calls],["preview-mission","preview-b1"])
            self.runprocess.side_effect=field.subprocess.CalledProcessError(2,["make","-s","preview-mission"])
            with patch("builtins.input") as answer,self.assertRaises(field.subprocess.CalledProcessError):
                self.cmd("solo go")
            answer.assert_not_called()
            self.assertEqual(show.call_count,2)
            self.assertFalse((field.STORE/"solo"/"mission_review.json").exists())

    def test_combined_blocked_preview_opens_diagnostic_without_prompt(self):
        ticket=self.mock_survey()
        draw=self.runprocess.side_effect
        def blocked(cmd,**kwargs):
            draw(cmd,**kwargs)
            raise field.subprocess.CalledProcessError(2,cmd)
        self.runprocess.side_effect=blocked
        with patch.object(field,"open_image") as show, patch("builtins.input") as answer:
            for action in ("go","go-b1"):
                with self.assertRaises(field.subprocess.CalledProcessError):
                    self.cmd("solo "+action)
                self.assertFalse(ticket.exists())
                answer.assert_not_called()
                self.assertEqual(show.call_args.args[0].name,"routes.png")
                self.assertNotEqual(show.call_args.args[0].parent,field.STORE/"solo")
            self.assertEqual(show.call_count,2)
            self.assertEqual([c[2] for c in self.preview_calls],["preview-mission","preview-b1"])

    def test_recheck_shows_only_new_failure_snapshot(self):
        ticket=self.mock_survey()
        draw=self.runprocess.side_effect
        with patch.object(sys.stdin,"isatty",return_value=True),patch.object(field,"open_image") as show:
            def changed(cmd,**kwargs):
                draw(cmd,**kwargs)
                if cmd[2] in ("mission","drive-b1"):
                    folder=show.call_args.args[0].parent/"recheck_120000_123"
                    folder.mkdir()
                    (folder/"routes.png").write_bytes(b"blocked")
                    raise field.subprocess.CalledProcessError(2,cmd)
            self.runprocess.side_effect=changed
            for action in ("go","go-b1"):
                with patch("builtins.input",return_value="solo") as answer,self.assertRaises(field.subprocess.CalledProcessError):
                    self.cmd("solo "+action)
                answer.assert_called_once()
                self.assertEqual(show.call_args.args[0].parent.name,"recheck_120000_123")
                self.assertEqual((field.STORE/"solo"/"latest.png").read_bytes(),b"blocked")
                self.assertFalse(ticket.exists())
            self.assertEqual(show.call_count,4)
            self.assertEqual(len(self.preview_calls),4)

    def test_no_mission_when_review_is_switched_stale_or_modified(self):
        ticket=self.mock_survey()
        with patch.object(sys.stdin,"isatty",return_value=True):
            for mode in ["report","renew","age","new_note"]:
                self.cmd("solo preview")
                def change(_):
                    d=json.loads(ticket.read_text())
                    if mode=="report":
                        (field.SEVEN/d["review"]).write_text("modified")
                    elif mode=="renew":
                        self.cmd("solo preview")
                    elif mode=="age":
                        d["time"]-=301
                        ticket.write_text(json.dumps(d))
                    else:
                        self.note(field.load("solo"),"B1",[.1,.2,.3],stamp="20261214_190000_000000")
                    return "solo"
                with patch("builtins.input",side_effect=change),self.assertRaises(ValueError):
                    self.cmd("solo mission")
            self.assertTrue(all(c[2]=="preview-mission" for c in self.preview_calls))

    def test_windows_viewer_detaches_and_failure_does_not_hang(self):
        image=self.root/"routes.png"
        sp=field.subprocess
        with patch.object(field.shutil,"which",return_value="ok"),patch.object(sp,"Popen") as viewer:
            with patch.object(sp,"check_output",return_value="C:/example/routes.png\n"):
                field.open_image(image)
            self.assertEqual(viewer.call_args.args[0],["explorer.exe","C:/example/routes.png"])
            self.assertTrue(viewer.call_args.kwargs["start_new_session"])
            self.assertTrue(all(viewer.call_args.kwargs[k]==sp.DEVNULL for k in ("stdin","stdout","stderr")))
            with patch.object(sp,"check_output",side_effect=sp.TimeoutExpired("wslpath",2)):
                field.open_image(image)
            viewer.assert_called_once()

    def test_reject_invalid_robot_domain_and_alias(self):
        for bad in ["one t1 tb_fake 233 --map lab9","one x tb_fake 01 --map lab9",
                    "one b ../bad 77 --map lab9","pair p tb_x tb_x 32 --map lab9",
                    "survey ../p tb_x 44","one b tb_x 31 --map lab9 --speed nan"]:
            with self.assertRaises(ValueError):
                self.cmd(bad)
        source=ROOT/"task1/maps/arena.yaml"
        m=yaml.safe_load(source.read_text())
        alias=self.root/"renamed.yaml"
        (self.root/"another.pgm").write_bytes((source.parent/m["image"]).read_bytes())
        alias.write_text(yaml.safe_dump(dict(m,image="another.pgm")))
        with self.assertRaisesRegex(ValueError,"仿真"):
            self.cmd("one s tb_fake 15 --map "+str(alias))

    def test_reject_map_replacement(self):
        self.cmd(self.base)
        file=field.STORE/"solo/arena/map.yaml"
        file.write_text(file.read_text()+"\n")
        with self.assertRaisesRegex(ValueError,"改变"):
            self.cmd("solo nav")
        self.runprocess.assert_not_called()

    def test_unknown_start_does_not_require_saved_poses(self):
        self.cmd(self.base)
        self.cmd("pair duo tb_a tb_b 62 --map lab9")
        with patch.dict(os.environ, {"LOCATE_PEER":"tb_stale","LOCATE_MODE":"apply"}):
            for action,robot,peer in [("solo locate","tb_fake",""),("duo locate","tb_a","tb_b"),
                                      ("duo locate-a","tb_a",""),("duo locate-b","tb_b","")]:
                for flag,mode in [("","apply"),(" --dry-run","observe")]:
                    line=self.cmd(action+flag+" --show")
                    self.assertIn("ROBOT_NAME="+robot+" ",line)
                    self.assertIn("LOCATE_MODE="+mode,line)
                    self.assertIn("LOCATE_PEER="+peer+" ",line)
                    self.assertIn("USE_SIM_TIME=false",line)
                    self.assertNotIn("tb_stale",line)
        self.assertIn("LOCATE_SIGNS=auto",self.cmd("duo locate --auto-signs --show"))
        self.assertIn("LOCATE_SIGNS=1",self.cmd("solo locate --signs --dry-run --show"))
        sample=self.cmd("duo locate --diagonal --dry-run --show")
        self.assertIn("LOCATE_SIGNS=diagonal",sample)
        self.assertIn("LOCATE_MODE=observe",sample)
        self.assertIn("LOCATE_PEER=tb_b",sample)
        self.assertIn("LOCATE_SIGNS=0",self.cmd("duo locate --show"))
        with patch.dict(os.environ, {"LOCATE_BAY":"a2"}):
            self.assertIn("LOCATE_BAY= ",self.cmd("solo locate --show"))
            self.assertNotIn("LOCATE_BAY",field.clean_env())
        self.assertIn("LOCATE_BAY=a2",self.cmd("solo locate --a2 --dry-run --show"))
        self.assertIn("seek → note A", self.cmd("solo start apple --seek --show"))
        with self.assertRaises(ValueError):
            self.cmd("solo start b1 --seek --a1 --show")
        self.assertIn("locate --a1",self.cmd("solo start b1 --a1 --show"))
        self.assertIn("locate --a2",self.cmd("solo start apple --a2 --show"))
        for bad in ("solo locate-b", "duo locate --force", "solo locate 1.5 2.5 0",
                    "solo locate --a2 --a1","solo start apple --manual --a1","duo locate-a --a2",
                    "solo start b1 --a2 --a1","duo locate --a1",
                    "duo locate-a --diagonal","duo locate-b --diagonal","solo locate --diagonal",
                    "duo locate --diagonal --auto-signs","duo locate --signs --diagonal",
                    "solo locate --auto-signs --signs"):
            with self.assertRaises(ValueError):
                self.cmd(bad)
        self.runprocess.assert_not_called()

    def test_live_is_read_only_scoped_to_one_mission_or_pair_trial(self):
        self.cmd(self.base)
        self.cmd("pair duo tb_a tb_b 62 --map lab9")
        for action in ("solo live", "duo live r01"):
            self.assertIn("不发车", self.cmd(action+" --show"))
        for action in ("solo live r01","duo live","duo live ../wrong","duo live r01 extra"):
            with self.assertRaises(ValueError):
                self.cmd(action+" --show")
        self.runprocess.assert_not_called()

    def test_seek_is_separate_and_scopes_both_robots(self):
        self.cmd(self.base)
        self.cmd("pair duo tb_a tb_b 62 --map lab9")
        for flag,mode in [("","apply"),(" --dry-run","observe")]:
            line=self.cmd("solo seek"+flag+" --show")
            for token in (" seek ", "LOCATE_SIGNS=auto","LOCATE_MODE="+mode,"LOCATE_PEER= "):
                self.assertIn(token,line)
            pair=self.cmd("duo seek"+flag+" --show")
            for token in (" seek ","LOCATE_PEER=tb_b","ROBOT_NAME=tb_a","LOCATE_MODE="+mode,"LOCATE_SIGNS=auto"):
                self.assertIn(token,pair)
        for bad in ["duo seek --diagonal","solo seek --turn","solo seek --signs","solo locate --seek"]:
            with self.assertRaises(ValueError):
                self.cmd(bad+" --show")
        self.runprocess.assert_not_called()

    def test_locate_view_never_falls_back_to_old_success(self):
        self.cmd(self.base)
        p=field.load("solo")
        parent=field.SEVEN/"logs/locate/REAL_solo"
        first=parent/"20261214_200000_000001"
        last=parent/"20261214_200002_000001"
        first.mkdir(parents=True)
        data=dict(session="solo",robots={"tb_fake":{"write":"verified"}},apply=True,passed=True,
                  domain=p["domain"],map_sha256=p["map_sha256"])
        (first/"result.json").write_text(json.dumps(data))
        (first/"tb_fake.png").write_text("synthetic")
        with patch.object(field,"open_image") as open_image:
            self.assertIn("已复核",self.cmd("solo locate-view"))
            open_image.assert_called_once_with(first/"tb_fake.png")
            open_image.reset_mock()
            last.mkdir()
            with self.assertRaisesRegex(ValueError,"中断"):
                self.cmd("solo locate-view")
            for change in (dict(domain="222"),dict(map_sha256="different"),dict(robots={"tb_b":{}})):
                (last/"result.json").write_text(json.dumps(dict(data,**change)))
                with self.assertRaisesRegex(ValueError,"不符"):
                    self.cmd("solo locate-view")
            (last/"result.json").write_text(json.dumps(dict(data,passed=False,reason="no scan")))
            self.assertIn("no scan",self.cmd("solo locate-view"))
            self.assertIn("无法复算",self.cmd("solo locate-view --replay"))
            # An interrupted look may have left a pre-turn image in older logs.
            data["robots"]["tb_fake"] = dict(write="none",
                view=dict(yaw=.85, commanded=True, last_odom_yaw=.25))
            (last/"result.json").write_text(json.dumps(dict(data,passed=False,reason="interrupted")))
            (last/"tb_fake.png").write_text("pre-turn")
            self.assertIn("只有转动前",self.cmd("solo locate-view"))
            self.assertIn("+14.3°",self.cmd("solo locate-view --replay"))
            open_image.assert_not_called()
            self.runprocess.assert_not_called()

    def test_real_replay_is_offline_and_bound_to_session(self):
        from field_replay import trajectory
        self.cmd(self.base)
        p=field.load("solo")
        survey=dict(session="solo",map_sha256=p["map_sha256"],robot="tb_fake",domain="61")
        folder=field.SEVEN/"logs/missions"
        folder.mkdir(parents=True)
        data=dict(mode="REAL",robot="tb_fake",survey=survey,signs=[],arrivals=[],duration_s=2.,
                  track=[[0.,1.,2.,0.],[.2,1.,2.,0.],[1.2,2.,2.,0.]],
                  success=False,reason="</script><script>window.bad()</script>",target="apple")
        base=folder/"REAL_20261215_010200_123456.json"
        base.write_text(json.dumps(data))
        other=dict(data,survey=dict(survey,domain="12"),reason="other-trial")
        (folder/"REAL_20261215_010200_123459.json").write_text(json.dumps(other))
        with patch.object(field,"open_image") as show:
            self.cmd("solo replay --show")
            show.assert_not_called()
            self.cmd("solo replay")
        out=show.call_args.args[0]
        text=out.read_text()
        self.assertIn('"sim":false',text)
        self.assertNotIn("other-trial",text)
        self.assertNotIn(data["reason"],text)
        self.assertNotIn("tb_fake",text)
        self.assertNotIn("@@RECORDS@@",text)
        self.assertEqual(json.loads(base.read_text()),data)
        self.runprocess.assert_not_called()
        with self.assertRaises(ValueError):
            trajectory([[3.,0.,0.],[1.,1.,0.]])
        with self.assertRaises(ValueError):
            trajectory([[0.,0.,float("nan")]])

    def test_short_replay_only_checks_the_b1_trip_in_this_session(self):
        from field_replay import single
        self.cmd(self.base)
        p=field.load("solo")
        goal=[1.,2.,.4]
        sign=dict(t_s=1.8,room="B1",marker_id=23,label="apple",image_stamps_ns=[5,6,7])
        data=dict(mode="REAL",session="solo",map_sha256=p["map_sha256"],robot="tb_fake",domain="61",
                  signs=[sign],arrivals=[dict(requested=goal,measured=goal,t_s=1.7)],duration_s=2.,requested_B1=goal,
                  track=[[0.,0.,1.,0.],[1.2,1.,2.,.4]],success=True,chosen="B1")
        folder=field.SEVEN/"logs/first_leg/REAL_solo"
        for i,record in enumerate((data,dict(data,domain="62"),dict(data,map_sha256="other"))):
            d=folder/f"20261215_14010{i}_123456"
            d.mkdir(parents=True)
            (d/"attempt.json").write_text(json.dumps(record))
        with patch.object(field,"open_image") as show:
            self.cmd("solo replay")
        text=show.call_args.args[0].read_text()
        self.assertIn('"policy":"b1"',text)
        self.assertIn('"order":[1]',text)
        self.assertIn("140100_123456",text)
        self.assertNotIn("140101_123456",text)
        self.assertNotIn("140102_123456",text)
        self.runprocess.assert_not_called()
        with self.assertRaises(ValueError):
            single(data,"never a full run")
        for bad in (dict(sign,room="B2"),dict(sign,image_stamps_ns=[5,5,8]),dict(sign,t_s=1.4)):
            with self.assertRaises(ValueError):
                single(dict(data,signs=[bad]),"inconsistent",short=True)
        result=single(dict(data,success=False,signs=[],chosen=None),"stopped",short=True)
        self.assertFalse(result["ok"])

    def test_real_dual_replay_requires_the_right_map_bots_and_trial(self):
        self.cmd("pair duo tb_a tb_b 62 --map lab9")
        p=field.load("duo")
        d=field.EIGHT/"results/runs/REAL_duo_r07"
        d.mkdir(parents=True)
        summary=dict(mode="REAL",robots={"A":"tb_a","B":"tb_b"},strategy="doors",
                     details=dict(map_sha256=p["map_sha256"],domain=62), success=False,
                     reason="test",duration_s=1.)
        (d/"summary.json").write_text(json.dumps(summary))
        (d/"events.csv").write_text("t_s,agent,event,detail\n0.5,B,wait,1 needs A 1\n")
        (d/"tf.csv").write_text("t_s,ax,ay,bx,by\n0,0,0,1,0\n0.5,0.1,0,1,0\n")
        (d/"plan.json").write_text(json.dumps({"A":[[0,0],[1,0]],"B":[[1,0],[0,0]]}))
        with patch.object(field,"open_image") as show:
            self.cmd("duo replay r07")
            text=show.call_args.args[0].read_text()
            self.assertIn('"minMm":900',text)
            self.assertIn('"kind":"pair"',text)
            self.assertNotIn("tb_a",text)
            for change in (dict(mode="SIM"),dict(robots={"A":"tb_b","B":"tb_a"}),
                           dict(details=dict(summary["details"],domain=99)),
                           dict(details=dict(summary["details"],map_sha256="other"))):
                (d/"summary.json").write_text(json.dumps(dict(summary,**change)))
                with self.assertRaises(ValueError):
                    self.cmd("duo replay r07")
            show.assert_called_once()
        self.runprocess.assert_not_called()

    def test_pair_station_ownership_and_plan(self):
        self.cmd("pair duo tb_a tb_b 62 --map lab9")
        p=field.load("duo")
        text=self.cmd("duo rviz-b --show")
        self.assertIn("ROBOT_NAME=tb_b ",text)
        self.assertNotIn("robots.yaml",text)
        self.assertIn("ROBOTS=results/field/duo/robots.yaml",self.cmd("duo localise --show"))
        self.assertIn("ROBOT_NAME=tb_b",self.cmd("duo note S2 --show"))
        self.assertIn("ROBOT_NAME=tb_b",self.cmd("duo align-b --show"))
        self.assertIn("ROBOT_NAME=tb_a",self.cmd("duo align-a --show"))
        self.note(p,"S1",[0,0,0])
        self.note(p,"S2",[1,0,0])
        with self.assertRaises(ValueError):
            self.cmd("duo points")
        self.note(p,"S2",[1,0,0],1)
        self.cmd("duo points")
        self.assertIn("inspect-swap ",self.cmd("duo inspect --show"))
        self.assertIn("inspect-joint ",self.cmd("duo inspect joint --show"))
        self.assertEqual(yaml.safe_load((field.STORE/"duo/swap.yaml").read_text()),{"S1":[0,0],"S2":[1,0]})
        for action,expected in [("plan r1","plan-pass-real"),("plan r3 cbs","plan-real "),
                                ("review r1","review-pass-real"),("review r3 cbs","review-real "),
                                ("run r1 stop","SYNC=1"),("run r2 progress","SYNC=0"),
                                ("run r3 cbs","execute-real "),("plan r4 joint","SCHEDULE_SOLVER=joint"),
                                ("review r4 joint","joint_r4.json"),("run r4 joint","execute-real ")]:
            self.assertIn(expected,self.cmd("duo "+action+" --show"))
        with self.assertRaises(ValueError):
            self.cmd("duo run r1 stop")
        with self.assertRaises(ValueError):
            self.cmd("duo run r1 rolling")
        self.runprocess.assert_not_called()

    def test_pair_location_only_no_trial_or_other_robots(self):
        import csv
        self.cmd("pair duo tb_a tb_b 62 --map lab9")
        profile=field.load("duo")
        for i,names in enumerate([["tb_a","tb_b"],["tb_b"],["tb_b","tb_a"],["tb_3"]]):
            stamp=f"20261215_103205_{i:06d}"
            dst=field.SEVEN/"logs/locate/REAL_duo"/stamp/"result.json"
            dst.parent.mkdir(parents=True)
            dst.write_text(json.dumps(dict(profile,mode="REAL",utc=stamp,passed=True,apply=True,
                robots={n:dict(write="verified") for n in names})))
        self.cmd("duo recap")
        self.runprocess.assert_not_called()
        path,=(field.STORE/"duo/replays").glob("*/localisation.csv")
        with path.open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual([r["scope"] for r in rows],["both","one_of_pair"])
        self.assertEqual(rows[0]["robots"],"tb_a / tb_b")
        self.assertFalse((path.parent/"runs.csv").exists())

    def test_pair_recap_filters_prefix_and_checks_identity_including_failures(self):
        self.cmd("pair duo tb_a tb_b 62 --map lab9")
        profile=field.load("duo")
        self.cmd("duo recap --show")
        self.runprocess.assert_not_called()
        records=field.EIGHT/"results/runs"
        for slot,trial,ok in [("duo","r1",True),("duo","r2",False),("duo_x","r3",True)]:
            d=records/("REAL_"+slot+"_"+trial)
            d.mkdir(parents=True)
            meta=dict(mode="REAL",robots=dict(A="tb_a",B="tb_b"),success=ok,reason="" if ok else "stop",
                      details=dict(session=slot,domain="62",map_sha256=profile["map_sha256"]))
            (d/"summary.json").write_text(json.dumps(meta))
        self.runprocess.return_value.returncode=0
        with patch.object(field,"open_image") as view:
            self.cmd("duo recap")
            self.assertEqual(self.runprocess.call_args.args[0][-2:],
                             [str(records/("REAL_duo_"+t)) for t in ("r1","r2")])
            view.assert_called_once()
            for bad in ("x_r3","r1 r1","../other","r4"):
                with self.assertRaises(ValueError):
                    self.cmd("duo recap "+bad)
            self.runprocess.assert_called_once()

    def test_door_plan_preserves_map_headings_and_never_skips_review(self):
        self.cmd("pair duo tb_a tb_b 62 --map lab9 --scale 3 --speed 0.07")
        p=field.load("duo")
        self.assertEqual(p["scale"],3)
        self.assertTrue(is_reference(field.STORE/"duo/arena/map.yaml"))
        self.note(p,"S1",[0,0,1.04])
        self.note(p,"S2",[1,0,-2.1],1)
        self.cmd("duo points")
        with patch.dict(os.environ, {"LAB8_FINE_LOCAL":"1"}):
            self.assertNotIn("LAB8_FINE_LOCAL", field.clean_env())
            self.assertNotIn("LAB8_FINE_LOCAL", self.cmd("duo nav --show"))
            self.assertIn("LAB8_FINE_LOCAL=1", self.cmd("duo nav doors --show"))
            for cmd in ["duo nav-a doors --show","duo nav turns --show"]:
                with self.assertRaises(ValueError):
                    self.cmd(cmd)
        self.assertNotIn("BOTH_MAPS=1",self.cmd("duo plan r01 doors --show"))
        for bad in ("review r01 doors --both-maps","run r01 doors --both-maps",
                    "plan r01 cbs --both-maps","plan r01 --both-maps",
                    "plan r01 doors --detour","plan r01 doors-sync --both-maps --detour",
                    "plan r01 cbs --detour","review r01 doors --detour","run r01 doors --detour"):
            with self.assertRaises(ValueError):
                self.cmd("duo "+bad+" --show")
        for command,expected in (("inspect doors","inspect-doors"),("plan r01 doors","SCHEDULE_SOLVER=doors"),
                                 ("plan r01 doors --both-maps","BOTH_MAPS=1"),
                                 ("plan r01 doors --both-maps --detour","DOOR_DETOUR=1"),
                                 ("plan r01 doors --detour --both-maps","BOTH_MAPS=1"),
                                 ("plan r02 doors-sync --both-maps","BOTH_MAPS=1"),
                                 ("plan r02 doors-sync","SCHEDULE_SOLVER=doors_sync"),
                                 ("review r02 doors-sync","doors_sync_r02.json"),
                                 ("run r02 doors-sync","doors_sync_r02.json"),
                                 ("review r01 doors","doors_r01.json"),("run r01 doors","execute-real")):
            self.assertIn(expected,self.cmd("duo "+command+" --show"))
        with self.assertRaises(ValueError):
            self.cmd("duo run r01 doors")
        self.cmd("pair slow tb_a tb_b 62 --map lab9")
        with self.assertRaisesRegex(ValueError,"限速"):
            self.cmd("slow plan r01 doors --show")
        self.runprocess.assert_not_called()

    def test_mapf_extensions_use_separate_reviewed_dual_costmap_plans(self):
        self.cmd("pair duo tb_a tb_b 62 --map lab9 --scale 3 --speed 0.07")
        self.cmd("pair fast tb_a tb_b 62 --map lab9 --speed 0.08")
        p = field.load("duo")
        self.note(p, "S1", [0, 0, 1.04])
        self.note(p, "S2", [1, 0, -2.1], 1)
        self.cmd("duo points")
        for method in ("parking", "reservation", "doors-cbs"):
            internal = method.replace("-", "_")
            with self.subTest(method=method):
                self.assertIn("INSPECT_ALGORITHM="+internal, self.cmd(f"duo inspect {method} --show"))
                plan = self.cmd(f"duo plan r01 {method} --both-maps --show")
                self.assertIn("BOTH_MAPS=1", plan)
                self.assertIn("SCHEDULE_SOLVER="+internal, plan)
                for action in ("review", "run"):
                    self.assertIn(internal+"_r01.json", self.cmd(f"duo {action} r01 {method} --show"))
                for bad in (f"duo plan r01 {method}", f"duo plan r01 {method} --both-maps --detour",
                            f"fast plan r01 {method} --both-maps", f"fast run r01 {method}"):
                    with self.assertRaises(ValueError):
                        self.cmd(bad+" --show")
                saved = field.STORE/"duo"/(internal+"_r01.json")
                saved.write_text(json.dumps({"planner": "doors"}))
                with self.assertRaisesRegex(ValueError, "规划方法"):
                    self.cmd(f"duo review r01 {method}")
                saved.write_text(json.dumps({"planner": internal}))
                if method == "doors-cbs":
                    with self.assertRaisesRegex(ValueError, "solver label"):
                        self.cmd(f"duo review r01 {method}")
                    saved.write_text(json.dumps({"planner": internal, "solver": "cbs"}))
                with self.assertRaisesRegex(ValueError, "预览记录"):
                    self.cmd(f"duo run r01 {method}")
        self.assertIn("SCHEDULE_SOLVER=cbs", self.cmd("duo plan r01 cbs --show"))
        self.assertIn("/cbs_r01.json", self.cmd("duo review r01 cbs --show"))
        self.runprocess.assert_not_called()

    def test_joint_review_needs_matching_order_and_unchanged_plan(self):
        self.cmd("pair duo tb_a tb_b 62 --map lab9")
        p=field.load("duo")
        self.note(p,"S1",[0,0,0])
        self.note(p,"S2",[1,0,0],1)
        self.cmd("duo points")
        folder=field.STORE/"duo"
        plan=folder/"joint_r1.json"
        plan.write_text('{"planner":"cbs"}')
        with self.assertRaisesRegex(ValueError,"规划方法"):
            self.cmd("duo review r1 joint")
        plan.write_text('{"planner":"joint"}')
        seen=[]
        def run(cmd,**_):
            seen.append(cmd[2])
            if cmd[2]=="review-real":
                file=field.EIGHT/"results/map_checks/synthetic/reachability.png"
                file.parent.mkdir(parents=True,exist_ok=True)
                file.write_bytes(b"synthetic only")
            if cmd[2]=="check-link":
                plan.write_text('{"planner":"joint","changed":true}')
        self.runprocess.side_effect=run
        with patch.object(field,"open_image") as show:
            self.cmd("duo review r1 joint")
            show.assert_called_once()
        with patch.object(sys.stdin,"isatty",return_value=True),patch("builtins.input",return_value="duo"):
            with self.assertRaisesRegex(ValueError,"有更新"):
                self.cmd("duo run r1 joint")
        self.assertNotIn("execute-real",seen)

    def test_first_leg_reference_and_capture_mismatch(self):
        self.cmd(self.base+" --scale 3")
        p=field.load("solo")
        self.note(p,"A",first_leg.REFERENCE_A)
        env=dict(MAP=str(field.STORE/"solo/arena/map.yaml"),ROS_DOMAIN_ID="61",
                 ROS_LOCALHOST_ONLY="0",ROBOT_NAME="tb_fake",LAB7_ROUTE="corridor",REAL_SPEED=".10")
        camera=field.SEVEN/"config/real_mission.yaml"
        camera.parent.mkdir(parents=True)
        for filename in ("real_mission.yaml","nav_tuning.yaml"):
            (camera.parent/filename).write_bytes((ROOT/"task1/config"/filename).read_bytes())
        with patch.object(first_leg,"LAB",field.SEVEN),patch.dict(os.environ,env):
            d,labels=first_leg.read_targets("solo",True,False)
            self.assertEqual(d["goal"],first_leg.REFERENCE_B1)
            self.assertEqual(labels[7],"banana")
            with self.assertRaises(ValueError):
                first_leg.read_targets("solo", False, False)
            self.note(p,"B1",[-1.145,1.22,1.5708],domain="23")
            with self.assertRaises(ValueError):
                first_leg.read_targets("solo",False,False)
            self.note(p,"A",[0,0,0])
            with self.assertRaisesRegex(ValueError,"A1"):
                first_leg.read_targets("solo",True,False)

    def room_fixture(self):
        self.cmd(self.base)
        self.cmd("one fresh tb_new 69 --map lab9")
        old=field.load("solo")
        labels={7:"banana",23:"apple",42:"strawberry"}
        self.note(old,"A",[.25,0.,0.])
        for i,(marker,label) in enumerate(labels.items(),1):
            x=-2.+i*.75
            self.note(old,f"B{i}",[x,1.,0.],marker_id=marker,label=label,image_stamps_ns=[1,2,3])
            self.note(old,f"P{i}",[x,2. if i==1 else 1.75,0.])
        folder=field.notes("solo")
        records={f.stem.split("_")[0]:json.loads(f.read_text()) for f in folder.glob("*.json")}
        data=field_notes.candidate(records,"apple",labels)
        data.update(survey=dict(robot="tb_fake",domain="61",session="solo",map_sha256=old["map_sha256"]),
                    marker_id_to_fruit=labels)
        cfg=folder/"20261214_102000_100000/real_mission.yaml"
        cfg.parent.mkdir()
        cfg.write_text(yaml.safe_dump(data))
        return field.load("fresh"),cfg

    def test_reuse_only_geometry_with_local_start_and_live_signs(self):
        p,original=self.room_fixture()
        saved=original.read_bytes()
        dest=field.notes("fresh")
        self.cmd("fresh reuse solo --show")
        self.assertFalse(dest.exists())
        self.cmd("fresh reuse solo")
        self.cmd("fresh reuse solo")
        self.assertEqual([f.name for f in dest.iterdir()],[field_notes.REFERENCE_FILE])
        self.assertEqual(len(field.borrowed_rooms(p)[0]),6)
        with self.assertRaisesRegex(ValueError,"AT=A"):
            field.snapshot(p,"A","tb_new")
        start=[0.,0.,0.]
        self.note(p,"A",start,stamp="20200101_000000_000000")
        for sub in ("maps","config"):
            (field.SEVEN/sub).symlink_to(ROOT/"task1"/sub,target_is_directory=True)
        with patch.object(first_leg,"LAB",field.SEVEN), patch.object(field_notes,"LAB",field.SEVEN), \
                patch.dict(os.environ,dict(ROS_LOCALHOST_ONLY="0",ROS_DOMAIN_ID="69",ROBOT_NAME="tb_new",
                    USE_SIM_TIME="false",LAB7_ROUTE="corridor",MAP=str(field.STORE/"fresh/arena/map.yaml"))), \
                patch.object(sys,"argv",["field_notes.py","assemble","--session","fresh","--fruit","strawberry"]):
            leg,_=first_leg.read_targets("fresh",False,False)
            self.assertEqual((leg["start"],leg["goal"]),(start,[-1.25,1.,0.]))
            field_notes.main()
            task=yaml.safe_load(field.latest_mission(p).read_text())
            self.assertEqual(task["survey"]["robot"],"tb_new")
            self.assertEqual(task["start_pose"],start)
            self.assertEqual(task["target_fruit"],"strawberry")
            self.assertEqual(len(task["room_reference"]["stations"]),6)
            self.assertIn("MISSION_DIR=",self.cmd("fresh preview --show"))
            self.note(p,"P2",[-.5,1.5,0.],stamp="20200101_000000_000001")
            with self.assertRaises(ValueError):
                field.latest_mission(p)
            field_notes.main()
            task=yaml.safe_load(field.latest_mission(p).read_text())
            self.assertNotIn("P2",task["room_reference"]["stations"])
            self.assertEqual(task["rooms"]["room_2"]["goal_pose"],[-.5,1.5,0.])
        self.cmd("fresh reuse --clear")
        self.assertEqual(field.borrowed_rooms(p),({},None))
        self.assertEqual(field.snapshot(p,"A","tb_new"),start)
        self.assertEqual(original.read_bytes(),saved)
        self.runprocess.assert_not_called()

    def test_reuse_rejects_mismatch_blockage_failed_local_and_modified_source(self):
        p,original=self.room_fixture()
        self.cmd("one scaled tb_new 69 --map lab9 --scale 2")
        with self.assertRaisesRegex(ValueError,"地图不一致"):
            self.cmd("scaled reuse solo")
        with patch("field_map.station_clearance",return_value={"P2":False}):
            with self.assertRaisesRegex(ValueError,"P2"):
                self.cmd("fresh reuse solo")
        self.assertFalse(field.notes("fresh").exists())
        self.cmd("fresh reuse solo")
        with self.assertRaises(ValueError):
            field.snapshot(p,"B1","tb_other")
        with self.assertRaises(ValueError):
            field.borrowed_rooms(dict(p,domain="80"))
        self.note(p,"B1",None,success=False)
        with self.assertRaisesRegex(ValueError,"B1"):
            field.snapshot(p,"B1","tb_new")
        original.write_bytes(original.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError,"已更改"):
            field.snapshot(p,"B2","tb_new")
        self.runprocess.assert_not_called()

    def test_assemble_and_recapture(self):
        self.cmd(self.base)
        p=field.load("solo")
        for at in field.STATIONS:
            self.note(p,at,[0,0,0])
        d=field.notes("solo")/"20261214_101000_100000"
        d.mkdir()
        cfg=d/"real_mission.yaml"
        cfg.write_text(yaml.safe_dump({"survey":dict(robot="tb_fake",domain="61",session="solo",
            map_sha256=p["map_sha256"]),"target_fruit":"apple"}))
        self.assertIn("MISSION_DIR=logs/poses/REAL_solo/20261214_101000_100000",self.cmd("solo preview --show"))
        with self.assertRaises(ValueError):
            self.cmd("solo mission")
        self.note(p,"P1",[1,0,0],stamp="20261214_102000_100000")
        with self.assertRaisesRegex(ValueError,"更新"):
            self.cmd("solo preview --show")
        self.runprocess.assert_not_called()

    def test_survey_only_has_safe_subset(self):
        self.cmd("survey map01 tb_test 67")
        self.assertIn("MAP=maps/map01.yaml",self.cmd("map01 save-map --show"))
        self.assertIn("mapping",self.cmd("map01 mapping --show"))
        with self.assertRaises(ValueError):
            self.cmd("map01 nav")
        self.runprocess.assert_not_called()

    def test_survey_snapshot_alias_and_no_overwrite(self):
        self.cmd("survey map01 tb_test 67")
        dry = self.cmd("map01 save-map map01b --show")
        self.assertIn("MAP=maps/map01b.yaml",dry)
        self.assertLess(dry.index("survey-save"),dry.index("save-map"))
        self.assertIn("survey-live",self.cmd("map01 live-map --show"))
        self.assertIn("survey-live",self.cmd("map01 teleop --show"))
        self.assertIn("survey-start",self.cmd("map01 mapping --show"))
        self.assertIn("map01b.yaml",self.cmd("map01 inspect-map map01b --show"))
        for arg in ("../wrong", "map.yaml", "a b", "/bad", "one"):
            with self.assertRaises(ValueError):
                self.cmd("map01 save-map "+arg)
        maps=field.EIGHT/"maps"
        maps.mkdir()
        for ext in (".pgm",".yaml"):
            path=maps/("map01"+ext)
            path.write_bytes(b"preserve")
            with self.assertRaisesRegex(ValueError,"已存在"):
                self.cmd("map01 save-map")
            self.assertEqual(path.read_bytes(),b"preserve")
            path.unlink()
        self.runprocess.assert_not_called()

    def test_survey_map_plot_and_new_localisation_session(self):
        import cv2
        self.cmd("survey map01 tb_test 67")
        maps=field.EIGHT/"maps"
        maps.mkdir()
        info=dict(image="map01.pgm", origin=[-1.5,-1.5,0], resolution=.05,
                  negate=0, mode="trinary", free_thresh=.25, occupied_thresh=.65)
        yml=maps/"map01.yaml"
        yml.write_text(yaml.safe_dump(info))
        grid=np.full((60,60),205,dtype=np.uint8)
        pgm=maps/info["image"]
        cv2.imwrite(str(pgm),grid)
        with self.assertRaisesRegex(ValueError,"墙或空地"):
            field.inspect_map(yml,field.STORE/"map01")
        grid[5:55,5:55]=254
        grid[5:55,5]=0
        cv2.imwrite(str(pgm),grid)
        original=read_map(yml)[2]
        with patch.object(field,"open_image") as show:
            self.assertIn("未知 1100 格",self.cmd("map01 inspect-map"))
            show.assert_called_once()
            self.assertTrue(show.call_args.args[0].is_file())
        self.cmd("one nav01 tb_test 67 --map "+str(yml)+" --scale 3")
        self.assertEqual(field.load("nav01")["unknown_preserved"],9900)
        self.assertEqual(read_map(yml)[2],original)
        with self.assertRaisesRegex(ValueError,"不能套用"):
            self.cmd("nav01 drive-b1 ref --show")
        self.runprocess.assert_not_called()

    def test_survey_source_must_match_selected_laser(self):
        spec=importlib.util.spec_from_file_location("survey",ROOT/"task2/scripts/check_survey.py")
        survey=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(survey)
        mapper=NS(node_namespace="/",node_name="rtabmap")
        old=NS(node_namespace="/",node_name="map_server")
        self.assertTrue(survey.source_ok([],[],"start"))
        self.assertFalse(survey.source_ok([],[],"live"))
        self.assertFalse(survey.source_ok([mapper],[],"save"))
        self.assertTrue(survey.source_ok([mapper],[mapper],"live"))
        for pubs,mode in (([mapper],"start"),([old],"save"),([old,mapper],"live"),
                          ([mapper,mapper],"save")):
            with self.assertRaises(RuntimeError):
                survey.source_ok(pubs,[mapper],mode)
        grid=NS(header=NS(frame_id="map"),data=[0,-1,-1,100],
                info=NS(width=2,height=2,resolution=.05,
                        origin=NS(position=NS(x=0.,y=0.))))
        self.assertIn("墙 1 格",survey.describe(grid))
        grid.data=[-1]*4
        self.assertIsNone(survey.describe(grid))
        grid.header.frame_id="odom"
        with self.assertRaises(RuntimeError):
            survey.describe(grid)

    def test_preview_ticket_expires_or_is_used(self):
        file=self.root/"ticket.json"
        file.write_text(json.dumps(dict(at=15,data={"v":2})))
        with patch.object(first_leg.time,"time",return_value=70):
            first_leg.match_ticket({"v":2},self.root)
            with self.assertRaises(ValueError):
                first_leg.match_ticket({"v":3},self.root)
        with patch.object(first_leg.time,"time",return_value=316),self.assertRaises(ValueError):
            first_leg.match_ticket({"v":2},self.root)
        (self.root/"attempt.json").write_text("{}")
        with patch.object(first_leg.time,"time",return_value=70),self.assertRaises(ValueError):
            first_leg.match_ticket({"v":2},self.root)


class ArenaComparison(unittest.TestCase):
    def test_only_matching_simulations_can_be_compared(self):
        from field_replay import render

        a = dict(sim=True, policy="ordered", case=0, end=123)
        b = dict(a, policy="fixed")
        def make(c):
            return render({}, [a, c], "abc", sim=True, paired=True)

        self.assertIn('"paired":true', make(b))
        for wrong in (a, dict(b, case=1), dict(b, sim=False), dict(b, end=0), dict(b, bothMaps=True)):
            with self.assertRaises(ValueError):
                make(wrong)

    def test_sim_baseline_keeps_scene_and_search_defaults_to_ordered(self):
        spec = importlib.util.spec_from_file_location("practice", ROOT/"rehearse.py")
        practice = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(practice)

        def command(*args):
            with patch.object(sys, "argv", ["rehearse.py", *args]), patch.object(
                    practice, "arena_trial", side_effect=lambda cmd, paired: (cmd, paired)):
                return practice.main()

        opts = ("sim-search", "--side", "left", "--order", "321", "--fruit", "banana", "--turns")
        varying, _ = command(*opts,"--bay-hint","--jitter","844","--shift-cm","-1","--place-cm","0","8")
        self.assertIn("--bay-hint",varying)
        self.assertEqual(varying[varying.index("--jitter")+1],"844")
        self.assertEqual(varying[varying.index("--shift-cm")+1],"-1")
        i = varying.index("--place-cm")
        self.assertEqual(varying[i+1:i+3],["0","8"])
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            command("sim-swap","--bay-hint")
        for mode in ("sim-search", "sim-b1", "sim-swap"):
            self.assertNotIn("--zenoh",command(mode)[0])
            self.assertIn("--zenoh",command(mode, "--zenoh")[0])
        for mode in ("sim-search", "sim-b1"):
            self.assertNotIn("--guided", command(mode)[0])
            cmd, paired = command(mode, "--guided", "--zenoh")
            self.assertFalse(paired)
            self.assertIn("--guided", cmd)
            self.assertIn("--zenoh", cmd)
        with contextlib.redirect_stderr(io.StringIO()):
            for bad in (("sim-b1","--slip"),("sim-b1","--obstruction"),("sim-search","--compare"),
                        ("sim-swap",), ("full",), ("sim-locate",)):
                with self.assertRaises(SystemExit):
                    command(*bad, "--guided")
        with patch.object(practice.sp, "call", return_value=0) as start:
            for mode in ("sim-locate", "sim-locate-pair"):
                self.assertEqual(command(mode, "--zenoh"),0)
                self.assertIn("--zenoh", start.call_args.args[0])
        with contextlib.redirect_stderr(io.StringIO()):
            for mode in ("full", "sim-relay", "locate", "pair"):
                with self.assertRaises(SystemExit):
                    command(mode, "--zenoh")
        slip, paired = command("sim-b1", "--turns", "--slip")
        self.assertIn("--slip",slip)
        self.assertFalse(paired)
        obstruction, paired = command("sim-b1","--obstruction")
        self.assertIn("--obstruction",obstruction)
        self.assertIn("--b1",obstruction)
        self.assertFalse(paired)
        with contextlib.redirect_stderr(io.StringIO()):
            for bad in (("sim-b1","--side","left"),("sim-b1","--slip"),("sim-search",),("full",)):
                with self.assertRaises(SystemExit):
                    command(*bad,"--obstruction")
        with contextlib.redirect_stderr(io.StringIO()):
            for bad in (("sim-b1","--side","left"),("sim-search",),("sim-swap",),("full",)):
                with self.assertRaises(SystemExit):
                    command(*bad,"--slip")
        leg, paired = command("sim-b1", "--turns", "--order", "321")
        self.assertFalse(paired)
        self.assertIn("--b1", leg)
        self.assertNotIn("--scout-123", leg)
        self.assertEqual(leg[leg.index("--side") + 1], "right")
        self.assertIn("--turns", leg)
        cmd, paired = command(*opts, "--compare")
        self.assertTrue(paired)
        self.assertIn("--scout-123", cmd)
        self.assertNotIn("--scout-123", command(*opts, "--scout")[0])
        self.assertEqual([s for s in cmd if s != "--scout-123"],
                         [s for s in command(*opts, "--baseline")[0] if s != "--baseline"])
        opts = ("sim-swap", "--diagonal", "--placement", "--delay", "6", "--inset-cm", "-4")
        self.assertNotIn("--both-maps",command(*opts)[0])
        for suffix in ("--baseline","--compare"):
            self.assertIn("--both-maps",command(*opts,"--both-maps",suffix)[0])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            command("sim-swap","--both-maps")
        cmd, paired = command(*opts, "--compare")
        self.assertTrue(paired)
        self.assertEqual(cmd, [s for s in command(*opts, "--baseline")[0] if s != "--baseline"])
        with contextlib.redirect_stderr(io.StringIO()):
            for flag in ("--baseline", "--scout-123", "--compare", "--manual"):
                with self.assertRaises(SystemExit):
                    command("sim-b1", flag)
            for bad in (("sim-swap",), ("sim-search", "--baseline"), ("locate",), ("full",)):
                with self.assertRaises(SystemExit):
                    command(*bad, "--compare")


class GeometricChecks(unittest.TestCase):
    def test_whole_track_uses_one_snapshot_but_not_a_stale_map(self):
        from field_map import read_map, square_margin, track_margins

        info, pixels, _ = read_map(LAB9)
        points = [first_leg.REFERENCE_A, first_leg.REFERENCE_B1, [-1.124, 2.017, 1.57], [-50, -50, 0]]
        expected = [square_margin(info, pixels, p, .15) for p in points]
        self.assertEqual(track_margins(info, pixels, iter(points), .15), expected)
        wall = pixels.copy()
        wall.fill(255 if info["negate"] else 0)
        self.assertLess(track_margins(info, wall, points, .15)[0], 0)
        self.assertGreater(expected[0], 0)

    def test_actual_orientation_matters_on_reference_raster(self):
        points = dict(A1=first_leg.REFERENCE_A,B1=first_leg.REFERENCE_B1,
                      B3=[.137,1.591,-.066],A2=[-1.598,.296,-.231])
        self.assertEqual(station_clearance(LAB9,points),
                         dict(A1=True,B1=True,B3=False,A2=False))

    def test_scan_filters_and_respects_laser_frame_orientation(self):
        scan=NS(angle_min=0.,angle_increment=math.pi/2,range_min=.1,range_max=4.,
                ranges=[1.,2.,math.inf,0.,math.nan,4.1])
        q=NS(x=0.,y=0.,z=math.sqrt(.5),w=math.sqrt(.5))
        tf=NS(translation=NS(x=1.,y=-1.),rotation=q)
        self.assertTrue(np.allclose(project(scan,tf),[[1.,0.],[-1.,-1.]]))
        tf.rotation=NS(x=1.,y=0.,z=0.,w=0.)
        self.assertTrue(np.allclose(project(scan,tf),[[2.,-1.],[1.,-3.]]))
        scan.angle_increment=0.
        with self.assertRaises(ValueError):
            project(scan,tf)

    def test_alignment_uses_wall_cells_not_unknowns_or_clipped_coordinates(self):
        cells=np.zeros((24,30),dtype=np.int8)
        cells[:,3]=100
        cells[4,12]=-1
        info=dict(resolution=.05,origin=[-1.,0.,0.])
        points=np.array([[-.825,.225],[-.725,.225],[-.375,.225],[-1.01,.225]])
        hits,data=compare(info,cells,points)
        self.assertEqual(list(hits),[True,True,False,False])
        self.assertEqual(data["wall_fraction"],.5)
        self.assertEqual(data["off_map"],1)
        with self.assertRaises(ValueError):
            compare(info,cells,np.zeros((0,2)))

    def test_full_payload_not_just_filename_or_extent(self):
        info,pixels,key=read_map(LAB9)
        origin=NS(position=NS(x=info["origin"][0],y=info["origin"][1]),orientation=NS(x=0,y=0,z=0,w=1))
        meta=NS(width=pixels.shape[1],height=pixels.shape[0],resolution=info["resolution"],origin=origin)
        msg=NS(header=NS(frame_id="map"),info=meta,data=occupancy(info,pixels).ravel().tolist())
        self.assertEqual(check_live(msg,LAB9),key)
        msg.data[0]=99
        with self.assertRaises(RuntimeError):
            check_live(msg,LAB9)
        meta.resolution*=2
        with self.assertRaises(RuntimeError):
            check_live(msg,LAB9)

    def test_preserve_grey_only_and_no_source_modification(self):
        info,pix,original=read_map(LAB9)
        with self.assertRaises(ValueError):
            preserve_unknown(LAB9)
        with tempfile.TemporaryDirectory() as t:
            dst=subdivide(LAB9,Path(t)/"fine",3)
            self.assertTrue(is_reference(dst))
            self.assertGreater(preserve_unknown(dst),0)
            fine,arr,_=read_map(dst)
            self.assertTrue(is_reference(dst))
            self.assertTrue(np.array_equal(occupancy(fine,arr)[::3,::3]==-1,pix[::-1]==205))
            for pose in [first_leg.REFERENCE_A,first_leg.REFERENCE_B1]:
                self.assertAlmostEqual(square_margin(info,pix,pose,.15),square_margin(fine,arr,pose,.15),places=5)
            self.assertLess(square_margin(fine,arr,[-100.,1.,0.],.15),0)
        self.assertEqual(read_map(LAB9)[2],original)

    def test_turn_requires_more_room_than_straight(self):
        arr=np.full((22,40),254,dtype=np.uint8)
        arr[7:14,:]=0
        f,t=planner.masks(arr,.05,.15)
        self.assertTrue(f[10,10])
        self.assertFalse(t[10,10])
        self.assertEqual(planner.search(arr,.05,(5,10),(35,10),.15),[(x,10) for x in range(5,36)])
        arr[10,18]=255
        self.assertFalse(planner.search(arr,.05,(5,10),(35,10),.15))
        arr[10,18]=0
        arr[10,20]=253
        self.assertFalse(planner.search(arr,.05,(5,10),(35,10),.15))

    def test_angled_corridor_closed_pixels_and_no_corner_cut(self):
        y,x=np.indices((44,44))
        grid=np.where(abs(y-x)<=5,0,254).astype(np.uint8)
        self.assertFalse(planner.search(grid,.05,(7,7),(36,36),.14))
        self.assertEqual(planner.search(grid,.05,(7,7),(36,36),.14,angled=True),
                         [(i,i) for i in range(7,37)])
        for value in (253,254,255):
            grid[21,22]=value
            self.assertFalse(planner.search(grid,.05,(7,7),(36,36),.14,angled=True))
        grid[21,22]=0
        grid[21,25]=255
        self.assertFalse(planner.search(grid,.05,(7,7),(36,36),.14,angled=True))

    def test_45_degree_sweep_checks_intermediate_headings_and_direction(self):
        for value in (254,255):
            grid=np.zeros((65,65),dtype=np.uint8)
            grid[32,32]=value
            step=1/60
            straight,rot=planner.masks(grid,step,.14)
            diag=planner.diagonal_mask(grid,step,.14)
            partial=planner.eighth_turn_masks(grid,step,.14)
            x,y=36,21
            self.assertTrue(straight[y,x] and diag[y,x])
            self.assertFalse(rot[y,x])
            def fits(a,b):
                return planner.turn_fits(a,b,x,y,rot,partial)
            self.assertTrue(fits((1,0),(1,1)))
            self.assertTrue(fits((-1,-1),(-1,0)))
            self.assertFalse(fits((1,0),(1,-1)))
            self.assertFalse(fits((0,1),(1,1)))
            self.assertFalse(fits((0,1),(1,0)))
            self.assertFalse(fits((0,1),(1,-1)))
            self.assertFalse(fits((0,1),(0,-1)))
            self.assertFalse(partial[1][0,0])

    def test_small_fit_at_rest(self):
        from fit_initial_pose import fit
        # Asymmetric test rectangle, with unknown cells beyond the wall.
        cells=np.full((180,200),-1,dtype=np.int8)
        cells[18:162,18:182]=100
        cells[20:160,20:180]=0
        x,y=np.linspace(.25,1.75,110),np.linspace(.25,1.55,110)
        pts=np.array([(a,b) for a in x for b in (.2,1.6)]+
                     [(a,b) for b in y for a in (.2,1.8)])
        info=dict(origin=[0,0,0],resolution=.01)
        centre=np.array([.79,.94])
        pose=[*centre,0.]
        c,s=math.cos(.08),math.sin(.08)
        raw=(pts-centre-[.02,-.01])@np.array([[c,-s],[s,c]])+centre
        target,before,after=fit(info,cells,pose,raw)
        self.assertLess(after,before)
        np.testing.assert_allclose(target,[.81,.93,.08],atol=.002)
        c,s=math.cos(.17),math.sin(.17)
        large=(pts-centre)@np.array([[c,-s],[s,c]])+centre
        with self.assertRaisesRegex(ValueError,"超出自动校正范围"):
            fit(info,cells,pose,large)
        with self.assertRaises(ValueError):
            fit(info,cells,pose,pts)
        with self.assertRaises(ValueError):
            fit(info,cells,pose,raw[:10])

    def test_open_room_minimum_bends_and_edges(self):
        arr=np.zeros((28,28),dtype=np.uint8)
        path=planner.search(arr,.05,(5,6),(20,19),.15)
        self.assertEqual(planner.bends(path),1)
        self.assertEqual(len(path),29)
        self.assertFalse(planner.search(arr,.05,(-1,0),(2,0),.15))
        self.assertFalse(planner.search(arr,.05,(2,0),(5,8),.15))
        self.assertTrue(planner.search(arr,.05,(9,9),(9,9),.15))
        with self.assertRaises(ValueError):
            planner.search(arr,math.nan,(9,9),(9,9),.15)


if __name__=="__main__":
    unittest.main()
