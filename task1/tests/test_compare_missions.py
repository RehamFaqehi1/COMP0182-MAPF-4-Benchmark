import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_missions as review


def evidence():
    return dict(mode="SIM", target="pear", chosen="room_2", success=True, duration_s=5,
                arrivals=[dict(t_s=i+1, requested=[i,.3,.1], measured=[i,.25,.12]) for i in range(4)],
                signs=[dict(t_s=i+1.2, room=f"room_{i+1}", marker_id=i*7, label=k,
                            image_stamps_ns=[i*3+1, i*3+2, i*3+3])
                       for i,k in enumerate(["banana","pear","apple"])])


class MissionReviewTests(unittest.TestCase):
    def test_recap_keeps_position_failures_and_observation_separate_from_drives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            profile=dict(session="demo",robot="tb_fake",map_sha256="f"*64,domain="39")
            robot=dict(method="scan",write="verified")
            for i,extra in enumerate([
                dict(bay="a2",robots={"tb_fake":dict(robot,rescan_after=2)}),
                dict(apply=False,robots={"tb_fake":dict(write="none")}),
                dict(seek=True,passed=False,reason="blocked",
                     robots={"tb_fake":dict(write="none",view=dict(commanded=True,last_odom_yaw=.5))}),
                dict(mode="SIM"),dict(domain=40),dict(map_sha256="a"*64),dict(utc="stale"),
                dict(robots={"tb_other":robot}),dict(session="demo_x"),dict(apply="false"),
            ]):
                key=f"20261215_104521_{i:06d}"
                p=root/"locate/REAL_demo"/key/"result.json"
                p.parent.mkdir(parents=True)
                p.write_text(json.dumps({**profile,"utc":key,"robots":{"tb_fake":robot},
                                         "apply":True,"passed":True,**extra}))
            self.assertIsNone(review.field_recap(root,profile,"20261214"))
            out=review.field_recap(root,profile,"20261215")
            self.assertEqual([p.name for p in out.iterdir()],["localisation.csv"])
            with (out/"localisation.csv").open(encoding="utf-8-sig") as f:
                rows=list(csv.DictReader(f))
            self.assertEqual([r["amcl_verified"] for r in rows],["True","","False"])
            self.assertEqual([r["start_bay"] for r in rows],["a2","",""])
            self.assertEqual([r["rescan_after"] for r in rows],["2","",""])
            self.assertEqual(rows[1]["dry_run"],"True")
            self.assertEqual(rows[2]["turn_commanded"],"True")
            self.assertEqual(rows[2]["settled_turn_deg"],"")
            self.assertTrue(all(not r["physical_pose_checked"] for r in rows))

    def test_preview_only_export_retains_interrupted_recheck_but_no_drive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            s=dict(session="demo",robot="tb_fake",map_sha256="f"*64,domain="39")
            p=root/"first_leg/REAL_demo/20261215_104521_151515/routes.json"
            p.parent.mkdir(parents=True)
            samples=[dict(state="堵",solved=False),dict(state="通",solved=True),dict(state="通",solved=True)]
            r=dict(s,mode="REAL",ready=True,watch=dict(samples=samples,accepted=True))
            p.write_text(json.dumps(r))
            q=p.parent/"recheck_104600_123456/routes.json"
            q.parent.mkdir()
            q.write_text(json.dumps(dict(r,ready=False)))
            out=review.field_recap(root,s,"20261215")
            self.assertEqual([x.name for x in out.iterdir()],["first_previews.csv"])
            with (out/"first_previews.csv").open(encoding="utf-8-sig") as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]["sequence"],"堵 | 通 | 通")
            self.assertEqual(rows[0]["recovered"],"True")
            self.assertEqual(rows[0]["failed_recheck"],str(q.relative_to(root)))

    def test_session_recap_separates_previews_and_rejects_other_robots_maps_days(self):
        from contextlib import redirect_stdout
        import io
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            survey=dict(robot="tb_example",domain="33",session="example",map_sha256="a"*64)
            run=dict(survey=survey,robot=survey["robot"],mode="REAL",success=False,reason="Start A mismatch",
                     start_pose=[0,0,0],track=[[.3,.3,.4,0]],duration_s=.4)
            self.assertIsNone(review.field_recap(root,survey,"20261215"))
            for group,record in (("missions/REAL_20261215_01.json",run),
                 ("missions/REAL_20261215_02.json",dict(run,survey=dict(survey,map_sha256="b"*64))),
                 ("missions/REAL_20261215_03.json",dict(run,robot="tb_other")),
                 ("missions/REAL_20261215_04.json",dict(run,mode="SIM")),
                 ("missions/REAL_20261214_05.json",run),
                 ("first_leg/REAL_example/20261215_06/attempt.json",dict(run,**survey)),
                 ("previews/REAL_20261215_07/routes.json",dict(run,reachable=True,ready=False))):
                path=root/group
                path.parent.mkdir(exist_ok=True,parents=True)
                path.write_text(json.dumps(record))
            with redirect_stdout(io.StringIO()) as log:
                out=review.field_recap(root,survey,"20261215")
            self.assertIn("预览通过 0/1，单段尝试 1，完整任务尝试 1",log.getvalue())
            self.assertIn("50.0 cm",log.getvalue())
            with (out/"field_review.csv").open(encoding="utf-8-sig") as stream:
                rows=list(csv.DictReader(stream))
                self.assertEqual([r["run"] for r in rows],["REAL_20261215_01"])
                self.assertEqual(rows[0]["success"],"")
            with (out/"previews.csv").open(encoding="utf-8-sig") as stream:
                rows=list(csv.DictReader(stream))
                self.assertEqual(len(rows),1)
                self.assertEqual((rows[0]["start_ok"],rows[0]["ready"]),("","False"))

    def test_first_leg_only_exports_without_inventing_a_full_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            survey=dict(robot="tb_example",domain="33",session="example",map_sha256="a"*64)
            leg=dict(**survey,mode="REAL",success=True,arrivals=[{}],duration_s=40,
                     signs=[dict(label="banana",marker_id=7,image_stamps_ns=[7,10,11])])
            for i,domain in enumerate(("33","78")):
                p=root/f"first_leg/REAL_example/20261215_0{i}/attempt.json"
                p.parent.mkdir(parents=True)
                p.write_text(json.dumps(dict(leg,domain=domain)))
            out=review.field_recap(root,survey,"20261215")
            with (out/"first_leg.csv").open(encoding="utf-8-sig") as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),1)
            self.assertEqual((rows[0]["marker"],rows[0]["frames"],rows[0]["confirmed_still"]),("7","3",""))
            self.assertFalse((out/"field_review.csv").exists())
            self.assertFalse((out/"runs.csv").exists())
            self.assertNotEqual(review.field_recap(root,survey,"20261215"),out)

    def test_stalled_feedback_is_not_a_confirmed_stop(self):
        entry = dict(mode="SIM", robot="tb_test", reason="Stale or invalid map pose", success=False,
                     last_stale_pose_ages_s={"odom": .01, "scan": .22, "map->tb_test/odom": -.7,
                                            "tb_test/odom->tb_test/base_footprint": .6},
                     cancel_acknowledged=True)
        row = review.audit("test", entry, {})
        self.assertIsNone(row["wheel_stop_observed"])
        self.assertTrue(row["cancel_acknowledged"])
        self.assertEqual(row["map_tf_age_s"], -.7)
        self.assertEqual(row["drive_tf_age_s"], .6)
        self.assertEqual(row["odom_age_s"], .01)
        entry.update(reason="other", stop_observed=False)
        row = review.audit("other", entry, {})
        self.assertIsNone(row["drive_tf_age_s"])
        self.assertIs(row["wheel_stop_observed"], False)

    def test_feedback_loss_retains_age_and_gap_separately(self):
        data=dict(mode="REAL", reason="Lost fresh scan feedback", success=False,
                  feedback_failure={"age_s":{"scan":-.64,"odom":.01},"silence_s":{"scan":.05}})
        row=review.audit("test",data,{})
        self.assertEqual(row["scan_age_s"],-.64)
        self.assertEqual(row["scan_silence_s"],.05)
        self.assertIsNone(row["odom_silence_s"])
        self.assertIsNone(row["wheel_stop_observed"])

    def test_target_requires_observation(self):
        e = evidence()
        spec = dict(expected_ids=[0,7,14], expected_room="room_2")
        self.assertTrue(review.audit("test", e, spec)["verified_sim"])
        self.assertFalse(review.audit("test", e, dict(spec, expected_room="room_1"))["verified_sim"])
        self.assertFalse(review.audit("test", e, dict(spec, expected_ids=[0,8,14]))["verified_sim"])
        with self.assertRaises(ValueError):
            review.audit("test", dict(e, chosen="room_3"), spec)

    def test_scout_ids_are_verified_in_physical_room_order(self):
        e=evidence()
        e.update(visit_order=["room_3","room_2","room_1"],scout=dict(order=["B3","B2","B1"]))
        for i,r in enumerate(e["signs"]):
            r.update(room=e["visit_order"][i],marker_id=14-7*i)
        spec=dict(expected_room="room_2",expected_ids=[0,7,14])
        self.assertTrue(review.audit("scout",e,spec)["verified_sim"])
        e["scout"]["order"].reverse()
        with self.assertRaisesRegex(ValueError,"visits"):
            review.audit("scout",e,spec)

    def test_invalid_success_is_rejected(self):
        for field in ("image", "pose", "station", "order", "clock", "duration"):
            with self.subTest(field=field):
                d = evidence()
                if field == "image":
                    d["signs"][0]["image_stamps_ns"] = [1,1,1]
                elif field == "pose":
                    d["arrivals"][-1]["measured"][0] += .6
                elif field == "station":
                    d["signs"][1]["room"] = "room_1"
                elif field == "order":
                    d["signs"][1]["t_s"] = 1.9
                elif field == "clock":
                    d["signs"][2]["image_stamps_ns"] = [2,3,4]
                else:
                    d["duration_s"] = 1.
                with self.assertRaises(ValueError):
                    review.audit("test", d, {})

    def test_recap_groups_camera_choices_and_keeps_start_failures(self):
        short = dict(mode="REAL", success=False, reason="camera unavailable")
        original = dict(evidence(), mode="REAL", duration_s=12)
        fixed = dict(original, duration_s=8, scout=dict(ordered=True, order=["B1","B2","B3"]))
        free = dict(original, duration_s=6, scout=dict(order=["B1","B2","B3"]))
        rows = [original, fixed, free, dict(short, requested_view_policy="ordered"), short]
        with tempfile.TemporaryDirectory() as tmp, patch.object(review, "figures") as draw:
            paths = [Path(tmp)/f"run{i}.json" for i in range(len(rows))]
            for path, record in zip(paths,rows):
                path.write_text(json.dumps(record))
            out = Path(tmp)/"summary"
            groups = review.report(paths, out)
            self.assertEqual({g["view_policy"]:(g["attempts"],g["program_successes"],
                                g["successful_median_wall_s"]) for g in groups},
                             dict(survey=(1,1,12),ordered=(2,1,8),scout=(1,1,6),unrecorded=(1,0,None)))
            for call in draw.call_args_list:
                _, group, suffix = call.args
                self.assertEqual({"_"+item["view_policy"] for item,_ in group},{suffix})
            with (out/"runs.csv").open(encoding="utf-8-sig") as fd:
                runs=list(csv.DictReader(fd))
            self.assertEqual(runs[3]["visit_order"],"")
            self.assertEqual(runs[3]["view_policy"],"ordered")
            with self.assertRaisesRegex(ValueError,"policies"):
                review.audit("conflict",dict(fixed,requested_view_policy="survey"),{})

    def test_single_map_real_review_is_unconfirmed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real, sim = root/"field.json", root/"sim.json"
            sim.write_text(json.dumps(evidence()))
            real.write_text(json.dumps(dict(evidence(), mode="REAL")))
            with self.assertRaises(ValueError):
                review.report([sim,real], root/"bad", False)
            with self.assertRaises(ValueError):
                review.report([sim,sim], root/"bad2", False)
            row, = review.report([real], root/"review", False)
            self.assertEqual(row["program_successes"], 1)
            self.assertIsNone(row["verified_sim_successes"])
            with (root/"review/field_review.csv").open(encoding="utf-8-sig") as fd:
                self.assertEqual(next(csv.DictReader(fd))["success"], "")

    def test_match_by_layout_even_when_order_changes(self):
        import itertools
        with tempfile.TemporaryDirectory() as tmp:
            folders = []
            for route in ("shortest","clearance"):
                root = Path(tmp)/route
                root.mkdir()
                folders.append(root)
                rows = []
                for order in itertools.permutations("123"):
                    for target in "123":
                        i = len(rows)
                        passed = i != int(route=="clearance")
                        rows.append(dict(mode="SIM", route=route, condition="normal",
                                         run=str(i), evidence=f"{route}/{i}",
                                         expected_ids=" ".join(order), target=target,
                                         expected_room="room_"+str(order.index(target)+1),
                                         verified_sim=passed, wall_s=i+5+(route=="clearance"), reason=""))
                review.write(root/"runs.csv", rows[::-1] if route=="clearance" else rows)
            summary, = review.pairs(folders, Path(tmp)/"pairs")
            self.assertEqual(summary["both_ok"],16)
            self.assertEqual(summary["median_clearance_minus_shortest_s"],1.)
            self.assertEqual((summary["only_shortest"],summary["only_clearance"]), (1,1))
            for invalid in (folders[::-1], folders*2, [folders[0]]):
                with self.assertRaises(ValueError):
                    review.pairs(invalid,Path(tmp)/"bad")

    def test_do_not_pool_survey_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b = [Path(tmp)/s for s in ("a.json","b.json")]
            for p in (a,b):
                p.write_text(json.dumps(dict(evidence(), mode="REAL", survey=dict(map_sha256=p.name))))
            with self.assertRaises(ValueError):
                review.report([a,b],Path(tmp)/"bad",False)

    def test_preserve_failed_setup_and_fault(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(review, "LAB", Path(tmp)):
            paths = []
            for i in range(3):
                p=Path(tmp)/"logs"/f"run_{i}"
                p.mkdir(parents=True)
                paths.append(p)
                (p/"test_task.yaml").touch()
                sc = dict(expected_ids=[0,7,14], expected_room="room_2", interrupted_vision=(i==2))
                (p/"scenario.json").write_text(json.dumps(sc))
                if i:
                    log = p/"log.json"
                    d = evidence()
                    if i==2:
                        d.update(success=False, signs=d["signs"][:1], chosen=None, arrivals=d["arrivals"][:2])
                        sc["detector_drop_expected_stop"]=True
                    log.write_text(json.dumps(d))
                    sc.update(evidence=str(log.relative_to(tmp)), success=d["success"])
                    (p/"verification.json").write_text(json.dumps(sc))
            a,b = review.report(paths, Path(tmp)/"review", False)
            self.assertEqual((a["attempts"], a["started"], a["verified_sim_successes"]), (2,1,1))
            self.assertEqual(b["expected_aborts"], 1)


if __name__ == "__main__":
    unittest.main()
