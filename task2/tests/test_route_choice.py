"""A delay may rank already-approved routes. It cannot grant permission to move."""
from dataclasses import replace
from importlib.util import find_spec
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from scripts.relay import compile_relay
from scripts import route_choice as choice


class Choice(unittest.TestCase):
    def setUp(self):
        self.primary = {
            "A":[(-.42,-.91),(-.15,-.47),(-.4,-.22),(-.7,-.22),(-1.,.08),(-1.17,.56),(-.87,1.05)],
            "B":[(-.87,1.05),(-1.17,.56),(-.85,.38),(-.52,.34),(-.52,.34),(-.15,-.47),(-.42,-.91)],
        }
        self.alternate = {k:list(reversed(self.primary[q])) for k,q in (("A","B"),("B","A"))}
        self.a, self.cert = compile_relay(self.primary,.51)
        self.b, cert = compile_relay(self.alternate,.51)
        self.branch = dict(paths=self.alternate,relay=cert)
        self.positions = {"A":self.primary["A"][1],"B":self.primary["B"][0]}

    def test_gates_follow_only_the_selected_geometry(self):
        verify=Mock(return_value=self.branch["relay"])
        routes=choice.verified(self.primary,[self.branch],.51,verify)
        verify.assert_called_once_with(self.alternate)
        self.assertEqual(routes,[self.a,self.b])
        self.assertEqual(choice.compare(routes,0)[0],0)
        self.assertEqual(choice.compare(routes,-14)[0],0)
        lag=choice.exit_lag(self.a,dict(A=1,B=0),self.positions)
        self.assertEqual(choice.compare(routes,lag)[0],1)
        self.assertEqual(choice.compare([self.a],lag)[0],0)
        self.assertTrue(self.a.enabled("A",dict(A=2,B=0)))
        self.assertFalse(self.b.enabled("A",dict(A=2,B=0)))
        self.assertGreaterEqual(self.b.verify()["swept_m"],.51)
        with self.assertRaises(ValueError):
            choice.verified(self.primary,[self.branch],.51,lambda _:self.cert)

    def test_no_rechoice_after_entering_a_divergent_segment(self):
        for a,b in ((0,0),(0,2),(2,1)):
            with self.assertRaises(RuntimeError):
                choice.exit_lag(self.a,dict(A=a,B=b),self.positions)
        for position in ((3.,0.),(math.nan,0.)):
            with self.assertRaises(RuntimeError):
                choice.exit_lag(self.a,dict(A=1,B=0),dict(self.positions,B=position))
        with self.assertRaises(ValueError):
            choice.compare([self.a],math.nan)
        for i in (0,1,-2,-1):
            altered=list(self.b.stops["A"])
            altered[i]=(0.,0.)
            with self.assertRaises(ValueError):
                choice.shared_exits([self.a,replace(self.b,stops=dict(self.b.stops,A=tuple(altered)))])
        with self.assertRaises(ValueError):
            choice.shared_exits([self.a,replace(self.b,minimum=.50)])

    @unittest.skipUnless(find_spec("rclpy") and find_spec("nav2_msgs"),"ROS overlay required")
    def test_supervisor_persists_the_selected_plan_before_release(self):
        from scripts.relay_control import RelayControl

        with TemporaryDirectory() as d:
            node=Mock(arrival_tolerance=.025,field_limits=True,paths=self.primary)
            node.trial.directory=Path(d)
            node.trial.info={"details":{}}
            with self.assertRaises(ValueError):
                RelayControl(node,self.a,barrier=True,detours=[self.branch])
            ctrl=RelayControl(node,self.a,detours=[self.branch])
            ctrl.done["A"]=1
            ctrl.choose(self.positions)
            self.assertIsNone(ctrl.choices)
            self.assertEqual(ctrl.route,self.b)
            self.assertEqual(node.paths,self.alternate)
            self.assertEqual(node.trial.info["details"]["choice"]["number"],2)
            self.assertEqual(node.trial.info["details"]["relay"],self.branch["relay"])
            self.assertEqual(json.loads((Path(d)/"plan.json").read_text()),json.loads(json.dumps(self.alternate)))
            self.assertEqual(len(json.loads((Path(d)/"options.json").read_text())),2)
            node.event.assert_called_once()
            node.send_goal.assert_not_called()
