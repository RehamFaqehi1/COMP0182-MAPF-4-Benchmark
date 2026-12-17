"""Only synthetic frames, temporary directories and local non-blocking sockets."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import field_live as live
import field_signal as signal


class FieldLive(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.profile = dict(robots=["tb_a"], session=self.root.name, domain=12, map_sha256="mock_map")
        self.frame = dict(mode="REAL", robot="tb_a", survey=self.profile,
                          track=[[.1, 0, 0, 1.1]], signs=[], arrivals=[], target="apple")

    def receiver(self):
        read = live.Receiver(self.profile)
        self.addCleanup(read.close)
        return read

    def test_channel_scope_no_network_and_no_reopening_closed_runs(self):
        read = self.receiver()
        file = self.root/"real.json"
        for key,value in (("domain", 42), ("session","elsewhere"), ("map_sha256","other")):
            with self.assertRaises(OSError):
                signal.send(file, dict(self.frame, survey=dict(self.profile,**{key:value})))
        signal.send(file, dict(self.frame,mode="SIM"))
        self.assertIsNone(read.poll())
        with self.assertRaises(RuntimeError):
            live.Receiver(self.profile)
        signal.send(file, self.frame)
        self.assertEqual(len(read.poll()["track"]),1)
        points=[[i/10, i*.1, 1, 2] for i in range(1,7)]
        data=dict(self.frame,track=points,signs=[dict(t_s=.6,room="room_3",label="apple",
                              marker_id=23,image_stamps_ns=[1,2,3])])
        signal.send(file,data)
        signal.send(file,data)
        signal.send(file,self.frame)
        state=read.poll()
        self.assertEqual(len(state["track"]),6)
        self.assertEqual(state["signs"],[[.6,"B3","apple",23,3]])
        signal.send(file, dict(data, duration_s=.65,success=True))
        signal.send(file,data)
        self.assertTrue(read.poll()["ok"])
        signal.send(self.root/"first.json",dict(self.frame,requested_B1=[0.,0.,0.]))
        signal.send(file,data)
        state=read.poll()
        self.assertFalse(state["done"])
        self.assertEqual(state["order"],["B1"])
        self.assertEqual(len(state["track"]),1)

    def test_no_viewer_or_full_queue_never_breaks_mission(self):
        from mission.field_check import FieldCheck
        obj=FieldCheck.__new__(FieldCheck)
        with patch.dict(os.environ,FIELD_SESSION=self.profile["session"]):
            obj.display_sample()
            obj.file=self.root/"single.json"
            obj.data=self.frame
            obj.display_sample()
            read=self.receiver()
            for _ in range(100):
                obj.display_sample()
            self.assertEqual(read.poll()["track"],self.frame["track"])
            with patch.object(signal,'send',side_effect=BlockingIOError):
                obj.display_sample()

    def test_pair_partial_record_and_untrusted_messages(self):
        self.profile["robots"].append("tb_b")
        self.assertIsNone(live.pair_frame(self.root,self.profile))
        data=dict(mode="REAL",robots={"A":"tb_a","B":"tb_b"},details=self.profile,reason="incomplete")
        paths=dict(A=[[1,2],[3,4]],B=[[3,4],[1,2]])
        file=self.root/'summary.json'
        file.write_text(json.dumps(data))
        (self.root/'plan.json').write_text(json.dumps(paths))
        (self.root/'tf.csv').write_text('t_s,ax,ay,bx,by\n0,1,2,3,4\n0.2,1,3,')
        (self.root/'events.csv').write_text('t_s,agent,event,detail\n0,A,move,1\n.1,B,abort,<unsafe>\n')
        state=live.pair_frame(self.root,self.profile)
        self.assertEqual(state["track"],[[0.,1.,2.,3.,4.]])
        self.assertEqual(state["events"][-1], [.1,"B","abort",""])
        self.assertFalse(state["done"])
        self.assertEqual(state["options"],[paths])
        for field,value in (("robots",["tb_b","tb_a"]),("domain","0"),("map_sha256","wrong"),
                            ("session","other")):
            with self.assertRaises(ValueError):
                live.pair_frame(self.root,dict(self.profile,**{field:value}))
        with self.assertRaises(ValueError):
            live.pair_frame(self.root)
        (self.root/'options.json').write_text(json.dumps([{"paths":paths}]*2))
        file.write_text(json.dumps(dict(data,duration_s=.3,reason="aborted",success=False)))
        state=live.pair_frame(self.root,self.profile)
        self.assertEqual(len(state["options"]),2)
        self.assertTrue(state["done"])
        self.assertFalse(state["ok"])
        file.write_text(json.dumps(dict(data,mode="SIM")))
        with self.assertRaises(ValueError):
            live.pair_frame(self.root,self.profile)
        self.assertEqual(len(live.pair_frame(self.root)["track"]),1)

    def test_statistics_before_trace_thinning_and_javascript_escaping(self):
        raw=[[.2*i,1.,1.,2.,1.] for i in range(600)]
        raw[1][3]=1.1
        state=live.compact({"track":raw})
        self.assertEqual(raw[-1],state["track"][-1])
        self.assertNotIn(raw[1],state["track"])
        self.assertAlmostEqual(state["nearest"],.1)
        rows=[[0,0,0,0],[.1,1,0,0],[.2,1,1,0],[2.,2,2,0]]
        self.assertAlmostEqual(live.compact(dict(track=rows))["metres"],2.)
        escaped=live.script_data(["a</script>&b"])
        self.assertNotIn("</",escaped)
        self.assertEqual(json.loads(escaped),["a</script>&b"])
        live.save_frame(self.root,31,None)
        self.assertEqual((self.root/"pulse.js").read_text(),"window.receive([31,null]);\n")
        self.assertFalse((self.root/"pulse.tmp").exists())
