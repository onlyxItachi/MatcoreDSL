"""Source-only P6 unit checks; no compilers, benchmark children or timings."""
import hashlib
import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import protocol as c
import source


class Contract(unittest.TestCase):
    def test_frozen_source(self):
        self.assertEqual(hashlib.sha256(source.render()).hexdigest(),source.RENDERED_SHA256)
        self.assertEqual(hashlib.sha256(source.P1.read_bytes()).hexdigest(),source.ORIGINAL)
        self.assertIn(b"return p1_pipeline(",source.render())

    def test_dimensions(self):
        self.assertEqual(c.payload(1,1024),3267440)
        self.assertEqual(16*5*c.R,40960)
        self.assertEqual(16*c.R,8192)
        self.assertEqual(4*c.M*c.N*35,170940)

    def test_order_and_argv(self):
        import run
        seq=run.slots()
        self.assertEqual(len(seq),18)
        self.assertEqual("".join(x["role"] for x in seq[1:-1]),"ABHAAHBABAAHHAAB")
        args={r:{tuple(run.command_for({"binary":"/fixed"},x)) for x in c.order() if x["role"]==r}
              for r in "ABH"}
        self.assertEqual(args["A"],args["B"])
        self.assertNotEqual(args["A"],args["H"])

    def test_wall_arithmetic_all_observations(self):
        vals=[[2_000_000*(1+(s["role"]=="H"))]*5 for s in c.order()]
        self.assertEqual(c.judge(vals)["status"],"PASS")
        vals[0][0]*=10
        j=c.judge(vals)
        self.assertEqual(j["status"],"FAILED")
        self.assertEqual(Fraction(*j["process_mean_ns"][0]),Fraction(sum(vals[0]),2560))
        vals[0][0]=c.FLOOR-1
        self.assertEqual(c.judge(vals)["status"],"INCONCLUSIVE")

    def test_exact_inputs(self):
        data=[[c.FLOOR]*5 for _ in c.order()]
        for value in (False,0,-2,2.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                c.judge([[value,*data[0][1:]],*data[1:]])

    def test_prelaunch_deadline_crossing_has_replayable_no_child_witness(self):
        import evidence as e
        import run
        with TemporaryDirectory() as tmp:
            root=Path(tmp); (root/"raw").mkdir()
            inert=root/"fixture"; inert.touch()
            prepared={"data":{"instances":{"timed":{"binary":str(inert),"modules":[str(inert)]}},
                              "pins":{str(inert):e.ident(inert)}}}
            e.write(root/"host-00-before.json",dict(tick=100,cpu=2,affinity=[2],logical=24,
                    load1=0.1,build_test=[],temperatures={},kernel="fixture",machine="x86_64",
                    governor="unavailable",boost="unavailable",siblings="unavailable"))
            e.write(root/"launch-00.json",dict(tick=9999))
            with patch.object(e,"now",return_value=10001), patch.object(e.subprocess,"Popen",
                    side_effect=AssertionError("a deadline-refused child must never start")):
                with self.assertRaisesRegex(e.Refused,"prelaunch-deadline"):
                    e.run_command(root,0,[str(inert),"--verify-only"],10000,c.PROCESS_SEC,c.CPU)
            self.assertEqual(list((root/"raw").iterdir()),[])
            self.assertEqual(e.read(root/"halt-00.json"),dict(tick=10001,deadline_ns=10000))
            result=run.trace(root,prepared,1,10000,True,e.now()+c.NS)
            self.assertEqual(result,dict(states=["REFUSED_BEFORE_PROCESS"]+["NOT_RUN"]*17,
                             last_ns=10001,decision=dict(status="INCONCLUSIVE",reason="prelaunch-deadline")))


if __name__=="__main__":
    unittest.main()
