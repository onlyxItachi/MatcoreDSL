"""P7 contract smoke tests: no compiler, native execution, benchmark or network."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("p7_runner_test_subject",here/"run.py")
run=importlib.util.module_from_spec(spec); spec.loader.exec_module(run)
from p7_support import c,e,source
import p7_plan as p
import p7_prepare as prep


def observations(old,peeled):
    return [[old if x["role"][0]=="O" else peeled]*5 for x in p.order()]


class Contract(unittest.TestCase):
    def test_cells_and_closed_environment(self):
        design=p.plan()
        self.assertEqual((design["mkn"],design["tiles"],design["cpu"]),([33,35,37],[5,3],2))
        self.assertEqual(design["environment"],c.ENV)
        self.assertEqual(design["seed"],c.SEED)
        self.assertEqual(design["interval"],c.SCOPE)
        self.assertEqual(design["rendered_source"],e.sha(source.render()))
        self.assertLessEqual(c.payload(0,80),design["payload_cap"])

    def test_budget_graph_and_work(self):
        labels=prep.graph()
        self.assertEqual((len(labels),len(set(labels))),(76,76))
        for role in p.PRODUCTS:
            items=[n.split(":")[-1] for n in labels if n.startswith(role+":")]
            self.assertEqual(len(items),10 if role in p.ROLES else 8)
            self.assertEqual((items[0],items[-1]),("issue","correctness"))
        self.assertEqual(len(p.slots()),34)
        self.assertEqual(len(p.order())*5*512,81920)
        self.assertEqual(len(p.order())*512,16384)
        self.assertEqual((p.PREP_SECONDS,p.AUDIT_SECONDS,p.COLLECTION_SECONDS,p.PROCESS_SECONDS),(300,180,180,20))

    def test_argv_distinguishes_only_publication(self):
        root=Path("/no/processes"); seen=set()
        for slot in p.slots():
            binary,_,_=prep.publication(root,slot["role"])
            cmd=run.command_for({"binary":str(binary)},slot)
            self.assertEqual(cmd[1:],["--verify-only"] if "endpoint" in slot else ["--measure","0","--cpu","2"])
            seen.add(str(binary))
        self.assertEqual(len(seen),4)
        self.assertEqual({len(x) for x in seen},{len(str(root/"bin/u0"))})

    def test_mean_and_categories(self):
        for q,want in ((2_000_000,"MATERIALLY_LOWER"),(3_000_000,"NO_COARSE_SEPARATION"),
                       (4_500_000,"MATERIALLY_HIGHER")):
            answer=p.judge(observations(3_000_000,q))
            self.assertEqual((answer["status"],answer["category"]),("QUALIFIED",want))
            self.assertEqual(answer["process_mean_ns"][0],[46875,8])
            self.assertEqual({k:len(v) for k,v in answer["contrasts"].items()},
                             {k:4 for k in ("Q2_Q1","O2_O1","Q2_O2","Q1_O1")})

    def test_no_filter_no_replacement(self):
        values=observations(2_000_000,2_000_000); values[9][4]=999999
        self.assertIn("floor",p.judge(values)["failures"])
        del values[9][4]
        with self.assertRaises(ValueError):
            p.judge(values)
        with self.assertRaises(ValueError):
            p.judge(observations(True,2_000_000))

    def test_shapes_and_ownership_are_physical(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/"inputs").mkdir()
            files=prep.fixtures(root,False)
            self.assertEqual(prep.fixtures(root,True),files)
            instances={r:prep.publication(root,r) for r in p.PRODUCTS}
            for a,b in (("O1","Q1"),("O2","Q2"),("OC","QC")):
                self.assertEqual(instances[a][1],instances[b][1])
            self.assertNotEqual(instances["O1"][1].stat().st_ino,instances["O2"][1].stat().st_ino)
            new=root/"inputs/r1/surplus"; new.mkdir()
            with self.assertRaises(ValueError):
                prep.fixtures(root,True)

    def test_late_success_and_unexplained_exit_require_integrity(self):
        rec=dict(pid=123,start_ns=1,end_ns=100,deadline_ns=99,returncode=0)
        inst=dict(modules=["/not/executed"],checks=dict(result_size=80)); slot=p.slots()[0]
        with self.assertRaises(ValueError):
            run.check_rows(rec,"","",slot,inst)
        rec["returncode"]=1
        with self.assertRaises(ValueError):
            run.check_rows(rec,"","",slot,inst)


if __name__=="__main__":
    unittest.main()
