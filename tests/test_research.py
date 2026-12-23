import tempfile
import unittest
from pathlib import Path
import registry
from study import evaluate


class TestResearch(unittest.TestCase):
    def test_settlement(self):
        with open("examples/demo.csv") as f:
            import csv
            r = evaluate(csv.DictReader(f))
        self.assertEqual([r[k] for k in ("win","loss","tie","overlap")], [1]*4)
        self.assertAlmostEqual(float(r["mean_net"]), -0.2/3)

    def test_gap(self):
        self.assertEqual(evaluate([dict(ts=1,index="1",signal=1)])["missing"], 1)

    def test_archive(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"docs").mkdir()
            (root/"docs/方向源.md").write_text("<!-- INDEX -->\n### R01 S Test\n", encoding="utf8")
            (root/"experiments").mkdir()
            (root/"experiments/a.md").write_text("test")
            row = dict(direction="R01",date="2026-01-01",status="待复验",question="q",
                       result="r",conclusion="c",next="n",evidence="experiments/a.md")
            registry.run(root,"archive",row)
            registry.run(root,"archive",dict(row,status="无效"))
            registry.run(root,"check")
            guide = root/registry.GUIDE
            text = registry.read(guide)
            self.assertIn("无效", text.split("###")[0])
            self.assertIn("待复验", text)
            guide.write_text("stale")
            with self.assertRaises(SystemExit):
                registry.run(root,"check")

class TestFeatures(unittest.TestCase):
    def test_flow(self):
        from features import features
        rows = [dict(ts_ms=1500,qty=q,buyer_maker=m) for q,m in [(8,False),(1,True),(1,True)]]
        r = next(features(rows))
        self.assertEqual((r["available_ts"],r["signed_volume"],r["count_balance"]), (2,6,-1))
        self.assertAlmostEqual(float(r["max_share"]), 0.8)
