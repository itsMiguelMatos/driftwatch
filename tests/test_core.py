import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from driftwatch import Store,train,predict,divergence,demo,compare

class ObservabilityTests(unittest.TestCase):
    def test_model(self):
        m=train([({"x":float(x)},int(x>0)) for x in range(-20,21)])
        self.assertGreater(predict(m,{"x":19.}),.8)
        self.assertLess(predict(m,{"x":-19.}),.2)
    def test_divergence(self):
        self.assertAlmostEqual(divergence(list(range(100)),list(range(100))),0)
        self.assertGreater(divergence(list(range(100)),list(range(1000,1100))),.5)
    def test_delayed_and_conflicting(self):
        with TemporaryDirectory() as d:
            s=Store(Path(d)/"x.db")
            self.assertTrue(s.record("a",10,"v",.8,{"x":2}))
            self.assertFalse(s.record("a",10,"v",.8,{"x":2}))
            with self.assertRaises(ValueError):s.record("a",10,"v",.4,{"x":2})
            s.label("a",30,1)
            self.assertIsNone(s.cohort("v",0,20,20)[0]["label"])
            self.assertEqual(s.cohort("v",0,20,30)[0]["label"],1)
            with self.assertRaises(ValueError):s.label("a",30,0)
            s.close()
    def test_demo(self):
        with TemporaryDirectory() as d:
            r=demo(Path(d)/"demo.db")
            self.assertIn("utilization",r["drift_alerts"])
            self.assertLess(r["current"]["accuracy"],r["reference"]["accuracy"])
            self.assertLess(r["current"]["coverage"],1)
    def test_small_cohort(self):
        r=[{"features":{"x":1},"score":.2,"label":None}]
        self.assertEqual(compare(r,r)["status"],"insufficient samples")

class ImportTests(unittest.TestCase):
    def test_retry(self):
        from ingest import ingest
        import json
        with TemporaryDirectory() as d:
            path=Path(d)/"rows.jsonl"
            path.write_text(json.dumps(dict(id="a",ts=1,model="v",score=.5,features={"x":1}))+"\n")
            store=Store(Path(d)/"data.sqlite")
            self.assertEqual(ingest(store,path,"predictions"),(1,0))
            self.assertEqual(ingest(store,path,"predictions"),(0,1))
            store.close()
