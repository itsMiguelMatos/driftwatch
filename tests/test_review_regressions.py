from driftwatch import Store, metrics
import unittest

class ReviewRegression(unittest.TestCase):
    def test_empty_metrics(self):
        self.assertEqual(metrics([])["coverage"],0)
        self.assertIsNone(metrics([])["accuracy"])

    def test_boolean_timestamp(self):
        with Store(":memory:") as store:
            with self.assertRaises(ValueError):
                store.record("x",True,"v1",.5,{"x":1})

    def test_conflicting_retry(self):
        with Store(":memory:") as store:
            self.assertTrue(store.record("x",1,"v1",.5,{"x":1}))
            self.assertFalse(store.record("x",1,"v1",.5,{"x":1}))
            with self.assertRaises(ValueError):
                store.record("x",1,"v1",.6,{"x":1})
