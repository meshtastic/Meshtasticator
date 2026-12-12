import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from lib.batch_results import paired_differences, summarize_differences
from lib.config import Config
from lib.discrete_event import sim_report


class TestBatchResults(unittest.TestCase):
    def test_paired_differences_and_missing_values(self):
        differences = paired_differences([1, 15, 0, np.nan], [0, 10, 4, 3])
        np.testing.assert_equal(differences, [1, 5, -4, np.nan])
        mean, std, count = summarize_differences(differences)
        self.assertAlmostEqual(mean, 2 / 3)
        self.assertAlmostEqual(std, np.std([1, 5, -4]))
        self.assertEqual(count, 3)
        self.assertEqual(summarize_differences(np.array([np.nan]))[2], 0)
        with self.assertRaises(ValueError):
            paired_differences([1, 2], [1])

    def test_report_names_distinguish_routers_and_comparisons(self):
        conf = Config()
        with tempfile.TemporaryDirectory() as directory:
            original = os.getcwd()
            try:
                os.chdir(directory)
                sim_report(conf, {"value": [1]}, "test", 5)
                baseline = conf.SELECTED_ROUTER_TYPE
                conf.SELECTED_ROUTER_TYPE = SimpleNamespace(name="OTHER")
                sim_report(conf, {"value": [2]}, "test", 5)
                sim_report(conf, {"value": [3]}, "test", 5, comparison_to=baseline)
            finally:
                os.chdir(original)
            files = sorted(path.name for path in (Path(directory) / "out/report/test").glob("*.csv"))
            self.assertEqual(files, [
                "simReport_LONG_FAST_5_MESHTASTIC.csv",
                "simReport_LONG_FAST_5_OTHER.csv",
                "simReport_LONG_FAST_5_OTHER_vs_MESHTASTIC.csv",
            ])

    def test_batch_outputs_include_broadcast_percentage(self):
        root = Path(__file__).resolve().parents[1]
        script = """
import matplotlib
matplotlib.use("Agg")
matplotlib.use = lambda *args, **kwargs: None
import matplotlib.pyplot as plt
plt.show = lambda: None
from lib.config import Config
original_init = Config.__init__
def init(self):
    original_init(self)
    self.SIMTIME = 120000
    self.PERIOD = 20000
    self.MOVEMENT_ENABLED = False
    self.MODEL_ASYMMETRIC_LINKS = True
Config.__init__ = init
import lib.discrete_event_sim as sim_module
original_sim = sim_module.DiscreteEventSim
settings = {}
tables = {}
class RecordingSim(original_sim):
    def __init__(self, conf, node_configs, graph=None):
        super().__init__(conf, node_configs, graph)
        settings[conf.SEED] = conf.BROADCAST_PERCENTAGE
        tables[(conf.SELECTED_ROUTER_TYPE.name, conf.SEED)] = [dict(n.nh.table) for n in self.mutated_state.nodes]
sim_module.DiscreteEventSim = RecordingSim
source = open(batch_path).read()
import re
source = re.sub(r"^repetitions = .*", "repetitions = 2", source, flags=re.MULTILINE)
source = re.sub(r"^numberOfNodes = .*", "numberOfNodes = [3]", source, flags=re.MULTILINE)
source = re.sub(r"^BROADCAST_PERCENTAGE = .*", "BROADCAST_PERCENTAGE = 10", source, flags=re.MULTILINE)
exec(compile(source, batch_path, "exec"), {"__name__": "__main__"})
for seed in range(2):
    assert any(tables[("MESHTASTIC", seed)])
assert settings == {0: 10, 1: 10}
"""
        with tempfile.TemporaryDirectory() as directory:
            env = os.environ.copy()
            env["PYTHONPATH"] = str(root)
            process = subprocess.run(
                [sys.executable, "-c", f"batch_path = {str(root / 'batchSim.py')!r}\n" + script],
                cwd=directory, env=env, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            out = Path(directory) / "out/report/hopLimit3"
            results = pd.read_csv(out / "simReport_LONG_FAST_3_MESHTASTIC.csv")
            self.assertEqual(list(results["seed"]), [0, 1])
            self.assertEqual(list(results["repetition"]), [0, 1])
            self.assertEqual(list(results["MODEM"]), ["LONG_FAST", "LONG_FAST"])
            self.assertEqual(list(results["BROADCAST_PERCENTAGE"]), [10, 10])


if __name__ == "__main__":
    unittest.main()
