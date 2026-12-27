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
import numpy as np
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
    def get_results(self):
        result = super().get_results()
        result.results["txQueueDropRate"] = (
            0.125 + self.conf.SEED * 0.25 if self.conf.NR_NODES == 3 else float("nan")
        )
        result.results["duplicateRate"] = (
            0.2 + self.conf.SEED * 0.4 if self.conf.NR_NODES == 3 else float("nan")
        )
        result.results["usefulness"] = 1 - result.results["duplicateRate"]
        return result
sim_module.DiscreteEventSim = RecordingSim
source = open(batch_path).read()
import re
source = re.sub(r"^repetitions = .*", "repetitions = 2", source, flags=re.MULTILINE)
source = re.sub(r"^numberOfNodes = .*", "numberOfNodes = [3, 5]", source, flags=re.MULTILINE)
source = re.sub(r"^BROADCAST_PERCENTAGE = .*", "BROADCAST_PERCENTAGE = 10", source, flags=re.MULTILINE)
exec(compile(source, batch_path, "exec"), {"__name__": "__main__"})
axes = [plt.figure(number).axes[0] for number in plt.get_fignums()]
drop_plot = next(ax for ax in axes if ax.get_ylabel() == "TX queue drop rate (%)")
assert drop_plot.lines[0].get_ydata()[0] == 25.0
assert np.isnan(drop_plot.lines[0].get_ydata()[1])
assert list(drop_plot.containers[0].lines[2][0].get_segments()[0][:, 1]) == [12.5, 37.5]
duplicate_plot = next(ax for ax in axes if ax.get_ylabel() == "Duplicate rate (%)")
assert np.isclose(duplicate_plot.lines[0].get_ydata()[0], 40)
assert np.isnan(duplicate_plot.lines[0].get_ydata()[1])
assert np.allclose(duplicate_plot.containers[0].lines[2][0].get_segments()[0][:, 1], [20, 60])
assert not any(ax.get_ylabel() == "Usefulness (%)" for ax in axes)
assert not any(ax.get_ylabel() == "Reachability (%)" for ax in axes)
assert any(ax.get_ylabel() == "Reachable delivery rate (%)" for ax in axes)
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
            conf = Config()
            out = Path(directory) / "out" / "report" / f"{conf.ROUTER_TYPE.MESHTASTIC.name}_hopLimit{conf.hopLimit}"
            results = pd.read_csv(out / "simReport_LONG_FAST_3_MESHTASTIC.csv")
            self.assertEqual(list(results["seed"]), [0, 1])
            self.assertEqual(list(results["repetition"]), [0, 1])
            self.assertEqual(list(results["MODEM"]), ["LONG_FAST", "LONG_FAST"])
            self.assertEqual(list(results["BROADCAST_PERCENTAGE"]), [10, 10])
            self.assertEqual(list(results["TxQueueDropRate"]), [12.5, 37.5])
            np.testing.assert_allclose(results["DuplicateRate"], [20, 60])
            np.testing.assert_allclose(results["DuplicateRate"] + results["Usefulness"], 100)
            self.assertIn("Reachability", results)
            self.assertNotIn("txQueueDropped", results)
            self.assertNotIn("txQueueAttempts", results)
            no_attempts = pd.read_csv(out / "simReport_LONG_FAST_5_MESHTASTIC.csv")
            self.assertTrue(no_attempts["TxQueueDropRate"].isna().all())
            self.assertTrue(no_attempts["DuplicateRate"].isna().all())


if __name__ == "__main__":
    unittest.main()
