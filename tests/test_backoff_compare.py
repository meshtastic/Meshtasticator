import math
import unittest
import warnings
from unittest.mock import patch

from backoffCompare import default_jobs, metrics, set_preset
from lib.config import Config
from lib.discrete_event_sim import DiscreteEventSim
from lib.node import NodeConfig
from lib.point import Point


class TestBackoffCompare(unittest.TestCase):
    def run_single_node(self, period):
        conf = Config()
        conf.NR_NODES = 1
        conf.PERIOD = period
        conf.SIMTIME = 60000
        conf.MOVEMENT_ENABLED = False
        sim = DiscreteEventSim(conf, [NodeConfig(0, Point(0, 0, conf.HM), conf.PERIOD, conf.PTX, conf.FREQ)])
        sim.run_simulation()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return metrics(sim.get_results())

    def test_messages_that_nobody_received(self):
        row = self.run_single_node(period=5000)
        self.assertGreater(row["messages"], 0)
        self.assertTrue(math.isnan(row["delay"]))
        self.assertTrue(math.isnan(row["delayP90"]))
        self.assertGreater(row["txPerMsg"], 0)

    def test_no_messages(self):
        row = self.run_single_node(period=1e12)
        self.assertEqual(row["messages"], 0)
        self.assertTrue(math.isnan(row["txPerMsg"]))

    def test_preset_sets_the_frequency(self):
        conf = Config()
        default = conf.FREQ
        set_preset(conf, "LONG_SLOW")
        self.assertEqual(conf.FREQ, 905375000)
        set_preset(conf, "LONG_FAST")
        self.assertEqual(conf.FREQ, default)

    def test_default_jobs_on_small_machines(self):
        for cpus, jobs in ((None, 1), (1, 1), (2, 1), (16, 8)):
            with self.subTest(cpus=cpus), patch("os.cpu_count", return_value=cpus):
                self.assertEqual(default_jobs(), jobs)


if __name__ == "__main__":
    unittest.main()
