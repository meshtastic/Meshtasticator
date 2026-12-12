import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lib.config import Config
from lib.packet import NODENUM_BROADCAST
from lib.point import Point
from lib.reliability import ReachableDeliveryTracker


class TestReachableDelivery(unittest.TestCase):
    def setUp(self):
        self.conf = Config()
        self.conf.PTX = 0
        self.nodes = [
            SimpleNamespace(nodeid=i, position=Point(i, 0, 1),
                            antennaGain=0, is_client_mute=False)
            for i in range(5)
        ]
        self.edges = {(0, 1), (1, 2), (2, 3)}
        self.tracker = ReachableDeliveryTracker(self.conf, self.nodes)

    def message(self, seq, hop_limit, dest=NODENUM_BROADCAST, origin=0):
        return SimpleNamespace(seq=seq, origTxNodeId=origin, destId=dest, hopLimit=hop_limit)

    def test_hops_directions_muted_relays_and_deduplication(self):
        patcher = patch("lib.reliability.link_rssi", side_effect=lambda conf, tx, rx:
                        0 if (tx.nodeid, rx.nodeid) in self.edges else -300)
        patcher.start()
        self.addCleanup(patcher.stop)
        first = self.message(1, 1)
        self.tracker.start_message(first)
        self.assertEqual(self.tracker.records[1][0], {1, 2})
        for node in (1, 1, 2, 3, 0):
            self.tracker.received(first, node)
        self.assertEqual(self.tracker.counts(), (2, 2))
        reverse = self.message(2, 3, origin=3)
        self.tracker.start_message(reverse)
        self.assertEqual(self.tracker.records[2][0], set())
        self.nodes[1].is_client_mute = True
        muted = self.message(3, 2)
        self.tracker.start_message(muted)
        self.assertEqual(self.tracker.records[3][0], {1})
        self.assertEqual(self.tracker.records[1][0], {1, 2})

    def test_direct_message_counts_only_reachable_destination(self):
        patcher = patch("lib.reliability.link_rssi", side_effect=lambda conf, tx, rx:
                        0 if (tx.nodeid, rx.nodeid) in self.edges else -300)
        patcher.start()
        self.addCleanup(patcher.stop)
        reachable = self.message(1, 1, dest=2)
        unreachable = self.message(2, 1, dest=3)
        self.tracker.start_message(reachable)
        self.tracker.start_message(unreachable)
        self.tracker.received(reachable, 1)
        self.assertEqual(self.tracker.counts(), (1, 0))
        self.tracker.received(reachable, 2)
        self.assertEqual(self.tracker.counts(), (1, 1))

    def test_topology_is_sampled_at_message_creation(self):
        def loss(conf, distance, freq, tx_z, rx_z):
            return 0 if distance <= 1.1 else 200
        with patch("lib.phy.estimate_path_loss", side_effect=loss):
            self.tracker.start_message(self.message(1, 0))
            self.nodes[1].position.x = 20
            self.tracker.start_message(self.message(2, 0))
        self.assertEqual(self.tracker.records[1][0], {1})
        self.assertEqual(self.tracker.records[2][0], set())


if __name__ == "__main__":
    unittest.main()
