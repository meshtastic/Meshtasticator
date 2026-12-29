import unittest

from lib.config import Config
from lib.discrete_event_sim import DiscreteEventSim
from lib.discrete_event_sim_components import PacketStore, PacketsAtNode
from lib.node import NodeConfig
from lib.point import Point


class FakePacket:
    def __init__(self, seq, sender=0, end=0):
        self.seq = seq
        self.txNodeId = sender
        self.endTime = end


class TestPacketStore(unittest.TestCase):
    def test_keeps_creation_order_after_a_removal(self):
        store = PacketStore()
        first, dropped, last = FakePacket(1), FakePacket(1), FakePacket(2)
        for p in (first, dropped, last):
            store.append(p)
        store.remove(dropped)
        self.assertEqual(list(store), [first, last])
        self.assertEqual(len(store), 2)
        self.assertNotIn(dropped, store)
        self.assertEqual(list(store.sent_by(0, 1)), [first])
        with self.assertRaises(ValueError):
            store.remove(dropped)

    def test_sent_by_is_per_node_and_message(self):
        store = PacketStore()
        own = FakePacket(1, sender=3)
        for p in (own, FakePacket(1, sender=4), FakePacket(2, sender=3)):
            store.append(p)
        self.assertEqual(list(store.sent_by(3, 1)), [own])
        self.assertEqual(list(store.sent_by(3, 9)), [])

    def test_on_air_includes_the_moment_a_frame_ends(self):
        store = PacketStore()
        store.start_transmission(FakePacket(1, end=100))
        self.assertEqual(len(store.on_air(100)), 1)
        self.assertEqual(len(store.on_air(101)), 0)


class TestPacketsAtNode(unittest.TestCase):
    def test_indexes_match_the_list(self):
        at_node = PacketsAtNode()
        ended, arriving = FakePacket(1, end=100), FakePacket(1, end=200)
        at_node.append(ended)
        at_node.append(arriving)
        self.assertEqual(list(at_node), [ended, arriving])
        self.assertEqual(list(at_node.copies(1)), [ended, arriving])
        self.assertEqual(list(at_node.on_air(100)), [arriving])


class TestResultTypes(unittest.TestCase):
    def test_results_hold_plain_lists(self):
        conf = Config()
        conf.NR_NODES = 2
        conf.PERIOD = 5000
        conf.SIMTIME = 60000
        conf.MOVEMENT_ENABLED = False
        sim = DiscreteEventSim(conf, [
            NodeConfig(i, Point(i * 100, 0, conf.HM), conf.PERIOD, conf.PTX, conf.FREQ) for i in range(2)])
        sim.run_simulation()
        results = sim.get_results()
        self.assertIs(type(results["packets"]), list)
        self.assertGreater(len(results["packets"]), 0)
        for at_node in results["packetsAtN"]:
            self.assertIs(type(at_node), list)
            self.assertGreater(len(at_node), 0)


if __name__ == "__main__":
    unittest.main()
