"""What a received frame does to a transmit delay that is still running (Config.TX_BACKOFF)."""
import unittest
from unittest.mock import patch

from lib.config import Config
from lib.discrete_event_sim import DiscreteEventSim
from lib.node import MESHTASTIC_ROLE, NodeConfig
from lib.packet import MeshPacket, NODENUM_BROADCAST
from lib.phy import get_current_slot_time
from lib.point import Point

ORIGIN, RELAY, OTHER = 0, 1, 2


class TestTxBackoff(unittest.TestCase):
    def setUp(self):
        patcher = patch("lib.node.is_channel_active", return_value=False)
        self.channel_active = patcher.start()
        self.addCleanup(patcher.stop)

    def make_sim(self, backoff, delays, cancel_dupes=False):
        """Three nodes in range of each other that originate nothing. Node 1 draws the given delays in turn."""
        conf = Config()
        conf.NR_NODES = 3
        conf.SIMTIME = 1
        conf.MOVEMENT_ENABLED = False
        conf.MODEL_ASYMMETRIC_LINKS = False
        conf.TX_BACKOFF = backoff
        conf.CANCEL_DUPES_IN_QUEUE = cancel_dupes
        sim = DiscreteEventSim(conf, [
            NodeConfig(i, Point(i * 100, i * 50, conf.HM), conf.PERIOD, conf.PTX, conf.FREQ,
                       role=MESHTASTIC_ROLE.REPEATER) for i in range(3)])
        for n in sim.mutated_state.nodes:
            n.role = MESHTASTIC_ROLE.CLIENT
        remaining = iter(delays)
        self.draws = 0

        def draw(node, packet):
            if node.nodeid != RELAY:
                return 0
            self.draws += 1
            return next(remaining)
        patcher = patch("lib.node.set_transmit_delay", side_effect=draw)
        patcher.start()
        self.addCleanup(patcher.stop)
        return sim

    def packet(self, sim, seq, orig, tx, hop_limit=0):
        node = sim.mutated_state.nodes[tx]
        p = MeshPacket(sim.conf, sim.mutated_state.nodes, orig, NODENUM_BROADCAST, tx, 40, seq, sim.env.now, False,
                       False, None, sim.env.now, node.connectivity_map, node.baseline_pathloss_matrix)
        p.hopLimit = hop_limit
        node.packets.append(p)
        return p

    def queue(self, sim, seq, orig=ORIGIN):
        p = self.packet(sim, seq, orig, RELAY)
        sim.mutated_state.nodes[RELAY].schedule_transmission(p)
        return p

    def frame_at(self, sim, at, seq):
        """OTHER sends a frame that RELAY hears from the given time on"""
        def send():
            yield sim.env.timeout(at)
            sim.mutated_state.nodes[OTHER].schedule_transmission(self.packet(sim, seq, OTHER, OTHER))
        sim.env.process(send())

    def run_one(self, backoff, delays, frames, orig=ORIGIN):
        sim = self.make_sim(backoff, delays)
        p = self.queue(sim, 1, orig)
        for i, at in enumerate(frames):
            self.frame_at(sim, at, 100 + i)
        sim.env.run(until=60000)
        self.assertTrue(p.transmitted)
        return p

    def test_uninterrupted_ignores_a_frame_that_ends_first(self):
        p = self.run_one("UNINTERRUPTED", [5000], [1000])
        self.assertAlmostEqual(p.startTime, 5000)

    def test_redraw_restarts_after_a_frame(self):
        p = self.run_one("REDRAW", [5000, 3000], [1000])
        self.assertAlmostEqual(p.startTime, 1000 + p.timeOnAir + 3000)

    def test_resume_pauses_for_a_frame(self):
        p = self.run_one("RESUME", [5000], [1000])
        self.assertAlmostEqual(p.startTime, 5000 + p.timeOnAir)

    def test_resume_counts_each_of_several_frames_once(self):
        p = self.run_one("RESUME", [5000], [1000, 3000])
        self.assertAlmostEqual(p.startTime, 5000 + 2 * p.timeOnAir)

    def test_resume_continues_when_the_timer_ran_out_during_the_frame(self):
        # The second draw is only a time to look again, as the frame might never complete
        p = self.run_one("RESUME", [1500, 9000], [1000])
        self.assertAlmostEqual(p.startTime, 1500 + p.timeOnAir)

    def test_resume_draws_again_with_less_than_a_slot_left(self):
        p = self.run_one("RESUME", [1000 + get_current_slot_time() / 2, 7000, 4000], [1000])
        self.assertAlmostEqual(p.startTime, 1000 + p.timeOnAir + 4000)

    def test_resume_leaves_own_packets_as_they_are(self):
        p = self.run_one("RESUME", [5000, 3000], [1000], orig=RELAY)
        self.assertAlmostEqual(p.startTime, 1000 + p.timeOnAir + 3000)

    def test_busy_channel_without_a_frame_looks_again(self):
        self.channel_active.side_effect = [True, False]
        p = self.run_one("RESUME", [1000, 700], [])
        self.assertAlmostEqual(p.startTime, 1700)

    def test_duplicate_leaves_the_queue_at_once(self):
        for cancel, waiting in ((False, 2), (True, 1)):
            with self.subTest(cancel=cancel):
                sim = self.make_sim("REDRAW", [20000, 20000, 20000, 20000], cancel_dupes=cancel)
                node = sim.mutated_state.nodes[RELAY]
                self.queue(sim, 1)
                duplicate = self.queue(sim, 2)
                node.timesReceived = {1: 1, 2: 1}
                self.frame_at(sim, 1000, 2)
                sim.env.run(until=3000)
                self.assertEqual(duplicate.cancelled, cancel)
                self.assertEqual(sum(not p.cancelled for p in node.txQueue), waiting)
                sim.env.run(until=60000)
                self.assertFalse(duplicate.transmitted)
                self.assertNotIn(duplicate, node.packets)

    def test_cancelled_packet_does_not_hold_up_the_next(self):
        sim = self.make_sim("REDRAW", [20000, 500], cancel_dupes=True)
        node = sim.mutated_state.nodes[RELAY]
        self.queue(sim, 1)
        following = self.queue(sim, 2)
        node.timesReceived = {1: 1, 2: 1}
        self.frame_at(sim, 1000, 1)
        sim.env.run(until=60000)
        self.assertAlmostEqual(following.startTime, 1000 + following.timeOnAir + 500)


if __name__ == "__main__":
    unittest.main()
