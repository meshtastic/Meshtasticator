import math
import unittest
from unittest.mock import patch

from lib.config import Config
from lib.discrete_event_sim import DiscreteEventSim, SimulationResults
from lib.node import MAX_TX_QUEUE, MESHTASTIC_ROLE, NodeConfig
from lib.next_hop import NUM_RELIABLE_RETX
from lib.packet import MeshPacket, NODENUM_BROADCAST
from lib.point import Point


class TestGracePeriod(unittest.TestCase):
    def make_sim(self):
        conf = Config()
        conf.NR_NODES = 2
        conf.SIMTIME = 10
        conf.MOVEMENT_ENABLED = False
        conf.MODEL_ASYMMETRIC_LINKS = False
        configs = [
            NodeConfig(i, Point(i * 100, 0, conf.HM), conf.PERIOD, conf.PTX, conf.FREQ,
                       role=MESHTASTIC_ROLE.REPEATER, hop_limit=0)
            for i in range(2)
        ]
        return DiscreteEventSim(conf, configs)

    def make_packet(self, sim, seq, dest=NODENUM_BROADCAST):
        sender = sim.mutated_state.nodes[0]
        packet = MeshPacket(sim.conf, sim.mutated_state.nodes, 0, dest, 0,
                            sim.conf.PACKETLENGTH, seq, sim.env.now, False, False,
                            None, sim.env.now, sender.connectivity_map,
                            sender.baseline_pathloss_matrix)
        sender.packets.append(packet)
        return packet

    @patch("lib.node.is_channel_active", return_value=False)
    @patch("lib.node.set_transmit_delay", return_value=25)
    def test_tx_queue_limit_counts_waiting_not_on_air(self, _delay, _channel):
        sim = self.make_sim()
        sim.conf.SIMTIME = 30
        sender = sim.mutated_state.nodes[0]
        queued = [self.make_packet(sim, i) for i in range(MAX_TX_QUEUE)]
        for packet in queued:
            sender.schedule_transmission(packet)
        dropped = self.make_packet(sim, MAX_TX_QUEUE)
        sender.schedule_transmission(dropped)
        self.assertTrue(dropped.cancelled)
        self.assertNotIn(dropped, sender.packets)
        self.assertEqual(len(sender.txQueue), MAX_TX_QUEUE)

        sim.env.run(until=26)
        self.assertTrue(queued[0].transmitted)
        self.assertEqual(len(sender.txQueue), MAX_TX_QUEUE - 1)
        extra = self.make_packet(sim, MAX_TX_QUEUE + 1)
        sender.schedule_transmission(extra)
        sim.run_simulation()
        results = sim.get_results()
        self.assertTrue(all(p.transmitted for p in queued + [extra]))
        self.assertAlmostEqual(results["txQueueDropRate"], 1 / 18)
        self.assertEqual(results["sent"], 17)

    @patch("lib.node.is_channel_active", return_value=False)
    @patch("lib.node.set_transmit_delay", return_value=25)
    def test_cancelled_packet_frees_queue_slot(self, _delay, _channel):
        sim = self.make_sim()
        sender = sim.mutated_state.nodes[0]
        queued = [self.make_packet(sim, i, 1) for i in range(MAX_TX_QUEUE)]
        for packet in queued:
            sender.schedule_transmission(packet)
        sender.nh.cancel_queued(queued[0].seq)
        extra = self.make_packet(sim, MAX_TX_QUEUE, 1)
        sender.schedule_transmission(extra)
        sim.run_simulation()
        self.assertFalse(queued[0].transmitted)
        self.assertTrue(extra.transmitted)
        self.assertEqual(sim.get_results()["txQueueDropRate"], 0)
        self.assertFalse(sender.nh.queued)

    def test_dropped_ack_can_be_queued_again(self):
        sim = self.make_sim()
        sender = sim.mutated_state.nodes[0]
        for i in range(MAX_TX_QUEUE):
            sender.schedule_transmission(self.make_packet(sim, i))
        incoming = self.make_packet(sim, 100, 1)
        sender.packets.remove(incoming)
        sender.send_ack_next_hop(incoming)
        dropped_ack = sender.nh.ackQueued[incoming.seq]
        self.assertTrue(dropped_ack.cancelled)
        next(iter(sender.txQueue)).cancelled = True
        sender.send_ack_next_hop(incoming)
        self.assertIsNot(sender.nh.ackQueued[incoming.seq], dropped_ack)
        self.assertFalse(sender.nh.ackQueued[incoming.seq].cancelled)
        self.assertEqual(sender.txQueueDropped, 1)

    def test_rejected_reliable_message_does_not_start_retries(self):
        sim = self.make_sim()
        sender = sim.mutated_state.nodes[0]
        for i in range(MAX_TX_QUEUE):
            sender.schedule_transmission(self.make_packet(sim, 100 + i))
        packet = sender.send_packet(1)
        self.assertTrue(packet.cancelled)
        self.assertNotIn(packet.seq, sender.nh.retransmissions)
        self.assertFalse(sender.nh.is_queued(packet.seq))
        self.assertEqual(sender.txQueueDropped, 1)

    @patch("lib.node.set_transmit_delay", return_value=10000)
    @patch("lib.node.get_retransmission_msec", return_value=1000)
    def test_retry_is_dropped_when_queue_fills(self, _retry, _delay):
        sim = self.make_sim()
        sender = sim.mutated_state.nodes[0]
        original = sender.send_packet(1)
        for i in range(MAX_TX_QUEUE - 1):
            packet = self.make_packet(sim, 100 + i)
            packet.origTxNodeId = 1
            sender.schedule_transmission(packet)
        sim.env.run(until=1001)
        self.assertEqual(sender.txQueueDropped, 1)
        self.assertEqual(sender.txQueueAttempts, MAX_TX_QUEUE + 1)
        self.assertEqual(sender.nh.retransmissions[original.seq].retries_sent, 1)
        self.assertEqual(len([p for p in sender.packets if p.seq == original.seq]), 1)

    @patch("lib.node.is_channel_active", return_value=False)
    @patch("lib.node.set_transmit_delay", return_value=25)
    def test_drains_queued_packet_and_reception(self, _delay, _channel):
        sim = self.make_sim()
        sender, receiver = sim.mutated_state.nodes
        packets = sim.mutated_state.packets

        def enqueue():
            yield sim.env.timeout(9)
            packet = MeshPacket(sim.conf, sim.mutated_state.nodes, 0, NODENUM_BROADCAST,
                                0, sim.conf.PACKETLENGTH, 1, sim.env.now,
                                False, False, None, sim.env.now, sender.connectivity_map,
                                sender.baseline_pathloss_matrix)
            packets.append(packet)
            sender.schedule_transmission(packet)

        sim.env.process(enqueue())
        sim.run_simulation()
        packet = packets[0]
        results = sim.get_results()
        self.assertTrue(packet.transmitted)
        self.assertGreater(packet.startTime, sim.conf.SIMTIME)
        self.assertTrue(packet.receivedAtN[receiver.nodeid])
        self.assertGreaterEqual(sim.env.now, packet.endTime)
        self.assertEqual(results["graceDuration"], sim.env.now - sim.conf.SIMTIME)
        self.assertFalse(sender.pendingTransmissions)
        self.assertAlmostEqual(results["txAirUtilizationRate"],
                               packet.timeOnAir / 2 / sim.env.now)

    @patch("lib.node.is_channel_active", return_value=False)
    @patch("lib.node.set_transmit_delay", return_value=1)
    @patch("lib.node.get_retransmission_msec", return_value=2000)
    def test_waits_for_reliable_retries_when_no_packet_is_in_flight(self, _retry, _delay, _channel):
        sim = self.make_sim()
        sender = sim.mutated_state.nodes[0]
        with patch.object(sender, "get_next_time", side_effect=[9, -1]):
            sim.env.process(sender.generate_message())
            sim.run_simulation()
        self.assertEqual(sim.mutated_state.messageSeq.peek(), 1)
        self.assertEqual(sender.nrPacketsSent, NUM_RELIABLE_RETX)
        self.assertFalse(sender.pendingReliableMessage)
        self.assertEqual(sim.env.now, 6009)

    @patch("lib.node.is_channel_active", return_value=False)
    @patch("lib.node.set_transmit_delay", return_value=1)
    @patch("lib.node.get_retransmission_msec", return_value=2000)
    def test_canceled_retries_do_not_restart_retry_budget(self, _retry, _delay, _channel):
        sim = self.make_sim()
        sender = sim.mutated_state.nodes[0]
        with patch.object(sender, "get_next_time", side_effect=[9, -1]), \
             patch.object(sender, "perhaps_cancel_dupe", return_value=True):
            sim.env.process(sender.generate_message())
            sim.run_simulation()
        self.assertEqual(sender.nrPacketsSent, 0)
        self.assertFalse(sender.pendingReliableMessage)
        self.assertFalse(sender.pendingTransmissions)
        self.assertEqual(sim.env.now, 6009)

    @patch("lib.node.is_channel_active", return_value=False)
    @patch("lib.node.set_transmit_delay", return_value=10000)
    @patch("lib.node.get_retransmission_msec", return_value=1000)
    def test_retry_timer_starts_when_queued(self, _retry, _delay, _channel):
        sim = self.make_sim()
        sender = sim.mutated_state.nodes[0]
        packet = sender.send_packet(1)
        sim.env.run(until=1001)
        retries = [p for p in sender.packets if p.seq == packet.seq and p is not packet]
        self.assertEqual(len(retries), 1)
        self.assertEqual(retries[0].now, 1000)
        self.assertFalse(packet.transmitted)

    @patch("lib.node.is_channel_active", return_value=False)
    @patch("lib.node.set_transmit_delay", return_value=10000)
    @patch("lib.node.get_retransmission_msec", return_value=1000)
    def test_ack_cancels_queued_retries_and_timer(self, _retry, _delay, _channel):
        sim = self.make_sim()
        sender = sim.mutated_state.nodes[0]
        packet = sender.send_packet(1)
        sim.env.run(until=1001)
        queued = [p for p in sender.packets if p.seq == packet.seq]
        sender.stop_relay_retransmission(packet.seq)
        sim.env.run(until=21000)
        self.assertTrue(all(p.cancelled and not p.transmitted for p in queued))
        self.assertNotIn(packet.seq, sender.nh.retransmissions)
        self.assertFalse(sender.pendingTransmissions)

    @patch("lib.node.is_channel_active", return_value=False)
    @patch("lib.node.set_transmit_delay", return_value=10000)
    @patch("lib.node.get_retransmission_msec", return_value=1000)
    def test_relay_retry_timer_starts_when_queued(self, _retry, _delay, _channel):
        sim = self.make_sim()
        sender = sim.mutated_state.nodes[0]
        packet = MeshPacket(sim.conf, sim.mutated_state.nodes, 1, 1, 0,
                            sim.conf.PACKETLENGTH, 99, 0, False, False, None, 0,
                            sender.connectivity_map, sender.baseline_pathloss_matrix)
        packet.nextHop = 1
        packet.relayRetx = True
        sender.packets.append(packet)
        sender.schedule_transmission(packet)
        sim.env.run(until=1001)
        retry = next(p for p in sender.packets if p.seq == 99 and p is not packet)
        self.assertEqual(retry.now, 1000)
        self.assertIsNone(retry.nextHop)
        self.assertFalse(packet.transmitted)

    @patch("lib.node.is_channel_active", return_value=False)
    @patch("lib.node.set_transmit_delay", side_effect=lambda node, packet: 10000 if node.nodeid == 0 else 1)
    @patch("lib.node.get_retransmission_msec", return_value=4000)
    def test_received_packet_extends_retry_timer(self, _retry, _delay, _channel):
        sim = self.make_sim()
        sender, other = sim.mutated_state.nodes
        original = sender.send_packet(1)

        def send_unrelated():
            yield sim.env.timeout(100)
            packet = MeshPacket(sim.conf, sim.mutated_state.nodes, 1, NODENUM_BROADCAST,
                                1, sim.conf.PACKETLENGTH, 99, sim.env.now,
                                False, False, None, sim.env.now, other.connectivity_map,
                                other.baseline_pathloss_matrix)
            sim.mutated_state.packets.append(packet)
            other.schedule_transmission(packet)

        sim.env.process(send_unrelated())
        sim.env.run(until=4001)
        self.assertEqual(len([p for p in sender.packets if p.seq == original.seq]), 1)
        sim.env.run(until=5100)
        retry = next(p for p in sender.packets if p.seq == original.seq and p is not original)
        unrelated = next(p for p in sender.packets if p.seq == 99)
        self.assertAlmostEqual(retry.now, 4000 + unrelated.timeOnAir)

    @patch("lib.node.is_channel_active", return_value=False)
    @patch("lib.node.set_transmit_delay", return_value=10000)
    @patch("lib.node.get_retransmission_msec", return_value=4000)
    def test_sending_unrelated_packet_extends_pending_timer(self, _retry, _delay, _channel):
        sim = self.make_sim()
        sender = sim.mutated_state.nodes[0]
        original = sender.send_packet(1)
        other = sender.send_packet(NODENUM_BROADCAST)
        self.assertAlmostEqual(sender.nh.retransmissions[original.seq].deadline, 4000 + other.timeOnAir)
        self.assertEqual(sender.nh.retransmissions[other.seq].deadline, 4000)

    @patch("lib.node.is_channel_active", return_value=False)
    @patch("lib.node.set_transmit_delay", return_value=25)
    def test_reliability_counts_late_delivery_once(self, _delay, _channel):
        sim = self.make_sim()
        sender = sim.mutated_state.nodes[0]
        def enqueue():
            yield sim.env.timeout(9)
            sender.send_packet(NODENUM_BROADCAST)
        sim.env.process(enqueue())
        sim.run_simulation()
        results = sim.get_results()
        self.assertEqual(results["reachableDeliveryEligible"], 1)
        self.assertEqual(results["reachableDeliveryCount"], 1)
        self.assertEqual(results["reachableDeliveryRate"], 1)

    @patch("lib.node.is_channel_active", return_value=False)
    @patch("lib.node.set_transmit_delay", return_value=1)
    def test_drains_rebroadcast_created_after_cutoff(self, _delay, _channel):
        sim = self.make_sim()
        sender, receiver = sim.mutated_state.nodes
        packet = MeshPacket(sim.conf, sim.mutated_state.nodes, 0, NODENUM_BROADCAST,
                            0, sim.conf.PACKETLENGTH, 1, 0, False, False, None, 0,
                            sender.connectivity_map, sender.baseline_pathloss_matrix)
        packet.hopLimit = 1
        sim.mutated_state.packets.append(packet)
        sender.schedule_transmission(packet)
        sim.run_simulation()
        self.assertTrue(packet.receivedAtN[receiver.nodeid])
        self.assertEqual(receiver.nrPacketsSent, 1)
        self.assertFalse(receiver.pendingTransmissions)
        self.assertGreater(sim.env.now, packet.endTime)

    def test_idle_simulation_needs_no_grace_period(self):
        sim = self.make_sim()
        sim.run_simulation()
        self.assertEqual(sim.env.now, sim.conf.SIMTIME)
        self.assertTrue(math.isnan(sim.get_results()["reachableDeliveryRate"]))
        self.assertTrue(math.isnan(sim.get_results()["txQueueDropRate"]))
        self.assertTrue(math.isnan(sim.get_results()["duplicateRate"]))

    @patch("lib.node.is_channel_active", return_value=False)
    @patch("lib.node.set_transmit_delay", return_value=1)
    def test_duplicate_rate_counts_repeated_receptions(self, _delay, _channel):
        sim = self.make_sim()
        sender = sim.mutated_state.nodes[0]
        sender.schedule_transmission(self.make_packet(sim, 100))
        sender.schedule_transmission(self.make_packet(sim, 100))
        sim.run_simulation()
        result = sim.get_results()
        self.assertEqual(result["nrReceived"], 2)
        self.assertEqual(result["duplicateRate"], 0.5)

    def test_collision_rate_excludes_untransmitted_packets(self):
        sim = self.make_sim()
        nodes = sim.mutated_state.nodes
        def packet():
            return MeshPacket(sim.conf, nodes, 0, NODENUM_BROADCAST, 0,
                              sim.conf.PACKETLENGTH, 1, 0, False, False, None, 0,
                              nodes[0].connectivity_map, nodes[0].baseline_pathloss_matrix)
        collided = packet()
        collided.transmitted = True
        collided.collidedAtN[1] = True
        clean = packet()
        clean.transmitted = True
        queued = packet()
        queued.collidedAtN[1] = True
        result = SimulationResults({
            "nodes": nodes, "packets": [collided, clean, queued], "delays": [1],
            "messageSeq": 1, "simulationDuration": 10, "totalPairs": 0,
            "reachableDeliveryEligible": 0, "reachableDeliveryCount": 0,
            "asymmetricLinks": 0, "symmetricLinks": 0, "noLinks": 0,
        })
        result.finalize(sim.conf)
        self.assertEqual(result["sent"], 2)
        self.assertEqual(result["nrSensed"], 2)
        self.assertEqual(result["nrCollisions"], 1)
        self.assertEqual(result["collisionRate"], 0.5)


if __name__ == "__main__":
    unittest.main()
