import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lib.config import Config
from lib.discrete_event_sim import DiscreteEventSim
from lib.next_hop import build_next_hop_tables, RetransmissionRecord, NUM_RELIABLE_RETX
from lib.node import MESHTASTIC_ROLE, NodeConfig
from lib.packet import MeshPacket, NODENUM_BROADCAST
from lib.phy import estimate_path_loss
from lib.point import Point

def audible_spacing(conf, margin_db=3):
    """Distance at which a link is just audible, with a margin."""
    low, high = 1.0, 50000.0
    for _ in range(60):
        mid = (low + high) / 2
        rssi = conf.PTX - estimate_path_loss(conf, mid, conf.FREQ)
        if rssi >= conf.current_preset["sensitivity"] + margin_db:
            low = mid
        else:
            high = mid
    return low


def line(count, d):
    return [(i * d, 0.0) for i in range(count)]


class TestNextHopTables(unittest.TestCase):
    def fake_tables(self, edges, delays, hop_limit, count, muted=()):
        conf = Config()
        nodes = [SimpleNamespace(nodeid=i, hopLimit=hop_limit, is_client_mute=i in muted,
                                 is_router=False, is_repeater=False) for i in range(count)]
        linked = {frozenset(e) for e in edges}

        def rssi(conf, tx, rx):
            return 0.0 if frozenset((tx.nodeid, rx.nodeid)) in linked else -300.0

        with patch("lib.next_hop.link_rssi", side_effect=rssi), \
             patch("lib.next_hop.get_tx_delay_msec_weighted", side_effect=lambda node, rssi, rng: delays.get(node.nodeid, 100)):
            return build_next_hop_tables(conf, nodes, random.Random(0))

    def test_line_routes_and_hop_limit(self):
        edges = [(i, i + 1) for i in range(5)]
        tables = self.fake_tables(edges, {i: 100 for i in range(6)}, hop_limit=3, count=6)
        self.assertEqual({x: tables[x][4] for x in (0, 1, 2, 3, 5)}, {0: 1, 1: 2, 2: 3, 3: 4, 5: 4})
        self.assertNotIn(5, tables[0])  # five transmissions would be needed, four are possible
        self.assertEqual(tables[0][3], 1)
        for node, table in tables.items():
            self.assertNotIn(node, table)

    def test_muted_node_receives_but_does_not_relay(self):
        tables = self.fake_tables([(0, 1), (1, 2), (2, 3)], {i: 100 for i in range(4)}, 3, 4, muted={1})
        self.assertEqual(tables[1][0], 0)
        self.assertNotIn(0, tables[2])
        self.assertNotIn(0, tables[3])

    def test_one_way_links_are_not_used(self):
        conf = Config()
        nodes = [SimpleNamespace(nodeid=i, hopLimit=3, is_client_mute=False, is_router=False,
                                 is_repeater=False) for i in range(2)]
        with patch("lib.next_hop.link_rssi", side_effect=lambda c, tx, rx: 0.0 if tx.nodeid == 0 else -300.0):
            tables = build_next_hop_tables(conf, nodes, random.Random(0))
        self.assertEqual(tables, {0: {}, 1: {}})

    def test_route_follows_flood_order_and_is_not_necessarily_shortest(self):
        # destination 0; node 4 is two hops away via 1, but hears the flood first through 0 -> 2 -> 3 -> 4
        edges = [(0, 1), (0, 2), (1, 4), (2, 3), (3, 4)]
        tables = self.fake_tables(edges, {1: 9000, 2: 100, 3: 100, 4: 100}, hop_limit=3, count=5)
        self.assertEqual(tables[4][0], 3)
        self.assertEqual(tables[3][0], 2)
        self.assertEqual(tables[2][0], 0)

    def test_nodes_the_flood_left_without_route_get_the_shortest_route(self):
        # hop limit 2: node 3 is reachable in three transmissions (3 -> 2 -> 1 -> 0), but node 2 first heard the flood
        # via the longer 0 -> 5 -> 4 -> 2, so no route through it fits in the hop limit
        edges = [(0, 1), (1, 2), (2, 3), (0, 5), (5, 4), (4, 2)]
        delays = {1: 9000, 2: 100, 3: 100, 4: 100, 5: 100}
        tables = self.fake_tables(edges, delays, hop_limit=2, count=6)
        self.assertEqual(tables[3][0], 2)
        self.assertEqual(tables[2][0], 1)  # re-parented onto the shortest route
        self.assertEqual(tables[1][0], 0)


class SimHelpers:
    def setUp(self):
        self.d = audible_spacing(Config())
        random.seed(1)

    def make_sim(self, router, positions, preseed=True, dms=True, roles=None, hop_limit=3):
        conf = Config()
        conf.SELECTED_ROUTER_TYPE = router
        conf.NR_NODES = len(positions)
        conf.MOVEMENT_ENABLED = False
        conf.MODEL_ASYMMETRIC_LINKS = False
        conf.BROADCAST_PERCENTAGE = 0 if dms else 100
        conf.SIMTIME = 1000000
        conf.PERIOD = 10 ** 12  # no generated traffic
        conf.NEXT_HOP_PRESEEDED = preseed
        conf.update_router_dependencies()
        configs = [NodeConfig(i, Point(x, y, conf.HM), conf.PERIOD, conf.PTX, conf.FREQ, role=(roles or {}).get(i, MESHTASTIC_ROLE.CLIENT),
                              hop_limit=hop_limit) for i, (x, y) in enumerate(positions)]
        sim = DiscreteEventSim(conf, configs)
        return conf, sim

    def run_sim(self, sim, sends, snapshots=()):
        """sends: (time, from, to) messages; returns {time: transmissions per node} of the snapshots."""
        nodes = sim.mutated_state.nodes
        taken = {}

        def traffic():
            for time, source, dest in sorted(sends):
                yield sim.env.timeout(time - sim.env.now)
                nodes[source].send_packet(dest)

        def snapshot(time):
            yield sim.env.timeout(time)
            taken[time] = [n.nrPacketsSent for n in nodes]

        sim.env.process(traffic())
        for time in snapshots:
            sim.env.process(snapshot(time))
        self.run_with_fixed_delays(sim)
        return taken

    def run_with_fixed_delays(self, sim):
        with patch("lib.node.is_channel_active", return_value=False), \
             patch("lib.node.set_transmit_delay", side_effect=lambda node, packet: 50 + 40 * node.nodeid):
            sim.run_simulation()


class TestNextHopSim(SimHelpers, unittest.TestCase):
    def relay_packet(self, sim, tx, next_hop, hop_limit, seq=99):
        nodes = sim.mutated_state.nodes
        sender = nodes[tx]
        packet = MeshPacket(sim.conf, nodes, 0, 3, tx, sim.conf.PACKETLENGTH, seq,
                            0, True, False, None, sim.env.now, sender.connectivity_map,
                            sender.baseline_pathloss_matrix)
        packet.nextHop = next_hop
        packet.hopLimit = hop_limit
        return packet

    def test_upstream_retries_preserve_queued_forward_and_fallback_timer(self):
        _, sim = self.make_sim(Config.ROUTER_TYPE.MESHTASTIC, line(4, self.d))
        node = sim.mutated_state.nodes[2]
        packet = self.relay_packet(sim, 1, 2, 2)
        node.receive_next_hop(packet, seenBefore=False)
        queued = node.nh.queued[packet.seq][0]
        record = node.nh.retransmissions[packet.seq]

        node.receive_next_hop(self.relay_packet(sim, 1, 2, 2), seenBefore=True)
        self.assertFalse(queued.cancelled)
        self.assertIs(node.nh.retransmissions[packet.seq], record)
        self.assertFalse(record.stopped)
        self.assertEqual(len(node.nh.queued[packet.seq]), 1)

        with patch("lib.node.is_channel_active", return_value=False), \
             patch("lib.node.set_transmit_delay", return_value=1), \
             patch.object(node.bc_pipe, "put"):
            sim.env.run(until=queued.timeOnAir + 2)
            self.assertTrue(queued.transmitted)
            node.receive_next_hop(self.relay_packet(sim, 1, 2, 2), seenBefore=True)
            self.assertIs(node.nh.retransmissions[packet.seq], record)
            self.assertEqual(len(node.nh.queued[packet.seq]), 1)
            sim.env.run(until=record.deadline + 2)
        sent = [p for p in node.packets if p.seq == packet.seq and p.txNodeId == 2 and p.transmitted]
        self.assertEqual([p.nextHop for p in sent], [3, 3, None])

    def test_downstream_duplicate_stops_timer_and_cancels_queued_forward(self):
        _, sim = self.make_sim(Config.ROUTER_TYPE.MESHTASTIC, line(4, self.d))
        node = sim.mutated_state.nodes[2]
        packet = self.relay_packet(sim, 1, 2, 2)
        node.receive_next_hop(packet, seenBefore=False)
        queued = node.nh.queued[packet.seq][0]
        record = node.nh.retransmissions[packet.seq]

        node.receive_next_hop(self.relay_packet(sim, 3, None, 1), seenBefore=True)
        self.assertTrue(queued.cancelled)
        self.assertTrue(record.stopped)
        self.assertNotIn(packet.seq, node.nh.retransmissions)

    def test_selected_next_hop_relays_after_overhearing_earlier_copy(self):
        _, sim = self.make_sim(Config.ROUTER_TYPE.MESHTASTIC, line(4, self.d))
        node = sim.mutated_state.nodes[2]
        node.receive_next_hop(self.relay_packet(sim, 0, 1, 3), seenBefore=False)
        self.assertNotIn(99, node.nh.queued)
        packet = self.relay_packet(sim, 1, 2, 2)
        node.receive_next_hop(packet, seenBefore=True)
        queued = node.nh.queued[99][0]
        record = node.nh.retransmissions[99]
        node.receive_next_hop(packet, seenBefore=True)
        self.assertFalse(queued.cancelled)
        self.assertIs(node.nh.retransmissions[99], record)

    def test_destination_reacks_duplicate_from_relay_without_redelivery(self):
        _, sim = self.make_sim(Config.ROUTER_TYPE.MESHTASTIC, line(4, self.d))
        node = sim.mutated_state.nodes[3]
        packet = self.relay_packet(sim, 2, 3, 1)
        node.receive_next_hop(packet, seenBefore=False)
        first_ack = node.nh.ackQueued[packet.seq]
        node.receive_next_hop(packet, seenBefore=True)
        self.assertIs(node.nh.ackQueued[packet.seq], first_ack)
        first_ack.transmitted = True
        node.receive_next_hop(packet, seenBefore=True)
        second_ack = node.nh.ackQueued[packet.seq]
        self.assertIsNot(second_ack, first_ack)
        self.assertEqual(second_ack.requestId, packet.seq)
        self.assertEqual(len([p for p in node.packets if p.isAck and p.requestId == packet.seq]), 2)

    def test_only_the_next_hops_relay_and_the_message_is_acknowledged(self):
        # line 0-1-2-3-4, and node 5 which hears (only) nodes 1 and 2
        positions = line(5, self.d) + [(1.5 * self.d, 0.5 * self.d)]
        conf, sim = self.make_sim(Config.ROUTER_TYPE.MESHTASTIC, positions)
        self.run_sim(sim, [(300000, 0, 4)])
        nodes = sim.mutated_state.nodes
        # data: 0 sends, 1-3 relay. ACK: 4 sends, 3-1 relay. Nothing is retransmitted, and node 5 stays silent
        self.assertEqual([n.nrPacketsSent for n in nodes], [1, 2, 2, 2, 1, 0])
        self.assertEqual([n.get_stats().packetsRebroadcast for n in nodes], [0, 2, 2, 2, 0, 0])
        self.assertEqual(sim.get_results()["reachableDeliveryRate"], 1)
        self.assertTrue(all(p.nextHop is not None for p in sim.mutated_state.packets))
        self.assertFalse(any(n.nh.retransmissions for n in nodes))
        self.assertEqual(sim.env.now, conf.SIMTIME)

    def test_acks_are_routed_back_through_the_next_hops(self):
        positions = line(4, self.d)
        conf, sim = self.make_sim(Config.ROUTER_TYPE.MESHTASTIC, positions)
        self.run_sim(sim, [(300000, 0, 3)])
        acks = [p for p in sim.mutated_state.packets if p.isAck]
        # node 3 sends the ACK and nodes 2 and 1 relay it. The last relayer has hop limit left to retransmit, so node 0
        # confirms it with a 0-hop ACK
        self.assertEqual([(p.txNodeId, p.nextHop, p.hopLimit) for p in acks], [(3, 2, 3), (2, 1, 2), (1, 0, 1), (0, 1, 0)])
        self.assertTrue(all(p.requestId is not None for p in acks))
        self.assertTrue(all(p.destId == 0 for p in acks[:3]) and acks[3].destId == 3)
        self.assertEqual([p.requestId for p in acks[:3]], [1, 1, 1])
        original = [p for p in sim.mutated_state.packets if p.origTxNodeId == 0 and not p.isAck][0]
        self.assertTrue(original.ackReceived)
        self.assertFalse(any(n.nh.retransmissions for n in sim.mutated_state.nodes))

    def test_direct_ack_confirmation_stops_ack_retransmission(self):
        _, sim = self.make_sim(Config.ROUTER_TYPE.MESHTASTIC, line(2, self.d))
        self.run_sim(sim, [(300000, 0, 1)])
        acks = [p for p in sim.mutated_state.packets if p.isAck and p.transmitted]
        self.assertEqual([(p.txNodeId, p.requestId, p.hopLimit) for p in acks],
                         [(1, 1, 3), (0, acks[0].seq, 0)])

    def test_ack_falls_back_to_flooding_if_confirmation_is_lost(self):
        _, sim = self.make_sim(Config.ROUTER_TYPE.MESHTASTIC, line(2, self.d))
        with patch.object(sim.mutated_state.nodes[0], "send_zero_hop_ack"):
            self.run_sim(sim, [(300000, 0, 1)])
        acks = [p for p in sim.mutated_state.packets if p.isAck and p.transmitted]
        self.assertEqual(len(acks), 2)
        self.assertEqual([p.txNodeId for p in acks], [1, 1])
        self.assertEqual([p.nextHop for p in acks], [0, None])
        self.assertEqual(acks[0].seq, acks[1].seq)

    def test_ack_cancels_queued_retry_at_destination(self):
        _, sim = self.make_sim(Config.ROUTER_TYPE.MESHTASTIC, line(2, self.d))
        node = sim.mutated_state.nodes[0]
        retry = SimpleNamespace(seq=10, cancelled=False)
        node.nh.enqueue(retry)
        record = RetransmissionRecord()
        node.nh.retransmissions[10] = record
        ack = SimpleNamespace(seq=11, origTxNodeId=1, txNodeId=1, destId=0,
                              nextHop=None, hopLimit=0, isAck=True, requestId=10)
        node.receive_next_hop(ack, seenBefore=False)
        self.assertTrue(retry.cancelled)
        self.assertTrue(record.stopped)
        self.assertNotIn(10, node.nh.retransmissions)

    def test_next_hops_are_learned_from_acks(self):
        positions = line(5, self.d) + [(1.5 * self.d, 0.5 * self.d)]
        conf, sim = self.make_sim(Config.ROUTER_TYPE.MESHTASTIC, positions, preseed=False)
        nodes = sim.mutated_state.nodes
        self.assertEqual([n.nh.table for n in nodes], [{} for _ in nodes])
        taken = self.run_sim(sim, [(300000, 0, 4), (700000, 0, 4)], snapshots=[600000])
        # the first message was flooded, the ACK taught the nodes on the route their next hop towards node 4
        self.assertEqual([n.nh.table.get(4) for n in nodes[:4]], [1, 2, 3, 4])
        second = [now - before for now, before in zip([n.nrPacketsSent for n in nodes], taken[600000])]
        self.assertEqual(second, [1, 2, 2, 2, 1, 0])
        self.assertEqual(sim.get_results()["reachableDeliveryRate"], 1)

    def test_falls_back_to_flooding_when_the_next_hop_does_not_relay(self):
        # node 3 is asked to relay but cannot (muted); node 5 is an alternative between nodes 2 and 4
        positions = line(5, self.d) + [(3 * self.d, 0.1 * self.d)]
        conf, sim = self.make_sim(Config.ROUTER_TYPE.MESHTASTIC, positions, roles={3: MESHTASTIC_ROLE.CLIENT_MUTE})
        nodes = sim.mutated_state.nodes
        nodes[2].nh.table[4] = 3  # as if node 3 had stopped working (the set up does not route via muted nodes)
        self.run_sim(sim, [(300000, 0, 4)])
        self.assertEqual(sim.get_results()["reachableDeliveryRate"], 1)
        self.assertEqual(nodes[3].nrPacketsSent, 0)
        self.assertGreaterEqual(nodes[5].nrPacketsSent, 1)  # relayed the flooded copy
        self.assertNotEqual(nodes[2].nh.table.get(4), 3)  # the next hop that did not work was reset
        sent_by_2 = [p for p in sim.mutated_state.packets if p.txNodeId == 2 and p.origTxNodeId == 0 and p.transmitted]
        self.assertEqual([p.nextHop for p in sent_by_2], [3, None])  # one retransmission, as a flood
        self.assertTrue(sent_by_2[1].startTime - sent_by_2[0].startTime > 5000)

    def test_origin_floods_on_its_last_retransmission(self):
        # the only route to node 2 runs through a node that cannot relay, so the message is never acknowledged
        positions = line(3, self.d)
        conf, sim = self.make_sim(Config.ROUTER_TYPE.MESHTASTIC, positions, roles={1: MESHTASTIC_ROLE.CLIENT_MUTE})
        origin = sim.mutated_state.nodes[0]
        origin.nh.table[2] = 1  # as if node 1 had stopped working (the set up does not route via muted nodes)
        with patch.object(origin, "get_next_time", side_effect=[300000, -1]), \
             patch.object(origin.nodeRng, "choice", return_value=2):
            self.run_with_fixed_delays(sim)
        sent = [p for p in sim.mutated_state.packets if p.txNodeId == 0 and p.transmitted]
        self.assertEqual([p.nextHop for p in sent], [1] * (NUM_RELIABLE_RETX - 1) + [None])
        self.assertNotIn(2, origin.nh.table)
        self.assertFalse(origin.pendingReliableMessage)

    def test_broadcasts_are_flooded(self):
        positions = line(4, self.d) + [(1.5 * self.d, 0.5 * self.d)]
        conf, sim = self.make_sim(Config.ROUTER_TYPE.MESHTASTIC, positions, dms=False)
        self.run_sim(sim, [(300000, 0, NODENUM_BROADCAST)])
        self.assertTrue(all(p.nextHop is None for p in sim.mutated_state.packets))
        self.assertEqual(sim.get_results()["reachableDeliveryRate"], 1)
        self.assertGreaterEqual(sim.mutated_state.nodes[1].nrPacketsSent, 1)

    def test_broadcast_and_dm_use_the_same_router(self):
        positions = line(5, self.d) + [(1.5 * self.d, 0.5 * self.d)]
        _, sim = self.make_sim(Config.ROUTER_TYPE.MESHTASTIC, positions)
        sim.conf.BROADCAST_PERCENTAGE = 10
        self.run_sim(sim, [(300000, 0, NODENUM_BROADCAST), (700000, 0, 4)])
        packets = sim.mutated_state.packets
        broadcast = [p for p in packets if p.destId == NODENUM_BROADCAST]
        direct = [p for p in packets if p.origTxNodeId == 0 and p.destId == 4]
        self.assertTrue(any(p.txNodeId != 0 for p in broadcast))
        self.assertTrue(all(p.nextHop is None for p in broadcast))
        self.assertEqual([p.txNodeId for p in direct], [0, 1, 2, 3])
        self.assertTrue(all(p.nextHop is not None for p in direct))
        self.assertTrue(direct[-1].receivedAtN[4])

    def test_generated_traffic_mix(self):
        for percentage in (0, 10, 100):
            with self.subTest(percentage=percentage):
                _, sim = self.make_sim(Config.ROUTER_TYPE.MESHTASTIC, line(3, 100),
                                       roles={i: MESHTASTIC_ROLE.REPEATER for i in range(3)})
                sim.conf.BROADCAST_PERCENTAGE = percentage
                sender = sim.mutated_state.nodes[0]
                destinations = []
                with patch.object(sender, "get_next_time", side_effect=[0] * 10000 + [-1]), \
                     patch.object(sender, "send_packet", side_effect=lambda dest: (
                         destinations.append(dest) or SimpleNamespace(wantAck=False))):
                    sim.env.process(sender.generate_message())
                    sim.env.run(until=1)
                broadcasts = destinations.count(NODENUM_BROADCAST)
                self.assertEqual(len(destinations), 10000)
                if percentage in (0, 100):
                    self.assertEqual(broadcasts, percentage * 100)
                else:
                    self.assertLess(abs(broadcasts - 1000), 100)
                self.assertTrue(all(dest in (1, 2, NODENUM_BROADCAST) for dest in destinations))

    def test_invalid_broadcast_percentage(self):
        for value in (-1, 101, float("nan")):
            with self.subTest(value=value):
                conf = Config()
                conf.BROADCAST_PERCENTAGE = value
                with self.assertRaisesRegex(ValueError, "BROADCAST_PERCENTAGE"):
                    DiscreteEventSim(conf, [])


if __name__ == "__main__":
    unittest.main()
