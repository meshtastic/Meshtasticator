from collections import deque
import heapq
import logging
import random

from lib.mac import get_tx_delay_msec_weighted
from lib.phy import airtime, link_rssi

logger = logging.getLogger(__name__)

NUM_RELAYERS = 3  # relayers of a packet that the firmware remembers
NUM_RELIABLE_RETX = 3  # total attempts including the initial send
NUM_INTERMEDIATE_RETX = 2  # total attempts including the initial send


class NextHopState:
    """Next-hop routing state of one node (the next-hop part of the firmware's NodeDB and PacketHistory)."""

    def __init__(self):
        self.table = {}  # destination node id -> next hop node id
        self.relayedBy = {}  # sequence number -> us and nodes heard relaying our transmission of it, newest first
        self.ourTxHopLimit = {}  # sequence number -> hop limit of our transmission of it
        self.receivedHopLimit = {}  # sequence number -> hop limit of the copy selected for relaying
        self.firstNextHop = {}  # sequence number -> next hop of the first copy we received
        self.floodSeen = set()  # sequence numbers of which we saw a copy without next-hop preference
        self.retransmissions = {}  # sequence number -> record of a pending intermediate retransmission
        self.queued = {}  # sequence number -> packets waiting in the transmit queue
        self.ackQueued = {}  # request sequence number -> the last ACK we queued for it

    def note_transmission(self, node_id, packet):
        others = [r for r in self.relayedBy.get(packet.seq, []) if r != node_id]
        self.relayedBy[packet.seq] = ([node_id] + others)[:NUM_RELAYERS]
        self.ourTxHopLimit[packet.seq] = packet.hopLimit

    def note_reception(self, node_id, packet):
        """Only a copy that is a relay of our own transmission (one hop further, or a neighbour's at our hop) counts."""
        relayedBy = self.relayedBy.get(packet.seq)
        if relayedBy and node_id in relayedBy and packet.hopLimit in (self.ourTxHopLimit[packet.seq], self.ourTxHopLimit[packet.seq] - 1):
            others = [r for r in relayedBy if r != packet.txNodeId]
            self.relayedBy[packet.seq] = ([packet.txNodeId] + others)[:NUM_RELAYERS]
    def enqueue(self, packet):
        self.queued.setdefault(packet.seq, []).append(packet)

    def dequeue(self, packet):
        packets = self.queued.get(packet.seq)
        if packets and packet in packets:
            packets.remove(packet)
            if not packets:
                del self.queued[packet.seq]

    def is_queued(self, seq):
        return any(not p.cancelled for p in self.queued.get(seq, ()))

    def cancel_queued(self, seq):
        for packet in self.queued.get(seq, ()):
            packet.cancelled = True


class RetransmissionRecord:
    def __init__(self, origin=False):
        self.origin = origin
        self.stopped = False
        self.retries_sent = 0
        self.changed = None


def build_next_hop_tables(conf, nodes, rng):
    """Set up next hops as an idealized managed flood would.

    For every destination, a collision-free flood from that destination (the ACK that teaches the next hops in the
    firmware) is simulated. Nodes relay after the SNR-weighted contention window of the firmware, and only within the hop
    limit. The next hop of a node towards the destination is the node from which it first heard the flood, provided that
    the route through it fits in the hop limit. A copy with more hops left than the best one so far (the firmware's hop
    limit upgrade) makes a node relay again if needed, but does not change its next hop. Duplicate relays are not
    cancelled. Only bidirectional links are used, as the firmware only sets a next hop after a two-way exchange. The routes
    follow the order in which nodes happened to rebroadcast, so they are not necessarily the shortest.

    Every node within reach of the destination gets a next hop: the few that the flood leaves without a route, because
    the nodes it could have used ran out of hops, are given the shortest route.

    Returns a dictionary node id -> {destination node id: next hop node id}.
    """
    nodeById = {n.nodeid: n for n in nodes}
    sensitivity = conf.current_preset["sensitivity"]
    rssi = {}
    for tx in nodes:
        for rx in nodes:
            if tx.nodeid != rx.nodeid:
                value = link_rssi(conf, tx, rx)
                if value >= sensitivity:
                    rssi[(tx.nodeid, rx.nodeid)] = value
    neighbours = {n.nodeid: [] for n in nodes}
    for (tx, rx) in rssi:
        if (rx, tx) in rssi:
            neighbours[tx].append(rx)

    preset = conf.current_preset
    ackAirtime = airtime(conf, preset["sf"], preset["cr"], conf.ACKLENGTH, preset["bw"])
    tables = {n.nodeid: {} for n in nodes}
    for dest in nodes:
        d = dest.nodeid
        maxHops = dest.hopLimit + 1  # transmissions of a packet with the hop limit of the destination

        parent = {}
        routeLength = {d: 0}  # transmissions needed to get to the destination along the parents
        depth = {d: 0}  # fewest transmissions in which a node heard the flood
        pending = {d}  # nodes that are waiting to transmit
        heap = [(0.0, d)]
        while heap:
            t, y = heapq.heappop(heap)
            pending.discard(y)
            for x in neighbours[y]:
                if x == d:
                    continue
                hops = depth[y] + 1
                if x not in parent and routeLength.get(y, maxHops) + 1 <= maxHops:
                    parent[x] = y
                    routeLength[x] = routeLength[y] + 1
                if x not in depth or hops < depth[x]:
                    depth[x] = hops
                    if x not in pending and hops <= dest.hopLimit and not nodeById[x].is_client_mute:
                        pending.add(x)
                        delay = get_tx_delay_msec_weighted(nodeById[x], rssi[(y, x)], rng)
                        heapq.heappush(heap, (t + ackAirtime + delay, x))

        # shortest routes to the nodes that can be reached, for those that the flood left without a (valid) route
        hops = {d: 0}
        predecessor = {}
        queue = deque([d])
        while queue:
            u = queue.popleft()
            if hops[u] > dest.hopLimit or (u != d and nodeById[u].is_client_mute):
                continue
            for v in neighbours[u]:
                if v not in hops:
                    hops[v] = hops[u] + 1
                    predecessor[v] = u
                    queue.append(v)
        for x in hops:
            if x != d and x not in parent:
                while x != d:
                    if x not in parent or routeLength[x] > hops[x]:
                        parent[x] = predecessor[x]
                        routeLength[x] = hops[x]
                    x = predecessor[x]

        for x, y in parent.items():
            tables[x][d] = y
    return tables


def seed_next_hop_tables(conf, nodes):
    tables = build_next_hop_tables(conf, nodes, random.Random(conf.SEED))
    for node in nodes:
        node.nh.table = tables[node.nodeid]
    logger.debug(f"Set up next hops: {sum(len(t) for t in tables.values())} routes")
