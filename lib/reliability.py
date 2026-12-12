from collections import deque

from lib.packet import NODENUM_BROADCAST
from lib.phy import link_rssi


class ReachableDeliveryTracker:
    """Track eventual deliveries to recipients reachable at message creation."""

    def __init__(self, conf, nodes):
        self.conf = conf
        self.nodes = nodes
        self.records = {}
        self._node_state = None
        self._links = {}
        self._reachable = {}

    def _refresh_links(self):
        node_state = tuple((n.position.x, n.position.y, n.position.z, n.antennaGain,
                            n.is_client_mute) for n in self.nodes)
        if node_state == self._node_state:
            return
        self._node_state = node_state
        self._reachable.clear()
        self._links = {n.nodeid: [] for n in self.nodes}
        for tx in self.nodes:
            for rx in self.nodes:
                if tx.nodeid == rx.nodeid:
                    continue
                rssi = link_rssi(self.conf, tx, rx)
                if rssi >= self.conf.current_preset["sensitivity"]:
                    self._links[tx.nodeid].append(rx.nodeid)

    def start_message(self, packet):
        self._refresh_links()
        key = (packet.origTxNodeId, packet.hopLimit)
        if key not in self._reachable:
            nodes = {node.nodeid: node for node in self.nodes}
            reached = {packet.origTxNodeId}
            queue = deque([(packet.origTxNodeId, 0)])
            while queue:
                node_id, hops = queue.popleft()
                if hops > packet.hopLimit or (hops > 0 and nodes[node_id].is_client_mute):
                    continue
                for neighbor in self._links[node_id]:
                    if neighbor not in reached:
                        reached.add(neighbor)
                        queue.append((neighbor, hops + 1))
            reached.remove(packet.origTxNodeId)
            self._reachable[key] = frozenset(reached)
        eligible = self._reachable[key]
        if packet.destId != NODENUM_BROADCAST:
            eligible = eligible.intersection({packet.destId})
        self.records[packet.seq] = (eligible, set())

    def received(self, packet, node_id):
        if packet.seq in self.records:
            eligible, delivered = self.records[packet.seq]
            if node_id in eligible:
                delivered.add(node_id)

    def counts(self):
        return (sum(len(eligible) for eligible, _ in self.records.values()),
                sum(len(delivered) for _, delivered in self.records.values()))
