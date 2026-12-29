from simpy import Environment as SimpyEnvironment

from lib.config import Config
from lib.discrete_event import BroadcastPipe

# This is where we put components of DiscreteEventSim that need to be referenced
# by other classes, to avoid circular imports

class Counter:
    """simple shared counter, so we have a more ergonomic way to get
    a strictly increasing integer for message IDs than manually handling an
    integer. Can add locking later if necessary (very likely won't be).
    """
    def __init__(self, start: int=0):
        """Create a counter

        Arguments:
        start -- integer to start counter at. First value from 'get' is start+1. Default 0.
        """
        self.counter = start

    def get(self):
        """increment the counter, returning its current value after the increment.
        """
        self.counter += 1
        return self.counter

    def peek(self):
        """return the current value of the counter. Do not modify the counter
        """
        return self.counter

class PacketStore:
    """All packets of a simulation in creation order, indexed so that a node
    can find its own copies of a message without scanning every packet.
    """
    def __init__(self):
        self._packets = {}
        self._by_sender = {}
        self._on_air = []

    def append(self, packet):
        self._packets[id(packet)] = packet
        self._by_sender.setdefault((packet.txNodeId, packet.seq), []).append(packet)

    def remove(self, packet):
        if id(packet) not in self._packets:
            raise ValueError("packet not in store")
        del self._packets[id(packet)]
        self._by_sender[(packet.txNodeId, packet.seq)].remove(packet)

    def __iter__(self):
        return iter(self._packets.values())

    def __len__(self):
        return len(self._packets)

    def __getitem__(self, index):
        return list(self._packets.values())[index]

    def __contains__(self, packet):
        return id(packet) in self._packets

    def sent_by(self, node_id, seq):
        """This node's copies of a message, whether sent or still waiting"""
        return self._by_sender.get((node_id, seq), ())

    def start_transmission(self, packet):
        self._on_air.append(packet)

    def on_air(self, now):
        self._on_air = [p for p in self._on_air if p.endTime >= now]
        return self._on_air


class PacketsAtNode(list):
    """Packets that arrived at a node, with the ones still on air and the copies of each message at hand"""
    def __init__(self):
        super().__init__()
        self._by_seq = {}
        self._on_air = []

    def append(self, packet):
        super().append(packet)
        self._by_seq.setdefault(packet.seq, []).append(packet)
        self._on_air.append(packet)

    def copies(self, seq):
        return self._by_seq.get(seq, ())

    def on_air(self, now):
        self._on_air = [p for p in self._on_air if p.endTime > now]
        return self._on_air


class SimulationState:
    """Class to hold all global mutated state of a simulation, not including
    node-specific state such as the position of a moving node.
    """
    def __init__(self, conf: Config, env: SimpyEnvironment):
        """Constructor

        Arguments:
        conf -- Config object of global sim constants. Only used for NR_NODES.
        env -- SimPy Environment for simulation. Required for internal BroadcastPipe.
        """
        self.env = env
        self.bc_pipe = BroadcastPipe(self.env)
        self.packets = PacketStore() # used mostly for data tracking, but also for state
        self.packetsAtN = [PacketsAtNode() for _ in range(conf.NR_NODES)]
        self.messageSeq = Counter()
        self.nodes = []
        self.connectivity_map = {} # node_id -> set of nodes which can hear it. (list would be faster for lookup)
        self.baseline_pathloss_matrix = [[None for _ in range(conf.NR_NODES)] for _ in range(conf.NR_NODES)] # cache for later lookup

class SimulationDataTracking:
    """Class to hold data used to monitor a simulation which has no
    impact on the state or progress of the simulation
    """
    def __init__(self, conf: Config, nodes):
        from lib.reliability import ReachableDeliveryTracker

        self.messages = []
        self.delays = []
        self.reachable_deliveries = ReachableDeliveryTracker(conf, nodes)
        self.totalPairs = 0
        self.totalLinks = 0
        self.noLinks = 0
