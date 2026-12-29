#!/usr/bin/env python3
from enum import Enum
import logging
import math
import random

import simpy

from lib.common import find_random_position
from lib.config import Config
from lib.discrete_event_sim_components import SimulationState, SimulationDataTracking
from lib.mac import set_transmit_delay, get_retransmission_msec
from lib.next_hop import (NextHopState, RetransmissionRecord,
                          NUM_RELIABLE_RETX, NUM_INTERMEDIATE_RETX)
from lib.phy import check_collision, is_channel_active, airtime, get_current_slot_time
from lib.packet import NODENUM_BROADCAST, MeshPacket, MeshMessage
from lib.phy import estimate_path_loss
from lib.point import Point

logger = logging.getLogger(__name__)

MAX_TX_QUEUE = 16 # Maximum number of packets allowed in the transmission queue, defined in the firmware

# roles taken from the protobuf config meshtastic/config.proto in https://github.com/meshtastic/protobufs
# deprecated roles are included for simulation utility
class MESHTASTIC_ROLE(Enum):
    CLIENT = 'CLIENT'
    CLIENT_MUTE = 'CLIENT_MUTE'
    ROUTER = 'ROUTER'
    ROUTER_CLIENT = 'ROUTER_CLIENT'
    REPEATER = 'REPEATER'
    TRACKER = 'TRACKER'
    SENSOR = 'SENSOR'
    TAK = 'TAK'
    CLIENT_HIDDEN = 'CLIENT_HIDDEN'
    LOST_AND_FOUND = 'LOST_AND_FOUND'
    TAK_TRACKER = 'TAK_TRACKER'
    ROUTER_LATE = 'ROUTER_LATE'
    CLIENT_BASE = 'CLIENT_BASE'

class MeshNodeStats:
    """Statistics, monitoring, and data tracking only relevant to and entirely
    internal to a single particular node
    """

    def __init__(self, nodeid: int):
        self.nodeid = nodeid

        self.packetsHeard = 0
        self.packetsRebroadcast = 0

    def get_stats_dictionary(self) -> dict:
        """Return dictionary holding all internal data
        (may not need this)
        """
        data = {
            "nodeid": self.nodeid,
            "packetsHeard": self.packetsHeard,
            "packetsRebroadcast": self.packetsRebroadcast,
        }
        return data

class NodeConfig:
    """Specific configuration for a node
    """
    def __init__(self, node_id: int, position: Point, period: int, tx_power: int, freq: float, role: MESHTASTIC_ROLE = MESHTASTIC_ROLE.CLIENT, antenna_gain: float = 0, hop_limit: int = 3, neighbor_info: bool = False):
        """Initial configuration of a node

        Arguments:
        node_id -- unique integer id of node (used as list index)
        position -- beginning Point(x, y, z) location of node
        period -- how often to generate messages. Average of an exponential distribution.
        tx_power -- transmit power in dB
        freq -- frequency in Hz
        role -- Meshtastic firmware role. Default: CLIENT
        antenna_gain -- antenna gain in dBi. Default 0
        hop_limit -- hop limit. Default 3
        neighbor_info -- if neighbor info is enabled. Default False
        """
        self.node_id = node_id
        self.position = position.copy() # make sure we keep our own point
        self.period = period
        self.tx_power = tx_power
        self.freq = freq
        self.role = role
        self.antenna_gain = antenna_gain
        self.hop_limit = hop_limit
        self.neighbor_info = neighbor_info

    @classmethod
    def from_gen_scenario_output(cls, node_id: int, node_dict: {}, period: int, tx_power: int, freq: float):
        """create NodeConfig from a node dict as returned from gen_scenario.
        You probably want to iterate over the keys that function gives you
        and pass individual values indexed by them to this method.

        Arguments:
        node_dict -- dictionary defining a single node. From gen_scenario.
        period -- how often to generate messages. Average of an exponential distribution.
        tx_power -- transmit power in dB
        freq -- frequency in Hz
        """
        nd = node_dict
        position = Point(nd['x'], nd['y'], nd['z'])

        # roles
        isRouter = nd['isRouter']
        isRepeater = nd['isRepeater']
        isClientMute = nd['isClientMute']

        # sanity check that only one role is set
        if (isRouter and isRepeater) or \
           (isRepeater and isClientMute) or \
           (isClientMute and isRouter):
           raise Exception(f"invalid combination of roles: {nd}")

        if isRouter:
            role = MESHTASTIC_ROLE.ROUTER
        elif isRepeater:
            role = MESHTASTIC_ROLE.REPEATER
        elif isClientMute:
            role = MESHTASTIC_ROLE.CLIENT_MUTE
        else:
            role = MESHTASTIC_ROLE.CLIENT

        return NodeConfig(node_id, position, period, tx_power, freq, role, nd['antennaGain'], nd['hopLimit'], nd['neighborInfo'])

    def compute_rssi_and_pathloss_to(self, rx_nodeconf, conf: Config) -> (float, float):
        """Compute RSSI and pathloss from this node config as the transmitting node
        to a receiving node, using a given config for various physical parameters.

        Arguments:
        rx_nodeconf -- NodeConfig of node we are transmitting to
        conf -- Config object specifying various physical parameters

        Returns:
        (rssi, pathloss) -- rssi at rx_nodeconf, and pathloss along the path
        """
        if self.node_id == rx_nodeconf.node_id:
            raise ValueError(f"Calculating rssi/pathloss between identical nodes is invalid. Node ID {self.node_id}")

        # compute path loss
        dist = self.position.euclidean_distance(rx_nodeconf.position)
        pl = estimate_path_loss(conf, dist, self.freq, self.position.z, rx_nodeconf.position.z)
        rssi = self.tx_power + self.antenna_gain + rx_nodeconf.antenna_gain - pl

        return (rssi, pl)

class MeshNode:
    """Class containing all the particular state of a MeshNode, references to necessary
    external resources like the simpy env, and process functions for simulation
    """
    def __init__(self, conf, sim_state: SimulationState, data_tracking: SimulationDataTracking, nodeConfig: NodeConfig):
        """Create a MeshNode. Houses all node-specific state, sim processes, and
        connections to broader sim environment and data collection.

        Arguments:
        conf -- Config object of various sim parameters
        sim_state -- object holding all mutating state of the simulation
        data_tracking -- object holding data collected from sim, doesn't influence state.
        nodeConfig -- initial configuration of node
        """
        self.conf = conf

        # initially to move repeated rssi/pathloss computation into NodeConfig class.
        # maybe move other state/config (role, period, etc.) into here explicitly
        # rather than binding to a member variable
        self.node_conf = nodeConfig

        self.nodeid = self.node_conf.node_id

        # set up internal RNGs
        self.moveRng = random.Random(self.nodeid)
        self.nodeRng = random.Random(self.nodeid)
        self.rebroadcastRng = random.Random()

        # require the user to specify a node configuration now, including position
        self.position = self.node_conf.position # explicitly use position in node_conf
        self.role = self.node_conf.role
        self.hopLimit = self.node_conf.hop_limit
        self.antennaGain = self.node_conf.antenna_gain
        self.period = self.node_conf.period

        # using this more like a struct than a proper object.
        self.my_stats = MeshNodeStats(self.nodeid)

        self.messageSeq = sim_state.messageSeq
        self.connectivity_map = sim_state.connectivity_map
        self.baseline_pathloss_matrix = sim_state.baseline_pathloss_matrix
        self.env = sim_state.env
        self.bc_pipe = sim_state.bc_pipe
        self.nodes = sim_state.nodes
        self.packetsAtN = sim_state.packetsAtN
        self.packets = sim_state.packets

        self.delays = data_tracking.delays
        self.messages = data_tracking.messages
        self.reachableDeliveries = data_tracking.reachable_deliveries

        self.nrPacketsSent = 0
        self.txQueue = set()
        self.txQueueAttempts = 0
        self.txQueueDropped = 0
        self.pendingTransmissions = set()
        self.nh = NextHopState()
        self.timesReceived = {}
        self.isReceiving = []
        self.isTransmitting = False
        self.framesArriving = set()
        self.frameEnd = self.env.event()
        self.idleTime = 0
        self.idleSince = 0
        self.usefulPackets = 0
        self.txAirUtilization = 0
        self.airUtilization = 0
        self.droppedByDelay = 0
        self.rebroadcastPackets = 0
        self.isMoving = False
        self.gpsEnabled = False

        # Track last broadcast position/time
        self.lastBroadcastPosition = self.position.copy()
        self.lastBroadcastTime = 0

        # track total transmit time for the last 6 buckets (each is 10s in firmware logic)
        self.channelUtilization = [0] * self.conf.CHANNEL_UTILIZATION_PERIODS  # each entry is ms spent on air in that interval
        self.channelUtilizationIndex = 0  # which "bucket" is current
        self.prevTxAirUtilization = 0.0   # how much total tx air-time had been used at last sample

        self.env.process(self.track_channel_utilization())
        if not self.is_repeater:  # repeaters don't generate messages themselves
            self.env.process(self.generate_message())
        self.env.process(self.receive(self.bc_pipe.get_output_conn()))
        self.transmitter = simpy.Resource(self.env, 1)

        # start mobility if enabled
        if self.conf.MOVEMENT_ENABLED and self.moveRng.random() <= self.conf.APPROX_RATIO_NODES_MOVING:
            self.isMoving = True
            if self.moveRng.random() <= self.conf.APPROX_RATIO_OF_NODES_MOVING_W_GPS_ENABLED:
                self.gpsEnabled = True

            # Randomly assign a movement speed
            possibleSpeeds = [
                self.conf.WALKING_METERS_PER_MIN,  # e.g.,  96 m/min
                self.conf.BIKING_METERS_PER_MIN,   # e.g., 390 m/min
                self.conf.DRIVING_METERS_PER_MIN   # e.g., 1500 m/min
            ]
            self.movementStepSize = self.moveRng.choice(possibleSpeeds)

            self.env.process(self.move_node())

    @property
    def is_router(self):
        return self.role == MESHTASTIC_ROLE.ROUTER

    @property
    def is_repeater(self):
        return self.role == MESHTASTIC_ROLE.REPEATER

    @property
    def is_client_mute(self):
        return self.role == MESHTASTIC_ROLE.CLIENT_MUTE

    @property
    def pendingReliableMessage(self):
        return any(record.origin for record in self.nh.retransmissions.values())

    def track_channel_utilization(self):
        """
        Periodically compute how many seconds of airtime this node consumed
        over the last 10-second block and store it in the ring buffer.
        """
        while True:
            # Wait 10 seconds of simulated time
            yield self.env.timeout(self.conf.TEN_SECONDS_INTERVAL)

            curTotalAirtime = self.txAirUtilization  # total so far, in *milliseconds*
            blockAirtimeMs = curTotalAirtime - self.prevTxAirUtilization

            self.channelUtilization[self.channelUtilizationIndex] = blockAirtimeMs

            self.prevTxAirUtilization = curTotalAirtime
            self.channelUtilizationIndex = (self.channelUtilizationIndex + 1) % self.conf.CHANNEL_UTILIZATION_PERIODS

    def channel_utilization_percent(self) -> float:
        """
        Returns how much of the last 60 seconds (6 x 10s) this node spent transmitting, as a percent.
        """
        sumMs = sum(self.channelUtilization)
        # 6 intervals, each 10 seconds = 60,000 ms total
        # fraction = sum_ms / 60000, then multiply by 100 for percent
        return (sumMs / (self.conf.CHANNEL_UTILIZATION_PERIODS * self.conf.TEN_SECONDS_INTERVAL)) * 100.0

    def move_node(self):
        while True:

            # Pick a random direction and distance
            angle = 2 * math.pi * self.moveRng.random()
            distance = self.movementStepSize * self.moveRng.random()

            # Compute new position
            dx = distance * math.cos(angle)
            dy = distance * math.sin(angle)

            leftBound = self.conf.OX - self.conf.XSIZE / 2
            rightBound = self.conf.OX + self.conf.XSIZE / 2
            bottomBound = self.conf.OY - self.conf.YSIZE / 2
            topBound = self.conf.OY + self.conf.YSIZE / 2

            # Then in moveNode:
            new_x = min(max(self.position.x + dx, leftBound), rightBound)
            new_y = min(max(self.position.y + dy, bottomBound), topBound)

            # Update node’s position
            self.position.update_xy(new_x, new_y)

            # update connectivity map:
            # - update for this node: we may have gained and lost reachable nodes
            # - new reachable nodes: add ourselves to their connectivity map entry
            # - lost reachable nodes: remove ourselves from their connectivity map entry
            if self.conf.ENABLE_CONNECTIVITY_MAP:
                # may need to deepcopy if we put more complex things in here
                old_reachable_set = self.connectivity_map[self.nodeid].copy()
                new_reachable_set = set()
                for rx_node in self.nodes:
                    if rx_node.nodeid == self.nodeid:
                        continue # skip self

                    (rssi, pl) = self.node_conf.compute_rssi_and_pathloss_to(rx_node.node_conf, self.conf)

                    # compare with extra margin (set based on 10-node standard test)
                    if rssi + self.conf.CONNECTIVITY_MAP_RSSI_MARGIN > self.conf.current_preset['sensitivity']:
                        new_reachable_set.add(rx_node.nodeid)

                    # cache path loss (it is symmetric, and static until one of the nodes moves)
                    self.baseline_pathloss_matrix[self.nodeid][rx_node.nodeid] = pl
                    self.baseline_pathloss_matrix[rx_node.nodeid][self.nodeid] = pl

                # calculate set differences to detect added and removed nodes
                lost_nodes = old_reachable_set.difference(new_reachable_set)
                gained_nodes = new_reachable_set.difference(old_reachable_set)

                logger.debug(f"{self.env.now:.3f} node {self.nodeid} moved. Connectivity change: -{len(lost_nodes)}, +{len(gained_nodes)}.")
                # TODO: -0, +0 case is very common. Skip what we can in this case.
                # update this node's connectivity map
                self.connectivity_map[self.nodeid] = new_reachable_set
                # add ourself to the connectivity map of every node we gained
                for node_id in gained_nodes:
                    self.connectivity_map[node_id].add(self.nodeid)
                # remove ourself from the connectivity map of every node we lost
                for node_id in lost_nodes:
                    self.connectivity_map[node_id].discard(self.nodeid)

                # connectivity map updated!

            if self.gpsEnabled:
                distanceTraveled = self.position.euclidean_distance(self.lastBroadcastPosition)
                logger.debug(f"{self.env.now:.3f} node {self.nodeid} checks last broadcast position distance: {distanceTraveled} from {self.lastBroadcastPosition} to {self.position}")
                timeElapsed = self.env.now - self.lastBroadcastTime
                if distanceTraveled >= self.conf.SMART_POSITION_DISTANCE_THRESHOLD and timeElapsed >= self.conf.SMART_POSITION_DISTANCE_MIN_TIME:
                    currentUtil = self.channel_utilization_percent()
                    if currentUtil < 25.0:
                        self.send_packet(NODENUM_BROADCAST, "POSITION")
                        self.lastBroadcastPosition.update_xy(self.position.x, self.position.y)
                        self.lastBroadcastTime = self.env.now
                    else:
                        logger.debug(f"{self.env.now:.3f} node {self.nodeid} SKIPS POSITION broadcast (util={currentUtil:.1f}% > 25%)")

            # Wait until next move
            nextMove = self.get_next_time(self.conf.ONE_MIN_INTERVAL)
            if nextMove >= 0:
                yield self.env.timeout(nextMove)
            else:
                break

    def send_packet(self, destId, type=""):
        """We have created a new message and wish to send it to the network
        """
        # increment the shared counter
        messageSeq = self.messageSeq.get()
        self.messages.append(MeshMessage(self.nodeid, destId, self.env.now, messageSeq))
        p = MeshPacket(self.conf, self.nodes, self.nodeid, destId, self.nodeid, self.conf.PACKETLENGTH, messageSeq, self.env.now, True, False, None, self.env.now, self.connectivity_map, self.baseline_pathloss_matrix)
        self.reachableDeliveries.start_message(p)
        logger.debug(f"{self.env.now:.3f} Node {self.nodeid} generated {type} message {p.seq} to {destId}")
        if self.uses_next_hop(p):
            p.nextHop = self.nh.table.get(destId)
        self.packets.append(p)
        self.schedule_transmission(p)
        return p

    def uses_next_hop(self, packet):
        """Next-hop routing is used for direct messages; broadcasts are always flooded."""
        return self.conf.SELECTED_ROUTER_TYPE == self.conf.ROUTER_TYPE.MESHTASTIC and packet.destId != NODENUM_BROADCAST

    def track_process(self, process):
        self.pendingTransmissions.add(process)
        process.callbacks.append(self.pendingTransmissions.remove)

    def schedule_transmission(self, packet, is_retry=False):
        self.txQueueAttempts += 1
        self.txQueue = {p for p in self.txQueue if not p.cancelled}
        if len(self.txQueue) >= MAX_TX_QUEUE:
            self.txQueueDropped += 1
            packet.cancelled = True
            if self.packets and self.packets[-1] is packet:
                self.packets.pop()
            else:
                self.packets.remove(packet)
            logger.debug(f"{self.env.now:.3f} Node {self.nodeid} drops packet {packet.unique_packet_seq}: TX queue full")
            return
        self.txQueue.add(packet)
        if packet.origTxNodeId == self.nodeid and not is_retry:
            self.extend_retransmission_timers(packet.timeOnAir, exclude_seq=packet.seq)
        if not is_retry:
            if packet.origTxNodeId == self.nodeid and packet.wantAck:
                self.start_retransmission(packet, NUM_RELIABLE_RETX, origin=True)
            elif packet.relayRetx:
                self.start_retransmission(packet, NUM_INTERMEDIATE_RETX, origin=False)
        if self.uses_next_hop(packet):
            self.nh.enqueue(packet)
        self.track_process(self.env.process(self.transmit(packet)))

    def get_next_time(self, period):
        nextGen = self.nodeRng.expovariate(1.0 / float(period))
        # do not generate message near the end of the simulation (otherwise flooding cannot finish in time)
        if self.env.now+nextGen + self.hopLimit * airtime(self.conf, self.conf.current_preset["sf"], self.conf.current_preset["cr"], self.conf.PACKETLENGTH, self.conf.current_preset["bw"]) < self.conf.SIMTIME:
            return nextGen
        return -1
    

    def was_seen_recently(self, packet, ownTransmit=False):
        if packet.seq not in self.timesReceived:
            # First time we know about this packet
            self.timesReceived[packet.seq] = 0 if ownTransmit else 1
            if not ownTransmit:
                self.usefulPackets += 1
        else:
            self.timesReceived[packet.seq] += 0 if ownTransmit else 1


    def perhaps_cancel_dupe(self, packet):
        # Cancel if we've already seen this sequence number
        if packet.seq in self.timesReceived:
            return self.timesReceived[packet.seq] > 2 if self.is_router or self.is_repeater else self.timesReceived[packet.seq] > 1
        return False


    def generate_message(self):
        while True:
            # Returns -1 if we don't make it before the sim ends
            nextGen = self.get_next_time(self.period)
            # do not generate a message near the end of the simulation (otherwise flooding cannot finish in time)
            if nextGen >= 0:
                yield self.env.timeout(nextGen)

                broadcast_percentage = self.conf.BROADCAST_PERCENTAGE
                if broadcast_percentage == 100 or (
                    broadcast_percentage > 0 and self.nodeRng.random() * 100 < broadcast_percentage
                ):
                    destId = NODENUM_BROADCAST
                else:
                    destId = self.nodeRng.choice([n.nodeid for n in self.nodes if n.nodeid != self.nodeid])

                p = self.send_packet(destId)
                record = self.nh.retransmissions.get(p.seq) if p.wantAck else None
                if record is not None:
                    yield record.process
            else:  # do not send this message anymore, since it is close to the end of the simulation
                break

    def frame_started(self, packet):
        """The radio locked onto a frame, which it will report as received or corrupt when it ends"""
        if not self.framesArriving:
            self.idleTime += self.env.now - self.idleSince
        self.framesArriving.add(packet)

    def frame_ended(self, packet):
        if packet not in self.framesArriving:
            return
        self.framesArriving.remove(packet)
        if not self.framesArriving:
            self.idleSince = self.env.now
        ended, self.frameEnd = self.frameEnd, self.env.event()
        ended.succeed()

    def idle_time(self):
        """How long this node has not been receiving since the start of the simulation"""
        return self.idleTime + (0 if self.framesArriving else self.env.now - self.idleSince)

    def is_busy(self):
        return any(self.isReceiving) or self.isTransmitting or is_channel_active(self, self.env)

    def left_queue(self, packet):
        """Whether the packet was dropped from the Tx queue before its turn"""
        return self.conf.CANCEL_DUPES_IN_QUEUE and packet.cancelled

    def wait_while_queued(self, packet, delay):
        """Wait out a delay, or less if a received frame makes the packet leave the queue"""
        timer = self.env.timeout(delay)
        if not self.conf.CANCEL_DUPES_IN_QUEUE:
            yield timer
            return
        while not packet.cancelled and not timer.processed:
            yield timer | self.frameEnd

    def wait_uninterrupted(self, packet):
        """Listen before talk, where only the state of the channel at the end of the delay matters"""
        if self.left_queue(packet):
            return
        txTime = set_transmit_delay(self, packet)
        logger.debug(f"{self.env.now:.3f} Node {self.nodeid} schedules tx. Picked wait time {txTime}")
        yield from self.wait_while_queued(packet, txTime)

        # wait when currently receiving or transmitting, or channel is active
        while not self.left_queue(packet) and self.is_busy():
            logger.debug(f"{self.env.now:.3f} Node {self.nodeid} delaying tx: busy Tx-ing {self.isTransmitting=} or Rx-ing {any(self.isReceiving)=}, else channel busy!")
            yield from self.wait_while_queued(packet, set_transmit_delay(self, packet))

    def wait_interruptible(self, packet):
        """Listen before talk from src/mesh/RadioLibInterface.cpp, where a received frame also acts on the running delay.

        With RESUME, a frame that leaves less than a slot of the delay took this node's turn. Other nodes can be in the
        same position, so it draws again. When the delay ends on a busy channel, the node looks again after a new delay,
        but still resumes from the original one.
        """
        if packet.cancelled:
            return
        resume = self.conf.TX_BACKOFF == "RESUME" and packet.origTxNodeId != self.nodeid
        delay = timer = set_transmit_delay(self, packet)
        idleAtStart = self.idle_time()
        while True:
            frameEnd = self.frameEnd
            yield self.env.timeout(timer) | frameEnd
            if packet.cancelled:
                return
            if frameEnd.triggered:
                remaining = delay - (self.idle_time() - idleAtStart)
                if not resume or remaining < get_current_slot_time():
                    remaining = set_transmit_delay(self, packet)
                delay = timer = remaining
                idleAtStart = self.idle_time()
            elif self.is_busy():
                timer = set_transmit_delay(self, packet)
            else:
                return

    def transmit(self, packet):
        with self.transmitter.request() as request:
            yield request

            if self.conf.TX_BACKOFF == "UNINTERRUPTED":
                yield from self.wait_uninterrupted(packet)
            else:
                yield from self.wait_interruptible(packet)
            logger.debug(f"{self.env.now:.3f} Node {self.nodeid} ends waiting for scheduled tx")

            # check if you received an ACK for this message in the meantime
            self.txQueue.discard(packet)
            self.was_seen_recently(packet, ownTransmit=True)
            if self.uses_next_hop(packet):
                self.nh.dequeue(packet)
                cancel = packet.cancelled
            else:
                cancel = packet.cancelled or self.perhaps_cancel_dupe(packet)
            if not cancel:  # if you did not receive an ACK for this message in the meantime
                logger.debug(f"{self.env.now:.3f} Node {self.nodeid} started low level send {packet.unique_packet_seq} for msg {packet.seq} hopLimit {packet.hopLimit} original Tx {packet.origTxNodeId}")
                self.nrPacketsSent += 1
                packet.transmitted = True
                for rx_node in self.nodes:
                    if packet.sensedByN[rx_node.nodeid]:
                        if check_collision(self.conf, self.env, packet, rx_node.nodeid, self.packetsAtN) == 0:
                            self.packetsAtN[rx_node.nodeid].append(packet)
                # packet's collidedAtN field is now computed/valid
                packet.startTime = self.env.now
                packet.endTime = self.env.now + packet.timeOnAir
                self.txAirUtilization += packet.timeOnAir
                self.airUtilization += packet.timeOnAir
                self.bc_pipe.put(packet) # queue for nodes to receive packet
                self.isTransmitting = True
                if self.uses_next_hop(packet):
                    self.nh.note_transmission(self.nodeid, packet)
                    if packet.nextHop is None:
                        self.nh.floodSeen.add(packet.seq)
                yield self.env.timeout(packet.timeOnAir)
                self.isTransmitting = False
            else:  # received ACK: abort transmit, remove from packets generated
                logger.debug(f"{self.env.now:.3f} Node {self.nodeid} in the meantime received ACK, abort packet with seq. nr {packet.unique_packet_seq} for msg {packet.seq}")
                self.packets.remove(packet)

    def receive(self, in_pipe):
        while True:
            p = yield in_pipe.get()

            logger.debug(f"{self.env.now:.3f} Node {self.nodeid} fetches packet {p.unique_packet_seq} for msg {p.seq} from {p.txNodeId} from bc_pipe: sensed: {p.sensedByN[self.nodeid]} collided: {p.collidedAtN[self.nodeid]} on air: {p.onAirToN[self.nodeid]}")
            if p.sensedByN[self.nodeid] and p.onAirToN[self.nodeid]:  # start of reception
                if p.collidedAtN[self.nodeid]:
                    # this packet collided, so we can sense it but not decode it.
                    # Mark it as no-longer on air and leave further processing to
                    # the 'end of transmission' branch
                    p.onAirToN[self.nodeid] = False
                    if not self.framesArriving and not self.isTransmitting:
                        self.frame_started(p)
                elif not self.isTransmitting:
                    logger.debug(f"{self.env.now:.3f} Node {self.nodeid} started receiving packet {p.unique_packet_seq} for msg {p.seq} from {p.txNodeId}")
                    p.onAirToN[self.nodeid] = False
                    self.isReceiving.append(True)
                    self.frame_started(p)
                else:  # if you were currently transmitting, you could not have sensed it
                    logger.debug(f"{self.env.now:.3f} Node {self.nodeid} was transmitting, so could not receive packet {p.unique_packet_seq} for msg {p.seq}")
                    p.sensedByN[self.nodeid] = False
                    p.onAirToN[self.nodeid] = False
            elif p.sensedByN[self.nodeid]:  # end of reception
                try:
                    self.isReceiving[self.isReceiving.index(True)] = False
                except Exception:
                    pass
                self.airUtilization += p.timeOnAir
                self.frame_ended(p)
                # begin receiving packet fine, but a collision begins before we finish receiving.
                if p.collidedAtN[self.nodeid]:
                    logger.debug(f"{self.env.now:.3f} Node {self.nodeid} could not decode packet {p.unique_packet_seq}.")
                    continue
                p.receivedAtN[self.nodeid] = True
                self.reachableDeliveries.received(p, self.nodeid)
                logger.debug(f"{self.env.now:.3f} Node {self.nodeid} received packet {p.unique_packet_seq} for msg {p.seq} with delay {round(self.env.now - p.genTime, 2)}") # TODO: better way to calculate delay for log
                self.delays.append(self.env.now - p.genTime)

                if p.origTxNodeId == self.nodeid:
                    self.stop_relay_retransmission(p.seq)
                self.extend_retransmission_timers(p.timeOnAir)

                # Update history of received packets
                seenBefore = p.seq in self.timesReceived
                self.was_seen_recently(p)

                if self.uses_next_hop(p):
                    if p.origTxNodeId != self.nodeid and p.destId != self.nodeid and p.hopLimit > 0:
                        self.my_stats.packetsHeard += 1
                    self.receive_next_hop(p, seenBefore)
                    continue

                if self.conf.CANCEL_DUPES_IN_QUEUE and self.perhaps_cancel_dupe(p):
                    for queued in self.txQueue:
                        if queued.seq == p.seq:
                            queued.cancelled = True

                # check if implicit ACK for own generated message
                if p.origTxNodeId == self.nodeid:
                    if p.isAck:
                        logger.debug(f"Node {self.nodeid} received real ACK on generated message.")
                    else:
                        logger.debug(f"Node {self.nodeid} received implicit ACK on message sent.")
                    p.ackReceived = True
                    continue

                ackReceived = False
                realAckReceived = False
                for sentPacket in self.packets:
                    # check if ACK for message you currently have in queue
                    if sentPacket.txNodeId == self.nodeid and sentPacket.seq == p.seq:
                        logger.debug(f"{self.env.now:.3f} Node {self.nodeid} received implicit ACK for message in queue.")
                        ackReceived = True
                        sentPacket.ackReceived = True
                    # check if real ACK for message sent
                    if sentPacket.origTxNodeId == self.nodeid and p.isAck and sentPacket.seq == p.requestId:
                        logger.debug(f"{self.env.now:.3f} Node {self.nodeid} received real ACK.")
                        realAckReceived = True
                        sentPacket.ackReceived = True

                # send real ACK if you are the destination and you did not yet send the ACK
                if p.wantAck and p.destId == self.nodeid and not any(pA.requestId == p.seq for pA in self.packets):
                    logger.debug(f"{self.env.now:.3f} Node {self.nodeid} sends a flooding ACK.")
                    messageSeq = self.messageSeq.get()
                    self.messages.append(MeshMessage(self.nodeid, p.origTxNodeId, self.env.now, messageSeq))
                    pAck = MeshPacket(self.conf, self.nodes, self.nodeid, p.origTxNodeId, self.nodeid, self.conf.ACKLENGTH, messageSeq, self.env.now, False, True, p.seq, self.env.now, self.connectivity_map, self.baseline_pathloss_matrix)
                    self.packets.append(pAck)
                    self.schedule_transmission(pAck)
                # Rebroadcasting Logic for received message. This is a broadcast or a DM not meant for us.
                elif not p.destId == self.nodeid and not ackReceived and not realAckReceived and p.hopLimit > 0:
                    self.my_stats.packetsHeard += 1 # packets which could potentially be rebroadcast
                    # FloodingRouter: rebroadcast received packet
                    if self.conf.SELECTED_ROUTER_TYPE == self.conf.ROUTER_TYPE.MESHTASTIC:
                        if not self.is_client_mute:
                            logger.debug(f"{self.env.now:.3f} Node {self.nodeid} schedules rebroadcast for received packet {p.unique_packet_seq} for msg {p.seq}")
                            self.my_stats.packetsRebroadcast += 1
                            pNew = MeshPacket(self.conf, self.nodes, p.origTxNodeId, p.destId, self.nodeid, p.packetLen, p.seq, p.genTime, p.wantAck, p.isAck, p.requestId, self.env.now, self.connectivity_map, self.baseline_pathloss_matrix)
                            pNew.hopLimit = p.hopLimit - 1
                            self.packets.append(pNew)
                            self.schedule_transmission(pNew)
                else:
                    self.droppedByDelay += 1

    def receive_next_hop(self, p, seenBefore):
        """Handle a received direct message or ACK with next-hop routing, following the firmware's NextHopRouter
        (shouldFilterReceived, sniffReceived and perhapsRebroadcast) and ReliableRouter.
        """
        nh = self.nh
        # a copy without next hop, after copies that asked someone else to relay (not us), when we did not relay it ourselves:
        # the relayer fell back to flooding
        wasFallback = (seenBefore and p.nextHop is None and p.seq not in nh.floodSeen and p.seq not in nh.ourTxHopLimit
                       and nh.firstNextHop.get(p.seq) not in (None, self.nodeid))
        previousHopLimit = nh.receivedHopLimit.get(p.seq)
        upstreamRetry = previousHopLimit is not None and p.hopLimit >= previousHopLimit
        if not seenBefore:
            nh.firstNextHop[p.seq] = p.nextHop
            nh.receivedHopLimit[p.seq] = p.hopLimit
        if p.nextHop is None:
            nh.floodSeen.add(p.seq)
        nh.note_reception(self.nodeid, p)

        if p.origTxNodeId == self.nodeid:  # someone relayed what we sent: implicit ACK
            p.ackReceived = True
            self.stop_relay_retransmission(p.seq)
            return

        if seenBefore:
            if p.destId == self.nodeid and p.wantAck and not p.isAck:
                self.send_ack_next_hop(p)
            elif wasFallback or upstreamRetry or (p.nextHop == self.nodeid and p.seq not in nh.ourTxHopLimit):
                if not nh.is_queued(p.seq):
                    self.relay_next_hop(p)
            else:
                self.stop_relay_retransmission(p.seq)
                if p.nextHop != self.nodeid and not (self.is_router or self.is_repeater):
                    nh.cancel_queued(p.seq)
            return

        if p.isAck:
            self.learn_next_hop(p)
            nh.cancel_queued(p.requestId)
            self.stop_relay_retransmission(p.requestId)
            if p.destId == self.nodeid:
                for sentPacket in self.packets:
                    if sentPacket.origTxNodeId == self.nodeid and sentPacket.seq == p.requestId:
                        logger.debug(f"{self.env.now:.3f} Node {self.nodeid} received real ACK.")
                        sentPacket.ackReceived = True
                if p.nextHop == self.nodeid and p.hopLimit > 0:
                    self.send_zero_hop_ack(p)  # the relayer retransmits unless it knows that we received it
                return
        elif p.destId == self.nodeid:
            if p.wantAck:
                self.send_ack_next_hop(p)
            elif p.nextHop == self.nodeid and p.hopLimit > 0:
                self.send_zero_hop_ack(p)
            return
        self.relay_next_hop(p)

    def relay_next_hop(self, p):
        """Relay a packet if we are its next hop, or it has no next hop. Returns whether it was relayed."""
        if p.destId == self.nodeid or p.hopLimit <= 0 or self.is_client_mute:
            return False
        if p.nextHop is not None and p.nextHop != self.nodeid:
            return False
        logger.debug(f"{self.env.now:.3f} Node {self.nodeid} relays received packet {p.seq} (next hop {p.nextHop})")
        pNew = MeshPacket(self.conf, self.nodes, p.origTxNodeId, p.destId, self.nodeid, p.packetLen, p.seq, p.genTime, p.wantAck, p.isAck, p.requestId, self.env.now, self.connectivity_map, self.baseline_pathloss_matrix)
        pNew.hopLimit = p.hopLimit - 1
        self.nh.receivedHopLimit[p.seq] = p.hopLimit
        self.my_stats.packetsRebroadcast += 1
        if p.nextHop is not None:  # we choose the next hop from our own knowledge; a flooded packet stays flooded
            pNew.nextHop = self.nh.table.get(p.destId)
            pNew.relayRetx = pNew.nextHop is not None and (pNew.hopLimit > 0 or pNew.wantAck)
        self.packets.append(pNew)
        self.schedule_transmission(pNew, is_retry=p.seq in self.nh.retransmissions)
        return True

    def send_ack_next_hop(self, p):
        last = self.nh.ackQueued.get(p.seq)
        if last is not None and not last.transmitted and not last.cancelled:  # an ACK is still waiting to be sent
            return
        logger.debug(f"{self.env.now:.3f} Node {self.nodeid} sends an ACK for {p.seq}.")
        messageSeq = self.messageSeq.get()
        self.messages.append(MeshMessage(self.nodeid, p.origTxNodeId, self.env.now, messageSeq))
        pAck = MeshPacket(self.conf, self.nodes, self.nodeid, p.origTxNodeId, self.nodeid, self.conf.ACKLENGTH, messageSeq, self.env.now, False, True, p.seq, self.env.now, self.connectivity_map, self.baseline_pathloss_matrix)
        pAck.nextHop = self.nh.table.get(p.origTxNodeId)
        pAck.relayRetx = pAck.nextHop is not None and pAck.hopLimit > 0
        self.nh.ackQueued[p.seq] = pAck
        self.packets.append(pAck)
        self.schedule_transmission(pAck)

    def send_zero_hop_ack(self, p):
        """ACK a packet that was relayed to us as the next hop, with hop limit 0, so that the relayer stops retransmitting."""
        messageSeq = self.messageSeq.get()
        self.messages.append(MeshMessage(self.nodeid, p.origTxNodeId, self.env.now, messageSeq))
        pAck = MeshPacket(self.conf, self.nodes, self.nodeid, p.origTxNodeId, self.nodeid, self.conf.ACKLENGTH, messageSeq, self.env.now, False, True, p.seq, self.env.now, self.connectivity_map, self.baseline_pathloss_matrix)
        pAck.hopLimit = 0
        pAck.nextHop = self.nh.table.get(p.origTxNodeId)
        self.packets.append(pAck)
        self.schedule_transmission(pAck)

    def learn_next_hop(self, ack):
        """Set the next hop towards the sender of an ACK to its relayer, if that node also relayed the message we are
        acknowledged for (a node that heard us), or if we were the only relayer and the ACK came directly from the sender.
        This ensures that a next hop is only set when there is a two-way connection.
        """
        relayedBy = self.nh.relayedBy.get(ack.requestId, [])
        relayer = ack.txNodeId
        directFromSender = ack.txNodeId == ack.origTxNodeId
        if (self.nodeid in relayedBy and relayer in relayedBy) or (directFromSender and relayedBy == [self.nodeid]):
            if self.nh.table.get(ack.origTxNodeId) != relayer:
                logger.debug(f"{self.env.now:.3f} Node {self.nodeid} sets next hop of {ack.origTxNodeId} to {relayer}")
                self.nh.table[ack.origTxNodeId] = relayer

    def stop_relay_retransmission(self, seq):
        record = self.nh.retransmissions.pop(seq, None)
        if record is not None:
            record.stopped = True
            if record.retries_sent:
                for packet in self.packets:
                    if packet.txNodeId == self.nodeid and packet.seq == seq and not packet.transmitted:
                        packet.cancelled = True
            if record.changed is not None and not record.changed.triggered:
                record.changed.succeed()

    def extend_retransmission_timers(self, duration, exclude_seq=None):
        for seq, record in self.nh.retransmissions.items():
            if seq != exclude_seq:
                record.deadline += duration
                if not record.changed.triggered:
                    record.changed.succeed()

    def start_retransmission(self, packet, attempts, origin):
        self.stop_relay_retransmission(packet.seq)
        record = RetransmissionRecord(origin)
        record.retries_left = attempts - 1
        record.deadline = self.env.now + get_retransmission_msec(self, packet)
        record.changed = self.env.event()
        self.nh.retransmissions[packet.seq] = record
        record.process = self.env.process(self.retransmit(packet, record))
        self.track_process(record.process)

    def retransmit(self, packet, record):
        while not record.stopped:
            if self.env.now < record.deadline:
                if record.changed.triggered:
                    record.changed = self.env.event()
                yield self.env.timeout(record.deadline - self.env.now) | record.changed
                continue
            if record.retries_left == 0:
                del self.nh.retransmissions[packet.seq]
                return

            pNew = MeshPacket(self.conf, self.nodes, packet.origTxNodeId, packet.destId, self.nodeid, packet.packetLen, packet.seq, packet.genTime, packet.wantAck, packet.isAck, packet.requestId, self.env.now, self.connectivity_map, self.baseline_pathloss_matrix)
            pNew.hopLimit = packet.hopLimit
            if self.uses_next_hop(pNew):
                if record.retries_left == 1:
                    self.nh.table.pop(packet.destId, None)
                else:
                    pNew.nextHop = self.nh.table.get(packet.destId)
            record.retries_left -= 1
            record.retries_sent += 1
            self.packets.append(pNew)
            self.schedule_transmission(pNew, is_retry=True)
            record.deadline = self.env.now + get_retransmission_msec(self, packet)

    def get_stats(self) -> MeshNodeStats:
        """Get internally-tracked statistics/data. Only valid after the sim ends.
        """
        return self.my_stats

def default_generate_node_list(conf: Config) -> [NodeConfig]:
    """Default function for randomly choosing node configurations for a simulation
    run, based on the provided config and desired number of nodes specified in
    the config.
    """
    # need to identically match RNG usage right now to pass the discrete sim
    # test. If we want to change the reference test, do that in a smaller change.

    node_configs = []

    # replicate default 'no prior config' setup:
    for i in range(conf.NR_NODES):
        # no specified node config, randomly generate one
        # get node's position
        x, y = find_random_position(conf, node_configs)
        z = conf.HM
        position = Point(x, y, z)

        # role
        isRouter = conf.router
        isRepeater = False
        isClientMute = False

        # other default values
        hopLimit = conf.hopLimit
        antennaGain = conf.GL

        # map misc. booleans into single role
        if isRouter:
            role = MESHTASTIC_ROLE.ROUTER
        else:
            role = MESHTASTIC_ROLE.CLIENT

        # make NodeConfig object to pass to MeshNode constructor
        node_configs.append(NodeConfig(i, position, conf.PERIOD, conf.PTX, conf.FREQ, role))

    return node_configs
