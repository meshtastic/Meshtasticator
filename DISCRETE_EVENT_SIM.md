# Discrete-event simulator
The discrete-event simulator mimics the radio section of the device software. It is currently based on Meshtastic 2.1.

## Usage
Please `git clone` or download this repository, navigate to the Meshtasticator folder (optionally create a virtual environment) and install the necessary requirements using:
```pip install -r requirements.txt```.

To start one simulation with the default configurations, run:

```python3 loraMesh.py [nr_nodes]```

If no argument is given, you first have to place the nodes on a plot. After you place a node, you can change its [role](https://meshtastic.org/docs/settings/config/device#role), hopLimit, height (elevation) and antenna gain. These settings will automatically save when you place a new node or when you start the simulation.

![](/img/configNode.png)

If the number of nodes is given, it will randomly place nodes in the area. It makes sure that each node can reach at least one other node. Furthermore, all nodes are placed at a configurable minimum distance (MINDIST) from each other.

For non-interactive smoke tests or CI runs, pass `--no-gui` together with either a node count or `--from-file`. This skips the Tk/Matplotlib placement graph and the final schedule plot while keeping the simulation logic unchanged:

```python3 loraMesh.py 10 --no-gui```

Short deterministic smoke runs can also override the configured duration and message period from the command line:

```python3 loraMesh.py 2 --no-gui --simtime-seconds 5 --period-seconds 0.5```

If you placed the nodes yourself, after a simulation the number of nodes, their coordinates and configuration are automatically saved and you can rerun the scenario with:

 ```python3 loraMesh.py --from-file```

If you want to change any of the configurations, adapt the file *out/nodeConfig.yaml* before running it with the above command.

For running multiple repetitions of simulations for a set of parameters, e.g. the number of nodes, run:

```python3 batchSim.py```

After the simulations are done, it plots relevant metrics obtained from the simulations. It saves these metrics in */out/report/* to analyze them later on. See *plotExample.py* for an example Python script to plot the results.

To simulate different parameters, you will have to change the *batchSim.py* script yourself.

## Custom configurations
Here we list some of the configurations, which you can change to model your scenario in */lib/config.py*. These apply to all nodes, except those that you configure per node when using the plot.
### Modem
The LoRa modem ([see Meshtastic radio settings](https://meshtastic.org/docs/overview/radio-settings#predefined-channels)) that is used, as defined below:
|Modem  | Name | Bandwidth (kHz) | Coding rate | Spreading Factor | Data rate (kbps)
|--|--|--|--|--|--|
| 0 |Short Fast|250|4/8|7|6.8
| 1 |Short Slow|250|4/8|8|3.9
| 2 |Mid Fast|250|4/8|9|2.2
| 3 |Mid Slow|250|4/8|10|1.2
| 4 |Long Fast|250|4/8|11|0.67
| 5 |Long Moderate|125|4/8|11|0.335
| 6 |Long Slow|125|4/8|12|0.18
| 7 |Very Long Slow|62.5|4/8|12|0.09

### Period
Mean period (in ms) with which the nodes generate a new message following an exponential distribution. E.g. if you set it to 300s, each node will generate a message on average once every five minutes.

### Simulation time and grace period
`SIMTIME` is the traffic-generation cutoff, in milliseconds. After it, the simulation continues until queued transmissions, in-flight packets, reliable retries, ACKs and resulting rebroadcasts have finished. No new periodic or movement-generated messages are started during this grace period. It has no fixed limit and can take a long time under heavy load. Results include `simulationDuration` and `graceDuration` in milliseconds; transmit-air utilization uses the full elapsed simulation duration.

### Reachable delivery reliability
`reachableDeliveryRate` is the number of unique message–recipient deliveries divided by the number theoretically possible at message creation. For each original message, the simulator snapshots baseline LoRa links using the path-loss model, gains, transmit power and sensitivity, then finds recipients reachable in at most `hopLimit + 1` transmissions.

### Packet length
Payload size of each generated message in bytes. For a position packet, it will be around 40 bytes.

### Model
This feature is referred to the path loss model, i.e. what the simulator uses to calculate how well a signal will propagate. Note that this is only a rough estimation of the physical environment and will not be 100% accurate, as it depends on a lot of factors. The implemented pathloss models are:
* ```0``` set the log-distance model
* ```1``` set the Okumura-Hata for small and medium-size cities model
* ```2``` set the Okumura-Hata for metropolitan areas
* ```3``` set the Okumura-Hata for suburban environments
* ```4``` set the Okumura-Hata for rural areas
* ```5``` set the 3GPP for suburban macro-cell
* ```6``` set the 3GPP for metropolitan macro-cell

### Broadcasts or direct messages (DMs)
`BROADCAST_PERCENTAGE` in `lib/config.py` sets the probability that a periodically generated message is a broadcast. It defaults to 100; set it to 0 for only DMs, or 10 for 10% broadcasts and 90% DMs on average. A DM's destination is chosen randomly from the other nodes. Movement-triggered position messages remain broadcasts. Override the setting with `--broadcast-percentage` when running `loraMesh.py`, or with `BROADCAST_PERCENTAGE` in `batchSim.py`. Values must be between 0 and 100.

### Router type and next-hop routing
`SELECTED_ROUTER_TYPE` defaults to `MESHTASTIC`, which models Meshtastic 2.6+ behavior: broadcasts use managed flooding, while DMs and their ACKs use next-hop routing. A DM without a known next hop falls back to flooding.

The router follows the firmware's NextHopRouter and ReliableRouter for DMs:
* Every node has a next hop per destination. A node sends a DM, or relays one, with the next hop it has for the destination. Only the node that is asked to relay does so; nodes that are not the next hop do not. A packet without a next hop (no route known, or after a fallback) is flooded.
* A relaying node retransmits a packet once if it does not hear the next hop relay it (or an ACK for it) within the retransmission time. This retransmission resets the next hop of the destination and is flooded, so that the packet can find another route. An original reliable sender makes up to three total attempts, including the initial transmission, and floods the last retry for a DM. Timers start when the packet is queued and are extended by successfully received packets and other locally originated sends.
* ACKs are routed back the same way and may be relayed or retried. When an ACK without `wantAck` reaches its designated next hop with hops left, the receiver sends a 0-hop ACK for it to stop the sender's pending retry.
* Next hops are learned from ACKs. A node remembers (like the firmware's PacketHistory) itself and the nodes it heard relay its own transmission of a message. When an ACK arrives via a node that is in that list, or directly from the destination when the node was the only relayer, that node becomes the next hop of the sender of the ACK. This ensures a two-way connection.
* By default (`NEXT_HOP_PRESEEDED = True`) the next hops to all reachable nodes are set before the simulation starts. For every destination an idealized, collision-free managed flood is simulated, with the firmware's SNR-weighted contention windows and the hop limit, over bidirectional links; the next hop of a node is the node it first heard the flood from. The routes are therefore not necessarily the shortest. A node that the flood left without a valid route gets the shortest route, so every node within `hopLimit + 1` transmissions of the destination has a next hop. Set `NEXT_HOP_PRESEEDED = False` to start without next hops, which are then only learned from ACKs. Routes can become outdated when nodes move, or after collisions; the retransmission falls back to flooding and the ACK sets the next hop again.

Simplifications with respect to the firmware: fallback detection uses the first next hop, whether the node has transmitted, and whether a flood was seen, but does not check the firmware's recorded relayers.

### Transmit backoff
`TX_BACKOFF` in `lib/config.py` sets what a received frame does to a transmit delay that is still running:
* `UNINTERRUPTED` (default): nothing. The channel is only checked when the delay ends.
* `REDRAW`: a new delay is drawn, as in the firmware.
* `RESUME`: a relay pauses its delay during the frame and then waits out the rest. With less than one slot left it draws a new delay, and so do a node's own packets.

`CANCEL_DUPES_IN_QUEUE = True` drops a queued relay as soon as enough duplicates are heard, as in the firmware. By default it stays in the Tx queue until its turn comes.

`backoffCompare.py` runs these modes on the same node layouts and writes the metrics to a CSV file; see `python3 backoffCompare.py --help`.

## Explanation
A discrete-event simulator jumps from event to event over time, where an event is a change in the state of the system. It is therefore well-suited for simulating communication networks.

For every node in the simulation, an instance is created that mimics the [Meshtastic logic](https://meshtastic.org/docs/overview/mesh-algo). Each node runs three processes in parallel: *generateMessage*, *transmit* and *receive*. The first creates an event by constructing a new message with unique sequence number at a random time, taken from an exponential distribution. For now, each generated message is of the same payload size. The second and third processes model the actual transmitting and receiving behavior, respectively.

The model of the LoRa physical (PHY) layer is in */lib/phy.py*. Depending on the modem used, it is calculated what the airtime of a packet is. The PHY layer uses a configurable pathloss model to estimate whether nodes at a specific distance can sense each other's packets. Furthermore, it determines whether two packets collide, which depends on the frequency, spreading factor, received time and received power of the two packets.

The routing behavior is implemented in each of the processes of the node. Inside *generateMessage*, reliable retransmissions are handled if no implicit acknowledgement is received. A MeshPacket (defined in */lib/packet.py*) is created to transfer the message. Note that there may be multiple packets created containing the same message, due to retransmissions and rebroadcasting. In *receive*, it is decided what to do on reception of a packet. A packet is flooded if its hoplimit is not zero and no rebroadcast of this packet was heard before. In *transmit*, delays of the Medium Access Control (MAC) layer are called from */lib/mac.py*. The MAC uses a listen-before-talk mechanism, including introducing (random or SNR-based) delays before transmitting a packet. When a packet is ready to be transferred over the air, it is first checked whether in the meantime still no acknowledgement was received, otherwise the transmission is canceled.

The actual communication between processes of different nodes is handled by a BroadcastPipe of [Simpy](https://simpy.readthedocs.io/en/latest/examples/process_communication.html). This ensures that a transmitted packet by one node creates events (one at the start of a packet and one at the end) at the receiving nodes.
