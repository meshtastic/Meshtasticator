#!/usr/bin/env python3
import collections
import time
import matplotlib

try:
    matplotlib.use("TkAgg")
except ImportError:
    print('Tkinter is needed. Install python3-tk with your package manager.')
    exit(1)

import simpy
import numpy as np
import random
import matplotlib.pyplot as plt

from lib.config import Config
from lib.common import find_random_position, setup_asymmetric_links
from lib.discrete_event import BroadcastPipe, sim_report
from lib.batch_results import paired_differences, summarize_differences
from lib.discrete_event_sim import DiscreteEventSim
from lib.gui import Graph, run_graph_updates
from lib.node import NodeConfig
from lib.point import Point

# TODO - There should really be two separate concepts here, a STATE and a CONFIG
# today, the config also maintains state
conf = Config()
VERBOSE = False
SHOW_GRAPH = False
SAVE = True


#############################
####### BATCH PARAMS ########
#############################

# Add your router types here
# This leaves room for new experimentation of different routing algorithms
routerTypes = [conf.ROUTER_TYPE.MESHTASTIC]

# Percentage of generated messages that are broadcasts; the remainder are DMs.
BROADCAST_PERCENTAGE = conf.BROADCAST_PERCENTAGE

# How many times should each combination run
repetitions = 3

# How many nodes should be simulated in each test
numberOfNodes = [3, 5, 10, 15, 30]

# Baseline must be included among routerTypes.
baselineRt = conf.ROUTER_TYPE.MESHTASTIC
if baselineRt not in routerTypes:
    raise ValueError("The baseline router must be included in routerTypes")

# Paired comparisons against the baseline.
pairedComparisons = [(rt, baselineRt) for rt in routerTypes if rt != baselineRt]


###########################################################
# Progress-logging process
###########################################################
def simulation_progress(env, currentRep, repetitions, endTime):
    """
    Keep track of the ratio of real time per sim-second over
    a fixed sliding window, so if the simulation slows down near the end,
    the time-left estimate adapts quickly.
    """
    startWallTime = time.time()
    lastWallTime = startWallTime
    lastEnvTime = env.now

    # We'll store the last N ratio measurements
    N = 10
    ratios = collections.deque(maxlen=N)

    while True:
        fraction = env.now / endTime
        fraction = min(fraction, 1.0)

        # Current real time
        currentWallTime = time.time()
        realTimeDelta = currentWallTime - lastWallTime
        simTimeDelta = env.now - lastEnvTime

        # Compute new ratio if sim actually advanced
        if simTimeDelta > 0:
            instant_ratio = realTimeDelta / simTimeDelta
            ratios.append(instant_ratio)

        # If we have at least one ratio, compute a 'recent average'
        if len(ratios) > 0:
            avgRatio = sum(ratios) / len(ratios)
        else:
            avgRatio = 0.0

        # time_left_est = avg_ratio * (endTime - env.now)
        simTimeRemaining = endTime - env.now
        timeLeftEst = simTimeRemaining * avgRatio

        # Format mm:ss
        minutes = int(timeLeftEst // 60)
        seconds = int(timeLeftEst % 60)

        if fraction < 1.0:
            print(
                f"\rSimulation {currentRep+1}/{repetitions} progress: "
                f"{fraction*100:.1f}% | ~{minutes}m{seconds}s left...",
                end="", flush=True
            )
        else:
            print(
                f"\rSimulation {currentRep+1}/{repetitions}: draining pending traffic "
                f"({(env.now - endTime)/1000:.0f} simulated seconds)...",
                end="", flush=True
            )

        # Update references
        lastWallTime = currentWallTime
        lastEnvTime = env.now

        yield env.timeout(10 * conf.ONE_SECOND_INTERVAL)


# We will collect the metrics in dictionaries keyed by router type.
# For example: collisions_dict[ routerType ] = [list of mean collisions, one per nrNodes]
collisions_dict = {}
collisionStds_dict = {}
txQueueDropRates_dict = {}
txQueueDropStds_dict = {}
meanDelays_dict = {}
delayStds_dict = {}
meanTxAirUtils_dict = {}
txAirUtilsStds_dict = {}
reliability_dict = {}
reliabilityStds_dict = {}
duplicateRates_dict = {}
duplicateRateStds_dict = {}

# If you have link asymmetry metrics
noLinkRate_dict = {}

# Initialize dictionaries for each router type
for rt in routerTypes:
    collisions_dict[rt] = []
    collisionStds_dict[rt] = []
    txQueueDropRates_dict[rt] = []
    txQueueDropStds_dict[rt] = []
    meanDelays_dict[rt] = []
    delayStds_dict[rt] = []
    meanTxAirUtils_dict[rt] = []
    txAirUtilsStds_dict[rt] = []
    reliability_dict[rt] = []
    reliabilityStds_dict[rt] = []
    duplicateRates_dict[rt] = []
    duplicateRateStds_dict[rt] = []

    noLinkRate_dict[rt] = []


##############################################################################
# Pre generate node positions so we have apples to apples between router types
##############################################################################
class TempNode:
    """A lightweight node-like object with position attribute."""
    def __init__(self, conf, x, y):
        self.position = Point(x, y, conf.HM)


positions_cache = {}  # (nrNodes, rep) -> list of (x, y)
paired_results = {}  # (routerType, nrNodes) -> per-repetition metrics


for nrNodes in numberOfNodes:
    for rep in range(repetitions):
        random.seed(rep)
        found = False
        temp_nodes = []

        # We attempt to place 'nrNodes' one by one using find_random_position,
        # but pass in a list of TempNode objects so it can use the position
        while not found:
            temp_nodes = []
            for _ in range(nrNodes):
                xnew, ynew = find_random_position(conf, temp_nodes)
                if xnew is None:
                    # means we failed to place a node
                    break
                # Wrap coordinates in a TempNode
                temp_nodes.append(TempNode(conf, xnew, ynew))

            if len(temp_nodes) == nrNodes:
                found = True
            else:
                pass

        # Convert the final TempNodes to (x, y) tuples
        coords = [(tn.position.x, tn.position.y) for tn in temp_nodes]
        positions_cache[(nrNodes, rep)] = coords

###########################################################
# Main simulation loops
###########################################################

# Outer loop for each router type
for routerType in routerTypes:
    routerTypeLabel = str(routerType)

    # Prepare arrays for the final plot data, one per metric
    collisions = []
    collisionsStds = []
    txQueueDropRates = []
    txQueueDropStds = []
    meanDelays = []
    delayStds = []
    meanTxAirUtils = []
    txAirUtilsStds = []
    reliability = []
    reliabilityStds = []
    duplicateRates = []
    duplicateRateStds = []
    noLinkRateAll = []

    # Inner loop for each nrNodes
    for p, nrNodes in enumerate(numberOfNodes):

        nodeReach = [0 for _ in range(repetitions)]
        reachableDelivery = [0 for _ in range(repetitions)]
        reachableEligible = [0 for _ in range(repetitions)]
        reachableDelivered = [0 for _ in range(repetitions)]
        nodeUsefulness = [0 for _ in range(repetitions)]
        duplicateRate = [0 for _ in range(repetitions)]
        collisionRate = [0 for _ in range(repetitions)]
        txQueueDropRate = [0 for _ in range(repetitions)]
        graceDuration = [0 for _ in range(repetitions)]
        meanDelay = [0 for _ in range(repetitions)]
        meanTxAirUtilization = [0 for _ in range(repetitions)]
        noLinkRate = [0 for _ in range(repetitions)]
        nrCollisions = [0 for _ in range(repetitions)]
        nrSensed = [0 for _ in range(repetitions)]
        nrReceived = [0 for _ in range(repetitions)]
        nrUseful = [0 for _ in range(repetitions)]
        messageSeq = [0 for _ in range(repetitions)]

        print(f"\n[Router: {routerTypeLabel}] Start of {p+1} out of {len(numberOfNodes)} - {nrNodes} nodes")

        for rep in range(repetitions):
            # For the highest degree of separation between runs, config
            # should be instantiated every repetition for this router type and node number
            routerTypeConf = Config()
            routerTypeConf.SELECTED_ROUTER_TYPE = routerType
            routerTypeConf.NR_NODES = nrNodes
            routerTypeConf.BROADCAST_PERCENTAGE = BROADCAST_PERCENTAGE
            routerTypeConf.update_router_dependencies()

            effectiveSeed = rep
            routerTypeConf.SEED = effectiveSeed
            random.seed(effectiveSeed)

            # Retrieve the pre-generated positions for this (nrNodes, rep)
            coords = positions_cache[(nrNodes, rep)]

            node_configs = []

            for nodeId in range(routerTypeConf.NR_NODES):
                x, y = coords[nodeId]

                # We create a NodeConfig object so that MeshNode will use that
                nodeConfig = NodeConfig(
                    node_id=nodeId, 
                    position=Point(x, y, routerTypeConf.HM), 
                    period=routerTypeConf.PERIOD, 
                    tx_power=routerTypeConf.PTX, 
                    freq=routerTypeConf.FREQ, 
                    antenna_gain=routerTypeConf.GL, 
                    hop_limit=routerTypeConf.hopLimit
                    )
                node_configs.append(nodeConfig)

            if SHOW_GRAPH:
                graph = Graph(routerTypeConf)
                sim = DiscreteEventSim(routerTypeConf, node_configs, graph)
            else:
                sim = DiscreteEventSim(routerTypeConf, node_configs)

            # Start the progress-logging process
            env = sim.get_env()
            env.process(simulation_progress(env, rep, repetitions, routerTypeConf.SIMTIME))

            # Start simulation
            sim.run_simulation()

            results = sim.get_results()

            packets = results["packets"]
            messageSeq[rep] = results["messageSeq"]
            delays = results["delays"]
            totalPairs = results["totalPairs"]
            noLinks = results["noLinks"]
            nodes = results["nodes"]

            # collect second-order results from finalized results
            nrCollisions[rep] = results['nrCollisions']
            nrSensed[rep] = results['nrSensed']
            nrReceived[rep] = results['nrReceived']
            nrUseful[rep] = results['nrUseful']

            # actually percentages, not rates
            collisionRate[rep] = results['collisionRate'] * 100
            txQueueDropRate[rep] = results['txQueueDropRate'] * 100
            nodeReach[rep] = results['nodeReach'] * 100
            reachableDelivery[rep] = results['reachableDeliveryRate'] * 100
            reachableEligible[rep] = results['reachableDeliveryEligible']
            reachableDelivered[rep] = results['reachableDeliveryCount']
            nodeUsefulness[rep] = results['usefulness'] * 100
            duplicateRate[rep] = results['duplicateRate'] * 100

            graceDuration[rep] = results['graceDuration']
            meanDelay[rep] = results['meanDelay']
            meanTxAirUtilization[rep] = results['txAirUtilizationRate']

            if routerTypeConf.MODEL_ASYMMETRIC_LINKS:
                # actually percentages, not rates
                noLinkRate[rep] = round(results['noLinkRate'] * 100, 2)

        # After finishing all repetitions for this nrNodes, compute means/stdevs
        collisions.append(np.nanmean(collisionRate))
        collisionsStds.append(np.nanstd(collisionRate))
        txQueueDropRates.append(np.nanmean(txQueueDropRate) if np.isfinite(txQueueDropRate).any() else np.nan)
        txQueueDropStds.append(np.nanstd(txQueueDropRate) if np.isfinite(txQueueDropRate).any() else np.nan)
        reliability.append(np.nanmean(reachableDelivery) if np.isfinite(reachableDelivery).any() else np.nan)
        reliabilityStds.append(np.nanstd(reachableDelivery) if np.isfinite(reachableDelivery).any() else np.nan)
        duplicateRates.append(np.nanmean(duplicateRate) if np.isfinite(duplicateRate).any() else np.nan)
        duplicateRateStds.append(np.nanstd(duplicateRate) if np.isfinite(duplicateRate).any() else np.nan)
        meanDelays.append(np.nanmean(meanDelay))
        delayStds.append(np.nanstd(meanDelay))
        meanTxAirUtils.append(np.nanmean(meanTxAirUtilization))
        txAirUtilsStds.append(np.nanstd(meanTxAirUtilization))
        noLinkRateAll.append(np.nanmean(noLinkRate))
        paired_results[(routerType, nrNodes)] = {
            "CollisionRate": collisionRate,
            "TxQueueDropRate": txQueueDropRate,
            "Reachability": nodeReach,
            "ReachableDeliveryRate": reachableDelivery,
            "DuplicateRate": duplicateRate,
            "meanDelay": meanDelay,
            "meanTxAirUtil": meanTxAirUtilization,
            "graceDuration": graceDuration,
        }

        # Saving to file if needed
        if SAVE:
            print('Saving to file...')
            data = {
                "CollisionRate": collisionRate,
                "TxQueueDropRate": txQueueDropRate,
                "Reachability": nodeReach,
                "ReachableDeliveryRate": reachableDelivery,
                "reachableDeliveryEligible": reachableEligible,
                "reachableDeliveryCount": reachableDelivered,
                "Usefulness": nodeUsefulness,
                "DuplicateRate": duplicateRate,
                "graceDuration": graceDuration,
                "meanDelay": meanDelay,
                "meanTxAirUtil": meanTxAirUtilization,
                "nrCollisions": nrCollisions,
                "nrSensed": nrSensed,
                "nrReceived": nrReceived,
                "usefulPackets": nrUseful,
                "MODEM": routerTypeConf.MODEM_PRESET,
                "MODEL": routerTypeConf.MODEL,
                "NR_NODES": routerTypeConf.NR_NODES,
                "INTERFERENCE_LEVEL": routerTypeConf.INTERFERENCE_LEVEL,
                "COLLISION_DUE_TO_INTERFERENCE": routerTypeConf.COLLISION_DUE_TO_INTERFERENCE,
                "XSIZE": routerTypeConf.XSIZE,
                "YSIZE": routerTypeConf.YSIZE,
                "MINDIST": routerTypeConf.MINDIST,
                "SIMTIME": routerTypeConf.SIMTIME,
                "PERIOD": routerTypeConf.PERIOD,
                "BROADCAST_PERCENTAGE": routerTypeConf.BROADCAST_PERCENTAGE,
                "PACKETLENGTH": routerTypeConf.PACKETLENGTH,
                "nrMessages": messageSeq,
                "repetition": list(range(repetitions)),
                "seed": list(range(repetitions)),
                "SELECTED_ROUTER_TYPE": routerTypeLabel
            }
            subdir = "hopLimit3"
            sim_report(routerTypeConf, data, subdir, nrNodes)

        # Print summary
        print('Collision rate average:', round(np.nanmean(collisionRate), 2))
        print('TX queue drop rate average (%):', round(txQueueDropRates[-1], 2))
        print('Grace period average (s):', round(np.nanmean(graceDuration) / 1000, 2))
        print('Reachability average:', round(np.nanmean(nodeReach), 2))
        print('Reachable delivery average (%):', round(reliability[-1], 2))
        print('Duplicate rate average (%):', round(duplicateRates[-1], 2))
        print('Delay average:', round(np.nanmean(meanDelay), 2))
        print('Tx air utilization average:', round(np.nanmean(meanTxAirUtilization), 2))
        if routerTypeConf.MODEL_ASYMMETRIC_LINKS:
            print('No Links:', round(np.nanmean(noLinkRate), 2))

    # After finishing all nrNodes for the *current* router type,
    # store these lists in the dictionary so we can plot after.
    collisions_dict[routerType] = collisions
    collisionStds_dict[routerType] = collisionsStds
    txQueueDropRates_dict[routerType] = txQueueDropRates
    txQueueDropStds_dict[routerType] = txQueueDropStds
    reliability_dict[routerType] = reliability
    reliabilityStds_dict[routerType] = reliabilityStds
    duplicateRates_dict[routerType] = duplicateRates
    duplicateRateStds_dict[routerType] = duplicateRateStds
    meanDelays_dict[routerType] = meanDelays
    delayStds_dict[routerType] = delayStds
    meanTxAirUtils_dict[routerType] = meanTxAirUtils
    txAirUtilsStds_dict[routerType] = txAirUtilsStds
    noLinkRate_dict[routerType] = noLinkRateAll


###########################################################
# Plotting
###########################################################
def router_type_label(rt):
    if rt == conf.ROUTER_TYPE.MESHTASTIC:
        return "Meshtastic"
    else:
        return str(rt)


###########################################################
# Choose a baseline router type for comparison
###########################################################
paired_metric_units = {
    "CollisionRate": "pp",
    "TxQueueDropRate": "pp",
    "Reachability": "pp",
    "ReachableDeliveryRate": "pp",
    "DuplicateRate": "pp",
    "meanDelay": "ms",
    "meanTxAirUtil": "fraction",
    "graceDuration": "ms",
}
paired_summaries = {}
for rt, base in pairedComparisons:
    for nrNodes in numberOfNodes:
        metrics = paired_results[(rt, nrNodes)]
        baseline = paired_results[(base, nrNodes)]
        data = {"repetition": list(range(repetitions)), "seed": list(range(repetitions))}
        print(f"\nPaired differences: {rt.name} - {base.name}, {nrNodes} nodes")
        for metric, unit in paired_metric_units.items():
            differences = paired_differences(metrics[metric], baseline[metric])
            mean, std, count = summarize_differences(differences)
            paired_summaries[(rt, base, nrNodes, metric)] = (mean, std, count)
            data[f"{metric}_difference"] = differences
            print(f"  {metric}: {mean:+.3f} {unit} (SD {std:.3f}, {count} valid pairs)")
        if SAVE:
            report_conf = Config()
            report_conf.SELECTED_ROUTER_TYPE = rt
            sim_report(report_conf, data, "hopLimit3", nrNodes, comparison_to=base)


###########################################################
# 1) Collision Rate (with annotations)
###########################################################
plt.figure()

# Plot all router types
for rt in routerTypes:
    plt.errorbar(
        numberOfNodes,
        collisions_dict[rt],
        collisionStds_dict[rt],
        fmt='-o', capsize=3, ecolor='red', elinewidth=0.5, capthick=0.5,
        label=router_type_label(rt)
    )

# Annotate the mean of the per-repetition differences, not a ratio of means.
for rt in routerTypes:
    if rt == baselineRt:
        # Skip annotating differences for the baseline itself
        continue

    for i, n in enumerate(numberOfNodes):
        mean, std, count = paired_summaries[(rt, baselineRt, n, "CollisionRate")]
        if count:
            plt.text(n, collisions_dict[rt][i] + 0.5, f'{mean:+.1f} pp', ha='center', fontsize=8)

plt.xlabel('#nodes')
plt.ylabel('Collision rate (%)')
plt.legend()
plt.title('Collision Rate')

###########################################################
# 2) Average Delay (with annotations)
###########################################################

plt.figure()

for rt in routerTypes:
    plt.errorbar(
        numberOfNodes,
        meanDelays_dict[rt],
        delayStds_dict[rt],
        fmt='-o', capsize=3, ecolor='red', elinewidth=0.5, capthick=0.5,
        label=router_type_label(rt)
    )

# Annotate differences (relative to baseline) at each data point
for rt in routerTypes:
    if rt == baselineRt:
        continue

    for i, n in enumerate(numberOfNodes):
        mean, std, count = paired_summaries[(rt, baselineRt, n, "meanDelay")]
        if count:
            plt.text(n, meanDelays_dict[rt][i] + 5, f'{mean:+.1f} ms', ha='center', fontsize=8)

plt.xlabel('#nodes')
plt.ylabel('Average delay (ms)')
plt.legend()
plt.title('Average Delay')

###########################################################
# 3) Average Tx air utilization (with annotations)
###########################################################

plt.figure()
for rt in routerTypes:
    plt.errorbar(
        numberOfNodes,
        meanTxAirUtils_dict[rt],
        txAirUtilsStds_dict[rt],
        fmt='-o', capsize=3, ecolor='red', elinewidth=0.5, capthick=0.5,
        label=router_type_label(rt)
    )

for rt in routerTypes:
    if rt == baselineRt:
        continue

    for i, n in enumerate(numberOfNodes):
        mean, std, count = paired_summaries[(rt, baselineRt, n, "meanTxAirUtil")]
        if count:
            plt.text(n, meanTxAirUtils_dict[rt][i], f'{mean * 100:+.1f} pp', ha='center', fontsize=8)

plt.xlabel('#nodes')
plt.ylabel('Average Tx air utilization (fraction)')
plt.legend()
plt.title('Tx Air Utilization')

###########################################################
# 4) TX queue drop rate (with annotations)
###########################################################

plt.figure()
for rt in routerTypes:
    plt.errorbar(
        numberOfNodes,
        txQueueDropRates_dict[rt],
        np.nan_to_num(txQueueDropStds_dict[rt], nan=0.0),
        fmt='-o', capsize=3, ecolor='red', elinewidth=0.5, capthick=0.5,
        label=router_type_label(rt)
    )

for rt in routerTypes:
    if rt == baselineRt:
        continue

    for i, n in enumerate(numberOfNodes):
        mean, std, count = paired_summaries[(rt, baselineRt, n, "TxQueueDropRate")]
        if count:
            plt.text(n, txQueueDropRates_dict[rt][i] + 0.5, f'{mean:+.1f} pp', ha='center', fontsize=8)

plt.xlabel('#nodes')
plt.ylabel('TX queue drop rate (%)')
plt.legend()
plt.title('TX Queue Drop Rate')

plt.figure()
for rt in routerTypes:
    plt.errorbar(
        numberOfNodes, reliability_dict[rt], reliabilityStds_dict[rt],
        fmt='-o', capsize=3, ecolor='red', elinewidth=0.5, capthick=0.5,
        label=router_type_label(rt)
    )
    if rt != baselineRt:
        for i, n in enumerate(numberOfNodes):
            mean, std, count = paired_summaries[(rt, baselineRt, n, "ReachableDeliveryRate")]
            if count:
                plt.text(n, reliability_dict[rt][i] + 0.5, f'{mean:+.1f} pp', ha='center', fontsize=8)
plt.xlabel('#nodes')
plt.ylabel('Reachable delivery rate (%)')
plt.legend()
plt.title('Delivery to Theoretically Reachable Recipients')

###########################################################
# 5) Duplicate rate (with annotations)
###########################################################

plt.figure()
for rt in routerTypes:
    plt.errorbar(
        numberOfNodes,
        duplicateRates_dict[rt],
        np.nan_to_num(duplicateRateStds_dict[rt], nan=0.0),
        fmt='-o', capsize=3, ecolor='red', elinewidth=0.5, capthick=0.5,
        label=router_type_label(rt)
    )

for rt in routerTypes:
    if rt == baselineRt:
        continue

    for i, n in enumerate(numberOfNodes):
        mean, std, count = paired_summaries[(rt, baselineRt, n, "DuplicateRate")]
        if count:
            plt.text(n, duplicateRates_dict[rt][i] + 0.5, f'{mean:+.1f} pp', ha='center', fontsize=8)

plt.xlabel('#nodes')
plt.ylabel('Duplicate rate (%)')
plt.legend()
plt.title('Duplicate Rate')

###########################################################
# 6) Show all the plots at once
###########################################################
plt.show()
