#!/usr/bin/env python3
"""Compare what a received frame does to a running transmit delay (Config.TX_BACKOFF), paired by node layout.

Variants:
  stock        the simulator's defaults
  redraw       the firmware today
  resume       the proposed alternative
  redraw-lazy  redraw, but a queued duplicate is only dropped when its turn comes
  resume-lazy  resume, with the same late dropping

python3 backoffCompare.py --nodes 30 60 100 --periods 100 300 900 --reps 20 --out out/backoff.csv
"""
import argparse
import csv
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

import lib.phy
from lib.config import CONFIG as conf  # lib.phy reads the module-level config
from lib.discrete_event_sim import DiscreteEventSim
from lib.node import MESHTASTIC_ROLE, default_generate_node_list

VARIANTS = {
    "stock": ("UNINTERRUPTED", False),
    "redraw": ("REDRAW", True),
    "resume": ("RESUME", True),
    "redraw-lazy": ("REDRAW", False),
    "resume-lazy": ("RESUME", False),
}


def default_jobs():
    return max(1, (os.cpu_count() or 1) // 2)


def set_preset(config, preset):
    """Select a modem preset, with the carrier frequency that Config derives from it"""
    config.MODEM_PRESET = preset
    config.FREQ = config.REGION["freq_start"] + config.current_preset["bw"] * config.CHANNEL_NUM


def metrics(r):
    """The CSV columns for the results of one run, NaN where nothing was sent or received"""
    delays = np.array(r["delays"]) / 1000
    messages = r["messageSeq"]
    return dict(
        messages=messages, sent=r["sent"],
        reachable=100 * r["reachableDeliveryRate"], queueDrop=100 * r["txQueueDropRate"],
        delay=delays.mean() if len(delays) else np.nan,
        delayP90=np.percentile(delays, 90) if len(delays) else np.nan,
        collision=100 * r["collisionRate"], duplicate=100 * r["duplicateRate"],
        txPerMsg=r["sent"] / messages if messages else np.nan,
        channelUtil=100 * np.mean([n.airUtilization for n in r["nodes"]]) / r["simulationDuration"],
        grace=r["graceDuration"] / 1000)


def run(job):
    variant, nodes, period, rep, opts = job
    conf.TX_BACKOFF, conf.CANCEL_DUPES_IN_QUEUE = VARIANTS[variant]
    conf.NR_NODES, conf.PERIOD, conf.SEED = nodes, period * 1000, rep
    conf.SIMTIME = opts["simtime"] * 60000
    conf.XSIZE = conf.YSIZE = opts["size"]
    set_preset(conf, opts["preset"])
    lib.phy.NUM_SYM_CAD = opts["cad"]
    random.seed(rep)
    layout = default_generate_node_list(conf)
    for i in random.sample(range(nodes), round(nodes * opts["routers"] / 100)):
        layout[i].role = MESHTASTIC_ROLE.ROUTER
    random.seed(rep + 100000)
    began = time.time()
    sim = DiscreteEventSim(conf, layout)
    sim.run_simulation()
    return dict(variant=variant, nodes=nodes, period=period, rep=rep, **metrics(sim.get_results()),
                wall=time.time() - began)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["stock", "redraw", "resume"], choices=VARIANTS)
    ap.add_argument("--nodes", nargs="+", type=int, default=[30, 60, 100])
    ap.add_argument("--periods", nargs="+", type=int, default=[100, 300, 900], help="mean seconds between a node's messages")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--simtime", type=int, default=30, help="minutes")
    ap.add_argument("--size", type=int, default=15000, help="side of the area in m")
    ap.add_argument("--preset", default="LONG_FAST")
    ap.add_argument("--cad", type=int, default=lib.phy.NUM_SYM_CAD, help="CAD symbols, 4 in current firmware")
    ap.add_argument("--routers", type=float, default=0, help="percentage of nodes")
    ap.add_argument("--jobs", type=int, default=default_jobs())
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    opts = {k: getattr(a, k) for k in ("simtime", "size", "preset", "cad", "routers")}
    jobs = [(v, n, p, rep, opts) for rep in range(a.reps) for p in a.periods for n in a.nodes for v in a.variants]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f, Pool(a.jobs, maxtasksperchild=4) as pool:
        writer = None
        for i, row in enumerate(pool.imap_unordered(run, jobs), 1):
            if writer is None:
                writer = csv.DictWriter(f, row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(f"\r{i}/{len(jobs)}", end="", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
