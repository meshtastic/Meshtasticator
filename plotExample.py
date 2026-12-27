#!/usr/bin/env python3
import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

try:
    matplotlib.use("TkAgg")
except ImportError:
    print('Tkinter is needed. Install python3-tk with your package manager.')

hopLimits = [1, 2, 3, 4, 5, 6, 7]
nrNodes = [3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25]
modem = "LONG_FAST"
router = "MESHTASTIC"
collisionRates = [[] for _ in hopLimits]
collisionStds = [[] for _ in hopLimits]
delivery = [[] for _ in hopLimits]
deliveryStds = [[] for _ in hopLimits]
duplicateRates = [[] for _ in hopLimits]
duplicateRateStds = [[] for _ in hopLimits]
meanDelays = [[] for _ in hopLimits]
delayStds = [[] for _ in hopLimits]
meanTxAirUtils = [[] for _ in hopLimits]
txAirUtilsStds = [[] for _ in hopLimits]


for hi, h in enumerate(hopLimits):
    for n in nrNodes:
        fname = f"out/report/{router}_hopLimit{h}/simReport_{modem}_{n}_{router}.csv"
        data = pd.read_csv(fname, header=0)
        collisionRates[hi].append(np.nanmean(data["CollisionRate"]))
        collisionStds[hi].append(np.nanstd(data["CollisionRate"]))
        delivery[hi].append(np.nanmean(data["ReachableDeliveryRate"]))
        deliveryStds[hi].append(np.nanstd(data["ReachableDeliveryRate"]))
        duplicateRate = data["DuplicateRate"] if "DuplicateRate" in data else 100 - data["Usefulness"]
        duplicateRates[hi].append(np.nanmean(duplicateRate))
        duplicateRateStds[hi].append(np.nanstd(duplicateRate))
        meanDelays[hi].append(np.nanmean(data["meanDelay"]))
        delayStds[hi].append(np.nanstd(data["meanDelay"]))
        meanTxAirUtils[hi].append(np.nanmean(data["meanTxAirUtil"]))
        txAirUtilsStds[hi].append(np.nanstd(data["meanTxAirUtil"]))

for hi, h in enumerate(hopLimits):
    plt.errorbar(nrNodes, collisionRates[hi], collisionStds[hi], color=plt.cm.tab10(hi), capsize=3, elinewidth=0.5, capthick=0.5, label=str(h))
plt.legend(title="HopLimit")
plt.xlabel("#nodes")
plt.ylabel("Collision rate (%)")

plt.figure()
for hi, h in enumerate(hopLimits):
    plt.errorbar(nrNodes, delivery[hi], deliveryStds[hi], color=plt.cm.tab10(hi), capsize=3, elinewidth=0.5, capthick=0.5, label=str(h))
plt.legend(title="HopLimit")
plt.xlabel("#nodes")
plt.ylabel("delivery (%)")

plt.figure()
for hi, h in enumerate(hopLimits):
    plt.errorbar(nrNodes, duplicateRates[hi], duplicateRateStds[hi], color=plt.cm.tab10(hi), capsize=3, elinewidth=0.5, capthick=0.5, label=str(h))
plt.legend(title="HopLimit")
plt.xlabel("#nodes")
plt.ylabel("Duplicate rate (%)")

plt.figure()
for hi, h in enumerate(hopLimits):
    plt.errorbar(nrNodes, meanDelays[hi], delayStds[hi], color=plt.cm.tab10(hi), capsize=3, elinewidth=0.5, capthick=0.5, label=str(h))
plt.legend(title="HopLimit")
plt.xlabel("#nodes")
plt.ylabel("Average delay (ms)")

plt.figure()
for hi, h in enumerate(hopLimits):
    plt.errorbar(nrNodes, meanTxAirUtils[hi], txAirUtilsStds[hi], color=plt.cm.tab10(hi), capsize=3, elinewidth=0.5, capthick=0.5, label=str(h))
plt.legend(title="HopLimit")
plt.xlabel("#nodes")
plt.ylabel("Average Tx air utilization per node (ms)")

plt.show()
