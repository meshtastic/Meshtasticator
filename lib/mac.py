import logging
import random

from lib.phy import airtime, get_current_slot_time

logger = logging.getLogger(__name__)

# checked as of tag v2.7.15.567b8ea in meshtastic-firmware repo
CWmin = 3
CWmax = 8
PR12544_CWmin = 0
PR12544_CWmax = 4
PR12544_REBROADCAST_BRACKET = 32
PROCESSING_TIME_MSEC = 4500


def set_transmit_delay(node, packet):  # from RadioLibInterface::setTransmitDelay
    for p in reversed(node.packetsAtN[node.nodeid]):
        if p.seq == packet.seq and p.rssiAtN[node.nodeid] != 0 and p.receivedAtN[node.nodeid] is True:
            return get_tx_delay_msec_weighted(node, p.rssiAtN[node.nodeid])  # weighted waiting based on RSSI
    return get_tx_delay_msec(node)


def get_tx_delay_msec_weighted(node, rssi, rng=random):  # from RadioInterface::getTxDelayMsecWeighted
    snr = rssi - node.conf.NOISE_LEVEL
    if node.conf.SELECTED_ROUTER_TYPE == node.conf.ROUTER_TYPE.MESHTASTIC_PR12544:
        snr = max(-20, min(snr, 10))
        CWsize = int((int(snr) + 20) * (PR12544_CWmax - PR12544_CWmin) / 30 + PR12544_CWmin)
        slot_time_msec = get_current_slot_time()
        if node.is_router:
            delay_slots = rng.randrange(2 * CWsize, 2 * (CWsize + PR12544_CWmax))
        else:
            low = CWsize * PR12544_REBROADCAST_BRACKET
            high = (CWsize + 1) * PR12544_REBROADCAST_BRACKET
            if CWsize == PR12544_CWmax:
                high += 96
            delay_slots = 4 * PR12544_CWmax + rng.randrange(low, high)
        return delay_slots * slot_time_msec

    SNR_MIN = -20
    SNR_MAX = 10
    slot_time_msec = get_current_slot_time()
    if snr < SNR_MIN:
        logger.debug(f'{node.env.now:.3f} Node {node.nodeid} clamping to Minimum SNR at RSSI of {rssi} dBm')
        snr = SNR_MIN
    if snr > SNR_MAX:
        logger.debug(f'{node.env.now:.3f} Node {node.nodeid} clamping to Maximum SNR at RSSI of {rssi} dBm')
        snr = SNR_MAX

    CWsize = int((snr - SNR_MIN) * (CWmax - CWmin) / (SNR_MAX - SNR_MIN) + CWmin)

    if node.is_router:
        delay = rng.randint(0, 2 * CWsize) * slot_time_msec
        logger.debug(f'{node.env.now:.3f} Node {node.nodeid} is router, has CW size {CWsize} and picked {delay=}')
    else:
        max_router_delay = 2 * CWmax * slot_time_msec
        delay = max_router_delay + rng.randint(0, 2 ** CWsize) * slot_time_msec
        logger.debug(f'{node.env.now:.3f} Node {node.nodeid} is not router, has CW size {CWsize} and picked {delay=}')
    return delay


def get_tx_delay_msec(node):  # from RadioInterface::getTxDelayMsec
    # channelUtilizationPercent is actually computed based on the last CHANNEL_UTILIZATION_PERIODS, summing
    # the utilization of those periods. In v2.7.15.567b8ea this macro is 6, with SECONDS_PER_PERIOD 3600
    channelUtil = node.airUtilization / node.env.now * 100 if node.env.now else 0
    if node.conf.SELECTED_ROUTER_TYPE == node.conf.ROUTER_TYPE.MESHTASTIC_PR12544:
        CWsize = int(channelUtil * PR12544_CWmax / 100)
        low = CWsize * PR12544_REBROADCAST_BRACKET
        high = (CWsize + 1) * PR12544_REBROADCAST_BRACKET
        if CWsize == PR12544_CWmax:
            high += 96
        return random.randrange(low, high) * get_current_slot_time()

    CWsize = int(channelUtil * (CWmax - CWmin) / 100 + CWmin)
    CW = random.randint(0, 2 ** CWsize)
    logger.debug(f'{node.env.now:.3f} Current channel utilization is {channelUtil}, so picked {CWsize=} and {CW=}')
    return CW * get_current_slot_time()


def get_retransmission_msec(node, packet):  # from RadioInterface::getRetransmissionMsec
    preset = node.conf.current_preset
    packetAirtime = int(airtime(node.conf, preset["sf"], preset["cr"], packet.packetLen, preset["bw"]))
    channelUtil = node.airUtilization / node.env.now * 100 if node.env.now else 0
    if node.conf.SELECTED_ROUTER_TYPE == node.conf.ROUTER_TYPE.MESHTASTIC_PR12544:
        CWsize = int(channelUtil * PR12544_CWmax / 100)
        bracket_slots = (CWsize + 1) * PR12544_REBROADCAST_BRACKET
        if CWsize == PR12544_CWmax:
            bracket_slots += 96
        router_slots = 4 * PR12544_CWmax
        mid_cw_slots = PR12544_REBROADCAST_BRACKET * int((PR12544_CWmax + PR12544_CWmin) / 2 + 1)
        return 2 * packetAirtime + (bracket_slots + router_slots + mid_cw_slots) * get_current_slot_time() + PROCESSING_TIME_MSEC

    CWsize = int(channelUtil * (CWmax - CWmin) / 100 + CWmin)
    return 2 * packetAirtime + (2 ** CWsize + 2 * CWmax + 2 ** (int((CWmax + CWmin) / 2))) * get_current_slot_time() + PROCESSING_TIME_MSEC

# NOTE: there is a getTxDelayMsecWeightedWorst function that we haven't implemented yet.
