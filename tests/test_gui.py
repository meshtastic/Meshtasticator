import unittest
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
with patch("matplotlib.use"):
    from lib import gui

from matplotlib.backend_bases import MouseEvent
import matplotlib.pyplot as plt

from lib.packet import MeshMessage, NODENUM_BROADCAST


class TestSchedulePlot(unittest.TestCase):
    def test_destination_labels_and_legend_persist_between_schedules(self):
        messages = [
            MeshMessage(0, 2, 100, 1),
            MeshMessage(0, NODENUM_BROADCAST, 105, 2),
            MeshMessage(2, 0, 110, 3),
            MeshMessage(0, 1, 500, 4),
        ]
        packets = [
            SimpleNamespace(seq=1, origTxNodeId=0, destId=2, txNodeId=0, isAck=False, requestId=None, startTime=100, endTime=130),
            SimpleNamespace(seq=2, origTxNodeId=0, destId=NODENUM_BROADCAST, txNodeId=0, isAck=False, requestId=None, startTime=105, endTime=135),
            SimpleNamespace(seq=3, origTxNodeId=2, destId=0, txNodeId=2, isAck=True, requestId=1, startTime=110, endTime=140),
            SimpleNamespace(seq=4, origTxNodeId=0, destId=1, txNodeId=0, isAck=False, requestId=None, startTime=500, endTime=530),
        ]
        for packet in packets:
            packet.timeOnAir = packet.endTime - packet.startTime
            packet.collidedAtN = [False] * 3
            packet.receivedAtN = [False] * 3

        with patch.object(gui, "scheduleIdx", 0), patch.object(gui, "move_figure"), \
             patch.object(plt, "show"):
            gui.plot_schedule(SimpleNamespace(NR_NODES=3), packets, messages)
            fig = plt.gcf()
            self.addCleanup(plt.close, fig)
            labels = [text.get_text() for text in fig.axes[0].texts]
            self.assertIn("0->2", labels)
            self.assertIn("2->0", labels)
            self.assertIn("2", labels)
            self.assertFalse(any("4294967295" in label for label in labels))
            legend = fig.legends[0]
            self.assertEqual([text.get_text() for text in legend.get_texts()],
                             ["Data", "ACK", "Reception", "Collision"])

            fig.canvas.callbacks.process(
                "button_press_event", MouseEvent("button_press_event", fig.canvas, 0, 0, dblclick=True)
            )
            self.assertIn("0->1", [text.get_text() for text in fig.axes[0].texts])
            self.assertIs(fig.legends[0], legend)

    def test_delayed_ack_chain_and_intervening_traffic_share_frame(self):
        messages = [
            MeshMessage(0, 2, 100, 10),
            MeshMessage(1, NODENUM_BROADCAST, 200, 20),
            MeshMessage(2, 0, 300, 30),
            MeshMessage(0, 2, 500, 40),
            MeshMessage(1, 0, 800, 50),
        ]
        packets = []
        for message, request_id in zip(messages, (None, None, 10, 30, None)):
            packets.append(SimpleNamespace(
                seq=message.seq, origTxNodeId=message.origTxNodeId,
                destId=message.destId, txNodeId=message.origTxNodeId,
                isAck=request_id is not None, requestId=request_id,
                startTime=message.genTime, endTime=message.genTime + 30,
                timeOnAir=30, collidedAtN=[False] * 3, receivedAtN=[False] * 3,
            ))
        with patch.object(gui, "scheduleIdx", 0), patch.object(gui, "move_figure"), \
             patch.object(plt, "show"):
            gui.plot_schedule(SimpleNamespace(NR_NODES=3), packets, messages)
            fig = plt.gcf()
            self.addCleanup(plt.close, fig)
            self.assertIn("1/2", fig._suptitle.get_text())
            labels = [text.get_text() for text in fig.axes[0].texts]
            for seq in ("10", "20", "30", "40"):
                self.assertIn(seq, labels)
            self.assertNotIn("50", labels)
            fig.canvas.callbacks.process(
                "button_press_event", MouseEvent("button_press_event", fig.canvas, 0, 0, dblclick=True)
            )
            self.assertIn("50", [text.get_text() for text in fig.axes[0].texts])

    def test_transitive_overlap_and_unsent_ack(self):
        messages = [
            MeshMessage(0, 2, 100, 1),
            MeshMessage(1, NODENUM_BROADCAST, 120, 2),
            MeshMessage(2, NODENUM_BROADCAST, 140, 3),
            MeshMessage(2, 0, 105, 4),
        ]
        packets = [
            SimpleNamespace(
                seq=message.seq, origTxNodeId=message.origTxNodeId,
                destId=message.destId, txNodeId=message.origTxNodeId,
                isAck=message.seq == 4, requestId=1 if message.seq == 4 else None,
                startTime=message.genTime,
                endTime=0 if message.seq == 4 else message.genTime + 30,
                timeOnAir=30, collidedAtN=[False] * 3, receivedAtN=[False] * 3,
            )
            for message in messages
        ]
        with patch.object(gui, "move_figure"), patch.object(plt, "show"):
            gui.plot_schedule(SimpleNamespace(NR_NODES=3), packets, messages)
            fig = plt.gcf()
            self.addCleanup(plt.close, fig)
            self.assertIn("1/1", fig._suptitle.get_text())
            labels = [text.get_text() for text in fig.axes[0].texts]
            for seq in ("1", "2", "3", "4"):
                self.assertIn(seq, labels)
            self.assertNotIn("2->0", labels)

    def test_no_transmitted_messages_does_not_open_a_plot(self):
        messages = [MeshMessage(0, 1, 100, 1)]
        with patch.object(plt, "figure") as figure:
            gui.plot_schedule(SimpleNamespace(NR_NODES=2), [], messages)
        figure.assert_not_called()


if __name__ == "__main__":
    unittest.main()
