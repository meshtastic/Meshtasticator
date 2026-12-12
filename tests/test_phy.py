import unittest
from types import SimpleNamespace

import lib.phy

class TestPhy(unittest.TestCase):

    def test_path_loss_estimator(self):
        # make sure we reject invalid model selection integers
        from lib.config import CONFIG
        conf = CONFIG

        model = -1 # invalid model
        self.assertRaises(ValueError, lib.phy.estimate_path_loss, conf, 50, 915, 3, 3, model)
        model = 7 # invalid model
        self.assertRaises(ValueError, lib.phy.estimate_path_loss, conf, 50, 915, 3, 3, model)
        model = 10 # invalid model
        self.assertRaises(ValueError, lib.phy.estimate_path_loss, conf, 50, 915, 3, 3, model)
        model = -10 # invalid model
        self.assertRaises(ValueError, lib.phy.estimate_path_loss, conf, 50, 915, 3, 3, model)

        # TODO: hardcode some expected values for the calculations across different
        # models, to detect unintended changes. This also requires verifying
        # the calculations are correct.
    def test_timing_collision_uses_milliseconds_and_strict_boundary(self):
        conf = SimpleNamespace(NPREAM=16)
        env = SimpleNamespace(now=1000.0)
        packet = SimpleNamespace(sf=11, bw=125000)
        threshold = env.now + 180.224

        for end_time, expected in (
            (env.now - 1, False),
            (env.now + 1, False),
            (threshold - 0.001, False),
            (threshold, False),
            (threshold + 0.001, True),
        ):
            with self.subTest(end_time=end_time):
                other = SimpleNamespace(endTime=end_time)
                self.assertEqual(lib.phy.timing_collision(conf, env, packet, other), expected)

    def test_check_collision_respects_preamble_timing(self):
        conf = SimpleNamespace(NPREAM=16, COLLISION_DUE_TO_INTERFERENCE=False)
        env = SimpleNamespace(now=1000.0)
        def packet(end_time):
            return SimpleNamespace(
                sf=11, bw=125000, freq=908750000, endTime=end_time,
                rssiAtN=[-100], collidedAtN=[False], seq=1, unique_packet_seq=1, txNodeId=1,
            )

        for end_time, expected in ((1100.0, False), (1200.0, True)):
            with self.subTest(end_time=end_time):
                current = packet(0)
                other = packet(end_time)
                collided = lib.phy.check_collision(conf, env, current, 0, [[other]])
                self.assertEqual(bool(collided), expected)
                self.assertEqual(current.collidedAtN[0], expected)
                self.assertEqual(other.collidedAtN[0], expected)

    def test_rootFinder(self):
        # double-check we can find the roots of some polynomials
        message = "sanity-check Newton-Raphson root-finding implementation"
        tolerance = 0.0000001

        def poly1(x):
            ''' roots at x=-3, 0, 2.5 '''
            return (x+3)*(x-2.5)*x

        # should find -3
        res = lib.phy.rootFinder(poly1, -3.5, tol=tolerance)
        diff = abs(res - -3)
        self.assertLess(diff, tolerance, message)

        # should find 0
        res = lib.phy.rootFinder(poly1, -1, tol=tolerance)
        diff = abs(res - 0)
        self.assertLess(diff, tolerance, message)

        # should find 2.5
        res = lib.phy.rootFinder(poly1, 3, tol=tolerance)
        diff = abs(res - 2.5)
        self.assertLess(diff, tolerance, message)


if __name__ == '__main__':
    unittest.main()
