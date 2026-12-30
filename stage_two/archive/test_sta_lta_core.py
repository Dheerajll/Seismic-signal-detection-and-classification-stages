from collections import deque
import math
import unittest
import warnings
warnings.filterwarnings('ignore')
FS = 50
NSTA = FS
NLTA = 30 * FS


def sta_lta_core(samples):
    sta = deque()
    lta = deque()
    sta_sum = 0.0
    lta_sum = 0.0

    for sample in samples:
        if sample is None or any(
            v is None or not math.isfinite(v) for v in sample
        ):
            sta.clear()
            lta.clear()
            sta_sum = lta_sum = 0.0
            yield None
            continue

        z, n, e = sample
        power = (z*z + n*n + e*e) / 3.0

        sta.append(power)
        sta_sum += power
        if len(sta) > NSTA:
            sta_sum -= sta.popleft()

        lta.append(power)
        lta_sum += power
        if len(lta) > NLTA:
            lta_sum -= lta.popleft()

        if len(lta) < NLTA or lta_sum <= 0:
            yield None
        else:
            yield (sta_sum / NSTA) / (lta_sum / NLTA)


class TestSTALTA(unittest.TestCase):

    def test_constant_background(self):
        ratios = list(sta_lta_core([(1, 1, 1)] * 2000))
        self.assertIsNone(ratios[1498])
        
        self.assertAlmostEqual(ratios[1499], 1.0)#type:ignore
        self.assertAlmostEqual(ratios[-1], 1.0)#type:ignore
        
    def test_energy_increase(self):
        samples = [(1, 1, 1)] * 2000 + [(3, 3, 3)] * 100
        ratios = list(sta_lta_core(samples))
        self.assertGreater(max(r for r in ratios if r is not None), 3)

    def test_component_order(self):
        a = [(1, 2, 3)] * 1600 + [(4, 2, 1)] * 100
        b = [(3, 1, 2)] * 1600 + [(1, 4, 2)] * 100
        self.assertEqual(list(sta_lta_core(a)), list(sta_lta_core(b)))

    def test_gap_resets_warmup(self):
        samples = [(1, 1, 1)] * 2000 + [None] + [(1, 1, 1)] * 100
        ratios = list(sta_lta_core(samples))
        self.assertIsNone(ratios[-1])


if __name__ == "__main__":
    unittest.main(verbosity=2)