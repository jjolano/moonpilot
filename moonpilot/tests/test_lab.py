import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from openpilot.common.realtime import DT_CTRL

from moonpilot import lab
from moonpilot.lab import lag_s, reversals_per_s
from moonpilot.lab.estimators import _fresh_lead_samples
from moonpilot.lab.routes import expand


class TestLabMetrics(unittest.TestCase):
  def test_reversals_count_direction_changes_and_skip_holds(self):
    # up, hold, up, down, hold, down, up: two direction changes in one run of 7 frames.
    x = np.array([0.0, 1.0, 1.0, 2.0, 1.0, 1.0, 0.0, 3.0])
    self.assertAlmostEqual(reversals_per_s(x, np.ones(len(x), dtype=bool)), 2 / (len(x) * DT_CTRL))

  def test_reversals_never_count_across_a_masked_gap(self):
    x = np.array([0.0, 1.0, 2.0, 0.0, -1.0, -2.0])
    mask = np.array([True, True, True, False, True, True])
    # inside each run the command only moves one way; the drop across the gap is not a reversal.
    self.assertEqual(reversals_per_s(x, mask), 0.0)

  def test_lag_recovers_a_known_delay_below_one_frame(self):
    t = np.arange(0, 60, DT_CTRL)
    ref = np.sin(2 * np.pi * 0.3 * t) + 0.5 * np.sin(2 * np.pi * 0.11 * t)
    delay = 0.037
    x = np.interp(t - delay, t, ref)
    self.assertAlmostEqual(lag_s(ref, x, np.ones(len(t), dtype=bool)), delay, delta=0.002)

  def test_filesystem_route_sets_use_the_requested_root(self):
    with tempfile.TemporaryDirectory() as root:
      (Path(root) / "000003f8--0").mkdir()
      (Path(root) / "000003f8--0" / "rlog.zst").touch()
      self.assertEqual(expand(["all"], root=root), ["000003f8"])
      self.assertEqual(expand(["claims"], root=root), ["000003f8"])

  def test_the_cache_is_keyed_by_the_root_as_well_as_the_route(self):
    """The same route id under another root is another drive (same segment names, different content)."""
    with tempfile.TemporaryDirectory() as cache, tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
      segs = lambda route, root: [os.path.join(root, f"{route}--0", "rlog.zst")]  # noqa: E731
      with mock.patch.object(lab, "DEFAULT_CACHE", cache), mock.patch.object(lab, "segments", segs):
        first = lab.cached("r", "x", 1, a, lambda s: {"v": np.array([1.0])})
        second = lab.cached("r", "x", 1, b, lambda s: {"v": np.array([2.0])})
        again = lab.cached("r", "x", 1, a, lambda s: {"v": np.array([9.0])})
      self.assertEqual((first["v"][0], second["v"][0], again["v"][0]), (1.0, 2.0, 1.0))

  def test_lead_replay_uses_fresh_radar_stamps(self):
    calls = []

    class Estimator:
      def update(self, lead, t):
        calls.append((lead, t))
        return t, 0.0

    radar = SimpleNamespace(leadOne=1, leadTwo=2)
    with mock.patch("moonpilot.lab.estimators.LeadAccelEstimator", Estimator):
      rows = list(_fresh_lead_samples([(1_000_000_000, radar), (1_000_000_000, radar), (1_130_000_000, radar)]))
    self.assertEqual(len(rows), 2)
    self.assertAlmostEqual(rows[0][0], 1.0)
    self.assertAlmostEqual(rows[1][0], 1.13)
    self.assertEqual(calls, [(1, rows[0][0]), (2, rows[0][0]), (1, rows[1][0]), (2, rows[1][0])])


if __name__ == "__main__":
  unittest.main()
